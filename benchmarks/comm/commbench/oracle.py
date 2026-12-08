# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT

"""Independent communication lower bounds and deterministic schedule search.

The lower bound uses only necessary data movement and specified physical caps.
The upper estimate is a witness in a separate, explicitly modeled machine. It
does not imply that a backend exposes or can attain that particular schedule.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
import hashlib
from itertools import combinations
import json
import math
from time import monotonic
from typing import Callable

from ._schedule import (
    _Placement,
    _Reservation,
    _Route,
    _Task,
    _as_schedule,
    _greedy,
    _ready_order,
    _refine,
    _seed,
    _tail_lengths,
    _wall,
    verify_schedule,
)
from .cases import Case, RankPlacement
from .topology import Service, Topology


@dataclass(frozen=True)
class _Value:
    source: int
    readers: tuple[int, ...]
    size: int


@dataclass(frozen=True)
class _Reduction:
    sources: tuple[int, ...]
    readers: tuple[int, ...]
    size: int


@dataclass(frozen=True)
class _Semantics:
    values: tuple[_Value, ...]
    reductions: tuple[_Reduction, ...] = ()


def _semantics(case: Case) -> _Semantics:
    ranks = tuple(rank.rank for rank in case.ranks)
    shard = case.shard_bytes
    element = case.bytes_per_element
    operation = case.operation
    if operation == "barrier":
        return _Semantics(())
    if operation == "broadcast":
        values = (_Value(case.root, ranks, shard),)
    elif operation in {"gather", "all_gather", "all_gatherv", "directed_gather"}:
        readers = (case.root,) if operation == "gather" else ranks
        if operation == "directed_gather":
            readers = case.receivers
        counts = {rank: n * element for rank, n in zip(ranks, case.counts)}
        values = tuple(_Value(rank, readers, counts.get(rank, shard)) for rank in ranks)
    elif operation == "scatter":
        values = tuple(_Value(case.root, (rank,), shard) for rank in ranks)
    elif operation == "all_to_all":
        values = tuple(_Value(src, (dst,), shard) for src in ranks for dst in ranks)
    elif operation in {"all_to_allv", "p2p"}:
        values = tuple(_Value(src, (dst,), count * element) for src, dst, count in case.transfers)
    elif operation in {"reduce", "all_reduce", "reduce_scatter"}:
        groups = tuple((rank,) for rank in ranks) if operation == "reduce_scatter" else (
            ((case.root,),) if operation == "reduce" else (ranks,)
        )
        return _Semantics((), tuple(_Reduction(ranks, group, shard) for group in groups if shard))
    else:
        raise ValueError(f"no oracle semantics for operation {operation!r}")
    return _Semantics(tuple(v for v in values if v.size and v.readers))


def _return_exchange(case: Case, forward: _Semantics) -> _Semantics | None:
    if case.pipeline != "round_trip":
        return None
    # AllToAll(V) delivers each input shard to exactly one peer. The adapter
    # swaps that first request's input and output split vectors for the return.
    return _Semantics(tuple(_Value(dst, (value.source,), value.size)
                            for value in forward.values for dst in value.readers))


def _subset_choices(nodes: tuple[int, ...]) -> tuple[frozenset[int], ...]:
    """Every nontrivial directional cut on small allocations, singleton cuts otherwise."""
    if len(nodes) <= 8:
        return tuple(frozenset(group) for size in range(1, len(nodes))
                     for group in combinations(nodes, size))
    singles = tuple(frozenset((node,)) for node in nodes)
    roster = frozenset(nodes)
    return singles + tuple(roster - single for single in singles)


def _necessary_payload(semantic: _Semantics, location: dict[int, int],
                       left: frozenset[int], right: set[int]) -> int:
    payload = sum(value.size for value in semantic.values
                  if location[value.source] in left and
                  any(location[rank] in right for rank in value.readers))
    # An arbitrary fixed-width partial of each output shard may influence
    # the final result. One reduced shard suffices per cut direction.
    return payload + sum(reduction.size for reduction in semantic.reductions
                         if any(location[rank] in left for rank in reduction.sources)
                         and any(location[rank] in right for rank in reduction.readers))


def _cut(semantic: _Semantics, ranks: tuple[RankPlacement, ...],
         topology: Topology, rails: str) -> dict:
    host = {rank.rank: rank.node for rank in ranks}
    nodes = tuple(sorted(set(host.values())))
    candidates = []
    for left in _subset_choices(nodes):
        right = set(nodes) - left
        payload = _necessary_payload(semantic, host, left, right)
        left_ports = sum(topology.host_ports(ranks, node, rails) for node in left)
        right_ports = sum(topology.host_ports(ranks, node, rails) for node in right)
        capacities = []
        if topology.tx_bps is not None:
            capacities.append(left_ports * topology.tx_bps)
        if topology.rx_bps is not None:
            capacities.append(right_ports * topology.rx_bps)
        if topology.fabric_cap_bps is not None:
            capacities.append(topology.fabric_cap_bps)
        rate = min(capacities) if capacities else None
        service = (payload * 10**9 / rate) if rate and payload else 0.0
        candidates.append(dict(from_nodes=sorted(left), to_nodes=sorted(right), bytes=payload,
                               tx_ports=left_ports, rx_ports=right_ports,
                               capacity_bytes_per_second=rate, lower_ns=service))
    top = max(candidates, key=lambda candidate: candidate["lower_ns"], default=None)
    # If this is explicitly one shared bidirectional fabric, the host-singleton
    # incident directions both consume it; adding all singleton cuts would
    # charge multicast shards more than once.
    combined = 0.0
    if topology.fabric_cap_bps is not None:
        per_cut = {(tuple(x["from_nodes"]), tuple(x["to_nodes"])): x["bytes"] for x in candidates}
        combined = max(((size + per_cut.get((right, left), 0)) * 10**9 / topology.fabric_cap_bps
                        for (left, right), size in per_cut.items()), default=0.0)
    return dict(lower_ns=max(top["lower_ns"] if top else 0.0, combined),
                strongest_direction=top, bidirectional_fabric_lower_ns=combined,
                evaluated_directional_cuts=len(candidates),
                unknown_port_service=(len(nodes) > 1 and topology.tx_bps is None
                                      and topology.rx_bps is None
                                      and topology.fabric_cap_bps is None))


def _local_cut_capacity(left: frozenset[int], right: set[int], topology: Topology) -> float | None:
    def by_socket(groups):
        sockets = {}
        for group in groups:
            socket, die = divmod(group, topology.dies_per_socket)
            sockets.setdefault(socket, []).append(die)
        return sockets

    capacity = 0.0
    destinations = by_socket(right)
    for source, source_dies in by_socket(left).items():
        for target, target_dies in destinations.items():
            if source != target:
                rates = topology.socket_link_cap_bps
                if rates is None:
                    return None
                # All pairs on these sides can use the same directed socket
                # link. Its capacity is counted once, including unused dies.
                capacity += rates[int(source > target)]
            else:
                rates = topology.die_link_cap_bps
                if rates is None:
                    return None
                capacity += sum(rates[int(a > b)] for a in source_dies for b in target_dies)
    return capacity


def _local_cut(semantic: _Semantics, ranks: tuple[RankPlacement, ...], topology: Topology) -> dict:
    if len({rank.node for rank in ranks}) > 1:
        return dict(lower_ns=0.0, scope="single-node bound not applied to network routing")
    sockets = tuple(range(topology.sockets))
    # Any nontrivial partition of a multi-socket node has at least one
    # possible directed socket crossing, even if its ranks share a socket.
    required_cap = topology.socket_link_cap_bps if len(sockets) > 1 else topology.die_link_cap_bps
    if required_cap is None:
        return dict(lower_ns=0.0, scope="no certified local link capacity")
    width = topology.dies_per_socket
    dies = tuple(range(len(sockets) * width))
    location = {rank.rank: rank.socket * width + rank.die for rank in ranks}
    # Keep whole-socket cuts even when the bounded die enumeration only
    # visits singleton partitions. Pure cuts keep their existing receipt.
    partitions = {}
    for left in _subset_choices(sockets):
        members = frozenset(die for die in dies if die // width in left)
        partitions[members] = dict(scope="directed-socket-links", from_groups=sorted(left),
                                   to_groups=sorted(set(sockets) - left))
    if len(sockets) == 1 or width > 1:
        for left in _subset_choices(dies):
            if left in partitions:
                continue
            right = set(dies) - left
            if len(sockets) == 1:
                partitions[left] = dict(scope="directed-die-links", from_groups=sorted(left),
                                        to_groups=sorted(right))
            else:
                partitions[left] = dict(scope="directed-socket-and-die-links",
                                        from_dies=[list(divmod(die, width)) for die in sorted(left)],
                                        to_dies=[list(divmod(die, width)) for die in sorted(right)])

    candidates = []
    for left, receipt in partitions.items():
        right = set(dies) - left
        capacity = _local_cut_capacity(left, right, topology)
        if capacity is None:
            continue
        amount = _necessary_payload(semantic, location, left, right)
        candidates.append(dict(lower_ns=amount * 10**9 / capacity, bytes=amount,
                               capacity_bytes_per_second=capacity, **receipt))
    return max(candidates, key=lambda row: row["lower_ns"],
               default=dict(lower_ns=0.0, scope="directed-die-links"))


def _service_time(amount: int, rate: float) -> int:
    return math.ceil(amount * 10**9 / rate)


def _rank_compute(rank: int) -> str:
    return f"rank{rank}:compute-team"


def _control(rank: int, owner: str) -> tuple[str, str]:
    if owner == "dedicated":
        return (f"rank{rank}:progress-owner", "owner_cpu")
    return (_rank_compute(rank), "caller_progress_cpu")


def _pool(value: str) -> str:
    return "ddr" if value == "default" else value


def _serial_route(method: str, service: Service, amount: int,
                  limits: tuple[tuple[str, float], ...], control: tuple[tuple[str, str], ...],
                  compute: int | None = None) -> _Route:
    # Several operations can share one physical resource even when they
    # traverse different logical links. If this operation touches the same
    # resource more than once, reserve for both services.
    resource_time: dict[str, float] = {}
    for resource, rate in limits:
        resource_time[resource] = resource_time.get(resource, 0.0) + amount * 10**9 / rate
    tail_ns = max(_service_time(amount, service.rate),
                  math.ceil(max(resource_time.values(), default=0.0))) + service.startup_ns
    uses = [_Reservation(resource, service.issue_ns, tail_ns) for resource in resource_time if tail_ns]
    uses.extend(_Reservation(name, 0, service.issue_ns, category)
                for name, category in dict.fromkeys(control) if service.issue_ns)
    elapsed = service.issue_ns + tail_ns
    if compute is not None and elapsed:
        uses.append(_Reservation(_rank_compute(compute), 0, elapsed, "compute_cpu"))
    return _Route(method, elapsed, tuple(uses))


def _fixed_route(method: str, rank: int, duration: int, category: str) -> _Route:
    return _Route(method, duration, (
        _Reservation(_rank_compute(rank), 0, duration, category),
    ) if duration else ())


_RouteFactory = Callable[[int, int, int, str, str, str], tuple[_Route, ...]]


class _SearchTimeExpired(RuntimeError):
    """The candidate under construction exceeded the modeled search budget."""


def _route_factory(case: Case, topology: Topology, rails: str, owner: str, *, seed: bool = False) -> _RouteFactory:
    by_rank = {rank.rank: rank for rank in case.ranks}

    def memory_service(rank, pool: str, write: bool) -> tuple[tuple[str, float], ...]:
        memory = topology.memory_bps.get(pool)
        if memory is None:
            return ()
        # Legacy HBM serves each CPU NUMA independently, DDR shares one
        # controller per die. Pool service always shares reads with writes.
        domain = f"numa{rank.numa}" if pool == "hbm" else f"socket{rank.socket}:die{rank.die}"
        return ((f"node{rank.node}:{pool}:{domain}", memory[write]),)

    @lru_cache(maxsize=8_192)
    def routes(source: int, target: int, size: int, kind: str,
               source_pool: str, target_pool: str) -> tuple[_Route, ...]:
        src, dst = by_rank[source], by_rank[target]
        sdie, ddie = (src.socket, src.die), (dst.socket, dst.die)
        memory_uses = memory_service(src, source_pool, False) + memory_service(dst, target_pool, True)
        if kind == "reduction":
            service = topology.reduction.get(case.dtype)
            if service is None:
                return ()
            # The staged contribution and existing accumulator are both
            # read; the combine then overwrites the accumulator.
            limits = memory_uses + memory_service(dst, target_pool, False)
            return (_serial_route("cpu-reduction", service, size, limits, (), compute=target),)
        if src.node == dst.node:
            limits = memory_uses + topology.local_links(src.node, sdie, ddie)
            copies = topology.cpu_copy.get((source_pool, target_pool))
            options = []
            if copies is not None:
                if not seed:
                    options.append(_serial_route("cpu-copy", copies, size, limits, (), compute=source))
                if seed or src.rank != dst.rank:
                    options.append(_serial_route("cpu-copy", copies, size, limits, (), compute=target))
            for index, engine in enumerate(topology.sdma):
                service = engine.get((source_pool, target_pool))
                if service is not None:
                    dma = (f"node{src.node}:sdma{index}", service.rate)
                    options.append(_serial_route(f"sdma{index}", service, size, limits + (dma,),
                                                 (_control(source, owner),)))
                    if seed:
                        break
            return tuple(options)
        if topology.network is None:
            return ()
        options = []
        fabric = () if topology.fabric_cap_bps is None else (("fabric:shared", topology.fabric_cap_bps),)
        source_dies = topology.port_dies(src, rails)
        target_dies = topology.port_dies(dst, rails)
        ports = range(topology.ports_per_die)
        if seed:
            # Keep one legal pair, preferring each endpoint's local die. The
            # full search still considers every permitted rail attachment.
            source_dies = (sdie,) if sdie in source_dies else source_dies[:1]
            target_dies = (ddie,) if ddie in target_dies else target_dies[:1]
        tx_ports = (target % len(ports),) if seed else ports
        rx_ports = (source % len(ports),) if seed else ports
        for s_attach in source_dies:
            source_links = topology.local_links(src.node, sdie, s_attach)
            for d_attach in target_dies:
                target_links = topology.local_links(dst.node, d_attach, ddie)
                for tx in tx_ports:
                    tx_port = f"node{src.node}:socket{s_attach[0]}:die{s_attach[1]}:port{tx}:tx"
                    for rx in rx_ports:
                        rx_port = f"node{dst.node}:socket{d_attach[0]}:die{d_attach[1]}:port{rx}:rx"
                        limits = (
                            memory_uses + source_links + target_links + fabric
                            + ((tx_port, topology.tx_bps), (rx_port, topology.rx_bps))
                        )
                        options.append(_serial_route("network-p2p", topology.network, size, limits,
                                                     (_control(source, owner), _control(target, owner))))
        return tuple(options)

    return routes


def _tasks(case: Case, semantic: _Semantics, routes: _RouteFactory, recipe: str,
           splits: int, produce: int, compute: int, consume: int,
           deadline: float = math.inf, *, reverse: _Semantics | None = None) -> list[_Task]:
    ranks = tuple(rank.rank for rank in case.ranks)
    host = {rank.rank: rank.node for rank in case.ranks}
    program: list[_Task] = []
    producers: dict[int, int] = {}
    terminals: dict[int, set[int]] = {rank: set() for rank in ranks}
    element = case.bytes_per_element
    input_pool = _pool(case.input_pool)
    output_pool = _pool(case.output_pool)

    def add(kind, name, dependencies, options, source=None, target=None, amount=0):
        if monotonic() >= deadline:
            raise _SearchTimeExpired
        index = len(program)
        program.append(_Task(kind, name, tuple(sorted(set(dependencies))), options, source, target, amount))
        return index

    for rank in ranks:
        if produce:
            producers[rank] = add("producer", f"produce rank{rank}", (),
                                  (_fixed_route("produce", rank, produce, "compute_cpu"),),
                                  target=rank)
        if compute:
            work = add("independent_compute", f"independent compute rank{rank}", (),
                       (_fixed_route("compute", rank, compute, "independent_compute"),),
                       target=rank)
            terminals[rank].add(work)

    def prerequisites(rank):
        return (producers[rank],) if rank in producers else ()

    def chunks(size):
        count = size // element
        return tuple((count * (part + 1) // splits - count * part // splits) * element
                     for part in range(splits) if count * (part + 1) // splits > count * part // splits)

    def deliver(src, dst, amount, name, deps, *, source_pool=input_pool, target_pool=output_pool,
                same_rank_alias=True):
        if src == dst and same_rank_alias and source_pool == target_pool:
            return add("dependency", name, deps, (_Route("source-alias", 0),), src, dst, amount)
        options = routes(src, dst, amount, "transfer", source_pool, target_pool)
        return add("transfer", name, deps, options, src, dst, amount)

    def replicate(src, readers, amount, label, deps, *, reduction_output=False):
        source_pool = output_pool if reduction_output else input_pool
        groups: dict[int, list[int]] = {}
        for receiver in readers:
            groups.setdefault(host[receiver], []).append(receiver)
        for node, destinations in sorted(groups.items()):
            delegate = destinations[0]
            if recipe == "hierarchical-striped":
                delegate = destinations[(src + len(program)) % len(destinations)]
            if recipe == "shared-publish":
                # Materialize each unique fragment at most once per node.
                # A view in another address space is valid only after the
                # shared publication completes. This route assumes mappings
                # prepared outside the timed window.
                publisher = src if node == host[src] else delegate
                sole_local_reader = destinations == [src]
                may_reuse = sole_local_reader and (
                    reduction_output or case.input_layout == case.output_layout
                )
                published = deliver(src, publisher, amount, f"{label}: publish node{node}",
                                    deps, source_pool=source_pool, same_rank_alias=may_reuse)
                for target in destinations:
                    visible = add("dependency", f"{label}: map shared view rank{target}", (published,),
                                  (_Route("shared-read-view", 0),), publisher, target, amount)
                    terminals[target].add(visible)
                continue
            if recipe == "direct" or node == host[src] or len(destinations) == 1:
                for target in destinations:
                    # A regular private output has its own storage even if
                    # the bytes originate on this rank. A completed reduction
                    # may be accumulated directly into the result slot.
                    own_result = reduction_output or (case.ownership != "private"
                                                      and case.input_layout == case.output_layout)
                    done = deliver(src, target, amount, f"{label}: rank{src}>rank{target}",
                                   deps, source_pool=source_pool, same_rank_alias=own_result)
                    terminals[target].add(done)
                continue
            published = deliver(src, delegate, amount, f"{label}: rank{src}>delegate{delegate}",
                                deps, source_pool=source_pool, same_rank_alias=False)
            for target in destinations:
                if target == delegate:
                    terminals[target].add(published)
                else:
                    done = deliver(delegate, target, amount, f"{label}: delegate{delegate}>rank{target}",
                                   (published,), source_pool=output_pool, same_rank_alias=False)
                    terminals[target].add(done)

    def exchange(stage, label, requires, source_pool, target_pool):
        completed: dict[int, set[int]] = {rank: set() for rank in ranks}
        for index, value in enumerate(stage.values):
            src = value.source
            dst, = value.readers
            dependencies = (*requires(src), *requires(dst))
            for part, amount in enumerate(chunks(value.size)):
                done = deliver(src, dst, amount, f"{label} {index}/{part}: rank{src}>rank{dst}",
                               dependencies, source_pool=source_pool,
                               target_pool=target_pool, same_rank_alias=False)
                completed[src].add(done)
                completed[dst].add(done)
        return completed

    if reverse is None:
        for value_index, value in enumerate(semantic.values):
            for part, amount in enumerate(chunks(value.size)):
                replicate(value.source, value.readers, amount, f"value {value_index}/{part}",
                          prerequisites(value.source))
    else:
        forward = exchange(semantic, "forward", prerequisites, input_pool, output_pool)
        # A rank's first request must release its sends and complete its
        # receives before the next submission. Other ranks may still be in
        # the first exchange. A modeled transfer needs both posted endpoints.
        ready = {rank: add("dependency", f"forward complete rank{rank}",
                           (*prerequisites(rank), *terminals[rank], *forward[rank]),
                           (_Route("rank-request-complete", 0),), target=rank)
                 for rank in ranks}
        returned = exchange(reverse, "reverse", lambda rank: (ready[rank],), output_pool, input_pool)
        for rank in ranks:
            terminals[rank].add(ready[rank])
            terminals[rank].update(returned[rank])

    for reduction_index, reduction in enumerate(semantic.reductions):
        anchor = reduction.readers[0]
        for part, amount in enumerate(chunks(reduction.size)):
            label = f"reduction {reduction_index}/{part}"
            accumulated: tuple[int, ...] | list[int] = prerequisites(anchor)
            if len(reduction.sources) == 1:
                # For a communicator of size one, reduction is an identity.
                # The sole source may still need a private output copy.
                replicate(anchor, reduction.readers, amount, label, accumulated)
                continue
            # The first accumulation into independent output storage must
            # start with the anchor's input. In-place can reuse its bytes.
            initialized = deliver(anchor, anchor, amount, f"{label}: initialize accumulator",
                                  accumulated, same_rank_alias=case.ownership == "inplace")
            accumulated = (initialized,)
            for sender in reduction.sources:
                if sender == anchor:
                    continue
                stage = deliver(sender, anchor, amount, f"{label}: partial from rank{sender}",
                                prerequisites(sender), same_rank_alias=False)
                combine = add("combine", f"{label}: combine rank{sender}",
                              (*accumulated, stage),
                              routes(anchor, anchor, amount, "reduction", output_pool, output_pool),
                              sender, anchor, amount)
                accumulated = (combine,)
            replicate(anchor, reduction.readers, amount, label, accumulated, reduction_output=True)

    if case.ownership == "inplace" and case.operation != "barrier":
        # Defer committing the output into the original addresses until all
        # sends have released their input. This witness uses temporary
        # materialization and leaves buffer sizes/lifetimes as model assumptions.
        complete = tuple(sorted(set().union(*terminals.values())))
        for rank in ranks:
            output_bytes = sum(program[id_].size for id_ in terminals[rank]
                               if program[id_].kind in {"transfer", "dependency"})
            if output_bytes:
                target = deliver(rank, rank, output_bytes, f"inplace commit rank{rank}",
                                 complete, source_pool=output_pool, same_rank_alias=False)
                terminals[rank].add(target)

    if case.operation == "barrier":
        arrival = tuple(producers.values())
        zero = _Route("ideal-rendezvous", 0)
        barrier = add("rendezvous", "barrier", arrival, (zero,))
        for rank in ranks:
            terminals[rank].add(barrier)
    for rank in ranks:
        add("consumer", f"result visible rank{rank}", tuple(terminals[rank]) + prerequisites(rank),
            (_fixed_route("consume", rank, consume, "compute_cpu"),), target=rank)
    return program


def _composition(schedule: list[dict]) -> dict:
    occupied = {"compute_cpu": 0, "caller_progress_cpu": 0,
                "owner_cpu": 0, "independent_compute": 0}
    per_rank: dict[int, dict[str, int]] = {}
    by_id = {step["id"]: step for step in schedule}
    for step in schedule:
        for part in step["reservations"]:
            key = part["category"]
            if key in occupied:
                occupied[key] += part["end_ns"] - part["start_ns"]
        rank = step["target"]
        if rank is None:
            continue
        row = per_rank.setdefault(rank, dict(producer_ready_ns=0,
                                             independent_compute_end_ns=0,
                                             consumer_input_ready_ns=0,
                                             consumer_start_ns=0))
        if step["kind"] == "producer":
            row["producer_ready_ns"] = step["end_ns"]
        if step["kind"] == "independent_compute":
            row["independent_compute_end_ns"] = step["end_ns"]
        if step["kind"] == "consumer":
            row["consumer_start_ns"] = step["start_ns"]
            row["consumer_input_ready_ns"] = max(
                (by_id[pred]["end_ns"] for pred in step["dependencies"]
                 if by_id[pred]["kind"] != "independent_compute"), default=0,
            )
    for row in per_rank.values():
        ready = max(row["independent_compute_end_ns"], row["producer_ready_ns"])
        row["consumer_exposed_wait_ns"] = max(0, row["consumer_input_ready_ns"] - ready)
    return dict(compute_cpu_team_ns=occupied["compute_cpu"],
                caller_progress_cpu_team_ns=occupied["caller_progress_cpu"],
                communication_owner_cpu_ns=occupied["owner_cpu"],
                independent_compute_team_ns=occupied["independent_compute"],
                per_rank=per_rank)


def _timing_ns(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer number of ns")
    return value


def _adjust_ports(topology: Topology, ports_per_die: int | None) -> Topology:
    if ports_per_die is None:
        return topology
    ports = _timing_ns(ports_per_die, "ports_per_die")
    if not 1 <= ports <= topology.ports_per_die:
        raise ValueError("ports_per_die must select an existing nonempty port subset")
    return replace(topology, ports_per_die=ports)


def _case_hash(case: Case) -> str:
    return hashlib.sha256(json.dumps(case.to_dict(), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _model_scope(case: Case, produce: int, compute: int, consume: int) -> dict:
    scope = dict(producer_ns=produce, independent_compute_ns=compute, consumer_ns=consume,
                 logical_requests=1, case_queue_depth=case.queue_depth,
                 window=("with_explicit_work" if produce or compute or consume else "transport_only"),
                 input_pool_model=_pool(case.input_pool), output_pool_model=_pool(case.output_pool))
    if case.pipeline == "round_trip":
        scope.update(window="round_trip", logical_requests=2,
                     intermediate_pool_model=_pool(case.output_pool), output_pool_model=_pool(case.input_pool))
    return scope


def verify_witness(case: Case, topology: Topology, result: dict) -> None:
    """Replay the saved witness against independently reconstructed modeled tasks."""
    if result["case_sha256"] != _case_hash(case):
        raise ValueError("witness describes a different case")
    if result["provenance"] != [dict(path=path, sha256=sha) for path, sha in topology.provenance]:
        raise ValueError("witness describes a different machine profile")
    topology = _adjust_ports(topology, result["requested_ports_per_die"])
    topology.validate_ranks(case.ranks)
    trace = result["schedule"]
    if trace is None:
        raise ValueError("witness unavailable for this result")
    verify_schedule(trace)
    route = _route_factory(case, topology, result["rail_policy"], result["progress_owner_model"])
    scope = result["scope"]
    produce, compute, consume = (scope[name] for name in ("producer_ns", "independent_compute_ns", "consumer_ns"))
    semantic = _semantics(case)
    reverse = _return_exchange(case, semantic)
    if reverse is not None and (scope != _model_scope(case, produce, compute, consume) or result["recipe"] != "direct"):
        raise ValueError("witness does not describe the two-request round-trip scope")
    expected = _tasks(case, semantic, route, result["recipe"], result["chunks"],
                      produce, compute, consume, reverse=reverse)
    if len(trace) != len(expected):
        raise ValueError("witness omits required logical tasks")
    for step in trace:
        index = step["id"]
        selection = expected[index].routes
        if not any(_as_schedule(expected, (_Placement(index, option, step["start_ns"]),))[0] == step
                   for option in selection):
            raise ValueError(f"witness task {index} does not match its dependencies or a legal route")
    if result["scheduled_ns"] != max((row["end_ns"] for row in trace), default=0):
        raise ValueError("witness makespan does not match its schedule")


def solve(case: Case, topology: Topology, *, rail_policy: str = "all",
          search_budget: int = 256, producer_ns: int = 0, independent_compute_ns: int = 0,
          consumer_ns: int = 0, progress_owner: str = "caller",
          ports_per_die: int | None = None, time_budget: float | None = 8.0) -> dict:
    """Compute a physical lower bound and search a separate schedule model.

    Optional durations are declared per-rank work windows. A producer releases
    the complete source after its window; a consumer needs the complete local
    result. Independent work competes with CPU copies/caller progress for the
    same rank team. The output distinguishes modeled owner and compute time.
    """
    if rail_policy not in {"all", "rank-die"}:
        raise ValueError(f"unknown rail policy {rail_policy!r}")
    if progress_owner not in {"caller", "dedicated"}:
        raise ValueError(f"unknown progress owner {progress_owner!r}")
    if (time_budget is not None and (isinstance(time_budget, bool)
            or not isinstance(time_budget, (int, float))
            or not math.isfinite(time_budget) or time_budget < 0)):
        raise ValueError("time_budget must be finite and nonnegative, in seconds")
    begin = monotonic()
    budget = _timing_ns(search_budget, "search_budget")
    produce = _timing_ns(producer_ns, "producer_ns")
    compute = _timing_ns(independent_compute_ns, "independent_compute_ns")
    consume = _timing_ns(consumer_ns, "consumer_ns")
    topology = _adjust_ports(topology, ports_per_die)
    topology.validate_ranks(case.ranks)
    semantic = _semantics(case)
    reverse = _return_exchange(case, semantic)
    cut = _cut(semantic, case.ranks, topology, rail_policy)
    local_cut = (dict(lower_ns=0.0, scope="shared view may remain remote until consumption")
                 if case.ownership == "read_only_shared" and not consume
                 else _local_cut(semantic, case.ranks, topology))
    cut_ns = max(cut["lower_ns"], local_cut["lower_ns"])
    lower = max(produce + cut_ns + consume, compute)
    terms = dict(network=cut, local=local_cut, producer_consumer_chain_ns=produce + consume,
                 independent_compute_ns=compute)
    if reverse is not None:
        # The intermediate is checked but the final bytes also exist in the
        # original input. A return trip through the fabric is a witness
        # constraint, not a necessity of the final value contract.
        lower = max(produce + cut_ns, produce + consume, compute)
        both = _Semantics(semantic.values + reverse.values)
        two_network = _cut(both, case.ranks, topology, rail_policy)
        two_local = _local_cut(both, case.ranks, topology)
        terms["round_trip"] = dict(
            physical_payload="forward_materialization",
            conditional_payload="reverse_materialized_from_intermediate",
            network=two_network, local=two_local,
            conditional_cut_lower_ns=max(two_network["lower_ns"], two_local["lower_ns"]),
        )
    deadline = monotonic() + time_budget if time_budget is not None else math.inf
    routes = _route_factory(case, topology, rail_policy, progress_owner)
    schedules = []
    unavailable = set()
    recipes = ("hierarchical-striped", "hierarchical", "direct")
    if not semantic.values and not semantic.reductions:
        recipes = ("direct",)
    has_multiple_hosts = len({rank.node for rank in case.ranks}) > 1
    forks_across_hosts = any(len({rank.node for rank in case.ranks if rank.rank in value.readers}) > 1
                             for value in semantic.values)
    if not has_multiple_hosts or not (forks_across_hosts or semantic.reductions):
        recipes = ("direct",)
    if reverse is None and case.ownership == "read_only_shared" and (semantic.values or semantic.reductions):
        recipes = ("shared-publish",) + recipes
    sizes = {part.size for part in (*semantic.values, *semantic.reductions)}
    can_split = max(sizes, default=0) >= 2 * case.bytes_per_element
    split_counts = (1, 2, 4) if can_split else (1,)

    def missing_routes(tasks):
        return [(f"{task.name.split(maxsplit=1)[0]} " if reverse is not None else "")
                + f"{task.kind} {task.source}>{task.target}" for task in tasks if not task.routes]

    limited_by = "lower-bound-only" if time_budget == 0 else None
    if not limited_by and case.dtype not in topology.reduction:
        # These combines are required by every modeled recipe for this case.
        # Report the missing service before enumerating unrelated routes.
        unavailable.update(f"combine {sender}>{reduction.readers[0]}"
                           for reduction in semantic.reductions for sender in reduction.sources
                           if sender != reduction.readers[0])
        if unavailable:
            limited_by = "missing-reduction-service"
    if not limited_by:
        seed_routes = _route_factory(case, topology, rail_policy, progress_owner, seed=True)
        for recipe in recipes:
            try:
                tasks = _tasks(case, semantic, seed_routes, recipe, 1, produce, compute, consume, deadline,
                               reverse=reverse)
            except _SearchTimeExpired:
                limited_by = "time-budget"
                break
            missing = missing_routes(tasks)
            if missing:
                unavailable.update(missing)
                continue
            initial = _seed(tasks, deadline)
            if initial is None:
                limited_by = "time-budget"
            else:
                priority = tuple(-length for length in _tail_lengths(tasks))
                compact = _greedy(tasks, _ready_order(tasks, priority), deadline)
                if compact is None:
                    limited_by = "time-budget"
                elif _wall(compact) < _wall(initial):
                    initial = compact
                schedules.append((_wall(initial), recipe, 1, tasks, initial))
            break
    seed_candidates = len(schedules)
    for splits in split_counts:
        if limited_by:
            break
        for recipe in recipes:
            if monotonic() >= deadline:
                limited_by = "time-budget"
                break
            try:
                tasks = _tasks(case, semantic, routes, recipe, splits, produce, compute, consume, deadline,
                               reverse=reverse)
            except _SearchTimeExpired:
                limited_by = "time-budget"
                break
            missing = missing_routes(tasks)
            if missing:
                unavailable.update(missing)
                continue
            tail = tuple(-length for length in _tail_lengths(tasks))
            critical = _ready_order(tasks, tail)
            sequence = _ready_order(tasks, (0,) * len(tasks))
            for order in dict.fromkeys((critical, sequence)):
                placed = _greedy(tasks, order, deadline)
                if placed is None:
                    limited_by = "time-budget"
                    break
                schedules.append((_wall(placed), recipe, splits, tasks, placed))

    enabled = {}
    for rank in case.ranks:
        enabled.setdefault(rank.node, set()).update(topology.port_dies(rank, rail_policy))
    result = dict(
        schema="commbench-bound/1",
        case=case.id,
        case_sha256=_case_hash(case),
        rail_policy=rail_policy,
        requested_ports_per_die=ports_per_die,
        attached_ports_by_node={
            node: [dict(socket=socket, die=die, port=port)
                   for socket, die in sorted(dies) for port in range(topology.ports_per_die)]
            for node, dies in enabled.items()
        },
        progress_owner_model=progress_owner,
        machine=topology.name,
        provenance=[dict(path=path, sha256=sha) for path, sha in topology.provenance],
        assumptions=[
            *topology.assumptions,
            "Physical cut work assumes arbitrary, lossless full-width payloads without compression.",
            "Physical lower bound ignores control overhead, cache copies, memory and local link rates unless a cap is proven.",
            "Scheduling uses pinned logical rank buffers and enough temporary scratch for all live shards.",
            "Default-pool buffers use DDR in the scheduling model.",
            "Candidate copies use dense byte payload costs; any strided packing overhead is unmodeled.",
            "A read-only shared publication candidate assumes pre-established node-local shared mappings.",
            "Staged samples assume a full-shard release and a full per-rank consumer dependency.",
            "This model does not assert asynchronous provider progress or engine registration.",
        ],
        scope=_model_scope(case, produce, compute, consume),
        lower_ns=lower,
        bound_terms=terms,
        schedule_model="fixed routes, exclusive per-service intervals, explicit dependencies",
        search_budget_states=budget,
        search_time_budget_seconds=time_budget,
        greedy_candidates=len(schedules)-seed_candidates,
        seed_candidates=seed_candidates,
        model_status={"lower-bound-only": "physical_only", "time-budget": "search_timed_out"}.get(
            limited_by, "no_route_model"
        ),
        search_stopped=limited_by,
        unavailable_methods=sorted(unavailable),
        scheduled_ns=None,
        modeled_gap_ns=None,
        schedule=None,
    )
    if reverse is not None:
        result["assumptions"].extend((
            "Round-trip physical lower bound charges the verified forward intermediate; original inputs can supply the final values.",
            "The round-trip witness materializes both exchanges in distinct buffers and gates reverse submissions on per-rank forward completion.",
            "The conditional cut sums payloads across both exchanges on each resource without a global stage barrier.",
        ))
    if not schedules:
        result["solver_wall_seconds"] = monotonic() - begin
        return result

    chosen = min(schedules, key=lambda entry: entry[0])
    _, recipe, splits, tasks, placement = chosen
    searched = 0
    # The bounded DFS changes route assignment and launch order. Larger cases
    # still search the complete recipe/fragmentation/priority seed set above.
    if tasks and budget and len(tasks) <= 32 and not limited_by:
        if seed_candidates and chosen is schedules[0]:
            try:
                tasks = _tasks(case, semantic, routes, recipe, splits, produce, compute, consume, deadline,
                               reverse=reverse)
            except _SearchTimeExpired:
                limited_by = "time-budget"
        if not limited_by:
            placement, searched, limited_by = _refine(tasks, placement, budget, deadline)
    scheduled = _wall(placement)
    if lower > scheduled + 1e-7:
        raise AssertionError("modeled schedule undercuts a mandatory physical capacity")
    if reverse is not None and terms["round_trip"]["conditional_cut_lower_ns"] > scheduled + 1e-7:
        raise AssertionError("round-trip witness undercuts capacity for its required transfers")
    trace = _as_schedule(tasks, placement)
    verify_schedule(trace)

    points = {}
    for wall, point_recipe, point_splits, point_tasks, point_schedule in (
        *schedules, (scheduled, recipe, splits, tasks, placement),
    ):
        occupancies = _composition(_as_schedule(point_tasks, point_schedule))
        cpu = occupancies["compute_cpu_team_ns"] + occupancies["caller_progress_cpu_team_ns"]
        owner = occupancies["communication_owner_cpu_ns"]
        points.setdefault((wall, cpu, owner), dict(wall_ns=wall, compute_team_ns=cpu,
                                                   owner_cpu_ns=owner, recipe=point_recipe,
                                                   chunks=point_splits))
    frontier = [
        point for axes, point in sorted(points.items())
        if not any(other != axes and all(y <= x for x, y in zip(axes, other)) for other in points)
    ]

    result.update(
        model_status="modeled_witness",
        scheduled_ns=scheduled,
        modeled_gap_ns=scheduled - lower,
        physical_bound_equal_to_model_witness=math.isclose(lower, scheduled, rel_tol=0, abs_tol=1e-7),
        recipe=recipe,
        chunks=splits,
        search_states=searched,
        search_stopped=limited_by or ("fixed-recipe-search-complete"
                                     if searched else "greedy-family-only"),
        schedule=trace,
        composition=_composition(trace),
        candidate_pareto=frontier,
    )
    result["solver_wall_seconds"] = monotonic() - begin
    return result
