# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT

from collections import Counter
import copy
from dataclasses import replace
import json
from pathlib import Path

import pytest

from commbench.cases import Case, RankPlacement
from commbench.matrix import select_cases
from commbench._schedule import (
    _Reservation,
    _Route,
    _Task,
    _greedy,
    _refine,
    _wall,
)
from commbench.oracle import _local_cut_capacity, solve, verify_schedule, verify_witness
from commbench.topology import load_topology


REPO = Path(__file__).resolve().parents[3]
LX = REPO / "configs/memory/hardware/920f-lx-flat.toml"
MODEL = """
schema = "oracle-machine/1"
name = "known one-port duplex topology"

[units]
bandwidth = "B/s"

[physical]
sockets = 2
dies_per_socket = 1
ports_per_die = 1
port_bandwidth = 1000
socket_link = [800, 400]

[service.network]
bandwidth = 1000

[service.cpu_copy."ddr>ddr"]
bandwidth = 1000

[service.cpu_copy."ddr>hbm"]
bandwidth = 500

[service.reduction.i32]
bandwidth = 700
"""


@pytest.fixture
def machine(tmp_path):
    path = tmp_path / "machine.toml"
    path.write_text(MODEL)
    return path


@pytest.fixture
def mixed_machine(machine):
    machine.write_text(MODEL.replace("dies_per_socket = 1", "dies_per_socket = 2")
                       .replace("socket_link = [800, 400]", "socket_link = [800, 400]\ndie_link = [100, 70]"))
    return load_topology(machine)


def ranks(*node_counts):
    return tuple(RankPlacement(rank, node, 0, 0, numa)
                 for rank, (node, numa) in enumerate(
                     (node, numa) for node, count in enumerate(node_counts)
                     for numa in range(count)))


def p2p(edges, *counts):
    return Case("p2p", "p2p", ranks(*counts), transfers=tuple(edges), mode="eager_async")


def test_row_gather_unique_payload_and_explicit_four_ports(tmp_path):
    path = tmp_path / "placements.json"
    # Fixture uses realistic four-die placements, independently of the workload catalog.
    numas = {str(numa): {"socket": index // 2, "die": index % 2}
             for index, group in enumerate(((0, 1), (4, 5), (8, 9), (12, 13)))
             for numa in group}
    path.write_text(json.dumps({"schema": "commbench.placements/1", "nodes": [
        {"host": "first", "numas": numas}, {"host": "second", "numas": numas},
    ]}), encoding="utf-8")
    case, = select_cases(topology="2x{0,1,4,5,8,9,12,13}",
                         names="row-gather-768.*.graph.cc", placements=path)
    topology = load_topology(LX)
    eight = solve(case, topology, time_budget=0)
    four = solve(case, topology, ports_per_die=1, time_budget=0)
    for result, ports, expected in ((eight, 8, 11_796.48), (four, 4, 23_592.96)):
        cut = result["bound_terms"]["network"]["strongest_direction"]
        assert cut["bytes"] == 8 * 294_912
        assert cut["tx_ports"] == cut["rx_ports"] == ports
        assert len(result["attached_ports_by_node"][0]) == ports
        assert result["lower_ns"] == pytest.approx(expected)
        assert result["schedule"] is None
        assert result["search_stopped"] == "lower-bound-only"
        assert result["model_status"] == "physical_only"


def test_physical_cut_counts_gather_source_once_and_alltoall_separately(machine):
    model = load_topology(machine)
    peers = ranks(2, 2)
    allgather = Case("gather", "all_gather", peers, (4,))
    alltoall = Case("alltoall", "all_to_all", peers, (4,))
    assert solve(allgather, model, rail_policy="rank-die", time_budget=0)["lower_ns"] == 8_000_000
    assert solve(alltoall, model, rail_policy="rank-die", time_budget=0)["lower_ns"] == 16_000_000


def test_duplex_port_directions_are_shared_independently(machine):
    case = p2p(((0, 2, 3), (1, 3, 5), (2, 0, 4)), 2, 2)
    topology = load_topology(machine)
    result = solve(case, topology, rail_policy="rank-die")
    assert result["lower_ns"] == result["scheduled_ns"] == 8_000_000
    assert result["bound_terms"]["network"]["strongest_direction"]["bytes"] == 8
    verify_witness(case, topology, result)
    network_uses = [
        part for row in result["schedule"] for part in row["reservations"]
        if part["resource"].startswith("node0:")
    ]
    assert {row["resource"] for row in network_uses} == {
        "node0:socket0:die0:port0:tx",
        "node0:socket0:die0:port0:rx",
    }


def test_round_trip_transposes_unequal_counts_and_limits_physical_bound(machine):
    topology = load_topology(machine)
    case = Case("skewed-round-trip", "all_to_allv", ranks(1, 1), dtype="u8", pipeline="round_trip",
                transfers=((0, 1, 3), (1, 0, 7), (0, 0, 0)), mode="eager_sync")
    result = solve(case, topology, rail_policy="rank-die")
    assert result["lower_ns"] == 7_000_000
    assert result["bound_terms"]["network"]["strongest_direction"]["bytes"] == 7
    term = result["bound_terms"]["round_trip"]
    assert term["conditional_cut_lower_ns"] == 10_000_000
    assert term["network"]["strongest_direction"]["bytes"] == 10
    assert result["scheduled_ns"] >= term["conditional_cut_lower_ns"]
    assert result["scope"]["window"] == "round_trip"
    assert result["scope"]["logical_requests"] == 2
    amounts = {phase: Counter() for phase in ("forward", "reverse")}
    for step in result["schedule"]:
        if step["kind"] == "transfer":
            phase = step["name"].split()[0]
            amounts[phase][step["source"], step["target"]] += step["bytes"]
    assert amounts == {"forward": {(0, 1): 3, (1, 0): 7}, "reverse": {(0, 1): 7, (1, 0): 3}}
    verify_witness(case, topology, result)

    physical_only = solve(case, topology, rail_policy="rank-die", time_budget=0)
    assert physical_only["schedule"] is None
    assert physical_only["bound_terms"] == result["bound_terms"]
    with_work = solve(case, topology, rail_policy="rank-die", time_budget=0,
                      producer_ns=11, consumer_ns=17)
    assert with_work["lower_ns"] == 7_000_011


def test_round_trip_uses_per_rank_waits_without_a_global_barrier(machine):
    topology = load_topology(machine)
    case = Case("overlap-round-trip", "all_to_allv", ranks(1, 1, 1, 1), dtype="u8", pipeline="round_trip",
                transfers=((0, 1, 4), (1, 0, 7), (2, 3, 80)), mode="graph_pipeline")
    result = solve(case, topology)
    steps = result["schedule"]
    completions = {step["target"]: step for step in steps if step["method"] == "rank-request-complete"}
    assert set(completions) == {0, 1, 2, 3}
    for rank, milestone in completions.items():
        assert set(milestone["dependencies"]) == {
            step["id"] for step in steps if step["kind"] == "transfer" and step["name"].startswith("forward ")
            and rank in (step["source"], step["target"])
        }
    early_reverse = [step for step in steps if step["kind"] == "transfer" and step["name"].startswith("reverse ")
                     and step["source"] < 2]
    assert early_reverse
    assert all(set(step["dependencies"]) == {completions[0]["id"], completions[1]["id"]} for step in early_reverse)
    assert min(step["start_ns"] for step in early_reverse) < completions[2]["end_ns"]
    verify_witness(case, topology, result)

    broken = copy.deepcopy(result)
    reverse = next(step for step in broken["schedule"] if step["id"] == early_reverse[0]["id"])
    reverse["dependencies"].pop()
    verify_schedule(broken["schedule"])
    with pytest.raises(ValueError, match="legal route"):
        verify_witness(case, topology, broken)
    broken = copy.deepcopy(result)
    reverse = next(step for step in broken["schedule"] if step["id"] == early_reverse[0]["id"])
    reverse["source"], reverse["target"] = reverse["target"], reverse["source"]
    with pytest.raises(ValueError, match="legal route"):
        verify_witness(case, topology, broken)
    broken = copy.deepcopy(result)
    broken["scope"]["logical_requests"] = 1
    with pytest.raises(ValueError, match="round-trip scope"):
        verify_witness(case, topology, broken)


def test_round_trip_routes_first_and_final_buffers_through_their_actual_pools(machine):
    case = Case("pools-round-trip", "all_to_all", ranks(1), (11,), dtype="u8", pipeline="round_trip",
                input_pool="ddr", output_pool="hbm", mode="eager_sync")
    incomplete = solve(case, load_topology(machine))
    assert incomplete["model_status"] == "no_route_model"
    assert incomplete["unavailable_methods"] == ["reverse transfer 0>0"]

    machine.write_text(MODEL + '\n[service.cpu_copy."hbm>ddr"]\nbandwidth = 250\n')
    topology = load_topology(machine)
    result = solve(case, topology)
    assert result["scope"]["input_pool_model"] == result["scope"]["output_pool_model"] == "ddr"
    assert result["scope"]["intermediate_pool_model"] == "hbm"
    by_phase = Counter()
    for row in result["schedule"]:
        if row["kind"] == "transfer":
            phase = row["name"].split()[0]
            by_phase[phase] += row["end_ns"] - row["start_ns"]
    # Even a same-rank shard writes real intermediate and result storage.
    assert by_phase == {"forward": 22_000_000, "reverse": 44_000_000}
    verify_witness(case, topology, result)


def test_round_trip_local_cut_does_not_treat_socket_directions_as_interchangeable(machine):
    peers = (RankPlacement(0, 0, 0, 0, 0), RankPlacement(1, 0, 1, 0, 1))
    case = Case("socket-round-trip", "all_to_allv", peers, dtype="u8", pipeline="round_trip",
                transfers=((0, 1, 3), (1, 0, 7)), mode="eager_sync")
    topology = load_topology(machine)
    result = solve(case, topology)
    forward = result["bound_terms"]["local"]
    combined = result["bound_terms"]["round_trip"]["local"]
    assert (forward["from_groups"], forward["to_groups"], forward["bytes"]) == ([1], [0], 7)
    assert (combined["from_groups"], combined["to_groups"], combined["bytes"]) == ([1], [0], 10)
    assert result["lower_ns"] == 17_500_000
    assert result["bound_terms"]["round_trip"]["conditional_cut_lower_ns"] == 25_000_000
    verify_witness(case, topology, result)


def test_round_trip_bound_cli_emits_schedule_without_qualifying_a_transport_ratio(machine, tmp_path, capsys):
    from commbench.__main__ import main
    from commbench.cases import CASE_SCHEMA
    from commbench.runner import _bound_comparison

    case = Case("cli-round-trip", "all_to_all", ranks(1, 1), (4,), pipeline="round_trip", mode="graph_pipeline")
    manifest = tmp_path / "round-trip.json"
    manifest.write_text(json.dumps(dict(schema=CASE_SCHEMA, cases=[case.to_dict()])))
    main(["bound", "--machine", str(machine), "--manifest", str(manifest)])
    result, = json.loads(capsys.readouterr().out)
    assert result["model_status"] == "modeled_witness"
    verify_witness(case, load_topology(machine), result)

    summary = dict(machine_profile=result["provenance"][0])
    row = dict(placement_matches=True, measurement_scope="with_explicit_work", queue_depth=1,
               steady={"p50_ns": result["scheduled_ns"] * 4})
    comparison = _bound_comparison(row, summary, result)
    assert comparison["modeled_schedule_ns"] == result["scheduled_ns"]
    assert "round-trip contract" in comparison["comparison_unavailable"]
    assert "conservative_efficiency" not in comparison


def test_network_case_with_two_shared_fabric_directions(machine):
    machine.write_text(MODEL.replace("socket_link = [800, 400]",
                                     "socket_link = [800, 400]\nfabric_bandwidth = 1000"))
    case = p2p(((0, 1, 11), (1, 0, 7)), 1, 1)
    result = solve(case, load_topology(machine))
    assert result["scheduled_ns"] == result["lower_ns"] == 18_000_000
    assert result["bound_terms"]["network"]["bidirectional_fabric_lower_ns"] == 18_000_000


def test_independent_work_overlaps_offload_only_if_dependencies_allow(machine):
    case = p2p(((0, 1, 4),), 1, 1)
    topology = load_topology(machine)
    overlap = solve(case, topology, rail_policy="rank-die", independent_compute_ns=1_000_000)
    serial = solve(case, topology, rail_policy="rank-die", producer_ns=1_000_000, consumer_ns=200_000)
    assert overlap["lower_ns"] == overlap["scheduled_ns"] == 4_000_000
    assert overlap["composition"]["independent_compute_team_ns"] == 2_000_000
    assert overlap["composition"]["per_rank"][1]["consumer_exposed_wait_ns"] == 3_000_000
    assert serial["lower_ns"] == serial["scheduled_ns"] == 5_200_000
    assert serial["composition"]["compute_cpu_team_ns"] == 2_400_000


def test_dedicated_owner_is_separate_from_caller_compute(machine):
    machine.write_text(MODEL.replace("[service.network]\nbandwidth = 1000",
                                     "[service.network]\nbandwidth = 1000\nissue_ns = 20"))
    case = p2p(((0, 1, 4),), 1, 1)
    topology = load_topology(machine)
    caller = solve(case, topology, rail_policy="rank-die")
    dedicated = solve(case, topology, rail_policy="rank-die", progress_owner="dedicated")
    for key, owner in (("caller_progress_cpu_team_ns", caller), ("communication_owner_cpu_ns", dedicated)):
        assert owner["composition"][key] == 40
        assert owner["scheduled_ns"] == 4_000_020


def test_only_certified_local_link_capacity_enters_physical_bound(machine):
    placement = (RankPlacement(0, 0, 0, 0, 0), RankPlacement(1, 0, 1, 0, 1))
    case = Case("local", "p2p", placement, transfers=((0, 1, 4), (1, 0, 4)))
    topology = load_topology(machine)
    result = solve(case, topology)
    assert result["bound_terms"]["local"]["from_groups"] == [1]
    assert result["lower_ns"] == 10_000_000
    assert result["bound_terms"]["network"]["lower_ns"] == 0
    assert all(not part["resource"].endswith((":tx", ":rx"))
               for row in result["schedule"] for part in row["reservations"])


@pytest.mark.parametrize("source,target,capacity", [(0, 1, 500), (1, 0, 470)])
def test_split_die_cut_counts_possible_socket_detour_once(mixed_machine, source, target, capacity):
    peers = (RankPlacement(0, 0, 0, 0, 0), RankPlacement(1, 0, 0, 1, 1))
    case = Case("intra-socket", "p2p", peers, dtype="u8", transfers=((source, target, 13),))
    result = solve(case, mixed_machine, time_budget=0)
    cut = result["bound_terms"]["local"]
    # The strongest cut puts both empty dies on socket 1 on the sending
    # side. The cheaper socket 1 -> 0 link can feed the destination die.
    assert cut["scope"] == "directed-socket-and-die-links"
    assert cut["from_dies"] == [[0, source], [1, 0], [1, 1]]
    assert cut["to_dies"] == [[0, target]]
    assert cut["capacity_bytes_per_second"] == capacity
    assert cut["bytes"] == 13
    assert result["lower_ns"] == pytest.approx(13e9 / capacity)


def test_split_both_sockets_counts_each_direction_and_die_link_once(mixed_machine):
    topology = replace(mixed_machine, dies_per_socket=3)
    left, right = frozenset({0, 2, 3, 5}), {1, 4}
    # In each socket, die 0 -> 1 and die 2 -> 1 cross. Both socket
    # directions also cross, each shared by two distinct die pairs.
    assert _local_cut_capacity(left, right, topology) == 2 * (100 + 70) + 800 + 400


def test_single_socket_preserves_die_only_directional_bound(mixed_machine):
    peers = (RankPlacement(0, 0, 0, 0, 0), RankPlacement(1, 0, 0, 1, 1))
    case = Case("die-only", "p2p", peers, dtype="u8", transfers=((1, 0, 13),))
    topology = replace(mixed_machine, sockets=1, socket_link_cap_bps=None)
    cut = solve(case, topology, time_budget=0)["bound_terms"]["local"]
    assert cut == dict(scope="directed-die-links", from_groups=[1], to_groups=[0],
                       capacity_bytes_per_second=70, bytes=13, lower_ns=13e9 / 70)


def test_same_socket_eight_rank_cut_requires_caps_for_both_link_classes(mixed_machine):
    peers = tuple(RankPlacement(rank, 0, 0, rank // 4, rank) for rank in range(8))
    case = Case("same-socket-gather", "all_gather", peers, (64,), dtype="u8")
    complete = solve(case, mixed_machine, time_budget=0)
    assert complete["lower_ns"] == pytest.approx(4 * 64e9 / 470)
    for cap in ("die_link_cap_bps", "socket_link_cap_bps"):
        # A service rate is still available for routing a modeled witness.
        incomplete = replace(mixed_machine, **{cap: None})
        assert solve(case, incomplete, time_budget=0)["lower_ns"] == 0
    lx = load_topology(LX)
    assert lx.die_link_bps and lx.socket_link_bps
    assert lx.die_link_cap_bps is lx.socket_link_cap_bps is None
    assert solve(case, lx, time_budget=0)["lower_ns"] == 0


def test_wide_hierarchy_keeps_socket_cut_with_unmeasured_die_cap(mixed_machine):
    peers = (RankPlacement(0, 0, 0, 0, 0), RankPlacement(1, 0, 1, 0, 1))
    case = Case("socket", "p2p", peers, dtype="u8", transfers=((1, 0, 13),))
    topology = replace(mixed_machine, dies_per_socket=5, die_link_cap_bps=None)
    cut = solve(case, topology, time_budget=0)["bound_terms"]["local"]
    assert cut == dict(scope="directed-socket-links", from_groups=[1], to_groups=[0],
                       capacity_bytes_per_second=400, bytes=13, lower_ns=13e9 / 400)


def test_local_cut_never_charges_same_rank_shards(mixed_machine):
    peers = (RankPlacement(0, 0, 0, 0, 0), RankPlacement(1, 0, 0, 1, 1))
    case = Case("self", "all_to_allv", peers, dtype="u8", transfers=((0, 0, 99), (1, 1, 127)))
    assert solve(case, mixed_machine, time_budget=0)["lower_ns"] == 0
    cross = replace(case, transfers=case.transfers + ((0, 1, 13),))
    assert solve(cross, mixed_machine, time_budget=0)["bound_terms"]["local"]["bytes"] == 13


def test_mixed_hierarchy_preserves_network_cut_contract(mixed_machine):
    peers = (RankPlacement(0, 0, 0, 0, 0), RankPlacement(1, 0, 0, 1, 1),
             RankPlacement(2, 1, 0, 0, 0))
    case = Case("local-and-network", "p2p", peers, dtype="u8",
                transfers=((0, 1, 1000), (1, 2, 13)))
    result = solve(case, mixed_machine, rail_policy="rank-die", time_budget=0)
    assert result["lower_ns"] == 13_000_000
    assert result["bound_terms"]["network"]["strongest_direction"]["bytes"] == 13
    assert result["bound_terms"]["local"] == {
        "scope": "single-node bound not applied to network routing", "lower_ns": 0.0,
    }


def test_cross_pool_copy_reads_the_declared_source_pool(machine):
    case = Case("hbm", "all_gather", ranks(2), (4,), input_pool="ddr", output_pool="hbm")
    topology = load_topology(machine)
    result = solve(case, topology)
    assert result["scope"]["output_pool_model"] == "hbm"
    transfers = [row for row in result["schedule"] if row["kind"] == "transfer"]
    assert all(row["end_ns"] - row["start_ns"] == row["bytes"] * 2_000_000 for row in transfers)
    missing = Case("no-route", "all_gather", ranks(2), (4,), input_pool="hbm", output_pool="ddr")
    unmodeled = solve(missing, topology)
    assert unmodeled["model_status"] == "no_route_model"
    assert unmodeled["scheduled_ns"] is None


def test_seed_retains_a_witness_when_calendar_search_times_out(machine, monkeypatch):
    from commbench import oracle

    case = Case("bounded", "all_gather", ranks(2, 2), (16,))
    topology = load_topology(machine)
    physical = solve(case, topology, time_budget=0)
    monkeypatch.setattr(oracle, "_greedy", lambda *_: None)
    result = solve(case, topology, time_budget=None)

    assert result["search_stopped"] == "time-budget"
    assert result["seed_candidates"] == 1
    assert result["greedy_candidates"] == 0
    assert result["lower_ns"] == physical["lower_ns"]
    assert result["scheduled_ns"] >= result["lower_ns"]
    verify_witness(case, topology, result)


def test_missing_reduction_service_is_reported_before_route_search(machine):
    topology = replace(load_topology(machine), reduction={})
    case = Case("unmodeled-reduce", "all_reduce", ranks(2, 2), (16,), dtype="i32")
    physical = solve(case, topology, time_budget=0)
    sparse = solve(case, topology, time_budget=1e-12)
    assert sparse["lower_ns"] == physical["lower_ns"] > 0
    assert sparse["model_status"] == "no_route_model"
    assert sparse["search_stopped"] == "missing-reduction-service"
    assert sparse["unavailable_methods"] == ["combine 1>0", "combine 2>0", "combine 3>0"]
    assert sparse["scheduled_ns"] is None

    identity = Case("identity-reduce", "all_reduce", ranks(1), (16,), dtype="i32")
    result = solve(identity, topology)
    assert result["unavailable_methods"] == []
    verify_witness(identity, topology, result)


def test_variable_gather_and_reduction_keep_distinct_shards(machine):
    topology = load_topology(machine)
    gather = Case("ragged", "directed_gather", ranks(2, 2), counts=(0, 3, 5, 7),
                  receivers=(2, 3), dtype="i32")
    result = solve(gather, topology)
    assert result["bound_terms"]["network"]["strongest_direction"]["bytes"] == 3 * 4
    assert result["modeled_gap_ns"] >= 0
    verify_witness(gather, topology, result)
    reduce = Case("reduce", "reduce_scatter", ranks(1, 1), (3,), dtype="i32")
    result = solve(reduce, topology, rail_policy="rank-die")
    assert result["lower_ns"] == 12_000_000
    assert len([row for row in result["schedule"] if row["kind"] == "combine"]) >= 2
    verify_witness(reduce, topology, result)


def test_reduction_counts_two_reads_and_one_write_on_a_shared_pool(machine):
    topology = load_topology(machine)
    memory_limited = replace(topology, memory_bps={"ddr": (400, 200)})
    case = Case("rooted-memory-limited", "reduce", ranks(2), (5,), dtype="i32", root=1)
    result = solve(case, memory_limited)
    assert result["lower_ns"] == solve(case, topology, time_budget=0)["lower_ns"]
    combines = [row for row in result["schedule"] if row["kind"] == "combine"]
    assert sum(row["bytes"] for row in combines) == case.shard_bytes
    for row in combines:
        # Each logical byte uses two reads at 400 B/s and one write at 200 B/s.
        duration = row["bytes"] * 10_000_000
        assert row["end_ns"] - row["start_ns"] == duration
        memory, = [use for use in row["reservations"] if use["resource"] == "node0:ddr:socket0:die0"]
        assert memory["end_ns"] - memory["start_ns"] == duration
    verify_witness(case, memory_limited, result)


def test_same_rank_shared_view_and_empty_case(machine):
    topology = load_topology(machine)
    view = Case("view", "all_gather", ranks(1), (4,), ownership="read_only_shared")
    empty = Case("empty", "all_gather", ranks(1), (0,))
    for case in (view, empty):
        result = solve(case, topology)
        assert result["lower_ns"] == result["scheduled_ns"] == 0
        verify_witness(case, topology, result)


def test_cross_node_shared_view_reuses_one_published_copy_per_host(machine):
    case = Case("shared", "all_gather", ranks(2, 2), (1024,),
                ownership="read_only_shared", mode="graph_pipeline")
    topology = load_topology(machine)
    result = solve(case, topology, rail_policy="rank-die")
    assert result["recipe"] == "shared-publish"
    assert result["scheduled_ns"] == result["lower_ns"] == 2_048_000_000
    transfers = [row for row in result["schedule"] if row["method"] == "network-p2p"]
    assert sum(row["bytes"] for row in transfers) == 4 * 1024
    aliases = [row for row in result["schedule"] if row["method"] == "shared-read-view"]
    assert len(aliases) >= 16
    verify_witness(case, topology, result)


def test_schedule_replay_rejects_missing_resources_and_bad_dependencies(machine):
    case = p2p(((0, 1, 4),), 1, 1)
    topology = load_topology(machine)
    result = solve(case, topology, producer_ns=19)
    broken = copy.deepcopy(result)
    send = next(row for row in broken["schedule"] if row["kind"] == "transfer")
    # An edited receipt may be internally consistent but has changed its
    # mandated physical route. Semantic replay detects this.
    send["reservations"].clear()
    verify_schedule(broken["schedule"])
    with pytest.raises(ValueError, match="legal route"):
        verify_witness(case, topology, broken)
    send["start_ns"] = 0
    with pytest.raises(ValueError, match="before dependency"):
        verify_schedule(broken["schedule"])


def test_branch_search_reassigns_route_over_conflicting_resource():
    def route(resource, duration):
        return _Route(resource, duration, (_Reservation(resource, 0, duration),))

    tasks = [
        _Task("transfer", "first", (), (route("R", 7), route("S", 8))),
        _Task("transfer", "second", (), (route("R", 8),)),
        _Task("transfer", "third", (0,), (route("S", 1),)),
    ]
    seed = _greedy(tasks, (0, 1, 2), float("inf"))
    assert _wall(seed) == 15
    placed, visited, limit = _refine(tasks, seed, 128, float("inf"))
    assert _wall(placed) == 9
    assert visited > 0
    assert limit is None
    unchanged, visited, limit = _refine(tasks, seed, 1, float("inf"))
    assert _wall(unchanged) == 15
    assert visited == 1 and limit == "state-budget"


@pytest.mark.parametrize("replacement", ["0", "inf", "true", "[1,2,3]", "'1000'"])
def test_machine_rejects_invalid_bandwidth(machine, replacement):
    machine.write_text(MODEL.replace("port_bandwidth = 1000", f"port_bandwidth = {replacement}"))
    with pytest.raises(ValueError):
        load_topology(machine)


def test_invalid_port_mask_and_placement_are_reported(machine):
    topology = load_topology(machine)
    case = p2p(((0, 1, 4),), 1, 1)
    with pytest.raises(ValueError, match="existing"):
        solve(case, topology, ports_per_die=2)
    invalid = Case("bad-placement", "barrier", (RankPlacement(0, 0, 2, 0, 0),))
    with pytest.raises(ValueError, match="outside machine"):
        solve(invalid, topology)
