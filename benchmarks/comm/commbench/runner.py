# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Launcher-neutral measurement and reporting for communication benchmarks."""

from collections import defaultdict
from dataclasses import dataclass, replace
from errno import EDQUOT, ENOMEM, ENOSPC
from hashlib import sha256
import json
from math import ceil
import os
from pathlib import Path
import platform
from statistics import median
from time import perf_counter_ns, process_time_ns, thread_time_ns
import traceback

from .adapters import adapter_context


RESULT_SCHEMA = "commbench.result/1"


class IncorrectResultError(RuntimeError):
    """The benchmark reference check rejected a result."""


def _validate_result(validate, *args):
    try:
        validate(*args)
    except (AssertionError, ValueError) as error:
        raise IncorrectResultError(str(error)) from error


def _failure_kind(error):
    detail = str(error).casefold()
    if isinstance(error, IncorrectResultError):
        return "incorrect_result"
    if (isinstance(error, MemoryError)
            or isinstance(error, OSError) and error.errno in (EDQUOT, ENOMEM, ENOSPC)
            or any(token in detail for token in (
                "capacity_exhausted:", "shared_capacity.exhausted:", "physical free capacity exceeded",
            ))):
        return "resource_exhausted"
    if isinstance(error, TimeoutError) or any(token in detail for token in (
        "timed out", "timeout after", "deadline exceeded", "sequence timeout", "point-to-point timeout",
        "unbinding timeout", "stopped handshake timeout",
    )):
        return "timeout"
    if "peer aborted" in detail or "mpi_err_proc_failed" in detail:
        return "peer_abort"
    return "execution_error"


def _failure_record(error):
    return dict(status="failed", failure_kind=_failure_kind(error), reason=str(error),
                traceback="".join(traceback.format_exception(error)))


@dataclass(frozen=True)
class RunConfig:
    launcher: str
    compute_cores: int
    comm_workers: int
    torch_threads: int
    timeout: int


def _positive(value):
    number = int(value)
    if number <= 0:
        raise ValueError("expected a positive integer")
    return number


def _nonnegative(value):
    number = int(value)
    if number < 0:
        raise ValueError("expected a nonnegative integer")
    return number


def configure_run(parser):
    from .matrix import TIERS

    parser.add_argument("--case", action="append", default=[], help="case id, may be repeated")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--tier", choices=TIERS)
    scope.add_argument("--manifest", type=Path)
    parser.add_argument("--machine", type=Path, help="record the machine profile used by later bound comparison")
    parser.add_argument("--locality-map", type=Path, help="boot-bound NUMA-to-die receipt when sysfs omits die IDs")
    parser.add_argument("--adapter", default="vecops", help="vecops, gloo, mpi or module:factory")
    parser.add_argument("--output", type=Path, required=True, help="new shared result directory")
    parser.add_argument("--launcher", choices=("auto", "torch", "mpi"), default="auto")
    parser.add_argument("--compute-cores", type=_positive, help="require this many allocated compute cores per rank")
    parser.add_argument("--comm-workers", type=int, choices=(0, 1), default=0)
    parser.add_argument("--comm-cpu", type=_nonnegative, help="communication CPU in this rank's grant")
    parser.add_argument("--torch-threads", type=_positive, help="ATen worker team size (defaults to compute cores)")
    parser.add_argument("--rounds", type=_positive, default=30)
    parser.add_argument("--warmup", type=_nonnegative, default=10)
    parser.add_argument("--timeout", type=_positive, default=240)
    parser.add_argument("--verify-placement", action="store_true",
                        help="reject the case unless CPU placement matches its declared hierarchy")
    parser.add_argument("--observe-completion", action="store_true",
                        help="probe eager handle completion before wait, inside the timing window")
    parser.add_argument("--allow-unsupported", action="store_true",
                        help="allow unavailable cases to exit normally after recording their reasons")


def configure_compare(parser):
    parser.add_argument("inputs", type=Path, nargs="+", help="result directories or summaries")
    parser.add_argument("--bound", type=Path, action="append", default=[], help="load an independent bound receipt")
    parser.add_argument("--match-contracts", action="store_true",
                        help="group matching transport-only eager and graph measurements")
    parser.add_argument("--output", type=Path, help="save comparison JSON")


def _text(path, default=None):
    try:
        return path.read_text().strip()
    except OSError:
        return default


def _address(cpu):
    base = Path(f"/sys/devices/system/cpu/cpu{cpu}")
    topo = base / "topology"
    numa = sorted(int(item.name[4:]) for item in base.glob("node[0-9]*")
                  if item.name[4:].isdecimal())
    return (_topology_number(topo / "physical_package_id"), _topology_number(topo / "die_id"),
            numa[0] if len(numa) == 1 else None)


def _topology_number(path):
    value = _text(path, "")
    return int(value) if value.isdecimal() else None


def _locality_receipt(path, host, boot):
    if path is None:
        return None, None
    raw = path.read_bytes()
    payload = json.loads(raw)
    if payload.get("schema") != "commbench.locality/1":
        raise ValueError("unknown locality receipt schema")
    entry = payload.get("hosts", {}).get(host)
    if not boot or entry is None or entry.get("boot_id") != boot:
        raise ValueError(f"locality receipt is not bound to the current boot of {host}")
    return entry.get("numa", {}), dict(path=str(path.resolve()), sha256=sha256(raw).hexdigest())


def _qualify_address(raw, external):
    socket, die, numa = raw
    if external is None:
        return raw
    mapped = external.get(str(numa))
    if mapped is None:
        if die is not None:
            return raw
        raise ValueError(f"locality receipt does not cover bound NUMA node {numa}")
    if (type(socket) is not int or mapped.get("socket") != socket or
            type(mapped.get("die")) is not int or mapped["die"] < 0):
        raise ValueError(f"locality receipt disagrees with live socket of NUMA node {numa}")
    if die is not None and mapped["die"] != die:
        raise ValueError(f"locality receipt disagrees with live die of NUMA node {numa}")
    return socket, mapped["die"], numa


def _placement(compute, comm, path=None):
    host = platform.node().split(".")[0]
    boot = _text(Path("/proc/sys/kernel/random/boot_id"))
    external, source = _locality_receipt(path, host, boot)
    locality = sorted({_qualify_address(_address(cpu), external) for cpu in compute}, key=str)
    return dict(host=host, boot_id=boot, locality_receipt=source,
                compute_cpus=list(compute), comm_cpu=comm, compute_locality=locality,
                comm_locality=_qualify_address(_address(comm), external) if comm is not None else None,
                memory_grant=_text(Path("/proc/self/status"), "").partition("Mems_allowed_list:\t")[2].split("\n")[0])


def _same_partition(left, right):
    forward, reverse = {}, {}
    for expected, observed in zip(left, right, strict=True):
        if forward.setdefault(expected, observed) != observed or reverse.setdefault(observed, expected) != expected:
            return False
    return True


def placement_error(case, locations):
    for row in locations:
        if len(row["compute_locality"]) != 1 or any(value is None for value in row["compute_locality"][0]):
            return "each rank must have one verified socket/die/NUMA compute placement"
        if row["comm_cpu"] is not None and row["comm_locality"] != row["compute_locality"][0]:
            return "a dedicated communication CPU is outside its rank's NUMA placement"
    if any(not row["boot_id"] for row in locations):
        return "rank boot identity is unavailable"
    levels = (
        [(rank.node,) for rank in case.ranks],
        [(rank.node, rank.socket) for rank in case.ranks],
        [(rank.node, rank.socket, rank.die) for rank in case.ranks],
        [(rank.node, rank.socket, rank.die, rank.numa) for rank in case.ranks],
    )
    realized = [[(row["boot_id"], *row["compute_locality"][0][:depth]) for row in locations]
                for depth in range(len(levels))]
    for level, expected, observed in zip(("node", "socket", "die", "NUMA"), levels, realized, strict=True):
        if not _same_partition(expected, observed):
            return f"declared and observed {level} partitions differ"
    claimed = defaultdict(set)
    for row in locations:
        grant = set(row["compute_cpus"])
        if row["comm_cpu"] is not None:
            grant.add(row["comm_cpu"])
        if claimed[row["boot_id"]] & grant:
            return "CPU grants overlap between ranks on a host"
        claimed[row["boot_id"]].update(grant)
    return None


def _launcher(configured, adapter):
    if configured != "auto":
        return configured
    if adapter == "mpi" or any(key in os.environ for key in (
        "OMPI_COMM_WORLD_RANK", "PMI_RANK", "PMIX_RANK", "LX_WORLD_RANK"
    )):
        return "mpi"
    return "torch"


def _rank_environment(launcher):
    if launcher == "mpi":
        for name in ("LX_WORLD_RANK", "OMPI_COMM_WORLD_RANK", "PMI_RANK", "PMIX_RANK"):
            if name in os.environ:
                return int(os.environ[name])
    return int(os.environ.get("RANK", "0"))


def _bind_rank(args):
    original = sorted(os.sched_getaffinity(0))
    compiler_threads = args.compute_cores
    if compiler_threads is not None and len(original) != compiler_threads + args.comm_workers:
        raise ValueError(f"CPU grant {original} differs from {compiler_threads} compute + {args.comm_workers} comm")
    if len(original) <= args.comm_workers:
        raise ValueError("CPU grant leaves no compute cores")
    if args.comm_cpu is not None and (args.comm_workers != 1 or args.comm_cpu not in original):
        raise ValueError("communication CPU must belong to a one-worker communication grant")
    prior_env = {name: os.environ.get(name) for name in (
        "VECOPS_COMM_CPU", "VECOPS_NUM_THREADS", "VECOPS_THREAD_POOL_CPU_LIST")}
    cpu = (args.comm_cpu if args.comm_cpu is not None else original[-1]) if args.comm_workers else None
    compute = tuple(core for core in original if core != cpu)
    if args.torch_threads is not None and args.torch_threads > len(compute):
        raise ValueError("ATen threads exceed the compute grant")
    os.sched_setaffinity(0, compute)
    if cpu is None:
        os.environ.pop("VECOPS_COMM_CPU", None)
    else:
        os.environ["VECOPS_COMM_CPU"] = str(cpu)
    os.environ.update(VECOPS_NUM_THREADS=str(len(compute)),
                      VECOPS_THREAD_POOL_CPU_LIST=",".join(map(str, compute)))
    return original, prior_env, compute, cpu


def _restore_rank(original, prior_env):
    os.sched_setaffinity(0, original)
    for key, value in prior_env.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value


def _save(path, value):
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def _ratio_groups(values):
    result = dict(count=len(values), min_ns=min(values), p50_ns=median(values), max_ns=max(values))
    ordered = sorted(values)
    if len(values) >= 20:
        result["p95_ns"] = ordered[ceil(0.95 * len(values)) - 1]
    if len(values) >= 100:
        result["p99_ns"] = ordered[ceil(0.99 * len(values)) - 1]
    return result


def _round(adapter, case, prepared, index, *, observe):
    prepared.reset(index)
    adapter.barrier()
    cpu_start = process_time_ns()
    caller_start = thread_time_ns()
    start = perf_counter_ns()
    record = {}
    if case.mode.startswith("graph"):
        prepared.replay()
        finish = perf_counter_ns()
    elif case.mode == "eager_sync":
        prepared.submit(0, blocking=True)
        finish = perf_counter_ns()
    else:
        requests = [prepared.submit(slot) for slot in range(case.queue_depth)]
        submitted = perf_counter_ns()
        compute_duration = None
        if prepared.compute is not None:
            prepared.compute.run()
            compute_duration = perf_counter_ns() - submitted
        if case.mode == "eager_progress":
            progress_start = perf_counter_ns()
            completed = [request.progress() for request in requests]
            record.update(progress_ns=perf_counter_ns() - progress_start, progress_completion=completed)
        if observe:
            record["completion_probe"] = [
                request.completed() if hasattr(request, "completed") else None for request in requests
            ]
        wait_start = perf_counter_ns()
        for request in requests:
            request.wait()
        finish = perf_counter_ns()
        record.update(submit_api_ns=submitted - start, wait_ns=finish - wait_start,
                      compute_ns=compute_duration)
    record.update(round=index, wall_ns=finish - start, caller_cpu_ns=thread_time_ns() - caller_start,
                  process_cpu_ns=process_time_ns() - cpu_start)
    # A leader-visible window includes exit alignment and intentionally stays
    # in a separate series. No monotonic clock stamps cross process domains.
    adapter.barrier()
    if adapter.rank == 0:
        record["leader_aligned_ns"] = perf_counter_ns() - start
    _validate_result(prepared.validate, index)
    return record


def _compute_control(adapter, compute, rounds):
    if compute is None:
        return []
    compute.run()
    result = []
    for _ in range(rounds):
        adapter.barrier()
        start = perf_counter_ns()
        compute.run()
        result.append(perf_counter_ns() - start)
    _validate_result(compute.validate)
    return result


def _communication_control(adapter, case, args):
    mode = "graph" if case.mode == "graph_overlap" else "eager_async"
    control = replace(case, id=case.id + ".communication-control", mode=mode, compute=None)
    adapter.barrier()
    prepared = adapter.prepare(control)
    try:
        for index in range(args.warmup + 1):
            _round(adapter, control, prepared, index, observe=args.observe_completion)
        return [_round(adapter, control, prepared, index, observe=args.observe_completion)["wall_ns"]
                for index in range(args.warmup + 1, args.warmup + args.rounds + 1)]
    finally:
        prepared.close()


def _case_record(adapter, case, args, locations, reasons):
    reason = placement_error(case, locations)
    if args.verify_placement and reason:
        return dict(status="placement_mismatch", reason=reason)
    if any(reasons):
        return dict(status="unsupported", reasons_by_rank=reasons)
    adapter.barrier()
    setup_start = perf_counter_ns()
    prepared = adapter.prepare(case)
    setup = perf_counter_ns() - setup_start
    try:
        first = _round(adapter, case, prepared, 0, observe=args.observe_completion)
        for index in range(1, args.warmup + 1):
            _round(adapter, case, prepared, index, observe=args.observe_completion)
        samples = [_round(adapter, case, prepared, index, observe=args.observe_completion)
                   for index in range(args.warmup + 1, args.warmup + args.rounds + 1)]
        adapter.barrier()
        controls = _compute_control(adapter, prepared.compute, args.rounds)
        adapter.barrier()
        row = dict(status="ok", preparation_ns=setup, preparation=prepared.description,
                   first=first, samples=samples, independent_compute_ns=controls,
                   verified_samples=1 + args.rounds + args.warmup, placement_matches=reason is None,
                   placement_mismatch=reason)
    finally:
        prepared.close()
    del prepared
    if case.compute is not None:
        row["communication_only_ns"] = _communication_control(adapter, case, args)
    return row


def _aggregate(case, rows):
    from .reference import input_shards, output_shards

    statuses = {row["status"] for row in rows}
    if statuses != {"ok"}:
        if len(statuses) != 1:
            raise RuntimeError(f"ranks disagree about result status for {case.id}: {sorted(statuses)}")
        return dict(status=rows[0]["status"], details=rows)
    measurements = []
    available = ("submit_api_ns", "wait_ns", "compute_ns", "caller_cpu_ns", "process_cpu_ns", "progress_ns")
    for synchronized in zip(*(row["samples"] for row in rows), strict=True):
        if len({row["round"] for row in synchronized}) != 1:
            raise RuntimeError("a coordinated measurement round is missing or out of order")
        rank = max(range(len(synchronized)), key=lambda index: synchronized[index]["wall_ns"])
        bottleneck = synchronized[rank]
        measurements.append(dict(round=bottleneck["round"], wall_ns=bottleneck["wall_ns"],
                                 critical_rank=rank, leader_aligned_ns=synchronized[0]["leader_aligned_ns"],
                                 **{key: bottleneck[key] for key in available
                                    if bottleneck.get(key) is not None}))
    durations = [row["wall_ns"] for row in measurements]
    result = dict(status="ok", timing_window="rank-local-wall:max-across-ranks",
                  queue_depth=case.queue_depth, first_max_rank_ns=max(row["first"]["wall_ns"] for row in rows),
                  setup_max_rank_ns=max(row["preparation_ns"] for row in rows),
                  steady=_ratio_groups(durations), critical_samples=measurements,
                  verified_samples_per_rank=rows[0]["verified_samples"],
                  placement_matches=rows[0]["placement_matches"],
                  placement_mismatch=rows[0]["placement_mismatch"])
    ranks = range(case.world_size)
    input_bytes = [sum(shard.elements for shard in input_shards(case, rank)) * case.bytes_per_element
                   for rank in ranks]
    output_bytes = [sum(shard.elements for shard in output_shards(case, rank)) * case.bytes_per_element
                    for rank in ranks]
    result["logical_input_bytes_per_rank"] = input_bytes
    result["logical_output_bytes_per_rank"] = output_bytes
    if sum(output_bytes) and result["steady"]["p50_ns"] > 0:
        # Bytes per nanosecond equals decimal GB/s. Includes every logical
        # result written or read, independent of network or copy traffic.
        result["logical_output_GBps_at_batch_p50"] = (
            sum(output_bytes) * case.queue_depth / result["steady"]["p50_ns"])
    if case.queue_depth > 1:
        result["amortized_p50_ns_per_issued_operation"] = result["steady"]["p50_ns"] / case.queue_depth
    if rows[0]["independent_compute_ns"]:
        result["independent_compute"] = _ratio_groups(
            [max(control) for control in zip(*(row["independent_compute_ns"] for row in rows), strict=True)])
    if rows[0].get("communication_only_ns"):
        result["communication_only"] = _ratio_groups(
            [max(control) for control in zip(*(row["communication_only_ns"] for row in rows), strict=True)])
        result["overlap_estimate_ns_from_control_medians"] = (
            result["independent_compute"]["p50_ns"] + result["communication_only"]["p50_ns"]
            - result["steady"]["p50_ns"])
    return result


def _run(args, config, locations, cases):
    init_start = perf_counter_ns()
    with adapter_context(args.adapter, config) as adapter:
        init_ns = perf_counter_ns() - init_start
        if adapter.rank != _rank_environment(config.launcher):
            raise ValueError("adapter rank disagrees with launcher rank")
        matching = [case for case in cases if case.world_size == adapter.size]
        if not matching:
            raise ValueError(f"no selected case matches the launched world size {adapter.size}")
        if args.case and len(matching) != len(cases):
            raise ValueError("an explicitly selected case does not match the launched world size")
        cases = matching
        args.output.mkdir(parents=True, exist_ok=True)
        rank_path = args.output / f"rank-{adapter.rank}.json"
        with rank_path.open("x"):
            pass
        description = adapter.describe()
        description["comm_owner_cpu_time"] = ("unobserved_dedicated_owner" if config.comm_workers
                                              else "shared_with_caller_unattributed")
        description["cpu_time_scopes"] = dict(caller_cpu_ns="calling thread",
                                               process_cpu_ns="all rank threads summed")
        machine = (dict(path=str(args.machine.resolve()), sha256=sha256(args.machine.read_bytes()).hexdigest())
                   if args.machine is not None else None)
        rank_record = dict(schema=RESULT_SCHEMA, rank=adapter.rank, world_size=adapter.size,
                           adapter=description, placement=locations, records={}, initialization_ns=init_ns,
                           run_config=vars(config), machine_profile=machine,
                           measurement_protocol=dict(rounds=args.rounds, warmup=args.warmup,
                                                     observe_completion=args.observe_completion),
                           capabilities={case.id: adapter.unsupported(case) for case in cases})
        _save(rank_path, rank_record)
        adapter.barrier()
        peer_records = [json.loads((args.output / f"rank-{rank}.json").read_text())
                        for rank in range(adapter.size)]
        rank_locations = [row["placement"] for row in peer_records]
        if any((row.get("machine_profile") or {}).get("sha256") != (machine or {}).get("sha256")
               for row in peer_records):
            raise ValueError("ranks disagree on the recorded machine profile")
        for case in cases:
            try:
                reasons = [row["capabilities"][case.id] for row in peer_records]
                record = _case_record(adapter, case, args, rank_locations, reasons)
            except Exception as error:
                rank_record["records"][case.id] = _failure_record(error)
                _save(rank_path, rank_record)
                raise
            rank_record["records"][case.id] = record
            _save(rank_path, rank_record)
        adapter.barrier()
        if adapter.rank == 0:
            all_rows = [json.loads((args.output / f"rank-{rank}.json").read_text())
                        for rank in range(adapter.size)]
            results = {}
            for case in cases:
                results[case.id] = {"case": case.to_dict(),
                                    **_aggregate(case, [row["records"][case.id] for row in all_rows])}
                if results[case.id]["status"] == "ok":
                    # A plugin may declare its own window. Built-in graph
                    # pipeline/overlap cases include additional on-path work.
                    preparation = all_rows[0]["records"][case.id]["preparation"]
                    window = preparation.get("measurement_scope")
                    if window is None:
                        window = ("with_explicit_work" if case.mode in {
                            "eager_compute", "graph_overlap", "graph_pipeline",
                        } else "transport_only")
                    results[case.id]["measurement_scope"] = window
            summary = args.output / "summary.json"
            _save(summary, dict(schema=RESULT_SCHEMA, adapter=description,
                                                     rank_placements=rank_locations, results=results,
                                                     machine_profile=machine, run_config=vars(config),
                                                     measurement_protocol=rank_record["measurement_protocol"],
                                                     initialization_max_rank_ns=max(
                                                         row["initialization_ns"] for row in all_rows)))
            print(f"{sum(row['status'] == 'ok' for row in results.values())}/{len(cases)} cases measured: {summary}",
                  flush=True)
        failed = any(record["status"] == "placement_mismatch" or
                     (record["status"] == "unsupported" and not args.allow_unsupported)
                     for record in rank_record["records"].values())
        return 1 if failed else 0


def run_from_args(args):
    from .matrix import select_cases

    cases = select_cases(names=args.case, tier=args.tier, manifest=args.manifest)
    original, prior_env, compute, comm = _bind_rank(args)
    try:
        config = RunConfig(_launcher(args.launcher, args.adapter), len(compute), args.comm_workers,
                           args.torch_threads or len(compute), args.timeout)
        if config.comm_workers and args.adapter == "gloo":
            raise ValueError("Gloo has no explicit process-group communication CPU binding")
        if config.launcher == "mpi" and args.adapter == "gloo":
            raise ValueError("Gloo reference needs torchrun rank/store environment")
        return _run(args, config, _placement(compute, comm, args.locality_map), cases)
    finally:
        _restore_rank(original, prior_env)


def _read_bounds(paths):
    index = defaultdict(list)
    for path in paths:
        rows = json.loads(path.read_text())
        for row in rows if isinstance(rows, list) else [rows]:
            if row.get("schema") != "commbench-bound/1":
                raise ValueError(f"{path} has an unknown bound schema")
            index[row["case_sha256"]].append(row)
    return index


def _bound_comparison(row, payload, bound):
    """Keep a model interval distinct from a qualified measured efficiency."""
    lower = bound["lower_ns"]
    p50 = row["steady"]["p50_ns"]
    result = dict(machine=bound["machine"], rail_policy=bound["rail_policy"], lower_ns=lower,
                  modeled_schedule_ns=bound["scheduled_ns"], scope=bound["scope"])
    model_profile = (bound.get("provenance") or [{}])[0].get("sha256")
    run_profile = (payload.get("machine_profile") or {}).get("sha256")
    if not row["placement_matches"]:
        reason = "rank placement does not match the case"
    elif not model_profile or model_profile != run_profile:
        reason = "run did not attest the same machine profile as the solver"
    elif (
        bound["rail_policy"] != "all" or bound.get("requested_ports_per_die") is not None
        or bound.get("rail_port_budget_per_host") is not None
    ):
        reason = "conditional rail restriction has no independent run qualification"
    elif row.get("measurement_scope") != "transport_only" or bound["scope"]["window"] != "transport_only":
        reason = "modeled and measured windows do not both use a transport-only contract"
    elif row["queue_depth"] != 1 or bound["scope"]["logical_requests"] != 1:
        reason = "per-operation bound and measured batch differ"
    elif lower <= 0 or p50 <= 0:
        reason = "model or measurement has no positive elapsed duration"
    elif lower > p50:
        reason = "measurement is below the physical bound; audit inputs and scope"
    else:
        result["conservative_efficiency"] = lower / p50
        return result
    result["comparison_unavailable"] = reason
    return result


def _comparison_settings(payload):
    run = payload.get("run_config", {})
    protocol = payload.get("measurement_protocol", {})
    machine = payload.get("machine_profile") or {}
    return {
        "rank_placements": [
            {key: position.get(key) for key in (
                "host", "boot_id", "compute_cpus", "comm_cpu", "compute_locality",
            )}
            for position in payload.get("rank_placements", [])
        ],
        "machine_profile_sha256": machine.get("sha256"),
        "compute_cores": run.get("compute_cores"),
        "comm_workers": run.get("comm_workers"),
        "torch_threads": run.get("torch_threads"),
        "warmup_rounds": protocol.get("warmup"),
        "observe_completion": protocol.get("observe_completion", payload.get("observe_completion")),
    }


def compare_from_args(args):
    measurements = defaultdict(list)
    skipped = []
    bounds = _read_bounds(args.bound)
    for path in args.inputs:
        source = path / "summary.json" if path.is_dir() else path
        payload = json.loads(source.read_text())
        if payload.get("schema") != RESULT_SCHEMA:
            raise ValueError(f"{source} has an unknown result schema")
        settings = json.dumps(_comparison_settings(payload), sort_keys=True)
        for case_id, row in payload["results"].items():
            if row["status"] != "ok":
                skipped.append(dict(case=case_id, source=str(source), status=row["status"]))
                continue
            case = row["case"]
            serialized = json.dumps(case, sort_keys=True, separators=(",", ":"))
            scope = row.get("measurement_scope")
            if args.match_contracts and scope == "transport_only":
                contract = {key: value for key, value in case.items() if key not in {"id", "provenance", "mode"}}
                group = json.dumps(contract, sort_keys=True, separators=(",", ":"))
            else:
                group = serialized
            key = (group, scope, settings)
            measurement = dict(source=str(source), adapter=payload["adapter"]["adapter"],
                               case_id=case_id, mode=case["mode"], p50_ns=row["steady"]["p50_ns"],
                               placement_matches=row["placement_matches"])
            matching_bounds = bounds.get(sha256(serialized.encode()).hexdigest(), ())
            if matching_bounds:
                measurement["bounds"] = [_bound_comparison(row, payload, bound) for bound in matching_bounds]
            measurements[key].append(measurement)
    output = []
    for (serialized, scope, settings), timings in measurements.items():
        reference = timings[0]["p50_ns"]
        for timing in timings:
            if (scope is not None and reference > 0 and timing["placement_matches"]
                    and timings[0]["placement_matches"]):
                timing["ratio_to_first_p50"] = timing["p50_ns"] / reference
        output.append(dict(case=json.loads(serialized), measurement_scope=scope,
                           settings=json.loads(settings), measurements=timings))
    result = dict(schema="commbench.comparison/1", matched_contracts=args.match_contracts,
                  cases=output, skipped=skipped)
    if args.output:
        _save(args.output, result)
    else:
        print(json.dumps(result, indent=2))
    return 0
