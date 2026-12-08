# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Launcher-neutral measurement and reporting for communication benchmarks."""

from collections import defaultdict
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from errno import EDQUOT, ENOMEM, ENOSPC
from hashlib import sha256
import json
from math import ceil, inf
import os
from pathlib import Path
import platform
from secrets import token_hex
from statistics import median
import sys
from time import perf_counter_ns, process_time_ns, thread_time_ns
import traceback

from .adapters import ROUND_TRIP_OUTPUTS, adapter_context
from .observations import phase_metrics, trace_clock_domain, trace_window
from .openmp import configure_openmp, wait_environment


RESULT_SCHEMA = "commbench.result/1"


class IncorrectResultError(RuntimeError):
    """The benchmark reference check rejected a result."""


def _validate_result(validate, *args):
    try:
        return validate(*args)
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
    timing: str = "wall"
    openmp_affinity: str = "inherit"
    openmp_wait_policy: str = "inherit"
    payload_memory: str | None = None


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
    from .matrix import configure_selection

    configure_selection(parser)
    parser.add_argument("--machine", type=Path, help="machine profile TOML for VecOps placement and bound comparison")
    parser.add_argument("--locality-map", type=Path, help="boot-bound NUMA-to-die receipt when sysfs omits die IDs")
    parser.add_argument("--adapter", default="vecops", help="vecops, gloo, mpi or module:factory")
    parser.add_argument("--output", type=Path, required=True, help="new shared result directory")
    parser.add_argument("--launcher", choices=("auto", "torch", "mpi"), default="auto")
    parser.add_argument("--compute-cores", type=_positive, help="require this many allocated compute cores per rank")
    parser.add_argument("--payload-memory", help="strict VecOps payload pool key local to the rank")
    parser.add_argument("--comm-workers", type=int, choices=(0, 1), default=0)
    parser.add_argument("--comm-cpu", type=_nonnegative, help="communication CPU in this rank's grant")
    parser.add_argument("--torch-threads", type=_positive, help="ATen worker team size (defaults to compute cores)")
    parser.add_argument("--rounds", type=_positive, default=30)
    parser.add_argument("--warmup", type=_nonnegative, default=10)
    parser.add_argument("--timeout", type=_positive, default=240)
    parser.add_argument("--verify-placement", action="store_true",
                        help="reject the case unless CPU placement matches its declared hierarchy")
    parser.add_argument("--observe-endpoint-pages", action="store_true",
                        help="sample external tensor NUMA pages after the verified steady rounds")
    parser.add_argument("--observe-completion", action="store_true",
                        help="probe eager handle completion before wait, inside the timing window")
    parser.add_argument("--timing", choices=("wall", "phases", "trace"), default="wall",
                        help="add available phase aggregates or retain their per-rank intervals")
    parser.add_argument("--progress", action="store_true",
                        help="emit flushed per-rank setup and round progress to stderr outside timing windows")
    parser.add_argument("--slow-ms", type=_nonnegative, default=15,
                        help="count steady rounds at or above this latency")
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
    exact = getattr(case, "topology", None) is not None
    if len(case.ranks) != len(locations):
        return "observed rank count differs from the case"
    for rank, row in zip(case.ranks, locations, strict=True):
        if len(row["compute_locality"]) != 1:
            return "each rank must have one verified socket/die/NUMA compute placement"
        observed = row["compute_locality"][0]
        if exact:
            for name, expected, actual in zip(("socket", "die", "NUMA"),
                                               (rank.socket, rank.die, rank.numa), observed, strict=True):
                if expected is not None and expected != actual:
                    return f"rank {rank.rank} expected {name} {expected}, observed {actual}"
            expected_host = getattr(rank, "expected_host", None)
            if expected_host is not None and expected_host != row.get("host"):
                return f"rank {rank.rank} expected host {expected_host}, observed {row.get('host')}"
        elif any(value is None for value in observed):
            return "each rank must have one verified socket/die/NUMA compute placement"
        if row["comm_cpu"] is not None and row["comm_locality"] != observed:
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
        if exact and level != "node":
            continue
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


def _resolve_live_case(case, locations):
    if getattr(case, "topology", None) is None or placement_error(case, locations):
        return case
    ranks = tuple(replace(rank, socket=row["compute_locality"][0][0], die=row["compute_locality"][0][1])
                  for rank, row in zip(case.ranks, locations, strict=True))
    return replace(case, ranks=ranks)


def _case_roster_digest(cases):
    ordered = [case.to_dict() for case in cases]
    return sha256(json.dumps(ordered, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _verify_rank_headers(rows, local):
    common_config = ("launcher", "comm_workers", "torch_threads", "timeout",
                     "openmp_affinity", "openmp_wait_policy")
    for rank, row in enumerate(rows):
        if (row.get("schema"), row.get("rank"), row.get("world_size")) != (
                RESULT_SCHEMA, rank, local["world_size"]):
            raise ValueError(f"rank {rank} receipt has an unexpected identity")
        for field in ("case_roster_sha256", "measurement_protocol", "verify_placement"):
            if row.get(field) != local[field]:
                raise ValueError(f"rank {rank} disagrees on {field}")
        for field in common_config:
            if row["run_config"].get(field) != local["run_config"][field]:
                raise ValueError(f"rank {rank} disagrees on run_config.{field}")
        if ((row.get("machine_profile") or {}).get("sha256")
                != (local["machine_profile"] or {}).get("sha256")):
            raise ValueError(f"rank {rank} disagrees on the recorded machine profile")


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


@contextmanager
def _record_contract_failure(path, receipt, stage):
    try:
        yield
    except Exception as error:
        receipt["contract_failure"] = dict(stage=stage, **_failure_record(error))
        try:
            _save(path, receipt)
        except OSError as receipt_error:
            error.add_note(f"could not update the rank failure receipt: {receipt_error}")
        raise


def _ratio_groups(values):
    result = dict(count=len(values), min_ns=min(values), p50_ns=median(values), max_ns=max(values))
    ordered = sorted(values)
    if len(values) >= 20:
        result["p95_ns"] = ordered[ceil(0.95 * len(values)) - 1]
    if len(values) >= 100:
        result["p99_ns"] = ordered[ceil(0.99 * len(values)) - 1]
    return result


def _measure_execution(case, prepared, record, start, observe):
    if case.mode.startswith("graph"):
        prepared.replay()
        return perf_counter_ns()
    if case.mode == "eager_sync":
        prepared.submit(0, blocking=True)
        return perf_counter_ns()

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
    return finish


def _progress(enabled, rank, stage, case=None, index=None):
    if not enabled:
        return
    fields = [f"rank={rank}", f"stage={stage}"]
    if case is not None:
        fields.append(f"case={case.id}")
    if index is not None:
        fields.append(f"round={index}")
    print("commbench progress " + " ".join(fields), file=sys.stderr, flush=True)


def _round(adapter, case, prepared, index, *, observe, timing="wall", progress=False, trace_clock=None):
    _progress(progress, adapter.rank, "reset", case, index)
    prepared.reset(index)
    record = {}
    prearm = getattr(prepared, "prearm", None) if case.mode.startswith("graph") else None
    observer = (getattr(prepared, "observe_round", None) or getattr(adapter, "observe_round", None)
                if timing != "wall" else None)
    prearm_start = perf_counter_ns() if prearm else None
    with prearm() if prearm else nullcontext():
        if prearm_start is not None:
            record["prearm_ns"] = perf_counter_ns() - prearm_start
        with observer(timing) if observer else nullcontext() as observation:
            # Preparation on any rank must finish before peers start timing.
            _progress(progress, adapter.rank, "entry_barrier", case, index)
            adapter.barrier()
            cpu_start = process_time_ns()
            caller_start = thread_time_ns()
            start = perf_counter_ns()
            finish = _measure_execution(case, prepared, record, start, observe)
            record.update(round=index, wall_ns=finish - start, caller_cpu_ns=thread_time_ns() - caller_start,
                          process_cpu_ns=process_time_ns() - cpu_start)
    # A leader-visible window includes exit alignment and stays in a separate
    # series. Only trace mode can expose an attested common clock window.
    adapter.barrier()
    if adapter.rank == 0:
        record["leader_aligned_ns"] = perf_counter_ns() - start
    if timing != "wall":
        values = observation.record(start, finish) if observation is not None else {
            "reason": "adapter has no interval observer"
        }
        compute_window = None
        if record.get("compute_ns") is not None:
            compute_begin = start + record["submit_api_ns"]
            compute_window = compute_begin, compute_begin + record["compute_ns"]
        record["phases"] = phase_metrics(values, start, finish, trace=timing == "trace",
                                         independent_compute_window=compute_window)
        if timing == "trace":
            record["phases"]["trace_window"] = trace_window(trace_clock, values, start, finish)
    _progress(progress, adapter.rank, "validate", case, index)
    verified_outputs = _validate_result(prepared.validate, index)
    if (case.pipeline == "round_trip" and verified_outputs == ROUND_TRIP_OUTPUTS
            and prepared.description.get("workload_pipeline") == "round_trip"):
        record["round_trip_verified_outputs"] = list(verified_outputs)
    _progress(progress, adapter.rank, "verified", case, index)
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


def _case_record(adapter, case, args, locations, reasons, *, trace_clock=None):
    reason = placement_error(case, locations)
    if reason and (args.verify_placement or getattr(case, "topology", None) is not None):
        return dict(status="placement_mismatch", reason=reason)
    semantic = getattr(case, "not_applicable", None)
    if semantic:
        return dict(status="not_applicable", reason=semantic)
    if any(reasons):
        return dict(status="unsupported", reasons_by_rank=reasons)
    progress = getattr(args, "progress", False)
    _progress(progress, adapter.rank, "setup_barrier", case)
    adapter.barrier()
    _progress(progress, adapter.rank, "prepare", case)
    setup_start = perf_counter_ns()
    prepared = adapter.prepare(case)
    setup = perf_counter_ns() - setup_start
    _progress(progress, adapter.rank, "prepared", case)
    try:
        if case.compute is not None and prepared.compute is None:
            raise ValueError(f"{case.id} requires independent compute for its paired control")
        timing = getattr(args, "timing", "wall")
        first = _round(adapter, case, prepared, 0, observe=args.observe_completion, timing=timing, progress=progress,
                       trace_clock=trace_clock)
        _progress(progress, adapter.rank, "warmup", case)
        warmups = [_round(adapter, case, prepared, index, observe=args.observe_completion)
                   for index in range(1, args.warmup + 1)]
        _progress(progress, adapter.rank, "steady", case)
        first_steady = args.warmup + 1
        samples = [_round(adapter, case, prepared, index, observe=args.observe_completion, timing=timing,
                          progress=progress and index == first_steady, trace_clock=trace_clock)
                   for index in range(first_steady, first_steady + args.rounds)]
        _progress(progress, adapter.rank, "steady_verified", case)
        adapter.barrier()
        controls = _compute_control(adapter, prepared.compute, args.rounds)
        adapter.barrier()
        row = dict(status="ok", preparation_ns=setup, preparation=prepared.description,
                   first=first, warmup_samples=warmups, samples=samples, independent_compute_ns=controls,
                   verified_samples=1 + args.rounds + args.warmup, placement_matches=reason is None,
                   placement_mismatch=reason)
        if getattr(args, "observe_endpoint_pages", False):
            from .endpoint_pages import observe_endpoint_pages

            _progress(progress, adapter.rank, "endpoint_pages", case)
            row["endpoint_pages"] = observe_endpoint_pages(getattr(prepared, "endpoint_bundles", None))
    finally:
        prepared.close()
    del prepared
    if case.compute is not None:
        row["communication_only_ns"] = _communication_control(adapter, case, args)
    return row


def _measurement_scope(case, preparation):
    window = preparation.get("measurement_scope")
    if window is not None:
        if not isinstance(window, str) or not window:
            raise ValueError(f"{case.id} has an invalid measurement_scope")
        return window
    return ("with_explicit_work" if case.pipeline or case.mode in {
        "eager_compute", "graph_overlap", "graph_pipeline",
    } else "transport_only")


def _round_trip_window(ranks, rounds):
    return dict(logical_requests=2, verified_outputs=list(ROUND_TRIP_OUTPUTS),
                verified_ranks=ranks, verified_first_round=True, verified_steady_rounds_per_rank=rounds)


def _critical_samples(rows, field):
    available = ("submit_api_ns", "wait_ns", "compute_ns", "caller_cpu_ns", "process_cpu_ns", "progress_ns",
                 "prearm_ns")
    measurements = []
    for synchronized in zip(*(row[field] for row in rows), strict=True):
        rank = max(range(len(synchronized)), key=lambda index: synchronized[index]["wall_ns"])
        bottleneck = synchronized[rank]
        measurements.append(dict(round=bottleneck["round"], wall_ns=bottleneck["wall_ns"],
                                 critical_rank=rank, leader_aligned_ns=synchronized[0]["leader_aligned_ns"],
                                 **{key: bottleneck[key] for key in available
                                    if bottleneck.get(key) is not None}))
        if (phases := bottleneck.get("phases")) is not None:
            measurements[-1]["phases"] = {key: value for key, value in phases.items() if key != "intervals"}
    return measurements


def _warmup_summary(case, rows, count):
    indices = list(range(1, count + 1))
    for rank, row in enumerate(rows):
        warmups = row.get("warmup_samples")
        if not isinstance(warmups, list) or [sample["round"] for sample in warmups] != indices:
            raise ValueError(f"{case.id} rank {rank} did not record the requested warmup rounds")
        if any("phases" in sample for sample in warmups):
            raise ValueError(f"{case.id} rank {rank} recorded a different warmup timing window")
    return _critical_samples(rows, "warmup_samples")


def _aggregate(case, rows, *, protocol, placement_mismatch):
    from .reference import input_shards, output_shards

    if len(rows) != case.world_size:
        raise ValueError(f"{case.id} does not have one result per rank")
    statuses = {row["status"] for row in rows}
    if statuses != {"ok"}:
        if len(statuses) != 1:
            raise RuntimeError(f"ranks disagree about result status for {case.id}: {sorted(statuses)}")
        return dict(status=rows[0]["status"], details=rows)
    rounds = protocol["rounds"]
    first_steady = protocol["warmup"] + 1
    steady_indices = list(range(first_steady, first_steady + rounds))
    verified = first_steady + rounds
    placement_matches = placement_mismatch is None
    observed_phases = protocol["timing"] != "wall"
    scopes = []
    for rank, row in enumerate(rows):
        if (row["first"]["round"] != 0 or [sample["round"] for sample in row["samples"]] != steady_indices
                or row["verified_samples"] != verified):
            raise ValueError(f"{case.id} rank {rank} did not verify the requested rounds")
        if any(("phases" in sample) != observed_phases for sample in (row["first"], *row["samples"])):
            raise ValueError(f"{case.id} rank {rank} recorded a different timing window")
        if (row["placement_matches"], row["placement_mismatch"]) != (placement_matches, placement_mismatch):
            raise ValueError(f"{case.id} rank {rank} placement differs from the recorded rank locations")
        scopes.append(_measurement_scope(case, row["preparation"]))
    if len(set(scopes)) != 1:
        raise ValueError(f"{case.id} ranks disagree on measurement_scope: {scopes}")

    def control(field, *, required):
        samples = [row.get(field, []) for row in rows]
        lengths = {len(values) for values in samples}
        if lengths == {0} and not required:
            return None
        if lengths != {rounds}:
            raise ValueError(f"{case.id} ranks did not record matching {field} controls")
        return _ratio_groups([max(values) for values in zip(*samples, strict=True)])

    compute = control("independent_compute_ns", required=case.compute is not None)
    communication = control("communication_only_ns", required=case.compute is not None)
    if communication is not None and compute is None:
        raise ValueError(f"{case.id} has communication controls without independent compute controls")
    measurements = _critical_samples(rows, "samples")
    durations = [row["wall_ns"] for row in measurements]
    result = dict(status="ok", timing_window="rank-local-wall:max-across-ranks",
                  measurement_scope=scopes[0],
                  queue_depth=case.queue_depth, first_max_rank_ns=max(row["first"]["wall_ns"] for row in rows),
                  setup_max_rank_ns=max(row["preparation_ns"] for row in rows),
                  steady=_ratio_groups(durations), critical_samples=measurements,
                  slow_threshold_ns=protocol["slow_ms"] * 1_000_000,
                  slow_rounds=sum(value >= protocol["slow_ms"] * 1_000_000 for value in durations),
                  verified_samples_per_rank=verified,
                  placement_matches=placement_matches, placement_mismatch=placement_mismatch)
    if (case.pipeline == "round_trip" and case.queue_depth == 1 and case.compute is None
            and compute is None and scopes[0] == "with_explicit_work"
            and all(row["preparation"].get("workload_pipeline") == "round_trip"
                    and all(sample.get("round_trip_verified_outputs") == list(ROUND_TRIP_OUTPUTS)
                            for sample in (row["first"], *row["samples"])) for row in rows)):
        result["round_trip_window"] = _round_trip_window(len(rows), rounds)
    if protocol.get("observe_endpoint_pages"):
        from .endpoint_pages import SCHEMA, SNAPSHOT

        result["endpoint_page_status_by_rank"] = []
        for rank, row in enumerate(rows):
            receipt = row.get("endpoint_pages", {})
            if (receipt.get("schema"), receipt.get("snapshot")) != (SCHEMA, SNAPSHOT):
                raise ValueError(f"{case.id} rank {rank} did not record its endpoint page observation")
            result["endpoint_page_status_by_rank"].append(receipt["status"])
    phase_rows = [row["phases"] for row in measurements if "phases" in row]
    if phase_rows:
        keys = sorted({key for row in phase_rows for key in row if key.endswith("_ns")
                       and key != "observed_ns"})
        result["critical_phase_summary"] = {
            key: _ratio_groups(values) if (values := [row[key] for row in phase_rows
                                                     if row.get(key) is not None]) else None
            for key in keys
        }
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
    if compute is not None:
        result["independent_compute"] = compute
    if communication is not None:
        result["communication_only"] = communication
        result["overlap_estimate_ns_from_control_medians"] = (
            compute["p50_ns"] + communication["p50_ns"] - result["steady"]["p50_ns"])
    return result


def _publish_summary(path, leader, rank_locations, cases):
    all_rows = [json.loads((path.parent / f"rank-{rank}.json").read_text())
                for rank in range(leader["world_size"])]
    _verify_rank_headers(all_rows, leader)
    if [row["placement"] for row in all_rows] != rank_locations:
        raise ValueError("completed rank placements differ from the initial receipts")
    expected_cases = tuple(case.id for case in cases)
    for rank, row in enumerate(all_rows):
        if tuple(row["records"]) != expected_cases:
            raise ValueError(f"rank {rank} completed a different ordered case roster")
    protocol = leader["measurement_protocol"]
    results = {}
    for case in cases:
        rows = [row["records"][case.id] for row in all_rows]
        result = _aggregate(case, rows, protocol=protocol, placement_mismatch=placement_error(case, rank_locations))
        if result["status"] == "ok":
            result["critical_warmup_samples"] = _warmup_summary(case, rows, protocol["warmup"])
        results[case.id] = {"case": case.to_dict(), **result}
    summary = dict(schema=RESULT_SCHEMA, adapter=leader["adapter"], rank_placements=rank_locations,
                   results=results, machine_profile=leader["machine_profile"], run_config=leader["run_config"],
                   rank_openmp_wait_environments=[row["openmp_wait_environment"] for row in all_rows],
                   measurement_protocol=protocol,
                   initialization_max_rank_ns=max(row["initialization_ns"] for row in all_rows))
    if "trace_clock" in leader:
        summary["rank_trace_clocks"] = [row.get("trace_clock") for row in all_rows]
    _save(path, summary)
    return sum(row["status"] == "ok" for row in results.values())


def _run(args, config, locations, cases):
    progress = getattr(args, "progress", False)
    expected_rank = _rank_environment(config.launcher)
    timing = getattr(args, "timing", "wall")
    openmp_wait_environment = wait_environment()
    _progress(progress, expected_rank, "adapter_start")
    init_start = perf_counter_ns()
    with adapter_context(args.adapter, config) as adapter:
        init_ns = perf_counter_ns() - init_start
        _progress(progress, adapter.rank, "adapter_ready")
        if adapter.rank != expected_rank:
            raise ValueError("adapter rank disagrees with launcher rank")
        matching = [case for case in cases if case.world_size == adapter.size]
        if not matching:
            raise ValueError(f"no selected case matches the launched world size {adapter.size}")
        if getattr(args, "names", ()) and len(matching) != len(cases):
            raise ValueError("an explicitly selected case does not match the launched world size")
        cases = matching
        args.output.mkdir(parents=True, exist_ok=True)
        summary = args.output / "summary.json"
        if summary.exists():
            raise FileExistsError(f"result summary already exists: {summary}")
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
        entry_alignment = ("after_prearm_and_observer_setup" if timing == "wall"
                           else "after_prearm_and_observer_baseline")
        protocol = dict(rounds=args.rounds, warmup=args.warmup, observe_completion=args.observe_completion,
                        timing=timing, slow_ms=getattr(args, "slow_ms", 15), entry_alignment=entry_alignment)
        if getattr(args, "observe_endpoint_pages", False):
            protocol["observe_endpoint_pages"] = True
        rank_record = dict(schema=RESULT_SCHEMA, rank=adapter.rank, world_size=adapter.size,
                           adapter=description, placement=locations, records={}, initialization_ns=init_ns,
                           run_config=vars(config), machine_profile=machine,
                           case_roster_sha256=_case_roster_digest(cases),
                           verify_placement=args.verify_placement,
                           openmp_wait_environment=openmp_wait_environment,
                           measurement_protocol=protocol,
                           capabilities={case.id: (None if getattr(case, "not_applicable", None)
                                                   else adapter.unsupported(case)) for case in cases})
        trace_clock = None
        if timing == "trace":
            trace_clock = rank_record["trace_clock"] = trace_clock_domain(locations)
            if adapter.rank == 0:
                trace_clock["run_id"] = token_hex(16)
        _save(rank_path, rank_record)
        adapter.barrier()
        with _record_contract_failure(rank_path, rank_record, "admission"):
            peer_records = [json.loads((args.output / f"rank-{rank}.json").read_text())
                            for rank in range(adapter.size)]
            _verify_rank_headers(peer_records, rank_record)
        rank_locations = [row["placement"] for row in peer_records]
        if trace_clock is not None:
            # Use the rank receipts already exchanged before the first case.
            # The nonce prevents joining traces from separate benchmark runs.
            leader_clock = peer_records[0].get("trace_clock")
            trace_clock["run_id"] = leader_clock.get("run_id") if isinstance(leader_clock, dict) else None
        cases = [_resolve_live_case(case, rank_locations) for case in cases]
        runtime_images = getattr(adapter, "runtime_images", None)
        for position, case in enumerate(cases, 1):
            try:
                reasons = [row["capabilities"][case.id] for row in peer_records]
                record = _case_record(adapter, case, args, rank_locations, reasons, trace_clock=trace_clock)
            except Exception as error:
                rank_record["records"][case.id] = _failure_record(error)
                _save(rank_path, rank_record)
                raise
            rank_record["records"][case.id] = record
            if runtime_images is not None and position == len(cases):
                with _record_contract_failure(rank_path, rank_record, "runtime_provenance"):
                    rank_record["adapter"]["runtime_images"] = runtime_images()
            _save(rank_path, rank_record)
            _progress(progress, adapter.rank, f"case_{record['status']}", case)
        adapter.barrier()
        try:
            if adapter.rank == 0:
                with _record_contract_failure(rank_path, rank_record, "summary"):
                    measured_cases = _publish_summary(summary, rank_record, rank_locations, cases)
        finally:
            # A peer cannot exit successfully while rank zero is publishing
            # the completion marker, including when that write fails.
            adapter.barrier()
        if not summary.is_file():
            raise RuntimeError("rank 0 did not publish the result summary")
        _progress(progress, adapter.rank, "run_complete")
        if adapter.rank == 0:
            print(f"{measured_cases}/{len(cases)} cases measured: {summary}", flush=True)
        failed = any(record["status"] == "placement_mismatch" or
                     (record["status"] == "unsupported" and not args.allow_unsupported)
                     for record in rank_record["records"].values())
        return 1 if failed else 0


def run_from_args(args):
    from .matrix import selected_from_args, suite_openmp

    cases = selected_from_args(args)
    profile = args.profile
    if profile is None and args.manifest is None and not args.topology:
        profile = "local"
    openmp_affinity, openmp_wait_policy = suite_openmp(args.suite, profile)
    original, prior_env, compute, comm = _bind_rank(args)
    try:
        prior_env.update(configure_openmp(openmp_affinity, compute, wait_policy=openmp_wait_policy))
        if args.adapter == "vecops" and args.machine is not None:
            key = "VECOPS_MEMORY_HARDWARE"
            prior_env[key] = os.environ.get(key)
            os.environ[key] = str(args.machine.resolve(strict=True))
        config = RunConfig(_launcher(args.launcher, args.adapter), len(compute), args.comm_workers,
                           args.torch_threads or len(compute), args.timeout, args.timing,
                           openmp_affinity, openmp_wait_policy, args.payload_memory)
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
            if row.get("status") in {"not_applicable", "unsupported"}:
                continue
            index[row["case_sha256"]].append(row)
    return index


def _bound_window_mismatch(row, scope):
    case = row.get("case", {})
    if case.get("pipeline") == "round_trip" or scope["window"] == "round_trip":
        if (case.get("pipeline") != "round_trip" or row.get("measurement_scope") != "with_explicit_work"
                or row.get("timing_window") != "rank-local-wall:max-across-ranks"
                or scope["window"] != "round_trip"):
            return "modeled and measured windows do not share a round-trip contract"
        if (row["queue_depth"] != 1 or case.get("queue_depth") != 1
                or scope.get("case_queue_depth") != 1 or scope.get("logical_requests") != 2):
            return "round-trip comparison requires two requests in a single measured slot"
        if (case.get("compute") is not None or row.get("independent_compute") is not None
                or any(scope.get(key) != 0 for key in ("producer_ns", "independent_compute_ns", "consumer_ns"))):
            return "round-trip comparison requires no outside producer, compute or consumer work"
        ranks, rounds = len(case.get("ranks", ())), row["steady"].get("count", 0)
        if not ranks or not rounds or row.get("round_trip_window") != _round_trip_window(ranks, rounds):
            return "round-trip window is missing validated output receipts from all timed rounds and ranks"
    elif row.get("measurement_scope") != "transport_only" or scope["window"] != "transport_only":
        return "modeled and measured windows do not both use a transport-only contract"
    elif row["queue_depth"] != 1 or scope["logical_requests"] != 1:
        return "per-operation bound and measured batch differ"
    return None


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
    else:
        reason = _bound_window_mismatch(row, bound["scope"])
        if reason is None:
            if not all(type(value) in (int, float) and -inf < value < inf for value in (lower, p50)):
                reason = "model or measurement elapsed duration must be finite and real"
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
    settings = {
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
        "openmp_affinity": run.get("openmp_affinity", "inherit"),
        "openmp_wait_policy": run.get("openmp_wait_policy", "inherit"),
        "rank_openmp_wait_environments": payload.get("rank_openmp_wait_environments"),
        "warmup_rounds": protocol.get("warmup"),
        "timing": protocol.get("timing", "wall"),
        "entry_alignment": protocol.get("entry_alignment"),
        "observe_completion": protocol.get("observe_completion", payload.get("observe_completion")),
    }
    if protocol.get("observe_endpoint_pages"):
        settings["observe_endpoint_pages"] = True
    return settings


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
