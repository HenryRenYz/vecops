# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Regression cases for measurement windows, rank placement and receipts."""

from contextlib import contextmanager, nullcontext
from copy import deepcopy
from dataclasses import replace
import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from . import observations, runner
from .adapters import ROUND_TRIP_OUTPUTS
from .adapters.torch_adapter import TorchAdapter
from .cases import Case, Compute, RankPlacement
from .matrix import suite_openmp
from .observations import observed_round, phase_metrics
from .openmp import configure_openmp, wait_environment
from .runner import (IncorrectResultError, RunConfig, _aggregate, _bound_comparison, _failure_record,
                     _qualify_address, _round, placement_error)


def _case(name):
    if name == "barrier-1r":
        return Case(name, "barrier", (RankPlacement(0, 0, 0, 0, 0),), ())
    ranks = tuple(RankPlacement(index, 0, 0, 0, index) for index in range(2))
    return Case(name, "all_gather", ranks, (256,), mode="graph" if name.endswith("-graph") else "eager_sync")


def _rank(cpus, numa, *, node="boot1", socket=0, die=0, owner=None):
    return dict(compute_cpus=cpus, boot_id=node, compute_locality=[(socket, die, numa)],
                comm_cpu=owner, comm_locality=(socket, die, numa) if owner is not None else None)


def test_openmp_profile_uses_rank_compute_cpus_and_restores_launcher_state(tmp_path, monkeypatch):
    from argparse import ArgumentParser

    suite = tmp_path / "suite.toml"
    suite.write_text('schema = "commbench.suite/1"\n[profiles.demo]\ntopologies = ["1r"]\n'
                     'openmp_affinity = "compute"\nopenmp_wait_policy = "passive"\n')
    parser = ArgumentParser()
    runner.configure_run(parser)
    args = parser.parse_args(["--suite", str(suite), "--profile", "demo", "--case", "barrier.1r.eager_sync.cc",
                              "--output", str(tmp_path), "--compute-cores", "3", "--comm-workers", "1",
                              "--comm-cpu", "8", "--torch-threads", "2"])
    mask = {2, 4, 6, 8}

    def bind(_pid, cpus):
        mask.clear()
        mask.update(cpus)

    monkeypatch.setattr(os, "sched_getaffinity", lambda _: set(mask))
    monkeypatch.setattr(os, "sched_setaffinity", bind)
    monkeypatch.setattr(runner, "_placement", lambda *_: {})
    monkeypatch.setenv("OMP_PLACES", "threads")
    monkeypatch.setenv("OMP_PROC_BIND", "spread")
    monkeypatch.setenv("OMP_DYNAMIC", "TRUE")
    monkeypatch.setenv("KMP_AFFINITY", "compact")
    inherited_wait = dict(OMP_WAIT_POLICY="ACTIVE", GOMP_SPINCOUNT="99",
                          KMP_BLOCKTIME="100", KMP_LIBRARY="turnaround")
    for variable, value in inherited_wait.items():
        monkeypatch.setenv(variable, value)

    def check_run(args, config, location, cases):
        assert config.openmp_affinity == "compute" and config.torch_threads == 2
        assert config.openmp_wait_policy == "passive"
        assert mask == {2, 4, 6}
        assert os.environ["OMP_PLACES"] == "{2},{4},{6}"
        assert os.environ["OMP_PROC_BIND"] == "close"
        assert os.environ["OMP_DYNAMIC"] == "FALSE"
        assert "KMP_AFFINITY" not in os.environ
        assert wait_environment() == dict(OMP_WAIT_POLICY="PASSIVE", GOMP_SPINCOUNT="0",
                                          KMP_BLOCKTIME="0", KMP_LIBRARY=None)
        raise ValueError("unable to initialize workers")

    monkeypatch.setattr(runner, "_run", check_run)
    with pytest.raises(ValueError, match="unable to initialize"):
        runner.run_from_args(args)
    assert mask == {2, 4, 6, 8}
    assert os.environ["OMP_PLACES"] == "threads"
    assert os.environ["OMP_PROC_BIND"] == "spread"
    assert os.environ["OMP_DYNAMIC"] == "TRUE"
    assert os.environ["KMP_AFFINITY"] == "compact"
    assert wait_environment() == inherited_wait
    assert suite_openmp(profile="local") == ("inherit", "inherit")
    assert suite_openmp(profile="lx2") == ("compute", "passive")
    assert suite_openmp(profile="pair") == ("compute", "passive")


def test_wait_policy_can_be_selected_without_changing_affinity(monkeypatch):
    monkeypatch.setenv("OMP_PLACES", "cores")
    monkeypatch.setenv("OMP_WAIT_POLICY", "PASSIVE")
    monkeypatch.setenv("GOMP_SPINCOUNT", "0")
    monkeypatch.setenv("KMP_BLOCKTIME", "0")
    monkeypatch.setenv("KMP_LIBRARY", "throughput")
    inherited = wait_environment()
    assert configure_openmp("inherit", (2, 4)) == {}
    assert wait_environment() == inherited
    assert configure_openmp("inherit", (2, 4), wait_policy="active") == inherited
    assert os.environ["OMP_PLACES"] == "cores"
    assert wait_environment() == dict(OMP_WAIT_POLICY="ACTIVE", GOMP_SPINCOUNT=None,
                                      KMP_BLOCKTIME=None, KMP_LIBRARY=None)


def test_invalid_wait_policy_is_rejected(tmp_path):
    suite = tmp_path / "suite.toml"
    suite.write_text('schema = "commbench.suite/1"\n[profiles.demo]\ntopologies = ["1r"]\n'
                     'openmp_wait_policy = "busy"\n')
    with pytest.raises(ValueError, match="openmp_wait_policy"):
        suite_openmp(suite, "demo")


def test_torch_openmp_reports_distinct_places_and_preserves_caller_grant():
    torch = pytest.importorskip("torch")
    if "ATen parallel backend: OpenMP" not in torch.__config__.parallel_info():
        pytest.skip("Torch does not use OpenMP for ATen")
    cpus = sorted(os.sched_getaffinity(0))[::2][:3]
    if len(cpus) < 2:
        pytest.skip("OpenMP placement test needs at least two CPUs")
    code = """
import os
import sys
from commbench.openmp import configure_openmp, initialize_torch, wait_environment
from commbench.runner import RunConfig

cpus = tuple(map(int, sys.argv[1:]))
os.sched_setaffinity(0, cpus)
configure_openmp("compute", cpus, wait_policy="passive")
torch, places = initialize_torch(RunConfig("torch", len(cpus), 0, len(cpus), 1,
                                           openmp_affinity="compute", openmp_wait_policy="passive"))
assert wait_environment() == dict(OMP_WAIT_POLICY="PASSIVE", GOMP_SPINCOUNT="0",
                                  KMP_BLOCKTIME="0", KMP_LIBRARY=None)
assert set(places) == {(cpu,) for cpu in cpus}
assert os.sched_getaffinity(0) == set(cpus)
torch.empty(2_097_152).fill_(0)
assert os.sched_getaffinity(0) == set(cpus)
workers = {frozenset(os.sched_getaffinity(int(tid))) for tid in os.listdir("/proc/self/task")
           if int(tid) != os.getpid()}
assert {frozenset((cpu,)) for cpu in cpus[1:]} <= workers

# OpenMP retains its initial places in a process even after the environment changes.
new_grant = cpus[:-1]
os.sched_setaffinity(0, new_grant)
configure_openmp("compute", new_grant)
try:
    initialize_torch(RunConfig("torch", len(new_grant), 0, len(new_grant), 1, openmp_affinity="compute"))
except ValueError as error:
    assert "differ from the compute grant" in str(error), error
else:
    raise AssertionError("accepted a different grant on an initialized OpenMP runtime")
assert os.sched_getaffinity(0) == set(new_grant)
"""
    result = subprocess.run([sys.executable, "-c", code, *map(str, cpus)],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr


def test_placement_accepts_label_renaming_but_rejects_aliases():
    case = _case("allgather-2r-eager")
    first, second = _rank([8, 9], 4), _rank([10, 11], 5)
    assert placement_error(case, (first, second)) is None
    assert "NUMA" in placement_error(case, (first, _rank([10, 11], 4)))
    assert "overlap" in placement_error(case, (first, _rank([9, 10], 5)))
    assert "node" in placement_error(case, (first, _rank([10, 11], 5, node="boot2")))


def test_die_fallback_requires_live_numa_socket_agreement():
    external = {"8": {"socket": 1, "die": 0}}
    assert _qualify_address((1, None, 8), external) == (1, 0, 8)
    with pytest.raises(ValueError, match="live socket"):
        _qualify_address((0, None, 8), external)
    with pytest.raises(ValueError, match="live die"):
        _qualify_address((1, 1, 8), external)


def test_exact_physical_placement_rejects_rank_swap_and_checks_known_host():
    expected = tuple(SimpleNamespace(rank=i, socket=None, die=None, node=0, numa=numa,
                                     expected_host="host1") for i, numa in enumerate((0, 4)))
    case = SimpleNamespace(topology="{0,4}", ranks=expected)
    first = dict(_rank([8, 9], 0, die=None), host="host1")
    second = dict(_rank([10, 11], 4, die=None), host="host1")
    assert placement_error(case, (first, second)) is None
    assert "rank 0 expected NUMA 0" in placement_error(case, (second, first))
    assert "rank 1 expected host host1" in placement_error(case, (first, dict(second, host="host2")))


def _interval(kind, start, stop):
    return dict(kind=kind, start_ns=start, end_ns=stop)


@pytest.mark.parametrize(("cpu", "mpi", "overlap", "outside"), (
    ((10, 20), (20, 60), 0, 0),
    ((10, 30), (20, 60), 10, 0),
    ((20, 30), (10, 50), 10, 10),
))
def test_serial_partial_and_fully_overlapped_intervals(cpu, mpi, overlap, outside):
    observation = dict(
        intervals=(_interval("cpu", *cpu), _interval("mpi", *mpi)),
        coverage=dict(cpu="complete", mpi="complete", sdma="complete", wait="complete"),
    )
    result = phase_metrics(observation, 10, 60, trace=True)
    assert result["sync_cpu_ns"] == cpu[1]-cpu[0]
    assert result["async_inflight_ns"] == 40 and result["sdma_inflight_ns"] == 0
    assert result["sync_async_overlap_ns"] == overlap
    assert result["outside_cpu_and_async_ns"] == outside
    assert result["intervals"][0]["start_ns"] == cpu[0]-10


def test_clips_and_unions_overlapping_requests_and_preserves_partially_observed_scopes():
    observation = dict(
        intervals=(_interval("cpu", 10, 50), _interval("cpu", 30, 63),
                   _interval("mpi", 40, 90), _interval("sdma", 72, 130),
                   _interval("wait", 110, 120)),
        coverage=dict(cpu="partial", mpi="complete", sdma="complete", wait="partial"),
    )
    result = phase_metrics(observation, 20, 120, trace=True)
    assert result["sync_cpu_ns"] is None and result["sync_async_overlap_ns"] is None
    assert result["wait_interval_ns"] is None and result["outside_cpu_and_async_ns"] is None
    assert result["async_inflight_ns"] == 80
    assert result["observed_ns"] == dict(cpu=43, mpi=50, sdma=48, wait=10)
    assert result["observed_sync_async_overlap_ns"] == 23
    assert result["observed_sync_cpu_ns"] == 43
    assert result["outside_cpu_and_async_upper_bound_ns"] == 0
    assert result["intervals"][-2]["end_ns"] == 100
    assert result["intervals"][0]["start_clipped"] is True
    assert result["intervals"][-2]["end_clipped"] is True
    assert "end_clipped" not in result["intervals"][-1]
    assert "intervals" not in phase_metrics(observation, 20, 120)


def test_independent_compute_overlap_uses_the_async_union_and_requires_a_common_clock(monkeypatch):
    monkeypatch.setattr(observations, "_python_clock_is_monotonic", lambda: True)
    observation = dict(coverage=dict(mpi="complete", sdma="partial"), interval_clock=observations.TRACE_CLOCK,
                       intervals=[dict(kind="mpi", start_ns=13, end_ns=24),
                                  dict(kind="mpi", start_ns=18, end_ns=30),
                                  dict(kind="sdma", start_ns=30, end_ns=41),
                                  dict(kind="sdma", start_ns=46, end_ns=55)])
    window = (20, 50)
    result = phase_metrics(observation, 10, 60, trace=True, independent_compute_window=window)
    assert result["observed_compute_async_overlap_ns"] == 25
    assert result["independent_compute_window"] == {"start_ns": 10, "end_ns": 40}
    assert result["sync_async_overlap_ns"] is None
    assert phase_metrics(observation, 10, 60, independent_compute_window=(55, 57))[
        "observed_compute_async_overlap_ns"] == 0
    observation.pop("interval_clock")
    assert phase_metrics(observation, 10, 60, independent_compute_window=window)[
        "observed_compute_async_overlap_ns"] is None
    with pytest.raises(ValueError, match="outside the measured execution window"):
        phase_metrics(observation, 10, 60, independent_compute_window=(20, 65))


def test_counters_only_are_not_mistaken_for_async_duration():
    result = phase_metrics(dict(counters={"profile_mpi_poll_ns": 12}), 0, 100)
    assert result["mpi_inflight_ns"] is None and result["sync_async_overlap_ns"] is None
    assert result["counters"]["profile_mpi_poll_ns"] == 12


def _clock_receipt():
    place = dict(host="node-a", boot_id="12345678-0000-0000-0000-000000000001")
    return dict(placement=place, trace_clock=dict(status="attested", clock="CLOCK_MONOTONIC",
                **place, run_id="abcd" * 8, time_namespace=dict(device=4, inode=42)))


@pytest.mark.parametrize("field", ("host", "boot_id", "run_id", "device", "inode", "clock", "status"))
def test_only_same_boot_host_active_time_namespace_and_run_can_align(field):
    first = _clock_receipt()
    second = deepcopy(first)
    assert observations.shared_trace_clock(first, second)
    key = second["trace_clock"]
    if field in {"device", "inode"}:
        key["time_namespace"][field] += 1
    else:
        replacements = dict(host="node-b", boot_id="12345678-0000-0000-0000-000000000002",
                            run_id="1234" * 8, clock="unqualified", status="unavailable")
        key[field] = replacements[field]
        if field in {"host", "boot_id"}:
            second["placement"][field] = replacements[field]
    assert not observations.shared_trace_clock(first, second)
    assert not observations.shared_trace_clock(first, dict(trace_clock=first["trace_clock"], placement=None))


def test_trace_clock_attestation_rejects_unknown_clock_or_namespace(monkeypatch):
    place = _clock_receipt()["placement"]
    clock = SimpleNamespace(implementation="clock_gettime(CLOCK_MONOTONIC)", monotonic=True, adjustable=False)
    monkeypatch.setattr(observations, "get_clock_info", lambda _: clock)
    monkeypatch.setattr(observations, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(observations, "os", SimpleNamespace(readlink=lambda _: "time:[42]", stat=lambda _: (
        SimpleNamespace(st_dev=4, st_ino=42))))
    assert observations.trace_clock_domain(place)["time_namespace"] == dict(device=4, inode=42)
    observations.os.readlink = lambda _: "time:[43]"
    assert observations.trace_clock_domain(place)["status"] == "unavailable"
    observations.os.readlink = lambda _: "time:[42]"
    assert observations.trace_clock_domain({**place, "boot_id": None})["status"] == "unavailable"
    clock.implementation = "clock_gettime(CLOCK_REALTIME)"
    assert observations.trace_clock_domain(place)["status"] == "unavailable"
    clock.implementation = "clock_gettime(CLOCK_MONOTONIC)"
    observations.sys.platform = "darwin"
    assert observations.trace_clock_domain(place)["status"] == "unavailable"


def test_native_trace_capability_requires_a_native_declaration():
    native = SimpleNamespace(begin_phase_trace=lambda: None, end_phase_trace=lambda: dict(
        intervals=[], interval_clock="CLOCK_MONOTONIC"))
    for mode in ("trace", "phases"):
        with observed_round(mode, statistics=dict, native=native) as observer:
            pass
        assert observer.record(0, 10)["interval_clock"] == "CLOCK_MONOTONIC"
    native.end_phase_trace = lambda: dict(intervals=[])
    with observed_round("trace", statistics=dict, native=native) as observer:
        pass
    assert "interval_clock" not in observer.record(0, 10)
    native.end_phase_trace = lambda: dict(intervals=[], interval_clock_reason="native clock failed")
    with observed_round("trace", statistics=dict, native=native) as observer:
        pass
    failure = observations.trace_window(_clock_receipt()["trace_clock"], observer.record(0, 10), 0, 10)
    assert failure == dict(status="unavailable", reason="native clock failed")


@pytest.mark.parametrize("level", ("phases", "trace"))
def test_observed_round_merges_attested_synchronous_calls(level, monkeypatch):
    monkeypatch.setattr(observations.sys, "platform", "linux")
    monkeypatch.setattr(observations, "get_clock_info", lambda _: SimpleNamespace(
        implementation="clock_gettime(CLOCK_MONOTONIC)", monotonic=True, adjustable=False))
    provider = dict(intervals=[dict(kind="mpi", site="provider", start_ns=5, end_ns=8)],
                    coverage=dict(mpi="complete"), interval_clock="CLOCK_MONOTONIC")
    native = SimpleNamespace(begin_phase_trace=lambda: None, end_phase_trace=lambda: provider.copy())
    producer = dict(kind="cpu", phase="pointwise_producer", start_ns=1, end_ns=4)
    consumer = dict(kind="cpu", phase="pointwise_consumer", start_ns=8, end_ns=11)
    captured = []
    with observed_round(level, statistics=dict, native=native, synchronous_intervals=captured) as observer:
        captured.extend((producer, consumer))
    receipt = observer.record(0, 13)
    assert receipt["intervals"] == [*provider["intervals"], producer, consumer]
    assert receipt["coverage"] == dict(mpi="complete", cpu="partial")
    assert receipt["counters"] == dict(pointwise_producer_ns=3, pointwise_consumer_ns=3)
    assert receipt["interval_clock"] == "CLOCK_MONOTONIC"
    metrics = phase_metrics(receipt, 0, 13, trace=level == "trace")
    assert metrics["observed_sync_cpu_ns"] == 6
    assert metrics["sync_cpu_ns"] is None
    assert metrics["mpi_inflight_ns"] == 3
    assert ("intervals" in metrics) == (level == "trace")


@pytest.mark.parametrize(("native_clock", "python_clock"), (
    (None, "clock_gettime(CLOCK_MONOTONIC)"), ("CLOCK_MONOTONIC", "clock_gettime(CLOCK_REALTIME)"),
))
def test_observed_round_keeps_unmerged_intervals_on_clock_mismatch(native_clock, python_clock, monkeypatch):
    monkeypatch.setattr(observations.sys, "platform", "linux")
    monkeypatch.setattr(observations, "get_clock_info", lambda _: SimpleNamespace(
        implementation=python_clock, monotonic=True, adjustable=False))
    provider = dict(intervals=[dict(kind="mpi", start_ns=5, end_ns=8)],
                    coverage=dict(mpi="complete"), reason="provider reason")
    if native_clock is not None:
        provider["interval_clock"] = native_clock
    native = SimpleNamespace(begin_phase_trace=lambda: None, end_phase_trace=lambda: provider.copy())
    captured = [dict(kind="cpu", phase="pointwise_producer", start_ns=1, end_ns=4)]
    with observed_round("trace", statistics=dict, native=native, synchronous_intervals=captured) as observer:
        pass
    receipt = observer.record(0, 13)
    assert receipt["intervals"] == provider["intervals"]
    assert receipt["coverage"] == provider["coverage"]
    assert receipt["counters"] == {}
    assert receipt["reason"].startswith("provider reason. Python and provider clocks")


@pytest.mark.parametrize(("first", "last", "expected"), (
    (7, 7, 7), (0, 0, 0), (-1, -1, None), (None, 0, None), (7, None, None),
    (3, 7, None), (7, -1, None), (False, 0, None),
))
def test_observed_round_reports_sdma_device_as_stable_identity(first, last, expected):
    before, after = {"sdma_batches": 2}, {"sdma_batches": 5}
    for snapshot, device in ((before, first), (after, last)):
        if device is not None:
            snapshot["sdma_device"] = device
    stats = iter((before, after))
    with observed_round("phases", statistics=stats.__next__, native=SimpleNamespace()) as observation:
        pass
    result = phase_metrics(observation.record(0, 100), 0, 100)
    assert result["counters"] == {"sdma_batches": 3}
    assert result["counter_window"] == "entry_barrier_and_execution"
    if expected is None:
        assert "sdma_device" not in result
    else:
        assert result["sdma_device"] == expected


def test_explicit_pool_matches_expanded_granted_roles(tmp_path, monkeypatch):
    profile = tmp_path / "machine.toml"
    profile.write_text('[pools]\nhbm = {bind = "local-hbm"}\nddr = {bind = "local-ddr"}\n')
    monkeypatch.setenv("VECOPS_MEMORY_HARDWARE", str(profile))
    cpu = "node[0]/socket[0]/die[0]/cpu[1]"
    hbm, ddr = cpu + "/hbm[0]", cpu + "/ddr[0]"
    descriptors = (
        SimpleNamespace(backend="linux_cpu", object=cpu, labels={"os_numa": "1"}),
        SimpleNamespace(backend="linux_numa", object=hbm, labels={"os_numa": "17"}),
        SimpleNamespace(backend="linux_numa", object=ddr, labels={"os_numa": "1"}),
    )
    adapter = TorchAdapter("vecops", None)
    adapter._explicit_pools = None
    adapter.memory_runtime = SimpleNamespace(
        view=lambda: SimpleNamespace(executable_agents=[cpu], allocatable_pools=[hbm]),
        describe_bindings=lambda: descriptors,
    )
    assert adapter.explicit_pools() == dict(hbm=dict(pool=hbm, os_numa=17, fallback=False))


def test_eager_round_submits_distinct_buffers_before_any_wait():
    case = replace(_case("allgather-2r-eager"), mode="eager_async", queue_depth=2)
    trace = []

    def submit(slot):
        trace.append(("submit", slot))
        return SimpleNamespace(wait=lambda: trace.append(("wait", slot)))

    adapter = SimpleNamespace(rank=0, barrier=lambda: trace.append("barrier"))
    prepared = SimpleNamespace(reset=lambda n: trace.append(("reset", n)), compute=None,
                               submit=submit, validate=lambda n: trace.append(("validate", n)))
    result = _round(adapter, case, prepared, 3, observe=False)
    assert trace == [("reset", 3), "barrier", ("submit", 0), ("submit", 1),
                     ("wait", 0), ("wait", 1), "barrier", ("validate", 3)]
    assert "submit_api_ns" in result and result["wall_ns"] >= result["wait_ns"]
    assert result["leader_aligned_ns"] >= result["wall_ns"]


def test_graph_round_replays_without_synthesizing_submit_measurement():
    case = _case("allgather-2r-graph")
    trace = []
    adapter = SimpleNamespace(rank=0, barrier=lambda: trace.append("barrier"))
    prepared = SimpleNamespace(reset=lambda n: trace.append(("reset", n)),
                               replay=lambda: trace.append("replay"),
                               validate=lambda n: trace.append(("validate", n)))
    result = _round(adapter, case, prepared, 7, observe=True)
    assert trace == [("reset", 7), "barrier", "replay", "barrier", ("validate", 7)]
    assert "submit_api_ns" not in result and "wait_ns" not in result


@pytest.mark.parametrize("mode", ["eager_sync", "graph_pipeline", "graph"])
def test_round_trip_receipt_requires_prepared_pipeline_and_both_validated_outputs(mode):
    case = replace(_case("trip"), operation="all_to_all", pipeline="round_trip", mode=mode)
    order = []
    adapter = SimpleNamespace(rank=0, barrier=lambda: order.append("barrier"))

    def validate(_):
        order.append("validate")
        return ROUND_TRIP_OUTPUTS

    def run(*args, **kwargs):
        order.extend(("forward", "reverse"))

    prepared = SimpleNamespace(description={"workload_pipeline": "round_trip"},
                               reset=lambda _: None, submit=run, replay=run, validate=validate)
    row = _round(adapter, case, prepared, 4, observe=False)
    assert order == ["barrier", "forward", "reverse", "barrier", "validate"]
    assert row["round_trip_verified_outputs"] == list(ROUND_TRIP_OUTPUTS)

    prepared.description = {"workload_pipeline": "pointwise"}
    assert "round_trip_verified_outputs" not in _round(adapter, case, prepared, 5, observe=False)
    prepared.description = {"workload_pipeline": "round_trip"}
    prepared.validate = lambda _: ("output",)
    assert "round_trip_verified_outputs" not in _round(adapter, case, prepared, 6, observe=False)


def test_progress_is_opt_in_and_preserves_round_clock(monkeypatch, capsys):
    case = _case("allgather-2r-graph")
    prepared = SimpleNamespace(reset=lambda _: None, replay=lambda: None, validate=lambda _: None)
    adapter = SimpleNamespace(rank=0, barrier=lambda: None)
    for progress in (False, True):
        times = iter((100, 120, 140))
        monkeypatch.setattr(runner, "perf_counter_ns", lambda: next(times))
        row = _round(adapter, case, prepared, 2, observe=False, progress=progress)
        assert (row["wall_ns"], row["leader_aligned_ns"]) == (20, 40)
        messages = capsys.readouterr().err.splitlines()
        expected = [
            f"commbench progress rank=0 stage={stage} case={case.id} round=2"
            for stage in ("reset", "entry_barrier", "validate", "verified")
        ]
        assert messages == (expected if progress else [])


def test_graph_observation_and_prearming_are_outside_the_replay_window():
    case = _case("allgather-2r-graph")
    order = []

    @contextmanager
    def prearm():
        order.append("arm")
        yield
        order.append("disarm")

    def record(start, finish):
        order.append("record")
        return dict(coverage=dict(cpu="complete"), intervals=(_interval("cpu", start, finish),))

    @contextmanager
    def observe(level):
        order.append(level)
        yield SimpleNamespace(record=record, begin_execution=lambda: order.append("checkpoint"))
        order.append("end trace")

    adapter = SimpleNamespace(rank=0, barrier=lambda: order.append("barrier"), observe_round=observe)
    prepared = SimpleNamespace(reset=lambda n: order.append("reset"), prearm=prearm,
                               replay=lambda: order.append("replay"), validate=lambda n: order.append("validate"))
    result = _round(adapter, case, prepared, 1, observe=False, timing="trace")
    assert order == ["reset", "arm", "trace", "barrier", "replay", "end trace", "disarm",
                     "barrier", "record", "validate"]
    assert result["phases"]["sync_cpu_ns"] == result["wall_ns"] and result["prearm_ns"] >= 0
    assert result["phases"]["trace_window"]["status"] == "unavailable"


def test_entry_barrier_counts_in_statistics_but_not_in_timed_intervals(monkeypatch):
    case = _case("allgather-2r-graph")
    stats = {"profile_mpi_post_calls": 0}
    snapshots = []
    intervals = []
    native = SimpleNamespace(begin_phase_trace=intervals.clear, end_phase_trace=lambda: dict(
        intervals=intervals.copy(), coverage=dict(mpi="complete"), interval_clock="CLOCK_MONOTONIC"))

    def barrier():
        stats["profile_mpi_post_calls"] += 2
        intervals.append(_interval("mpi", 70, 95))

    def replay():
        stats["profile_mpi_post_calls"] += 1
        intervals.append(_interval("mpi", 105, 110))

    def statistics():
        snapshots.append(stats["profile_mpi_post_calls"])
        return stats.copy()

    def observe(level):
        return observed_round(level, statistics=statistics, native=native)

    monkeypatch.setenv("VECOPS_COMM_PROFILE_PHASES", "1")
    times = iter((100, 120, 140))
    monkeypatch.setattr(runner, "perf_counter_ns", lambda: next(times))
    prepared = SimpleNamespace(reset=lambda _: None, replay=replay, validate=lambda _: None)
    adapter = SimpleNamespace(rank=0, observe_round=observe, barrier=barrier)
    row = _round(adapter, case, prepared, 0, observe=False, timing="trace")
    assert row["wall_ns"] == 20
    assert row["phases"]["intervals"] == [_interval("mpi", 5, 10)]
    assert row["phases"]["counters"] == dict(profile_mpi_post_calls=3)
    assert row["phases"]["counter_window"] == "entry_barrier_and_execution"
    assert snapshots == [0, 3]
    assert stats["profile_mpi_post_calls"] == 5


def test_comparison_separates_preparation_aligned_measurements():
    before = {"measurement_protocol": {"timing": "wall"}}
    aligned = {"measurement_protocol": {"timing": "wall", "entry_alignment": "after_prearm_and_observer_setup"}}
    assert runner._comparison_settings(before) != runner._comparison_settings(aligned)


@pytest.mark.parametrize("mode", ("wall", "phases", "trace"))
def test_trace_clock_window_uses_existing_timing_points_only(mode, monkeypatch):
    case = _case("allgather-2r-graph")
    fixture = _clock_receipt()
    events = []
    prepared = SimpleNamespace(reset=lambda _: None, replay=lambda: None, validate=lambda _: None)

    @contextmanager
    def observe(_):
        yield SimpleNamespace(record=lambda start, stop: dict(
            intervals=[_interval("cpu", start - 2, stop)], coverage=dict(cpu="complete"),
            interval_clock="CLOCK_MONOTONIC"))

    adapter = SimpleNamespace(rank=0, observe_round=observe, barrier=lambda: events.append("barrier"))
    times = iter((100, 120, 140))
    monkeypatch.setattr(runner, "perf_counter_ns", lambda: next(times))
    row = _round(adapter, case, prepared, 0, observe=False, timing=mode, trace_clock=fixture["trace_clock"])
    assert len(events) == 2
    assert (row["wall_ns"], row["leader_aligned_ns"]) == (20, 40)
    if mode == "trace":
        assert row["phases"]["trace_window"] == dict(status="attested", start_ns=100, end_ns=120)
        assert row["phases"]["intervals"] == [dict(kind="cpu", start_ns=0, end_ns=20, start_clipped=True)]
        assert observations.trace_window(fixture["trace_clock"], {}, 100, 120)["status"] == "unavailable"
    else:
        assert "trace_window" not in row.get("phases", {})


@pytest.mark.parametrize(("error", "kind"), (
    (RuntimeError("capacity_exhausted: physical free capacity exceeded"), "resource_exhausted"),
    (RuntimeError("vecops communication peer aborted"), "peer_abort"),
    (RuntimeError("vecops communication sequence timeout"), "timeout"),
    (TimeoutError("elapsed"), "timeout"),
    (ValueError("invalid timeout setting"), "execution_error"),
))
def test_failure_receipt_preserves_category_reason_and_traceback(error, kind):
    try:
        raise error
    except Exception as raised:
        record = _failure_record(raised)
    assert record["status"] == "failed"
    assert record["failure_kind"] == kind
    assert record["reason"] == str(error)
    assert type(error).__name__ in record["traceback"]


def test_replay_validation_failure_preserves_original_error():
    def bad_output(_index):
        raise ValueError("wrong rank marker")

    case = _case("allgather-2r-graph")
    adapter = SimpleNamespace(rank=0, barrier=lambda: None)
    prepared = SimpleNamespace(reset=lambda n: None, replay=lambda: None, validate=bad_output)
    with pytest.raises(IncorrectResultError, match="wrong rank marker") as raised:
        _round(adapter, case, prepared, 0, observe=False)
    record = _failure_record(raised.value)
    assert record["failure_kind"] == "incorrect_result"
    assert "ValueError: wrong rank marker" in record["traceback"]


def test_failed_case_writes_rank_receipt_and_reraises(tmp_path, monkeypatch):
    case = _case("barrier-1r")
    failure = RuntimeError("capacity_exhausted: physical free capacity exceeded")

    def fail_prepare(_case):
        raise failure

    adapter = SimpleNamespace(rank=0, size=1, describe=lambda: {}, barrier=lambda: None,
                              unsupported=lambda _case: None, prepare=fail_prepare)
    monkeypatch.setattr(runner, "adapter_context", lambda _name, _config: nullcontext(adapter))
    monkeypatch.setattr(runner, "_rank_environment", lambda _launcher: 0)
    args = SimpleNamespace(adapter="fake", case=[], output=tmp_path, machine=None,
                           rounds=1, warmup=0, observe_completion=False, verify_placement=False)
    with pytest.raises(RuntimeError) as raised:
        runner._run(args, RunConfig("torch", 1, 0, 1, 1), _rank([8], 0), [case])
    assert raised.value is failure
    rank = json.loads((tmp_path / "rank-0.json").read_text())
    assert rank["records"][case.id]["failure_kind"] == "resource_exhausted"
    assert not (tmp_path / "summary.json").exists()


def test_final_receipts_include_lazily_loaded_runtime_images(tmp_path, monkeypatch):
    cases = [_case("barrier-1r"), replace(_case("barrier-1r"), id="second")]
    calls = []
    image = dict(path="/loaded/libvecops_torch_rt.so", sha256="a" * 64)

    def prepare(case):
        return SimpleNamespace(compute=None, description={}, reset=lambda _: None, submit=lambda *_a, **_kw: None,
                               close=lambda: calls.append(case.id), validate=lambda _: None)

    def runtime_images():
        assert calls == [case.id for case in cases]
        calls.append("runtime images")
        return [image]

    adapter = SimpleNamespace(rank=0, size=1, describe=lambda: {"runtime_images": []}, barrier=lambda: None,
                              unsupported=lambda _: None, prepare=prepare, runtime_images=runtime_images)
    monkeypatch.setattr(runner, "adapter_context", lambda _name, _config: nullcontext(adapter))
    monkeypatch.setattr(runner, "_rank_environment", lambda _launcher: 0)
    args = SimpleNamespace(adapter="fake", output=tmp_path, machine=None,
                           rounds=1, warmup=0, observe_completion=False, verify_placement=False)
    assert runner._run(args, RunConfig("torch", 1, 0, 1, 1), _rank([8], 0), cases) == 0
    for name in ("rank-0.json", "summary.json"):
        assert json.loads((tmp_path / name).read_text())["adapter"]["runtime_images"] == [image]


@pytest.mark.parametrize("mismatch", (
    "case_order", "case_workload", "measurement_protocol", "observe_endpoint_pages", "verify_placement",
    "run_config", "identity",
))
def test_rank_admission_stops_before_collectives_on_a_different_workload(tmp_path, monkeypatch, mismatch):
    cases = [_case("allgather-2r-eager"), _case("allgather-2r-graph")]

    def publish_peer():
        peer_path = tmp_path / "rank-1.json"
        assert not peer_path.exists(), "benchmark entered a case after mismatched rank admission"
        row = json.loads((tmp_path / "rank-0.json").read_text())
        row["rank"] = 1
        if mismatch == "case_order":
            row["case_roster_sha256"] = runner._case_roster_digest(list(reversed(cases)))
        elif mismatch == "case_workload":
            row["case_roster_sha256"] = runner._case_roster_digest([replace(cases[0], shape=(128,)), cases[1]])
        elif mismatch == "measurement_protocol":
            row["measurement_protocol"]["warmup"] += 1
        elif mismatch == "observe_endpoint_pages":
            row["measurement_protocol"]["observe_endpoint_pages"] = True
        elif mismatch == "verify_placement":
            row["verify_placement"] = True
        elif mismatch == "run_config":
            row["run_config"]["torch_threads"] += 1
        else:
            row["rank"] = 0
        peer_path.write_text(json.dumps(row))

    adapter = SimpleNamespace(rank=0, size=2, describe=lambda: {}, barrier=publish_peer,
                              unsupported=lambda _case: None)
    monkeypatch.setattr(runner, "adapter_context", lambda _name, _config: nullcontext(adapter))
    monkeypatch.setattr(runner, "_rank_environment", lambda _launcher: 0)
    args = SimpleNamespace(adapter="fake", output=tmp_path, machine=None,
                           rounds=1, warmup=0, observe_completion=False, verify_placement=False)
    with pytest.raises(ValueError, match="rank 1"):
        runner._run(args, RunConfig("torch", 1, 0, 1, 1), _rank([8], 0), cases)
    failed = json.loads((tmp_path / "rank-0.json").read_text())
    assert failed["records"] == {}
    assert failed["contract_failure"]["stage"] == "admission"
    assert "rank 1" in failed["contract_failure"]["reason"]
    assert not (tmp_path / "summary.json").exists()


@pytest.mark.parametrize("observe", (False, True))
def test_endpoint_observation_runs_after_validation_and_before_close(tmp_path, monkeypatch, observe):
    case = _case("barrier-1r")
    events = []

    def endpoints():
        events.append("page observation")
        return ()

    prepared = SimpleNamespace(compute=None, description={}, reset=lambda _index: None,
                               submit=lambda _slot, **_kwargs: None,
                               validate=lambda index: events.append(("validate", index)),
                               endpoint_bundles=endpoints, close=lambda: events.append("close"))
    adapter = SimpleNamespace(rank=0, size=1, describe=lambda: {}, barrier=lambda: None,
                              unsupported=lambda _case: None, prepare=lambda _case: prepared)
    monkeypatch.setattr(runner, "adapter_context", lambda _name, _config: nullcontext(adapter))
    monkeypatch.setattr(runner, "_rank_environment", lambda _launcher: 0)
    args = SimpleNamespace(adapter="fake", output=tmp_path, machine=None, rounds=1, warmup=1,
                           observe_completion=False, observe_endpoint_pages=observe, verify_placement=False)
    assert runner._run(args, RunConfig("torch", 1, 0, 1, 1), _rank([8], 0), [case]) == 0
    expected = [("validate", i) for i in range(3)] + (["page observation"] if observe else []) + ["close"]
    assert events == expected
    record = json.loads((tmp_path / "rank-0.json").read_text())
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert record["measurement_protocol"].get("observe_endpoint_pages", False) is observe
    assert summary["measurement_protocol"] == record["measurement_protocol"]
    if observe:
        assert record["records"][case.id]["endpoint_pages"]["status"] == "empty"
        assert summary["results"][case.id]["endpoint_page_status_by_rank"] == ["empty"]
    else:
        assert "endpoint_pages" not in record["records"][case.id]
        assert "endpoint_page_status_by_rank" not in summary["results"][case.id]


def test_summary_write_failure_is_recorded_before_the_final_consensus(tmp_path, monkeypatch):
    from errno import EDQUOT

    case = _case("barrier-1r")
    events = []
    prepared = SimpleNamespace(compute=None, description={}, reset=lambda _index: None,
                               submit=lambda _slot, **_kwargs: None, validate=lambda _index: None,
                               close=lambda: None)
    adapter = SimpleNamespace(rank=0, size=1, describe=lambda: {},
                              barrier=lambda: events.append("barrier"),
                              unsupported=lambda _case: None, prepare=lambda _case: prepared)
    monkeypatch.setattr(runner, "adapter_context", lambda _name, _config: nullcontext(adapter))
    monkeypatch.setattr(runner, "_rank_environment", lambda _launcher: 0)
    save = runner._save

    def quota(path, record):
        if path.name == "summary.json":
            events.append("summary")
            raise OSError(EDQUOT, "quota")
        if "contract_failure" in record:
            events.append("failure receipt")
        save(path, record)

    monkeypatch.setattr(runner, "_save", quota)
    args = SimpleNamespace(adapter="fake", output=tmp_path, machine=None,
                           rounds=1, warmup=0, observe_completion=False, verify_placement=False)
    with pytest.raises(OSError) as raised:
        runner._run(args, RunConfig("torch", 1, 0, 1, 1), _rank([8], 0), [case])
    assert raised.value.errno == EDQUOT
    assert events[-3:] == ["summary", "failure receipt", "barrier"]
    record = json.loads((tmp_path / "rank-0.json").read_text())
    assert record["contract_failure"]["stage"] == "summary"
    assert record["contract_failure"]["failure_kind"] == "resource_exhausted"
    assert not (tmp_path / "summary.json").exists()


def _rank_case_record(counts, *, leader, warmups=()):
    def samples(values, begin):
        return [{"round": i, "wall_ns": value, **({"leader_aligned_ns": 150} if leader else {})}
                for i, value in enumerate(values, start=begin)]

    return dict(status="ok", warmup_samples=samples(warmups, 1), samples=samples(counts, len(warmups) + 1),
                placement_matches=True, placement_mismatch=None, preparation={},
                independent_compute_ns=[], verified_samples=1 + len(warmups) + len(counts),
                first={"round": 0, "wall_ns": 130},
                preparation_ns=10)


def _wall_case_summary(case, rows, *, placement_mismatch=None):
    return _aggregate(case, rows, protocol=dict(rounds=2, warmup=0, slow_ms=15, timing="wall"),
                      placement_mismatch=placement_mismatch)


def test_aggregation_uses_a_different_critical_rank_per_sample():
    case = _case("allgather-2r-eager")
    rows = [_rank_case_record((80, 110), leader=True), _rank_case_record((120, 90), leader=False)]
    rows[1]["preparation"]["measurement_scope"] = "transport_only"
    summary = _wall_case_summary(case, rows)
    assert summary["steady"]["p50_ns"] == 115
    assert [sample["critical_rank"] for sample in summary["critical_samples"]] == [1, 0]
    assert summary["measurement_scope"] == "transport_only"
    assert "p95_ns" not in summary["steady"]


def test_warmups_have_rank_maxima_and_do_not_contribute_to_steady_statistics():
    case = _case("allgather-2r-eager")
    rows = [_rank_case_record((80, 110), leader=True, warmups=(400, 900)),
            _rank_case_record((120, 90), leader=False, warmups=(800, 600))]
    protocol = dict(rounds=2, warmup=2, slow_ms=15, timing="trace")
    for row in rows:
        for sample in (row["first"], *row["samples"]):
            sample["phases"] = {"intervals": []}
    result = _aggregate(case, rows, protocol=protocol, placement_mismatch=None)
    warmups = runner._warmup_summary(case, rows, protocol["warmup"])
    assert result["steady"]["max_ns"] == 120
    assert [(sample["round"], sample["wall_ns"], sample["critical_rank"])
            for sample in warmups] == [(1, 800, 1), (2, 900, 0)]
    assert [sample["round"] for sample in result["critical_samples"]] == [3, 4]
    assert all("phases" not in sample for sample in warmups)
    rows[1]["warmup_samples"][0]["phases"] = {}
    with pytest.raises(ValueError, match="warmup timing window"):
        runner._warmup_summary(case, rows, protocol["warmup"])
    rows[1]["warmup_samples"].pop(0)
    with pytest.raises(ValueError, match="requested warmup rounds"):
        runner._warmup_summary(case, rows, protocol["warmup"])


@pytest.mark.parametrize(("override", "message"), (
    ({"preparation": {"measurement_scope": "custom"}}, "measurement_scope"),
    ({"samples": [{"round": 1, "wall_ns": 25}]}, "requested rounds"),
    ({"samples": [{"round": 2, "wall_ns": 25}, {"round": 1, "wall_ns": 50}]}, "requested rounds"),
    ({"first": {"round": 3, "wall_ns": 100}}, "requested rounds"),
    ({"verified_samples": 4}, "requested rounds"),
    ({"first": {"round": 0, "wall_ns": 100, "phases": {}}}, "different timing window"),
    ({"placement_matches": False, "placement_mismatch": "outside NUMA"}, "recorded rank locations"),
    ({"independent_compute_ns": [25, 50]}, "independent_compute_ns"),
    ({"communication_only_ns": [25, 50]}, "communication_only_ns"),
))
def test_aggregation_rejects_incomplete_or_inconsistent_rank_records(override, message):
    case = _case("allgather-2r-eager")
    rows = [_rank_case_record((80, 110), leader=True), _rank_case_record((120, 90), leader=False)]
    rows[1].update(override)
    with pytest.raises(ValueError, match=message):
        _wall_case_summary(case, rows)


def test_aggregation_keeps_plugin_scope_and_rank_maxima_of_both_controls():
    case = replace(_case("allgather-2r-graph"), mode="graph_overlap", compute=Compute())
    rows = [_rank_case_record((80, 110), leader=True), _rank_case_record((120, 90), leader=False)]
    for row, compute, comm in zip(rows, ([50, 25], [10, 45]), ([5, 100], [95, 10]), strict=True):
        row["preparation"]["measurement_scope"] = "plugin_explicit_scope"
        row["independent_compute_ns"] = compute
        row["communication_only_ns"] = comm
    summary = _wall_case_summary(case, rows)
    assert summary["measurement_scope"] == "plugin_explicit_scope"
    assert summary["independent_compute"]["p50_ns"] == 47.5
    assert summary["communication_only"]["p50_ns"] == 97.5
    assert summary["overlap_estimate_ns_from_control_medians"] == 30


def test_bound_comparison_qualifies_machine_scope_and_latency():
    row = dict(placement_matches=True, measurement_scope="transport_only", queue_depth=1,
               steady={"p50_ns": 120})
    payload = {"machine_profile": {"sha256": "machine-hash"}}
    bound = dict(machine="test machine", rail_policy="all", lower_ns=60, scheduled_ns=105,
                 provenance=[{"sha256": "machine-hash"}],
                 scope={"window": "transport_only", "logical_requests": 1})
    result = _bound_comparison(row, payload, bound)
    assert result["conservative_efficiency"] == 0.5
    assert result["modeled_schedule_ns"] == 105
    for override, reason in (
        ({"queue_depth": 2}, "batch"),
        ({"measurement_scope": "with_explicit_work"}, "transport-only"),
        ({"placement_matches": False}, "placement"),
        ({"steady": {"p50_ns": 50}}, "below"),
    ):
        result = _bound_comparison({**row, **override}, payload, bound)
        assert reason in result["comparison_unavailable"]
        assert "conservative_efficiency" not in result
    assert "machine profile" in _bound_comparison(row, {}, bound)["comparison_unavailable"]
    assert "rail restriction" in _bound_comparison(
        row, payload, {**bound, "rail_policy": "rank-die"})["comparison_unavailable"]


@pytest.mark.parametrize("duration", (float("nan"), float("inf"), -float("inf"), True, "60", None))
def test_bound_comparison_refuses_nonfinite_or_nonnumeric_latency(duration):
    row = dict(placement_matches=True, measurement_scope="transport_only", queue_depth=1,
               steady={"p50_ns": 120})
    payload = {"machine_profile": {"sha256": "machine-hash"}}
    bound = dict(machine="test machine", rail_policy="all", lower_ns=60, scheduled_ns=None,
                 provenance=[{"sha256": "machine-hash"}],
                 scope={"window": "transport_only", "logical_requests": 1})
    for observed, model in (({**row, "steady": {"p50_ns": duration}}, bound),
                            (row, {**bound, "lower_ns": duration})):
        result = _bound_comparison(observed, payload, model)
        assert "finite and real" in result["comparison_unavailable"]
        assert "conservative_efficiency" not in result


def _round_trip_rank_records():
    rows = [_rank_case_record((80, 110), leader=True), _rank_case_record((120, 90), leader=False)]
    for row in rows:
        row["preparation"]["workload_pipeline"] = "round_trip"
        for sample in (row["first"], *row["samples"]):
            sample["round_trip_verified_outputs"] = list(ROUND_TRIP_OUTPUTS)
    return rows


def test_round_trip_window_preserves_public_scope_and_requires_every_rank_and_round():
    case = replace(_case("trip"), operation="all_to_all", pipeline="round_trip")
    rows = _round_trip_rank_records()
    measured = _wall_case_summary(case, rows)
    assert measured["measurement_scope"] == "with_explicit_work"
    assert measured["round_trip_window"] == dict(logical_requests=2, verified_ranks=2,
                                               verified_outputs=["intermediate_output", "output"],
                                               verified_first_round=True, verified_steady_rounds_per_rank=2)
    for receipt in ("preparation", "first", "steady"):
        incomplete = deepcopy(rows)
        rank = incomplete[1]
        if receipt == "preparation":
            del rank["preparation"]["workload_pipeline"]
        elif receipt == "first":
            del rank["first"]["round_trip_verified_outputs"]
        else:
            rank["samples"][1]["round_trip_verified_outputs"] = ["output"]
        incomplete = _wall_case_summary(case, incomplete)
        assert incomplete["measurement_scope"] == "with_explicit_work"
        assert "round_trip_window" not in incomplete
    pointwise = replace(case, pipeline="pointwise")
    assert "round_trip_window" not in _wall_case_summary(pointwise, rows)


@pytest.mark.parametrize("mode", ["eager_sync", "graph_pipeline", "graph"])
def test_bound_comparison_accepts_verified_round_trip_with_unconditional_bound_only(mode):
    case = replace(_case("trip"), operation="all_to_all", pipeline="round_trip", mode=mode)
    row = dict(case=case.to_dict(), **_wall_case_summary(case, _round_trip_rank_records()))
    payload = {"machine_profile": {"sha256": "machine-hash"}}
    scope = dict(window="round_trip", logical_requests=2, case_queue_depth=1, producer_ns=0,
                 independent_compute_ns=0, consumer_ns=0)
    bound = dict(machine="test machine", rail_policy="all", lower_ns=35, scheduled_ns=150,
                 provenance=[{"sha256": "machine-hash"}], scope=scope,
                 bound_terms={"round_trip": {"conditional_cut_lower_ns": 130}})
    comparison = _bound_comparison(row, payload, bound)
    assert comparison["conservative_efficiency"] == 35 / 115
    assert comparison["modeled_schedule_ns"] == 150

    def rejected(measured=row, model=bound, profile=payload):
        comparison = _bound_comparison(measured, profile, model)
        assert "conservative_efficiency" not in comparison
        return comparison["comparison_unavailable"]

    assert "receipts" in rejected({**row, "round_trip_window": None})
    assert "receipts" in rejected({
        **row, "round_trip_window": {**row["round_trip_window"], "verified_ranks": 1},
    })
    assert "round-trip contract" in rejected({**row, "case": replace(case, pipeline="pointwise").to_dict()})
    assert "round-trip contract" in rejected({**row, "measurement_scope": "transport_only"})
    assert "round-trip contract" in rejected({**row, "timing_window": "leader_aligned"})
    assert "single measured slot" in rejected({**row, "queue_depth": 2})
    assert "machine profile" in rejected(profile={})
    assert "rail restriction" in rejected(model={**bound, "requested_ports_per_die": 1})
    assert "positive elapsed duration" in rejected(model={**bound, "lower_ns": 0})
    assert "below" in rejected(model={**bound, "lower_ns": 116})
    for key, value in (("window", "transport_only"), ("logical_requests", 1), ("case_queue_depth", 2),
                       ("producer_ns", 1), ("independent_compute_ns", 1), ("consumer_ns", 1)):
        rejected(model={**bound, "scope": {**scope, key: value}})
