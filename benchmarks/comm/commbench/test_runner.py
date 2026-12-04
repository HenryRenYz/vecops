# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Regression cases for measurement windows, rank placement and receipts."""

from contextlib import nullcontext
from dataclasses import replace
import json
from types import SimpleNamespace

import pytest

from . import runner
from .adapters.torch_adapter import TorchAdapter
from .matrix import select_cases
from .runner import (IncorrectResultError, RunConfig, _aggregate, _bound_comparison, _failure_record,
                     _qualify_address, _round, placement_error)


def _case(name):
    return select_cases(names=[name])[0]


def _rank(cpus, numa, *, node="boot1", socket=0, die=0, owner=None):
    return dict(compute_cpus=cpus, boot_id=node, compute_locality=[(socket, die, numa)],
                comm_cpu=owner, comm_locality=(socket, die, numa) if owner is not None else None)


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


def test_aggregation_uses_a_different_critical_rank_per_sample():
    case = _case("allgather-2r-eager")

    def row(counts, *, leader):
        return dict(status="ok", samples=[
            {"round": i, "wall_ns": value, **({"leader_aligned_ns": 150} if leader else {})}
            for i, value in enumerate(counts, start=1)
        ], placement_matches=True, placement_mismatch=None,
                    independent_compute_ns=[], verified_samples=3, first={"wall_ns": 130}, preparation_ns=10)

    summary = _aggregate(case, (row((80, 110), leader=True), row((120, 90), leader=False)))
    assert summary["steady"]["p50_ns"] == 115
    assert [sample["critical_rank"] for sample in summary["critical_samples"]] == [1, 0]
    assert "p95_ns" not in summary["steady"]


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
