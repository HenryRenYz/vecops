# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Evidence validation tests for independent physical endpoint comparisons."""

from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import json

import pytest

from .cases import Case, Compute, RankPlacement
from .endpoint_pages import SCHEMA, SNAPSHOT
from .physical_comparison import UCX_VARIABLES, compare, main
from .reference import input_shards, output_shards
from .runner import RESULT_SCHEMA, _aggregate


def _write(path, value):
    path.write_text(json.dumps(value))


def _change(path, callback):
    value = json.loads(path.read_text())
    callback(value)
    _write(path, value)


def _pages(case, rank, node, method):
    source, target = input_shards(case, rank), output_shards(case, rank)
    forms = {"input": source, "output": target}
    if case.pipeline in {"pointwise", "round_trip"} or case.mode == "graph_pipeline":
        forms.update(output=source if case.pipeline == "round_trip" else target, intermediate_output=target)
    endpoints, storages = [], []
    for slot in range(case.queue_depth):
        ids = []
        for role, shards in forms.items():
            parts = [part for part in shards if part.elements]
            if parts:
                if role == "input" or case.ownership != "inplace":
                    ids = [len(storages)]
                    length = sum(part.elements for part in parts) * case.bytes_per_element
                    span = (length + 4095) // 4096
                    sampled = min(span, 17) if method == "move_pages" else span
                    storage = dict(id=ids[0], bytes=length, span_pages=span, method=method,
                                   coverage="complete" if sampled == span else "sampled",
                                   observed_pages=sampled, unknown_pages=span - sampled, node_pages={str(node): sampled})
                    if method == "move_pages":
                        storage.update(sampled_page_indices=([0] if sampled == 1 else [
                            i * (span - 1) // (sampled - 1) for i in range(sampled)]), sample_nodes=[node] * sampled)
                    storages.append(storage)
            else:
                ids = []
            endpoints.append(dict(slot=slot, role=role, logical_parts=len(shards), empty_parts=len(shards) - len(parts),
                                  storage_ids=ids))
    return dict(schema=SCHEMA, snapshot=SNAPSHOT, page_bytes=4096, status="observed" if storages else "empty",
                endpoints=endpoints, storages=storages)


def _arm(directory, adapter, case, *, runtime=True, method="move_pages"):
    directory.mkdir()
    dedicated = adapter == "vecops"
    protocol = dict(rounds=3, warmup=2, timing="wall", slow_ms=1, observe_completion=False, observe_endpoint_pages=True)
    machine = dict(sha256="a" * 64)
    config = dict(launcher="mpi", compute_cores=2, comm_workers=int(dedicated), torch_threads=2, timeout=120,
                  timing="wall", openmp_affinity="compute", openmp_wait_policy="passive")
    wall = [[10, 50, 20], [40, 22, 25]] if dedicated else [[7, 24, 12], [20, 11, 16]]
    locations, adapters, waits, rows = [], [], [], []
    for i, position in enumerate(case.ranks):
        cpus = [3 * i, 3 * i + 1]
        coordinates = [position.socket, position.die, position.numa]
        reserved = 3 * i + 2
        locations.append(dict(host=position.expected_host, boot_id=f"boot-{position.node}", compute_cpus=cpus,
                              comm_cpu=reserved if dedicated else None, compute_locality=[coordinates],
                              comm_locality=coordinates if dedicated else None, memory_grant="0-31"))
        description = dict(adapter=adapter, openmp_places=[[cpu] for cpu in cpus])
        if runtime:
            description["runtime_images"] = [dict(path="/opt/hmpi/libmpi.so.1", sha256="b" * 64)]
            description["environment" if dedicated else "mpi_transport_environment"] = dict.fromkeys(UCX_VARIABLES)
        if not dedicated:
            description["reserved_source_communication_cpu"] = reserved
        adapters.append(description)
        waits.append(dict(OMP_WAIT_POLICY="PASSIVE", GOMP_SPINCOUNT="0"))
        node = position.numa + (16 if case.input_pool == "hbm" else 0)
        preparation = {}
        if dedicated and case.input_pool == "hbm":
            preparation = {f"external_{side}_placement": dict(pool="node[0]/hbm[0]", os_numa=node, fallback=False)
                           for side in ("input", "output")}
        rows.append(dict(status="ok", preparation=preparation, preparation_ns=1, first=dict(round=0, wall_ns=1),
                         samples=[dict(round=round, wall_ns=elapsed, leader_aligned_ns=elapsed + 2)
                                  for round, elapsed in enumerate(wall[i], 3)], verified_samples=6,
                         placement_matches=True, placement_mismatch=None,
                         endpoint_pages=_pages(case, i, node, method)))
        if case.compute is not None:
            rows[-1].update(independent_compute_ns=[[2, 8, 3], [7, 3, 4]][i],
                            communication_only_ns=[[8, 12, 10], [9, 10, 17]][i])
    wall_summary = _aggregate(case, rows, protocol=protocol, placement_mismatch=None)
    summary = dict(schema=RESULT_SCHEMA, adapter=adapters[0], machine_profile=machine, rank_placements=locations,
                   rank_openmp_wait_environments=waits, run_config=config, measurement_protocol=protocol,
                   results={case.id: dict(case=case.to_dict(), **wall_summary)})
    _write(directory / "summary.json", summary)
    for i, row in enumerate(rows):
        _write(directory / f"rank-{i}.json", dict(schema=RESULT_SCHEMA, rank=i, world_size=2, adapter=adapters[i],
               machine_profile=machine, case_roster_sha256=sha256(case.id.encode()).hexdigest(), verify_placement=True,
               measurement_protocol=protocol, run_config=config, placement=locations[i], capabilities={case.id: None},
               openmp_wait_environment=waits[i], records={case.id: row}))


def _pair(tmp_path, *, case_change=None, mpi_change=None, runtime=True):
    ranks = (RankPlacement(0, 0, 0, 0, 0, "test-host"), RankPlacement(1, 0, 0, 0, 1, "test-host"))
    case = Case("graph-case", "all_to_all", ranks, (65536,), mode="graph", topology="2r")
    if case_change is not None:
        case = case_change(case)
    mode = "eager_compute" if case.compute is not None else ("eager_async" if case.queue_depth > 1 else "eager_sync")
    mpi = replace(case, id="mpi-case", mode=mode)
    if mpi_change is not None:
        mpi = mpi_change(mpi)
    left, right = tmp_path / "left", tmp_path / "right"
    _arm(left, "vecops", case, method="move_pages")
    _arm(right, "mpi", mpi, runtime=runtime, method="numa_maps")
    return left, case.id, right, mpi.id


def test_matches_boot_storage_and_rank_max_wall_with_distinct_progress(tmp_path):
    result = compare(*_pair(tmp_path))
    assert result["endpoint_placement"]["status"] == "matched"
    assert result["endpoint_placement"]["coverage"] == "sampled"
    assert result["mpi_runtime"]["status"] == "matched"
    progress = result["progress_owners"][1]
    assert (progress["vecops"], progress["mpi"], progress["compute_cpus"], progress["reserved_communication_cpu"]) == (
        "dedicated", "caller", [3, 4], 5)
    assert result["vecops_over_mpi_p50"] == 2.0
    assert [x["critical_rank"] for x in result["vecops"]["wall"]["critical_samples"]] == [1, 0, 1]
    assert [x["wall_ns"] for x in result["vecops"]["wall"]["critical_samples"]] == [40, 50, 25]
    scope = result["endpoint_placement"]["ranks"][0]
    assert {s["coverage"] for s in scope["vecops"]} == {"sampled"}
    assert {s["coverage"] for s in scope["mpi"]} == {"complete"}
    assert set(result["mpi"]["sha256_by_file"]) == {"summary.json", "rank-0.json", "rank-1.json"}


def test_missing_runtime_keeps_pages_but_withholds_ratio(tmp_path):
    result = compare(*_pair(tmp_path, runtime=False))
    assert result["endpoint_placement"]["status"] == "matched"
    assert result["mpi_runtime"]["status"] == "unavailable"
    assert "vecops_over_mpi_p50" not in result


@pytest.mark.parametrize("defect, reason", (("missing", "unknown"), ("mixed", "homogeneous"),
                                            ("different_numa", "NUMA nodes differ"),
                                            ("bad_sample", "intended offsets"),
                                            ("backing_short", "logical shards")))
def test_incomplete_or_conflicting_physical_evidence_withholds_ratio(tmp_path, defect, reason):
    left, source_id, right, mpi_id = _pair(tmp_path)
    index = 0 if defect == "bad_sample" else 2

    def alter_rank(raw):
        receipt = raw["records"][mpi_id if index else source_id]["endpoint_pages"]
        storage = receipt["storages"][0]
        count = storage["observed_pages"]
        if defect == "missing":
            receipt["status"] = "unavailable"
        elif defect == "mixed":
            storage["node_pages"] = {"0": 1, "1": count - 1}
        elif defect == "different_numa":
            storage["node_pages"] = {"1": count}
        elif defect == "bad_sample":
            storage["sample_nodes"][1] = None
        else:
            storage.update(bytes=4, span_pages=1, observed_pages=1, node_pages={"0": 1})

    _change((left if index == 0 else right) / "rank-0.json", alter_rank)
    if defect == "missing":
        _change(right / "summary.json", lambda raw: raw["results"][mpi_id]["endpoint_page_status_by_rank"].__setitem__(0, "unavailable"))
    result = compare(left, source_id, right, mpi_id)
    assert result["endpoint_placement"]["status"] == "unqualified"
    assert reason in result["endpoint_placement"]["ranks"][0]["reason"]
    assert "vecops_over_mpi_p50" not in result


def test_explicit_arena_needs_actual_pages_on_expected_node(tmp_path):
    pair = _pair(tmp_path, case_change=lambda case: replace(case, input_pool="hbm", output_pool="hbm"))
    assert compare(*pair)["endpoint_placement"]["status"] == "matched"
    left, source_id, _, _ = pair
    _change(left / "rank-0.json", lambda raw: raw["records"][source_id]["preparation"]
            ["external_output_placement"].__setitem__("os_numa", 0))
    result = compare(*pair)
    assert "explicit hbm arena" in result["endpoint_placement"]["ranks"][0]["reason"]


def test_preserves_round_trip_final_and_intermediate_endpoint_scopes(tmp_path):
    result = compare(*_pair(tmp_path, case_change=lambda case: replace(case, mode="graph_pipeline", pipeline="round_trip")))
    assert result["endpoint_placement"]["status"] == "matched"
    assert {role for storage in result["endpoint_placement"]["ranks"][0]["mpi"]
            for _, role in storage["scopes"]} == {"input", "intermediate_output", "output"}
    assert result["mpi"]["wall"]["measurement_scope"] == "with_explicit_work"


@pytest.mark.parametrize("mode,pipeline", (("eager_sync", "pointwise"), ("graph_pipeline", "pointwise"),
                                           ("graph_pipeline", None)))
def test_pointwise_uses_output_geometry_for_intermediate_and_consumer(tmp_path, mode, pipeline):
    result = compare(*_pair(tmp_path, case_change=lambda case: replace(
        case, operation="all_gather", mode=mode, pipeline=pipeline, dtype="bf16"),
        mpi_change=lambda case: replace(case, pipeline="pointwise")))
    assert result["endpoint_placement"]["status"] == "matched"
    assert result["mpi"]["case"]["mode"] == "eager_sync"
    assert result["mpi"]["wall"]["measurement_scope"] == "with_explicit_work"
    assert result["vecops_over_mpi_p50"] == 2.0
    for role in ("vecops", "mpi"):
        scopes = result["endpoint_placement"]["ranks"][0][role]
        assert {s["scopes"][0][1]: s["bytes"] for s in scopes} == {
            "input": 131072, "intermediate_output": 262144, "output": 262144}


def test_pointwise_cannot_use_transport_only_mpi_result(tmp_path):
    pair = _pair(tmp_path, case_change=lambda case: replace(case, operation="all_gather", pipeline="pointwise",
                                                          mode="eager_sync"),
                 mpi_change=lambda case: replace(case, pipeline=None))
    with pytest.raises(ValueError, match="same supported measured work"):
        compare(*pair)


def test_pointwise_missing_consumer_page_scope_withholds_ratio(tmp_path):
    pair = _pair(tmp_path, case_change=lambda case: replace(case, operation="all_gather", pipeline="pointwise",
                                                          mode="eager_sync"))
    _, _, right, mpi_id = pair
    _change(right / "rank-0.json", lambda raw: raw["records"][mpi_id]["endpoint_pages"]["endpoints"].pop(1))
    result = compare(*pair)
    assert "incomplete endpoint" in result["endpoint_placement"]["ranks"][0]["reason"]
    assert "vecops_over_mpi_p50" not in result


def _independent_compute_case(case, *, mode="graph_overlap"):
    return replace(case, operation="all_reduce", dtype="fp32", compute=Compute("cpu", 16384, 4), mode=mode)


@pytest.mark.parametrize("mode", ("graph_overlap", "eager_compute"))
def test_independent_compute_compares_full_wall_and_recomputes_controls(tmp_path, mode):
    result = compare(*_pair(tmp_path, case_change=lambda case: _independent_compute_case(case, mode=mode)))
    assert result["mpi"]["case"]["mode"] == "eager_compute"
    assert result["mpi"]["case"]["compute"] == result["vecops"]["case"]["compute"]
    assert result["vecops_over_mpi_p50"] == 2.0
    for role in ("vecops", "mpi"):
        wall = result[role]["wall"]
        assert wall["measurement_scope"] == "with_explicit_work"
        assert wall["independent_compute"] == {"count": 3, "min_ns": 4, "p50_ns": 7, "max_ns": 8}
        assert wall["communication_only"] == {"count": 3, "min_ns": 9, "p50_ns": 12, "max_ns": 17}
        assert "overlap_estimate_ns_from_control_medians" not in wall


@pytest.mark.parametrize("fault,reason", (("missing", "communication_only controls"),
                                           ("short", "independent_compute controls"),
                                           ("not_measured", "communication_only controls"),
                                           ("forged_summary", "recomputed rank-max"),
                                           ("changed_recipe", "same case"),
                                           ("transport_only", "same supported measured work")))
def test_independent_compute_rejects_unattested_controls_or_contract(tmp_path, fault, reason):
    mpi_change = None
    if fault == "changed_recipe":
        mpi_change = lambda case: replace(case, compute=Compute("cpu", 16384, 5))
    if fault == "transport_only":
        mpi_change = lambda case: replace(case, mode="eager_sync", compute=None)
    pair = _pair(tmp_path, case_change=_independent_compute_case, mpi_change=mpi_change)
    _, _, right, mpi_id = pair
    path = right / "rank-1.json"
    if fault == "missing":
        _change(path, lambda raw: raw["records"][mpi_id].pop("communication_only_ns"))
    elif fault == "short":
        _change(path, lambda raw: raw["records"][mpi_id]["independent_compute_ns"].pop())
    elif fault == "not_measured":
        _change(path, lambda raw: raw["records"][mpi_id]["communication_only_ns"].__setitem__(0, 0))
    elif fault == "forged_summary":
        _change(right / "summary.json", lambda raw: raw["results"][mpi_id]["independent_compute"]
                .__setitem__("p50_ns", 2))
    with pytest.raises(ValueError, match=reason):
        compare(*pair)


def test_in_place_aliases_are_part_of_the_backing_contract(tmp_path):
    pair = _pair(tmp_path, case_change=lambda case: replace(case, operation="all_reduce", ownership="inplace"))
    assert compare(*pair)["endpoint_placement"]["status"] == "matched"
    _, _, right, mpi_id = pair

    def separate(raw):
        receipt = raw["records"][mpi_id]["endpoint_pages"]
        another = deepcopy(receipt["storages"][0])
        another["id"] = 1
        receipt["storages"].append(another)
        receipt["endpoints"][1]["storage_ids"] = [1]

    _change(right / "rank-0.json", separate)
    assert "aliases" in compare(*pair)["endpoint_placement"]["ranks"][0]["reason"]


def test_queued_graph_uses_async_with_exact_depth(tmp_path):
    result = compare(*_pair(tmp_path, case_change=lambda case: replace(case, queue_depth=3)))
    assert result["mpi"]["case"]["mode"] == "eager_async"
    assert result["mpi"]["wall"]["queue_depth"] == 3


def test_two_successful_arms_from_different_boots_do_not_compare(tmp_path):
    pair = _pair(tmp_path)
    _, _, right, _ = pair
    for rank in range(2):
        _change(right / f"rank-{rank}.json", lambda raw: raw["placement"].__setitem__("boot_id", "rebooted"))
    _change(right / "summary.json", lambda raw: [row.update(boot_id="rebooted") for row in raw["rank_placements"]])
    with pytest.raises(ValueError, match="actual placement differs"):
        compare(*pair)


def test_empty_endpoints_do_not_produce_a_physical_ratio(tmp_path):
    result = compare(*_pair(tmp_path, case_change=lambda case: replace(case, shape=(0,))))
    assert result["endpoint_placement"]["status"] == "no_nonempty_endpoints"
    assert "vecops_over_mpi_p50" not in result


@pytest.mark.parametrize("defect, reason", (("summary_forged", "recomputed"), ("rank_missing", "rank file set"),
                                            ("comm_cpu_missing", "CPU reservation"), ("runtime_wrong", "library or UCX"),
                                            ("window_wrong", "raw rank disagrees"), ("case_wrong", "same case")))
def test_refuses_noncomparable_wall_receipts(tmp_path, defect, reason):
    pair = _pair(tmp_path, mpi_change=(lambda case: replace(case, shape=(16,))) if defect == "case_wrong" else None)
    _, _, right, mpi_id = pair
    if defect == "summary_forged":
        _change(right / "summary.json", lambda raw: raw["results"][mpi_id]["steady"].__setitem__("p50_ns", 3))
    elif defect == "rank_missing":
        (right / "rank-1.json").unlink()
    elif defect == "comm_cpu_missing":
        _change(right / "rank-0.json", lambda raw: raw["adapter"].pop("reserved_source_communication_cpu"))
    elif defect == "runtime_wrong":
        _change(right / "rank-0.json", lambda raw: raw["adapter"]["runtime_images"][0].__setitem__("sha256", "c" * 64))
    elif defect == "window_wrong":
        _change(right / "summary.json", lambda raw: raw["measurement_protocol"].__setitem__("rounds", 4))
    with pytest.raises(ValueError, match=reason):
        compare(*pair)


def test_standalone_cli_emits_unavailable_evidence_without_grade_ratio(tmp_path, capsys):
    left, source_id, right, mpi_id = _pair(tmp_path, runtime=False)
    args = ["--vecops", str(left), "--vecops-case", source_id, "--mpi", str(right), "--mpi-case", mpi_id]
    assert main(args) == 1
    assert json.loads(capsys.readouterr().out)["mpi_runtime"]["status"] == "unavailable"
