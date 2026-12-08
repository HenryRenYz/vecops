# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT

"""Qualify one pair of communication wall results using endpoint page receipts."""

from argparse import ArgumentParser
from dataclasses import dataclass, replace
from hashlib import sha256
import json
from pathlib import Path
import re

from .cases import Case
from .endpoint_pages import SCHEMA as PAGE_SCHEMA, SNAPSHOT, sample_indices
from .reference import input_shards, output_shards
from .runner import RESULT_SCHEMA, _aggregate, _verify_rank_headers, placement_error


COMPARISON_SCHEMA = "commbench.physical-comparison/1"
UCX_VARIABLES = ("UCX_TLS", "UCX_MAX_RNDV_RAILS", "UCX_NET_DEVICES")
_EAGER_MODES = frozenset({"eager_sync", "eager_async", "eager_progress", "eager_compute"})
WALL_FIELDS = ("status", "timing_window", "measurement_scope", "queue_depth", "first_max_rank_ns",
               "steady", "critical_samples", "slow_threshold_ns", "slow_rounds", "verified_samples_per_rank",
               "placement_matches", "placement_mismatch", "endpoint_page_status_by_rank", "logical_input_bytes_per_rank",
               "logical_output_bytes_per_rank")
CONTROL_FIELDS = ("independent_compute", "communication_only")


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _integer(value, minimum=0):
    return type(value) is int and value >= minimum


def _is_sha(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _load(path):
    raw = path.read_bytes()
    value = json.loads(raw)
    _require(isinstance(value, dict), f"{path}: expected an object")
    return value, sha256(raw).hexdigest()


@dataclass(frozen=True)
class _Arm:
    directory: Path
    case: Case
    summary: dict
    ranks: list
    wall: dict
    sha256_by_file: dict


def _load_arm(directory, case_id, adapter):
    directory = Path(directory).resolve()
    summary, summary_hash = _load(directory / "summary.json")
    _require(summary.get("schema") == RESULT_SCHEMA and summary["adapter"]["adapter"] == adapter,
             f"{adapter}: unexpected result or provider schema")
    result = summary["results"][case_id]
    case = Case.from_dict(result["case"])
    size = case.world_size
    protocol = summary["measurement_protocol"]
    config = summary["run_config"]
    machine = summary["machine_profile"] or {}
    _require(case.id == case_id and case.not_applicable is None and result["status"] == "ok",
             f"{adapter}: case did not complete successfully")
    _require(protocol["timing"] == config["timing"] == "wall" and protocol.get("observe_endpoint_pages") is True
             and type(protocol["observe_completion"]) is bool and _integer(protocol["rounds"], 1)
             and _integer(protocol["warmup"]) and _integer(protocol["slow_ms"]),
             f"{adapter}: expected sampled physical endpoints and a valid wall protocol")
    _require(_is_sha(machine.get("sha256")), f"{adapter}: missing machine profile digest")
    _require(config["launcher"] == "mpi" and _integer(config["compute_cores"], 1)
             and _integer(config["torch_threads"], 1) and _integer(config["comm_workers"])
             and config["comm_workers"] <= (1 if adapter == "vecops" else 0),
             f"{adapter}: invalid worker configuration for the MPI experiment")
    rank_names = [f"rank-{rank}.json" for rank in range(size)]
    _require(set(rank_names) == {path.name for path in directory.glob("rank-*.json")},
             f"{adapter}: incomplete rank file set")
    ranks, hashes = [], {"summary.json": summary_hash}
    for name in rank_names:
        rank, hashes[name] = _load(directory / name)
        ranks.append(rank)
    _require(ranks[0]["world_size"] == size and _is_sha(ranks[0]["case_roster_sha256"]),
             f"{adapter}: missing rank roster attestation")
    _verify_rank_headers(ranks, ranks[0])
    locations = summary["rank_placements"]
    wait_environments = summary["rank_openmp_wait_environments"]
    _require(len(locations) == len(wait_environments) == size, f"{adapter}: incomplete placement roster")
    rows = []
    for index, rank in enumerate(ranks):
        location = locations[index]
        cpus, communication_cpu = location["compute_cpus"], location["comm_cpu"]
        coordinates, = location["compute_locality"]
        _require(rank["adapter"]["adapter"] == adapter and rank["measurement_protocol"] == protocol
                 and not rank.get("contract_failure") and rank["machine_profile"]["sha256"] == machine["sha256"]
                 and rank["placement"] == location and rank["run_config"] == config
                 and rank["openmp_wait_environment"] == wait_environments[index]
                 and rank["capabilities"][case_id] is None
                 and tuple(rank["records"]) == tuple(summary["results"]),
                 f"{adapter} rank {index}: raw rank disagrees with the summary roster")
        _require(isinstance(location["host"], str) and bool(location["host"])
                 and isinstance(location["boot_id"], str) and bool(location["boot_id"])
                 and len(coordinates) == 3 and all(_integer(value) for value in coordinates)
                 and len(cpus) == config["compute_cores"] and all(_integer(cpu) for cpu in cpus)
                 and cpus == sorted(set(cpus)), f"{adapter} rank {index}: invalid actual compute placement")
        if config["comm_workers"]:
            _require(_integer(communication_cpu) and communication_cpu not in cpus
                     and location["comm_locality"] == coordinates,
                     f"{adapter} rank {index}: dedicated communication CPU is not separately pinned")
        else:
            _require(communication_cpu is None and location["comm_locality"] is None,
                     f"{adapter} rank {index}: caller-only run records an unexpected communication CPU")
        row = rank["records"][case_id]
        _require(row["status"] == "ok" and all(_integer(sample["wall_ns"], 1)
                 for sample in (row["first"], *row["samples"])),
                 f"{adapter} rank {index}: invalid verified wall sample")
        verify_independent_controls(case, row, protocol["rounds"], index)
        rows.append(row)
    error = placement_error(case, locations)
    _require(error is None, f"{adapter}: {error}")
    wall = _aggregate(case, rows, protocol=protocol, placement_mismatch=None)
    _require(all(key in result and result[key] == wall[key] for key in _wall_fields(case)),
             f"{adapter}: summary disagrees with recomputed rank-max wall results")
    return _Arm(directory, case, summary, ranks, wall, hashes)


def _effective_pipeline(case):
    if case.mode == "graph_pipeline" and case.pipeline is None:
        return "pointwise"
    return case.pipeline


def verify_independent_controls(case, row, rounds, rank):
    """Require one positive measured time per round for each requested control."""
    if case.compute is not None:
        for name in CONTROL_FIELDS:
            values = row.get(f"{name}_ns")
            _require(isinstance(values, list) and len(values) == rounds
                     and all(_integer(value, 1) for value in values),
                     f"{case.id} rank {rank}: incomplete or invalid {name} controls")


def _wall_fields(case):
    return WALL_FIELDS if case.compute is None else WALL_FIELDS + CONTROL_FIELDS


def mpi_reference_case(case, scope):
    """Return the completed eager MPI contract for a measured case."""
    pipeline = _effective_pipeline(case)
    explicit_work = pipeline is not None or case.compute is not None
    _require(pipeline in {None, "pointwise", "round_trip"} and case.not_applicable is None
             and scope == ("with_explicit_work" if explicit_work else "transport_only"),
             "source does not expose supported measured work")
    _require(pipeline is None or case.queue_depth == 1,
             "an explicit producer/consumer pipeline needs one complete request at a time")
    mode = case.mode
    if case.mode == "graph_overlap":
        mode = "eager_compute"
    elif case.mode in {"graph", "graph_pipeline"}:
        mode = "eager_sync" if case.queue_depth == 1 else "eager_async"
    _require(mode in _EAGER_MODES, "source does not expose a supported MPI completion mode")
    return replace(case, mode=mode, pipeline=pipeline)


def _match_contract(left, right):
    reference = right.case
    scope = left.wall["measurement_scope"]
    _require(scope == right.wall["measurement_scope"], "arms do not expose the same supported measured work")
    expected = mpi_reference_case(left.case, scope)
    _require(replace(expected, id=reference.id, graph_submission=reference.graph_submission) == reference,
             "arms do not expose the same case and completion contract")
    left_result, right_result = left.summary, right.summary
    _require(left_result["machine_profile"]["sha256"] == right_result["machine_profile"]["sha256"],
             "arms have different machine profile digests")
    _require(left_result["measurement_protocol"] == right_result["measurement_protocol"],
             "arms have different measurement protocols")
    configs = [{key: value for key, value in arm.summary["run_config"].items() if key != "comm_workers"}
               for arm in (left, right)]
    _require(configs[0] == configs[1]
             and left_result["rank_openmp_wait_environments"] == right_result["rank_openmp_wait_environments"],
             "arms have different OpenMP or execution configuration")
    progress = []
    for i, (source, target) in enumerate(zip(left_result["rank_placements"],
                                             right_result["rank_placements"], strict=True)):
        fields = ("host", "boot_id", "compute_cpus", "compute_locality", "memory_grant")
        _require(all(source[field] == target[field] for field in fields), f"rank {i}: actual placement differs")
        source_places = left.ranks[i]["adapter"]["openmp_places"]
        target_places = right.ranks[i]["adapter"]["openmp_places"]
        _require(source_places == target_places and (configs[0]["openmp_affinity"] != "compute"
                 or sorted(source_places or []) == [[cpu] for cpu in source["compute_cpus"]]),
                 f"rank {i}: effective OpenMP places differ or do not cover the compute grant")
        communication_cpu = source["comm_cpu"]
        if communication_cpu is not None:
            _require(right.ranks[i]["adapter"].get("reserved_source_communication_cpu") == communication_cpu
                     and communication_cpu not in target["compute_cpus"],
                     f"rank {i}: caller-only arm did not preserve the dedicated CPU reservation")
        progress.append(dict(rank=i, host=source["host"], boot_id=source["boot_id"],
                             compute_cpus=source["compute_cpus"], compute_locality=source["compute_locality"],
                             vecops="dedicated" if communication_cpu is not None else "caller", mpi="caller",
                             reserved_communication_cpu=communication_cpu))
    return progress


def _expected_endpoints(case, rank):
    source, target = input_shards(case, rank), output_shards(case, rank)
    roles = {"input": source, "output": target}
    pipeline = _effective_pipeline(case)
    if pipeline in {"pointwise", "round_trip"}:
        roles.update(intermediate_output=target, output=source if pipeline == "round_trip" else target)
    return {(slot, role): (len(parts), sum(part.elements == 0 for part in parts),
                           sum(part.elements for part in parts) * case.bytes_per_element)
            for slot in range(case.queue_depth) for role, parts in roles.items()}


def _observed_storages(records, page_bytes):
    storages = {}
    for storage in records:
        key, byte_count = storage["id"], storage["bytes"]
        span, observed, unknown = (storage[k] for k in ("span_pages", "observed_pages", "unknown_pages"))
        counts = storage["node_pages"]
        _require(_integer(key) and key not in storages and _integer(byte_count, 1) and _integer(span, 1)
                 and _integer(observed, 1) and _integer(unknown) and observed + unknown == span,
                 "invalid storage page counts")
        minimum_span = (byte_count + page_bytes - 1) // page_bytes
        _require(minimum_span <= span <= minimum_span + 1, "page span does not cover the declared storage")
        _require(len(counts) == 1, "observed storage pages do not have a homogeneous NUMA node")
        node, count = next(iter(counts.items()))
        _require(node.isdecimal() and str(int(node)) == node and _integer(count, 1) and count == observed,
                 "invalid observed NUMA node counts")
        coverage, method = storage["coverage"], storage["method"]
        _require(coverage == ("sampled" if unknown else "complete")
                 and (method == "move_pages" or (coverage == "complete" and method == "numa_maps")),
                 "storage evidence does not attest the indicated coverage")
        if method == "move_pages":
            indices, locations = storage["sampled_page_indices"], storage["sample_nodes"]
            _require(indices == sample_indices(span) and all(_integer(index) for index in indices)
                     and len(indices) == len(locations) == observed
                     and all(_integer(location) and location == int(node) for location in locations),
                     "page sample locations do not attest all intended offsets")
        storages[key] = dict(bytes=byte_count, numa=int(node), coverage=coverage, span_pages=span,
                             observed_pages=observed, unknown_pages=unknown, method=method, scopes=[])
    return storages


def _page_scopes(case, rank, receipt):
    expected = _expected_endpoints(case, rank)
    _require(receipt["schema"] == PAGE_SCHEMA and receipt["snapshot"] == SNAPSHOT
             and _integer(receipt["page_bytes"], 1), "unknown physical observation schema or window")
    _require(receipt["status"] == ("observed" if any(size for _, _, size in expected.values()) else "empty"),
             "one or more intended endpoint page observations are unknown")
    storages = _observed_storages(receipt["storages"], receipt["page_bytes"])
    seen = set()
    for endpoint in receipt["endpoints"]:
        scope = (endpoint["slot"], endpoint["role"])
        _require(_integer(scope[0]) and scope in expected and scope not in seen,
                 "unexpected or duplicate endpoint role or slot")
        seen.add(scope)
        parts, empty, size = expected[scope]
        keys = endpoint["storage_ids"]
        _require(endpoint["logical_parts"] == parts and endpoint["empty_parts"] == empty
                 and len(keys) == len(set(keys)) and all(_integer(key) and key in storages for key in keys)
                 and len(keys) <= parts - empty and bool(keys) == (parts > empty)
                 and sum(storages[key]["bytes"] for key in keys) >= size,
                 "endpoint scope does not describe its logical shards and nonempty storage")
        _require(len({storages[key]["numa"] for key in keys}) <= 1,
                 "observed endpoint storages do not have a homogeneous NUMA node")
        for key in keys:
            storages[key]["scopes"].append(scope)
    _require(seen == set(expected) and all(storage["scopes"] for storage in storages.values()),
             "incomplete endpoint or unmapped storage scopes")
    for storage in storages.values():
        storage["scopes"].sort()
    return sorted(storages.values(), key=_storage_key)


def _storage_key(storage):
    return storage["scopes"], storage["bytes"], storage["numa"]


def _require_pool(case, rank, storages, preparation):
    for storage in storages:
        for _, role in storage["scopes"]:
            side = "input" if role == "input" or (role == "output" and case.pipeline == "round_trip") else "output"
            pool = getattr(case, f"{side}_pool")
            if pool == "default":
                continue
            declared = preparation.get(f"external_{side}_placement", {})
            pool_id = declared.get("pool") or ""
            _require(declared.get("fallback") is False and _integer(declared.get("os_numa"))
                     and declared["os_numa"] == storage["numa"]
                     and re.fullmatch(rf"{pool}\[\d+\]", pool_id.rsplit("/", 1)[-1]) is not None,
                     f"rank {rank}: physical observation differs from the explicit {pool} arena for {role}")


def _match_pages(left, right):
    ranks = []
    for i, (source, target) in enumerate(zip(left.ranks, right.ranks, strict=True)):
        source = source["records"][left.case.id]
        target = target["records"][right.case.id]
        result = {"rank": i}
        try:
            a, b = (row.get("endpoint_pages", {}) for row in (source, target))
            a_scopes, b_scopes = (_page_scopes(arm.case, i, receipt)
                                  for arm, receipt in ((left, a), (right, b)))
            result.update(vecops=a_scopes, mpi=b_scopes)
            _require(a["page_bytes"] == b["page_bytes"], "base page sizes differ")
            _require(list(map(_storage_key, a_scopes)) == list(map(_storage_key, b_scopes)),
                     "observed endpoint storage scopes, backing lengths, aliases or NUMA nodes differ")
            _require_pool(left.case, i, a_scopes, source["preparation"])
        except (KeyError, TypeError, ValueError) as error:
            result.update(status="unqualified", reason=str(error))
        else:
            result.update(status="matched" if a_scopes else "empty", page_bytes=a["page_bytes"])
        ranks.append(result)
    status, coverage = "unqualified", "unknown"
    if all(rank["status"] != "unqualified" for rank in ranks):
        status = "matched" if any(rank["status"] == "matched" for rank in ranks) else "no_nonempty_endpoints"
        if status == "matched":
            coverage = "sampled" if any(storage["coverage"] == "sampled" for rank in ranks
                                        for arm in ("vecops", "mpi") for storage in rank[arm]) else "complete"
        else:
            coverage = "empty"
    return dict(status=status, coverage=coverage, snapshot=SNAPSHOT, ranks=ranks)


def _runtime(arm):
    evidence = []
    key = "environment" if arm.summary["adapter"]["adapter"] == "vecops" else "mpi_transport_environment"
    for rank in arm.ranks:
        record = rank["adapter"]
        images = [image for image in record.get("runtime_images", []) if Path(image["path"]).name.startswith("libmpi.so")]
        config = record.get(key, {})
        _require(len(images) <= 1, "multiple mapped MPI library identities in one rank")
        mapped = images[0] if images else None
        library = mapped if mapped and _is_sha(mapped.get("sha256")) and Path(mapped["path"]).is_absolute() else None
        evidence.append(dict(library=library,
                             ucx={k: config[k] for k in UCX_VARIABLES} if all(k in config for k in UCX_VARIABLES) else None))
    return evidence


def _match_runtime(left, right):
    source, target = _runtime(left), _runtime(right)
    present = [e for arm in (source, target) for e in arm]
    hashes = {e["library"]["sha256"] for e in present if e["library"] is not None}
    settings = {tuple(e["ucx"].items()) for e in present if e["ucx"] is not None}
    _require(len(hashes) <= 1 and len(settings) <= 1, "attested MPI library or UCX settings differ")
    complete = all(e["library"] is not None and e["ucx"] is not None for e in present)
    return dict(status="matched" if complete else "unavailable", vecops=source, mpi=target)


def compare(vecops, vecops_case, mpi, mpi_case):
    """Return an evidence receipt from benchmark output directories."""
    left, right = _load_arm(vecops, vecops_case, "vecops"), _load_arm(mpi, mpi_case, "mpi")
    progress = _match_contract(left, right)
    pages, runtime = _match_pages(left, right), _match_runtime(left, right)
    receipt = dict(schema=COMPARISON_SCHEMA, endpoint_placement=pages, mpi_runtime=runtime,
                   progress_owners=progress, machine_sha256=left.summary["machine_profile"]["sha256"],
                   measurement_protocol=left.summary["measurement_protocol"])
    for role, arm in (("vecops", left), ("mpi", right)):
        receipt[role] = dict(directory=str(arm.directory), case=arm.case.to_dict(), sha256_by_file=arm.sha256_by_file,
                             wall={key: arm.wall[key] for key in _wall_fields(arm.case)})
    if pages["status"] == runtime["status"] == "matched":
        receipt["vecops_over_mpi_p50"] = left.wall["steady"]["p50_ns"] / right.wall["steady"]["p50_ns"]
    return receipt


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--vecops", type=Path, required=True, help="VecOps measurement directory")
    parser.add_argument("--vecops-case", required=True)
    parser.add_argument("--mpi", type=Path, required=True, help="independent MPI measurement directory")
    parser.add_argument("--mpi-case", required=True)
    args = parser.parse_args(argv)
    try:
        result = compare(args.vecops, args.vecops_case, args.mpi, args.mpi_case)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))
    return 0 if "vecops_over_mpi_p50" in result else 1


if __name__ == "__main__":
    raise SystemExit(main())
