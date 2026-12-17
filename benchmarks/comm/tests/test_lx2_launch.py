# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT

import builtins
import importlib.util
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
from threading import Event
from types import SimpleNamespace

import pytest


BENCH = Path(__file__).resolve().parents[1]
REPO = BENCH.parents[1]
LAUNCHER = BENCH / "launch/lx2.py"
SPEC = importlib.util.spec_from_file_location("commbench_lx2_launch", LAUNCHER)
lx2 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(lx2)

from commbench.placement import parse_topology


def request(tmp_path, *extra):
    return subprocess.run(
        [sys.executable, str(LAUNCHER), "submit", "--dry-run",
         "--suite", str(BENCH / "commbench/fixtures/suite.toml"), "--profile", "lx2",
         "--machine", str(REPO / "configs/memory/hardware/920f-lx-flat.toml"),
         "--output", str(tmp_path / "result"), *extra],
        capture_output=True, text=True,
    )


def test_sparse_node_list_and_rank_grants_are_preserved_in_donau_request(tmp_path):
    result = request(tmp_path, "--topology", "2x{0,4,8,12}", "--nodes", "cn11225,cn11229",
                     "--", "--case", "gather-4m.*", "--timing", "trace")
    assert result.returncode == 0, result.stderr
    receipt = json.loads(result.stdout)
    argv = receipt["submit_argv"]
    assert argv[argv.index("-nl") + 1] == "cn11225 cn11229"
    assert argv[argv.index("-N") + 1] == "8"
    assert argv[argv.index("-rpn") + 1] == "4"
    assert argv[argv.index("-R") + 1].startswith("cpu=37,")
    assert receipt["request"]["topology"] == "2x{0,4,8,12}"
    assert receipt["request"]["benchmark"] == ["--case", "gather-4m.*", "--timing", "trace"]


def test_rank_configures_passive_wait_before_importing_vecops(tmp_path, monkeypatch):
    from commbench import __main__ as command
    from commbench.openmp import wait_environment

    state = tmp_path / "state"
    state.mkdir()
    sdk = tmp_path / "sdk"
    args = dict(topology="1r", suite=str(BENCH / "commbench/fixtures/suite.toml"), profile="lx2",
                machine="machine.toml", communication_policy=None, calibration=None, adapter="vecops",
                payload_memory=None, compute_cores=2, comm_workers=1, benchmark=[])
    lx2.dump(tmp_path / "request.json", args)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(lx2.os, "environ", {
        "OMP_WAIT_POLICY": "ACTIVE", "GOMP_SPINCOUNT": "999", "KMP_BLOCKTIME": "999",
    })
    monkeypatch.setattr(lx2.os, "dup2", lambda *_: None)
    monkeypatch.setattr(lx2, "rank_id", lambda: 0)
    monkeypatch.setattr(lx2, "admit_rank",
                        lambda *_: dict(numa=0, cpus=[0, 1, 2], compute=[1, 2], comm=0))
    monkeypatch.setattr(lx2, "capacity_directory", lambda _: state / "capacity")
    requests = []
    monkeypatch.setattr(lx2.os, "sched_setaffinity", lambda _, cpus: requests.append(cpus))
    monkeypatch.setattr(lx2.os, "sched_getaffinity", lambda _: set(requests[-1]))
    real_import = builtins.__import__
    checked = []

    def verify(*call, **kwargs):
        if call[0] == "vecops":
            assert wait_environment() == dict(OMP_WAIT_POLICY="PASSIVE", GOMP_SPINCOUNT="0",
                                              KMP_BLOCKTIME="0", KMP_LIBRARY=None)
            assert lx2.os.environ["OMP_PLACES"] == "{1},{2}"
            checked.append(True)
            return SimpleNamespace(__file__=str(sdk / "vecops/__init__.py"), memory=object())
        return real_import(*call, **kwargs)

    monkeypatch.setattr(builtins, "__import__", verify)

    def run(argv):
        assert argv[argv.index("--comm-cpu") + 1] == "0"
        assert requests == [[0, 1, 2]]
        return 0

    monkeypatch.setattr(command, "main", run)
    assert lx2.rank_run(tmp_path, state, str(sdk)) == 0
    assert checked


@pytest.mark.parametrize("extra", [
    ["--topology", "2x1r", "--nodes", "cn11225,cn11225"],
    ["--topology", "2x1r", "--nodes", "cn11225"],
    ["--topology", "2x{4,0}", "--nodes", "cn11225,cn11229"],
])
def test_invalid_node_or_numa_selection_fails_before_submission(tmp_path, extra):
    result = request(tmp_path, *extra)
    assert result.returncode != 0
    assert not result.stdout


@pytest.fixture
def admission(tmp_path):
    args = dict(nodes=["node-a", "node-b"], compute_cores=2, comm_workers=1)
    topology = parse_topology("2x{0,4}")
    for host in args["nodes"]:
        lx2.dump(tmp_path / f"host-{host}.json", dict(host=host, boot=f"boot-{host}", numas={
            "0": dict(socket=0, die=0, cpus=[1, 2, 3]),
            "4": dict(socket=0, die=1, cpus=[5, 6, 7]),
        }))
    return tmp_path, args, topology


def receipt(rank, host):
    slot = rank % 2
    cpus = [5, 6, 7] if slot else [1, 2, 3]
    return dict(status="ok", rank=rank, host=host, boot=f"boot-{host}", numa=4 * slot,
                local_ranks={"PMIX_LOCAL_RANK": slot}, cpus=cpus, compute=cpus[1:], comm=cpus[0])


def role(directory, name, rows):
    state = directory / name
    paths = state / "rank-admission"
    paths.mkdir(parents=True)
    for rank, row in enumerate(rows):
        if row is not None:
            lx2.dump(paths / f"rank-{rank}.json", row, exclusive=True)
    return state


def test_pmix_order_defines_roster_and_paired_roles_must_match(admission, monkeypatch):
    directory, args, topology = admission
    allocation = "node-a 6 2\nnode-b 6 2\n"
    (directory / "allocation.txt").write_text(allocation)
    assert lx2.allocation_hosts(allocation, args["nodes"], 2, 3) == ("node-a", "node-b")
    rows = [receipt(rank, "node-b" if rank < 2 else "node-a") for rank in range(4)]
    monkeypatch.setattr(lx2, "rank_cpu_receipt", lambda *args: rows[0])
    first = role(directory, "baseline", [None, *rows[1:]])
    assert lx2.admit_rank(directory, first, args, topology, 0, timeout=0) == rows[0]
    assert lx2.load_json(first / "launch.json")["status"] == "ok"
    assert lx2.load_json(directory / "rank-hosts.json") == ["boot-node-b"] * 2 + ["boot-node-a"] * 2
    assert [node["host"] for node in lx2.load_json(directory / "placements.json")["nodes"]] == ["node-b", "node-a"]
    assert (directory / "allocation.txt").read_text() == allocation

    second = role(directory, "candidate", rows)
    assert lx2.publish_rank_roster(directory, second, args, topology, lx2.monotonic())["ranks"] == rows
    reversed_rows = [receipt(rank, "node-a" if rank < 2 else "node-b") for rank in range(4)]
    reordered = role(directory, "reordered", reversed_rows)
    with pytest.raises(ValueError, match="PMIx placement differs from the first role"):
        lx2.publish_rank_roster(directory, reordered, args, topology, lx2.monotonic())
    assert lx2.load_json(directory / "rank-roster.json")["ranks"] == rows


@pytest.mark.parametrize(("hosts", "change", "error"), [
    (["node-a", "node-b", "node-a", "node-b"], {}, "spans hosts"),
    (["node-a"] * 4, {}, "duplicate or unallocated host"),
    (["node-a", "node-a", "node-c", "node-c"], {}, "duplicate or unallocated host"),
    (["node-a", "node-a", "node-b", "node-b"], {"boot": "another-boot"}, "boot or NUMA slot"),
    (["node-a", "node-a", "node-b", "node-b"], {"local_ranks": {"PMIX_LOCAL_RANK": 0}}, "boot or NUMA slot"),
])
def test_coordinator_rejects_invalid_physical_roster(admission, hosts, change, error):
    directory, args, topology = admission
    rows = [receipt(rank, host) for rank, host in enumerate(hosts)]
    rows[3].update(change)
    state = role(directory, "baseline", rows)
    with pytest.raises(ValueError, match=error):
        lx2.publish_rank_roster(directory, state, args, topology, lx2.monotonic())
    assert not (directory / "placements.json").exists()


def test_worker_failure_is_published_and_missing_rank_has_a_deadline(admission, monkeypatch):
    directory, args, topology = admission
    monkeypatch.setattr(lx2, "rank_cpu_receipt", lambda *args: receipt(0, "node-a"))
    failed = role(directory, "failed", [None, dict(status="failed", reason="affinity grant rejected"), None, None])
    with pytest.raises(ValueError, match="rank 1 failed admission: affinity grant rejected"):
        lx2.admit_rank(directory, failed, args, topology, 0, timeout=0)
    assert lx2.load_json(failed / "launch.json")["status"] == "failed"
    missing = role(directory, "missing", [None] * 4)
    with pytest.raises(ValueError, match=r"timed out waiting for PMIx rank receipts: \[1, 2, 3\]"):
        lx2.admit_rank(directory, missing, args, topology, 0, timeout=0)
    assert lx2.load_json(missing / "launch.json")["status"] == "failed"


def test_worker_rendezvous_releases_every_rank_after_all_receipts(admission, monkeypatch):
    directory, args, topology = admission
    state = role(directory, "baseline", [None] * 4)
    entered, release = Event(), Event()
    rows = [receipt(rank, "node-a" if rank < 2 else "node-b") for rank in range(4)]

    def local_receipt(_directory, _args, _topology, rank):
        if rank == 3:
            entered.set()
            assert release.wait(3)
        return rows[rank]

    monkeypatch.setattr(lx2, "rank_cpu_receipt", local_receipt)
    with ThreadPoolExecutor(max_workers=4) as executor:
        arrivals = [executor.submit(lx2.admit_rank, directory, state, args, topology, rank, 3) for rank in range(4)]
        try:
            assert entered.wait(3)
            assert not (directory / "placements.json").exists()
            assert not any(arrival.done() for arrival in arrivals)
        finally:
            release.set()
        assert [arrival.result() for arrival in arrivals] == rows


def test_rank_receipt_checks_live_boot_slot_and_affinity(admission, monkeypatch):
    directory, args, topology = admission
    boot = directory / "live-boot"
    boot.write_text("boot-node-b\n")
    monkeypatch.setattr(lx2, "BOOT_ID", boot)
    monkeypatch.setattr(lx2.socket, "gethostname", lambda: "node-b.cluster")
    for key in ("OMPI_COMM_WORLD_LOCAL_RANK", "MPI_LOCALRANKID", "LOCAL_RANK"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("PMIX_LOCAL_RANK", "1")
    requested = []
    monkeypatch.setattr(lx2.os, "sched_setaffinity", lambda _pid, cpus: requested.append(cpus))
    monkeypatch.setattr(lx2.os, "sched_getaffinity", lambda _pid: set(requested[-1]))
    assert lx2.rank_cpu_receipt(directory, args, topology, 1) == receipt(1, "node-b")
    assert requested == [[5, 6, 7], [6, 7]]
    monkeypatch.delenv("PMIX_LOCAL_RANK")
    assert lx2.rank_cpu_receipt(directory, args, topology, 1)["local_ranks"] == {}
    monkeypatch.setenv("PMIX_LOCAL_RANK", "0")
    with pytest.raises(ValueError, match="local rank .* differs from expected slot 1"):
        lx2.rank_cpu_receipt(directory, args, topology, 1)
    boot.write_text("rebooted\n")
    with pytest.raises(ValueError, match="boot identity does not match"):
        lx2.rank_cpu_receipt(directory, args, topology, 1)
