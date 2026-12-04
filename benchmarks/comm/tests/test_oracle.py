# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT

import copy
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
from commbench.oracle import solve, verify_schedule, verify_witness
from commbench.topology import load_topology


REPO = Path(__file__).resolve().parents[3]
LX = REPO / "docs/memory-resource-model/configs/920f-lx.toml"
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


def ranks(*node_counts):
    return tuple(RankPlacement(rank, node, 0, 0, numa)
                 for rank, (node, numa) in enumerate(
                     (node, numa) for node, count in enumerate(node_counts)
                     for numa in range(count)))


def p2p(edges, *counts):
    return Case("p2p", "p2p", ranks(*counts), transfers=tuple(edges), mode="eager_async")


def test_740_grid_unique_payload_and_explicit_four_ports():
    case, = select_cases(names="af3-740-grid")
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
