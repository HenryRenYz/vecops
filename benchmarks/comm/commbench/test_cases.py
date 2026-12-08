# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Backend-free checks for workload and exact NUMA contracts."""

from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

from .cases import CASE_SCHEMA, OPERATIONS, Case, Compute, load_cases
from .matrix import TIERS, catalog, select_cases, suite_topologies
from .placement import PLACEMENTS_SCHEMA, expand_topology, load_placements, parse_topology
from .reference import expected_values, input_shards, output_shards, pattern


class CasesTest(unittest.TestCase):
    def test_exact_topology_expansion_and_identities(self):
        self.assertEqual(str(parse_topology("1x16r")), "16r")
        self.assertEqual(str(parse_topology("2x{0,1,2,3}")), "2x4r")
        sparse = parse_topology("2x{0, 4, 8, 12}")
        self.assertEqual(str(sparse), "2x{0,4,8,12}")
        self.assertEqual(sparse.id, "2xnuma-0-4-8-12")
        self.assertEqual(sparse.world_size, 8)
        self.assertEqual([(r.rank, r.node, r.numa) for r in expand_topology(sparse)], [
            (0, 0, 0), (1, 0, 4), (2, 0, 8), (3, 0, 12),
            (4, 1, 0), (5, 1, 4), (6, 1, 8), (7, 1, 12),
        ])
        self.assertEqual(parse_topology("2x4r").numas, (0, 1, 2, 3))
        for invalid in ("", "0r", "0x1r", "2 x 4", "{0,0}", "2x{4,0}", "{-1,0}", "{}"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                parse_topology(invalid)

    def test_lx2_matrix_and_1r_local(self):
        lx2 = suite_topologies(profile="lx2")
        self.assertEqual(len(lx2), 61)
        self.assertEqual(sum(topology.nodes > 1 for topology in lx2), 40)
        self.assertEqual(max(topology.world_size for topology in lx2), 256)
        self.assertEqual(suite_topologies(), (parse_topology("1r"),))
        covered = catalog("smoke", profile="lx2")
        for topology in lx2:
            rows = [c for c in covered if c.topology == str(topology) and c.id.startswith("gather-small.")]
            self.assertEqual({(c.input_contiguity, c.output_contiguity) for c in rows}, {
                ("contiguous", "contiguous"), ("contiguous", "strided"),
                ("strided", "contiguous"), ("strided", "strided"),
            })

    def test_inventory_uses_physical_mapping_and_host_order(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "placements.json"
            doc = {"schema": PLACEMENTS_SCHEMA, "nodes": [
                {"host": "first", "numas": {"0": {"socket": 9, "die": 2}, "4": {"socket": 1, "die": 7}}},
                {"host": "second", "numas": {"0": {"socket": 4, "die": 3}, "4": {"socket": 4, "die": 1}}},
            ]}
            path.write_text(json.dumps(doc), encoding="utf-8")
            case, = select_cases(topology="2x{0,4}", names="gather-small.*.graph.cs", placements=path)
            self.assertEqual([(r.expected_host, r.socket, r.die, r.numa) for r in case.ranks], [
                ("first", 9, 2, 0), ("first", 1, 7, 4),
                ("second", 4, 3, 0), ("second", 4, 1, 4),
            ])
            with self.assertRaisesRegex(ValueError, "absent NUMA"):
                expand_topology(parse_topology("2x2r"), load_placements(path))
            doc["nodes"][1]["host"] = "first"
            path.write_text(json.dumps(doc), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                load_placements(path)

    def test_catalog_unique_and_round_trips(self):
        cases = catalog(topology=["1r", "2x4r", "2x8r"])
        self.assertEqual(len(cases), len({case.id for case in cases}))
        self.assertEqual({case.operation for case in cases}, OPERATIONS)
        self.assertEqual({case.world_size for case in cases}, {1, 8, 16})
        self.assertTrue(all(catalog(tier, topology="2x4r") for tier in TIERS))
        for case in cases:
            with self.subTest(case=case.id):
                self.assertEqual(Case.from_dict(json.loads(json.dumps(case.to_dict()))), case)

    def test_resolved_manifest_rows_are_explicit(self):
        cases = select_cases(topology="2x4r", names=(
            "row-gather-768.*.graph.cc", "row-gather-768.*.eager_sync.cc",
        ))
        self.assertEqual([case.id for case in cases], [
            "row-gather-768.2x4r.graph.cc", "row-gather-768.2x4r.eager_sync.cc",
        ])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cases.json"
            descriptor = {"schema": CASE_SCHEMA, "cases": [case.to_dict() for case in cases]}
            path.write_text(json.dumps(descriptor), encoding="utf-8")
            self.assertEqual(load_cases(path), cases)
            self.assertEqual(select_cases(manifest=path, names=(cases[0].id,)), (cases[0],))
            descriptor["cases"].append(cases[0].to_dict())
            path.write_text(json.dumps(descriptor), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unique"):
                load_cases(path)

    def test_historical_geometry_and_rank_order(self):
        for world, topology in ((8, "2x4r"), (16, "2x8r")):
            gather, = select_cases(topology=topology, names="row-gather-768.*.graph.cc")
            self.assertEqual((gather.shape, gather.axis, gather.shard_bytes, gather.world_size),
                             ((768 // world, 1, 4, 768), 0, 4 * 768 * 768 // world * 2, world))
            self.assertEqual([rank.numa for rank in gather.ranks[:world // 2]], list(range(world // 2)))
            exchange, = select_cases(topology=topology, names="channel-pair-exchange-2560.*.graph.cc")
            self.assertEqual((exchange.shard_bytes, exchange.graph_submission),
                             (50 * 1024**2 if world == 8 else 25 * 512 * 1024, "blocking"))
            large, = select_cases(topology=topology, names="channel-pair-exchange-4096.*.graph.cc")
            self.assertEqual(large.shard_bytes, (128 if world == 8 else 32) * 1024**2)
        self.assertFalse(select_cases(topology="16x16r", tier="workloads",
                                      names="expert-dispatch-skewed.*.graph_pipeline.cc")[0].not_applicable)

    def test_pool_cases_vary_storage_sides_independently(self):
        for topology in ("2r", "{0,4}", "{0,8}", "2x4r", "2x8r"):
            cases = select_cases(topology=topology, names="pool-gather-8m-*.*")
            self.assertEqual(len(cases), 8)
            self.assertEqual({(case.input_pool, case.output_pool) for case in cases}, {
                ("ddr", "ddr"), ("ddr", "hbm"), ("hbm", "ddr"), ("hbm", "hbm"),
            })
            self.assertEqual({(case.input_contiguity, case.output_contiguity) for case in cases},
                             {("contiguous", "contiguous")})
            self.assertEqual({case.shard_bytes for case in cases}, {8 * 1024**2})
            self.assertEqual({case.mode for case in cases}, {"eager_sync", "graph"})

    def test_applicability_is_separate_from_layout_dimension(self):
        scalar, = select_cases(topology="1r", names="allreduce-scalar.*.eager_sync.cc")
        self.assertEqual(scalar.elements, 1)
        self.assertIsNone(scalar.not_applicable)
        self.assertIn("scalar", replace(scalar, output_contiguity="strided").not_applicable)
        inplace, = select_cases(topology="1r", names="allreduce-inplace.*.eager_sync.cs")
        self.assertIn("in-place", inplace.not_applicable)
        self.assertIsNone(replace(inplace, input_contiguity="strided").not_applicable)
        tensor_list, = select_cases(topology="2x4r", names="gather-list.*.graph.ss")
        self.assertEqual((tensor_list.output_layout, tensor_list.output_contiguity), ("list", "strided"))
        self.assertIsNone(tensor_list.not_applicable)

    def test_explicit_pipelines_support_standard_graph_without_independent_compute(self):
        case, = select_cases(topology="2r", names="alltoall-small.*.graph.cc")
        for pipeline in ("pointwise", "pack", "round_trip"):
            graph = replace(case, pipeline=pipeline)
            with self.subTest(pipeline=pipeline):
                self.assertIsNone(graph.not_applicable)
                self.assertIn("pipeline", replace(graph, mode="eager_async").not_applicable)
                self.assertIn("pipeline", replace(graph, mode="eager_compute", compute=Compute()).not_applicable)
                overlap = replace(graph, mode="graph_overlap", graph_submission="async", compute=Compute())
                self.assertIn("pipeline", overlap.not_applicable)

    def test_invalid_contracts_are_refused(self):
        case, = select_cases(topology="2r", names="gather-small.*.eager_sync.cc")
        for values in (
            {"counts": (1, 2)}, {"shape": ()}, {"shape": (True,)}, {"axis": 2},
            {"root": 1}, {"queue_depth": 2}, {"mode": "eager_compute"},
            {"ranks": (case.ranks[1], case.ranks[0])},
            {"topology": "2x1r"},
        ):
            with self.subTest(values=values), self.assertRaises(ValueError):
                replace(case, **values)
        with self.assertRaisesRegex(ValueError, "no benchmark"):
            select_cases(names=("missing",))

    def test_reference_balances_ranks_and_sizes(self):
        for case in catalog(topology=["1r", "2r", "2x4r"]):
            sources, destinations = {}, {}
            for rank in range(case.world_size):
                for shard in input_shards(case, rank):
                    contributor, = shard.contributors
                    self.assertEqual(contributor[0], rank)
                    key = (contributor, shard.edge_index)
                    self.assertNotIn(key, sources)
                    sources[key] = shard.elements
                for shard in output_shards(case, rank):
                    for contributor in shard.contributors:
                        key = (contributor, shard.edge_index)
                        self.assertEqual(destinations.setdefault(key, shard.elements), shard.elements)
                        self.assertIn(contributor[1], (-1, rank))
            with self.subTest(case=case.id):
                self.assertEqual(sources, destinations)

    def test_directionality_and_rank_scaled_cases(self):
        gather, = select_cases(topology="2x4r", names="gatherv-directed.*.eager_sync.cc")
        self.assertEqual(gather.receivers, (0, 7))
        self.assertEqual(input_shards(gather, 1)[0].elements, 0)
        self.assertEqual(output_shards(gather, 1), ())
        self.assertEqual(len(output_shards(gather, 7)), 8)
        exchange, = select_cases(topology="2x4r", names="expert-dispatch-skewed.*.eager_sync.cc")
        self.assertNotEqual(tuple(s.elements for s in input_shards(exchange, 0)),
                            tuple(s.elements for s in output_shards(exchange, 0)))
        p2p, = select_cases(topology="2x4r", names="pipeline-multi-field.*.eager_async.cc")
        self.assertEqual([s.edge_index for s in input_shards(p2p, 0)], [0, 1, 2])
        self.assertEqual([s.edge_index for s in output_shards(p2p, 1)], [0, 1, 2])

    def test_reference_marks_logical_rank_index_and_iteration(self):
        case, = select_cases(topology="2r", names="alltoall-small.*.graph.cc")
        base = pattern(case, 0, 0, 0, 0)
        self.assertNotEqual(base, pattern(case, 0, 0, 1, 0))
        self.assertNotEqual(base, pattern(case, 0, 0, 0, 1))
        self.assertNotEqual(base, pattern(case, 1, 0, 0, 0))
        self.assertNotEqual(base, pattern(case, 0, 1, 0, 0))
        case, = select_cases(topology="2r", names="reduce-scatter-shards.*.eager_sync.cc")
        shard, = output_shards(case, 1)
        self.assertEqual(shard.contributors, ((0, 1), (1, 1)))
        self.assertEqual(expected_values(case, shard, 13, 2),
                         pattern(case, 0, 1, 13, 2) + pattern(case, 1, 1, 13, 2))


if __name__ == "__main__":
    unittest.main()
