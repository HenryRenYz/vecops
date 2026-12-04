# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Backend-free regression checks for the benchmark interchange format."""

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from .cases import CASE_SCHEMA, OPERATIONS, Case, RankPlacement, load_cases
from .matrix import TIERS, catalog, select_cases
from .reference import expected_values, input_shards, output_shards, pattern


def get(id):
    return select_cases(names=(id,))[0]


class CasesTest(unittest.TestCase):
    def test_catalog_unique_and_round_trips(self):
        cases = catalog()
        self.assertEqual(len(cases), len({case.id for case in cases}))
        self.assertEqual({case.operation for case in cases}, OPERATIONS)
        self.assertEqual({case.world_size for case in cases}, {1, 2, 4, 6, 8, 16})
        self.assertTrue(all(catalog(tier) for tier in TIERS))
        for case in cases:
            with self.subTest(case=case.id):
                self.assertEqual(Case.from_dict(json.loads(json.dumps(case.to_dict()))), case)

    def test_cli_manifest_rows_are_explicit(self):
        cases = select_cases(names=("af3-740-grid", "af3-740-grid-*"))
        self.assertEqual([case.id for case in cases], [
            "af3-740-grid", "af3-740-grid-graph", "af3-740-grid-eager",
        ])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cases.json"
            descriptor = {"schema": CASE_SCHEMA, "cases": [case.to_dict() for case in cases]}
            path.write_text(json.dumps(descriptor), encoding="utf-8")
            self.assertEqual(load_cases(path), cases)
            self.assertEqual(select_cases(manifest=path, names=("af3-740-grid-graph",)), (cases[1],))
            descriptor["cases"].append(cases[0].to_dict())
            path.write_text(json.dumps(descriptor), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unique"):
                load_cases(path)
        with self.assertRaisesRegex(ValueError, "no benchmark"):
            select_cases(names=("missing",))

    def test_af3_geometry_and_roster(self):
        grid = get("af3-740-grid")
        self.assertEqual((grid.shape, grid.axis, grid.shard_bytes, grid.world_size),
                         ((48, 1, 4, 768), 0, 294912, 16))
        self.assertEqual([rank.numa for rank in grid.ranks[:8]], [0, 8, 2, 10, 4, 12, 6, 14])
        self.assertEqual(get("af3-t1044-triangle-front").shard_bytes, 13107200)
        dmd = get("af3-dmd-triangle-front")
        self.assertEqual((dmd.shard_bytes, dmd.world_size), (134217728, 8))

    def test_invalid_contracts_are_refused(self):
        case = get("allgather-2r-eager")
        for values in (
            {"counts": (1, 2)},
            {"shape": ()},
            {"shape": (True,)},
            {"axis": 2},
            {"ownership": "inplace"},
            {"input_layout": "transposed"},
            {"root": 1},
            {"queue_depth": 2},
            {"mode": "eager_compute"},
            {"ranks": (case.ranks[0], RankPlacement(1, 0, 1, 0, case.ranks[0].numa))},
        ):
            with self.subTest(values=values), self.assertRaises(ValueError):
                replace(case, **values)
        directed = get("directed-gather-4r")
        with self.assertRaisesRegex(ValueError, "distinct"):
            replace(directed, receivers=(1, 1))
        p2p = get("p2p-one-way-2r")
        with self.assertRaisesRegex(ValueError, "outside"):
            replace(p2p, transfers=((0, 2, 9),))
        with self.assertRaisesRegex(ValueError, "duplicated"):
            replace(p2p, transfers=((0, 1, 3), (0, 1, 4)))

    def test_reference_for_every_case_balances_ranks_and_sizes(self):
        for case in catalog():
            sources = {}
            destinations = {}
            for rank in range(case.world_size):
                for shard in input_shards(case, rank):
                    self.assertEqual(len(shard.contributors), 1)
                    self.assertEqual(shard.contributors[0][0], rank)
                    self.assertNotIn(shard.contributors[0], sources)
                    sources[shard.contributors[0]] = shard.elements
                for shard in output_shards(case, rank):
                    for contributor in shard.contributors:
                        self.assertEqual(destinations.setdefault(contributor, shard.elements), shard.elements)
                        self.assertIn(contributor[1], (-1, rank))
            with self.subTest(case=case.id):
                self.assertEqual(sources, destinations)

    def test_asymmetric_and_directed_semantics(self):
        case = get("alltoallv-asymmetric")
        self.assertEqual([shard.elements for shard in input_shards(case, 2)], [5, 0, 0, 16])
        self.assertEqual([shard.elements for shard in output_shards(case, 2)], [1, 0, 0, 0])
        case = get("directed-gather-4r")
        self.assertEqual(input_shards(case, 1)[0].elements, 0)
        self.assertEqual(output_shards(case, 0), ())
        self.assertEqual([shard.elements for shard in output_shards(case, 1)], [19, 0, 1024, 27])

    def test_reference_marks_logical_rank_index_and_iteration(self):
        case = get("alltoall-2r-graph")
        base = pattern(case, 0, 0, 0, 0)
        self.assertNotEqual(base, pattern(case, 0, 0, 1, 0))
        self.assertNotEqual(base, pattern(case, 0, 0, 0, 1))
        self.assertNotEqual(base, pattern(case, 1, 0, 0, 0))
        self.assertNotEqual(base, pattern(case, 0, 1, 0, 0))
        case = get("reducescatter-2r")
        shard = output_shards(case, 1)[0]
        self.assertEqual(shard.contributors, ((0, 1), (1, 1)))
        self.assertEqual(expected_values(case, shard, 13, 2),
                         pattern(case, 0, 1, 13, 2) + pattern(case, 1, 1, 13, 2))


if __name__ == "__main__":
    unittest.main()
