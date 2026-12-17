# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Whole BF16 packed-AB four-M-block columns reuse the native ZA family.

This is deliberately not a general PackedDot replacement: windows, ambiguous
packing roles, other dtypes, explicit vector requests and the existing tiny
ladder keep their previous dispatch. Runtime capacity follows SVL, not VL.
"""


import pytest
import vecops.language as T
from sme_packed_ab_test_utils import FUSED_MATRIX_OPTIONS as _OPTIONS
from sme_packed_ab_test_utils import check_native_column_cases as _run_native_column_cases
from sme_packed_ab_test_utils import packed_ab_column_template as _template
from sme_packed_ab_test_utils import packed_ab_geometry as _geometry
from sme_packed_ab_test_utils import packed_count as _count
from sme_packed_ab_test_utils import packing_metadata as _packing_metadata
from vecops._arm_vector_state import VectorState

_GATE = "/* packed AB four-M-block column uses ZA */"


@pytest.mark.parametrize("svl", (16, 32, 64, 256))
def test_capacity_and_four_block_boundary_proof_are_svl_relative(svl):
  lanes, panel, group = _geometry(machine="aarch64", state=VectorState(64, svl))
  assert (lanes, panel, group) == (svl // 4, svl // 2, 2)
  for m in (3 * lanes + 1, 4 * lanes):
    assert _count(m, 257, panel, group) == 4 * lanes * 258
    assert 3 * lanes < m <= 4 * lanes
  assert not 3 * lanes < 3 * lanes <= 4 * lanes
  assert not 3 * lanes < 4 * lanes + 1 <= 4 * lanes


def test_fixture_geometry_is_explicit_without_sme_and_metadata_plugin_cleans_up():
  with pytest.raises(pytest.skip.Exception, match="current SME SVL"):
    _geometry(machine="aarch64", state=VectorState(16, None))
  assert _geometry(machine="x86_64", state=VectorState(None, None)) == (16, 16, 32)
  with pytest.raises(RuntimeError, match="deliberate cleanup"), _packing_metadata(_template(), (), ()):
    raise RuntimeError("deliberate cleanup")
  assert "test-packed-ab-column-metadata" not in {entry.name for entry in T.passes.registered_passes()}


def test_native_whole_packed_ab_column_strict_boundaries_fusion_alias_and_split_k(tmp_path):
  _run_native_column_cases(tmp_path, options=_OPTIONS)
