# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""BF16 single-packed B rows use ZA, without changing other skinny routes.

The matched C++ source registration already consumes native SME-packed B in
its spatial ZA family. This is only a dispatch correction, not implicit A
packing, a threshold change, or a change to the PackedAB tiny/MMLA ladder.
"""


import pytest
from sme_single_packed_test_utils import check_native_row_cases as _run_native_row_cases
from sme_single_packed_test_utils import packed_row_capacity as _packed_count
from vecops._arm_vector_state import VectorState

_ROW_GATE = "/* single-packed B row uses ZA spatial lanes */"


@pytest.mark.parametrize("svl", (16, 32, 64, 256))
def test_row_fixture_capacity_uses_runtime_svl_and_multiple_spatial_panels(svl):
  count = _packed_count(machine="aarch64", vector_state=VectorState(16, svl))
  panel = svl // 2
  assert count == ((65 + panel - 1) // panel) * panel * 258
  assert count >= 65 * 257


def test_row_fixture_x86_geometry_and_unavailable_sme_are_explicit():
  assert _packed_count(machine="x86_64", vector_state=VectorState(None, None)) == 80 * 288
  with pytest.raises(pytest.skip.Exception, match="valid current SME vector length"):
    _packed_count(machine="aarch64", vector_state=VectorState(16, None))


@pytest.mark.parametrize("dtype", ("bfloat16", "float16"))
def test_native_single_packed_b_row_strict_fusion_prior_alias_and_tails(dtype, tmp_path):
  _run_native_row_cases(dtype, tmp_path, options={"cpu_matmul_pipeline": "off", "cpu_matmul_fusion": "always"})
