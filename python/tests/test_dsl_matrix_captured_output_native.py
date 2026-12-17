# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Native complete-capture output acceptance with the independent NumPy oracle."""

import platform

import numpy as np
import pytest
import vecops.language as T
from dsl_test_utils import make_compiler
from sme_matmul_test_utils import captured_output_template as template
from sme_matmul_test_utils import prepared_inputs as _arguments
from vecops._arm_vector_state import get_vector_state

pytestmark = pytest.mark.skipif(
  platform.machine().lower() not in {"aarch64", "arm64"} or get_vector_state().sme_bytes is None,
  reason="native complete-capture output acceptance requires SME",
)


@pytest.fixture(scope="module", params=[("bfloat16", "bfloat16", "float32"), ("uint8", "int8", "int32")])
def captured_kernel(request, tmp_path_factory):
  family = request.param
  root = tmp_path_factory.mktemp("sme-captured-output-" + family[0])
  compiled = T.compile(
    template(*family), compiler=make_compiler(jobs=2, cache_dir=root / "cache", build_dir=root / "build")
  )
  return compiled, family


def test_native_complete_capture_preserves_alias_seed_tail_and_zero_k(captured_kernel):
  compiled, family = captured_kernel
  reduction = 4097 if family[0] == "bfloat16" else 65
  for m, n, k, reverse, alias in (
    (65, 71, reduction, False, None),
    (65, 71, reduction, True, None),
    (65, 71, reduction, True, "A"),
    (65, 71, reduction, True, "B"),
    (17, 19, 0, False, None),
    (0, 19, 7, False, None),
    (17, 0, 7, False, None),
  ):
    a, b, prior, c, transformed_expected, root, before, mask = _arguments(family, m, n, k, reverse, alias)
    # The shared setup uses an exact independent integer oracle followed by
    # 2*x+1. This kernel has no epilogue: recover the exact pre-epilogue result.
    expected = ((transformed_expected.astype(np.int64) - 1) // 2).astype(c.dtype)
    if m == 0:
      prior = np.zeros((1, n), dtype=c.dtype)
    compiled(a, b, prior, c)
    np.testing.assert_array_equal(c, expected)
    np.testing.assert_array_equal(root[mask], before[mask])
