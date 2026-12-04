# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""BF16 min/max identities must include the full floating-point range."""

import numpy as np
import pytest
import vecops.language as T

from dsl_test_utils import make_compiler


def test_bf16_extreme_values_survive_masked_native_tail(tmp_path):
  bf16 = pytest.importorskip("ml_dtypes").bfloat16

  @T.template
  def extrema(
    values: T.Tensor((37,), dtype=T.bfloat16),
    mask: T.Tensor((37,), dtype=T.bool_),
    output: T.Tensor((2,), dtype=T.bfloat16, access="output"),
  ):
    x = T.load(values)
    active = T.load(mask)
    output[0] = T.reduce_min(x, mask=active)
    output[1] = T.reduce_max(x, mask=active)

  kernel = T.compile(
    extrema, compiler=make_compiler(cache_dir=tmp_path / "cache", build_dir=tmp_path / "build", output="quiet")
  )
  result = np.empty((2,), dtype=bf16)
  mask = np.arange(37) % 2 == 0
  for value in (np.inf, -np.inf):
    kernel(np.full((37,), value, dtype=bf16), mask, result)
    np.testing.assert_array_equal(result, np.full((2,), value, dtype=bf16))
  kernel(np.zeros((37,), dtype=bf16), np.zeros_like(mask), result)
  np.testing.assert_array_equal(result, np.asarray((np.inf, -np.inf), dtype=bf16))
