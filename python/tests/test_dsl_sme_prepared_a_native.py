# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Native full-K SME reuse against an independent exact integer oracle."""

import platform

import numpy as np
import pytest
import vecops.language as T
from dsl_test_utils import make_compiler
from sme_matmul_test_utils import prepared_inputs as _arguments
from vecops._arm_vector_state import get_vector_state
from vecops.language._library.matrix_recipe import _whole_k_matrix
from vecops.language._library.sme_matmul import dot_into, prepare_a, prepare_b

pytestmark = pytest.mark.skipif(
  platform.machine().lower() not in {"aarch64", "arm64"} or get_vector_state().sme_bytes is None,
  reason="native prepared-A acceptance requires SME",
)


@T.func
def _epilogue(value, row, column):
  return value * 2 + 1


def _template(a_dtype, b_dtype, acc_dtype):
  a_dtype, b_dtype, acc_dtype = map(T.DType, (a_dtype, b_dtype, acc_dtype))
  m, n, k = (T.dynamic(lower=0) for _ in range(3))

  @T.template
  def kernel(
    A: T.Tensor((m, k), (T.dynamic(), T.dynamic()), acc_dtype),
    B: T.Tensor((k, n), (T.dynamic(), T.dynamic()), acc_dtype),
    Prior: T.Tensor((1, n), (T.dynamic(), T.dynamic()), acc_dtype),
    C: T.Tensor((m, n), (T.dynamic(), T.dynamic()), acc_dtype, access="output"),
  ):
    # Both conversion DAGs must be packed, never replaced by raw layout reads.
    a = T.cast(T.load(A) * 2 + 1, a_dtype)
    b = T.cast(T.load(B) - 1, b_dtype)
    _whole_k_matrix((a, b), C, dot_into, prepare_a, prepare_b, 33,
                    acc=T.load(Prior), acc_dtype=acc_dtype, epilogue=_epilogue, raw_a=None, raw_b=None)

  return kernel


@pytest.fixture(scope="module", params=[("bfloat16", "bfloat16", "float32"), ("uint8", "int8", "int32")])
def full_k_kernel(request, tmp_path_factory):
  family = request.param
  root = tmp_path_factory.mktemp("sme-prepared-a-" + family[0])
  compiled = T.compile(_template(*family), compiler=make_compiler(
    jobs=2, cache_dir=root / "cache", build_dir=root / "build"))
  return compiled, family


def test_native_full_k_multiple_m_tiles_n_tail_conversion_alias_and_zero_k(full_k_kernel):
  compiled, family = full_k_kernel
  reduction = 4097 if family[0] == "bfloat16" else 65
  for m, n, k, reverse, alias in (
    (65, 71, reduction, False, None),
    (65, 71, reduction, True, None),
    (65, 71, reduction, True, "A"),
    (65, 71, reduction, True, "B"),
    (65, 71, 0, True, "A"),
    (65, 71, 0, True, "B"),
  ):
    a, b, prior, c, expected, root, before, mask = _arguments(family, m, n, k, reverse, alias)
    compiled.operator.native(a, b, prior, c, **compiled._core.specialization_values)
    np.testing.assert_array_equal(c, expected, err_msg=f"{family} K={k} reverse={reverse} alias={alias}")
    np.testing.assert_array_equal(root[mask], before[mask])
