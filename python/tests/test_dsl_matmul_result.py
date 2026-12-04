# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Rank-two matmul returns an accumulation-typed result with snapshot semantics."""

import numpy as np
import pytest
import vecops.language as T
from vecops.language._compiler.frontend.parser import lower
from vecops.language._debug.interpreter import Interpreter


@pytest.mark.parametrize("operation", [T.dot, T.matmul])
def test_matrix_product_rejects_tuple_operands_and_implicit_destination(operation):
  with pytest.raises((TypeError, SyntaxError), match="expects two matrix operands"):
    @T.template
    def kernel(
      A: T.Tensor((2, 2), dtype=T.float32),
      B: T.Tensor((2, 2), dtype=T.float32),
      Y: T.Tensor((2, 2), dtype=T.float32, access="output"),
    ):
      operation((A, B), Y)

    lower(kernel.ir)


@pytest.mark.parametrize(
  "dtype,acc_dtype", [("float32", "float32"), ("float64", "float64"), ("int8", "int32"), ("int16", "int64")]
)
def test_matmul_infers_accumulation_dtype_and_preserves_epilogue(dtype, acc_dtype):
  @T.template
  def kernel(
    A: T.Tensor((3, 3), dtype=dtype),
    B: T.Tensor((3, 3), dtype=dtype),
    Prior: T.Tensor((1, 3), dtype=acc_dtype),
    C: T.Tensor((3, 3), dtype=acc_dtype, access="output"),
  ):
    value = T.matmul(A, B, acc=T.load(Prior), implementation="vector")
    T.store(C, value * 2 + 1)

  a = (np.arange(9).reshape(3, 3) % 5 - 2).astype(dtype)
  b = (np.arange(9).reshape(3, 3) % 3 - 1).astype(dtype)
  prior = np.arange(3).reshape(1, 3).astype(acc_dtype)
  c = np.empty((3, 3), acc_dtype)
  program = lower(kernel.ir)
  Interpreter(program, {"A": a, "B": b, "Prior": prior, "C": c}).block(program.body)
  expected = (a.astype(np.int64) @ b.astype(np.int64) + prior) * 2 + 1
  np.testing.assert_array_equal(c, expected)


def test_native_rank_two_result_recomputes_and_preserves_aliases(tmp_path):
  from dsl_test_utils import make_compiler

  @T.template
  def kernel(
    A: T.Tensor((3, 7), (T.dynamic(), T.dynamic()), dtype=T.float32),
    B: T.Tensor((7, 5), (T.dynamic(), T.dynamic()), dtype=T.float32),
    C: T.Tensor((3, 5), (T.dynamic(), T.dynamic()), dtype=T.float32, access="output"),
  ):
    value = T.matmul(T.load(A) + 1, B, acc=T.load(C[:1, :]), implementation="vector")
    T.store(C, value * 2 + 1)

  compiled = T.compile(
    kernel, compiler=make_compiler(jobs=2, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build")
  )
  for alias in (None, "A", "B"):
    backing = np.arange(49, dtype=np.float32).reshape(7, 7) % 5 - 2
    c = backing[:3, :5]
    a = backing[:3, :] if alias == "A" else np.arange(21, dtype=np.float32).reshape(3, 7) % 3 - 1
    b = backing[:, :5] if alias == "B" else np.arange(35, dtype=np.float32).reshape(7, 5) % 5 - 2
    a, b, c = a[:, ::-1], b[::-1, ::-1], c[:, ::-1]
    for _ in range(2):
      expected = ((a.copy() + 1) @ b.copy() + c[:1, :].copy()) * 2 + 1
      compiled(a, b, c)
      np.testing.assert_array_equal(c, expected)
