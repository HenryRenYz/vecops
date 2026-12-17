# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""SME dot templates and independent prepared-operand test data."""

import numpy as np
import vecops.language as T
from vecops.language._library.matrix_recipe import _whole_k_matrix
from vecops.language._library.sme_matmul import dot_into, prepare_a, prepare_b


def exact_block_template(dtype="bfloat16", output="float32", *, packed=True, column_major=False, pipeline="relu"):
  M, N, K, PSA, PSB = (T.dynamic(lower=0) for _ in range(5))
  acc = "float64" if dtype == "float64" else "int32" if dtype in {"int8", "uint8"} else "float32"
  strides = (1, M) if column_major else (N, 1)

  @T.template
  def kernel(
    A: T.Tensor((M, K), dtype=dtype),
    B: T.Tensor((K, N), (1, K), dtype),
    D: T.Tensor((M, N), strides, acc),
    C: T.Tensor((M, N), strides, output, access="output"),
    AP: T.Tensor((PSA,), dtype=dtype),
    BP: T.Tensor((PSB,), dtype=dtype),
  ):
    a = T.packed_view(AP, (M, K), side="A", format="sme") if packed else T.load(A)
    b = T.packed_view(BP, (K, N), side="B", format="sme") if packed else T.load(B)
    result = T.dot(a, b, acc=T.load(D), implementation="sme")
    if pipeline == "relu":
      result = T.max(result, 0)
    elif pipeline == "affine":
      result = result * 0.5 + 1
    T.store(C, result)

  return kernel


def captured_output_template(a_dtype, b_dtype, acc_dtype):
  a_dtype, b_dtype, acc_dtype = map(T.DType, (a_dtype, b_dtype, acc_dtype))
  m, n, k = (T.dynamic(lower=0) for _ in range(3))

  @T.template
  def kernel(
    A: T.Tensor((m, k), (T.dynamic(), T.dynamic()), acc_dtype),
    B: T.Tensor((k, n), (T.dynamic(), T.dynamic()), acc_dtype),
    Prior: T.Tensor((1, n), (T.dynamic(), T.dynamic()), acc_dtype),
    C: T.Tensor((m, n), (T.dynamic(), T.dynamic()), acc_dtype, access="output"),
  ):
    a = T.cast(T.load(A) * 2 + 1, a_dtype)
    b = T.cast(T.load(B) - 1, b_dtype)
    _whole_k_matrix(
      (a, b),
      C,
      dot_into,
      prepare_a,
      prepare_b,
      T.max(1, n),
      acc=T.load(Prior),
      acc_dtype=acc_dtype,
      epilogue=None,
      raw_a=None,
      raw_b=None,
    )

  return kernel


def prepared_inputs(family, m, n, k, reverse, alias):
  memory_dtype = np.dtype(family[2])
  rows = max(m, k) + 4 if alias == "B" else m + 4
  columns = 2 * max(n, k) + 7 if alias == "A" else 2 * n + 7
  # A/C share a root for alias A; B/C share one for alias B. Each source
  # gets fully initialized before the oracle snapshots the overlapped views.
  output_root = np.full((rows, columns), -111, dtype=memory_dtype)
  a_root = output_root if alias == "A" else np.full((m + 4, 2 * k + 7), -111, dtype=memory_dtype)
  b_root = output_root if alias == "B" else np.full((k + 4, 2 * n + 7), -111, dtype=memory_dtype)
  a = a_root[1:m + 1, 2:2 + 2 * k:2]
  b = b_root[1:k + 1, 2:2 + 2 * n:2]
  c = output_root[1:m + 1, 2:2 + 2 * n:2]
  if reverse:
    a, b, c = a[::-1, ::-1], b[::-1, ::-1], c[::-1, ::-1]
  a[:] = (np.arange(m * k).reshape(m, k) % 4) if family[0] == "uint8" else (np.arange(m * k).reshape(m, k) % 5 - 2)
  b[:] = np.arange(k * n).reshape(k, n) % 5 - 2
  prior = c[:1]
  prior[:] = np.arange(n) % 5
  # Small integers remain exactly representable after native narrowing,
  # products and every partial sum. This oracle uses no vecops packing/dot.
  left = a.copy().astype(np.int64) * 2 + 1
  right = b.copy().astype(np.int64) - 1
  expected = ((left @ right) + prior.copy().astype(np.int64)) * 2 + 1
  before = output_root.copy()
  mask = np.ones(output_root.shape, dtype=bool)
  mask[1:m + 1, 2:2 + 2 * n:2] = False
  return a, b, prior, c, expected.astype(memory_dtype), output_root, before, mask
