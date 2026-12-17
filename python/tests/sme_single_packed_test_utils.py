# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Single packed-B matmul geometry and row execution contracts."""

import platform

import numpy as np
import pytest
import vecops
import vecops.language as T
from dsl_test_utils import make_compiler
from vecops._arm_vector_state import get_vector_state


def packed_b_template(
  dtype="bfloat16",
  *,
  shape=None,
  packing="B",
  format_="sme",
  transformed=False,
  level="dot",
  implementation="auto",
  epilogue=True,
):
  M, N, K = tuple(T.Const(v) for v in shape) if shape else tuple(T.dynamic(lower=0) for _ in range(3))
  PS = T.dynamic(lower=0)
  A0, A1, D0, D1, C0, C1 = (T.dynamic() for _ in range(6))
  memory = "float32" if transformed else dtype

  @T.template
  def kernel(
    A: T.Tensor((M, K), (A0, A1), memory),
    B: T.Tensor((K, N), (1, K), dtype),
    BP: T.Tensor((PS,), dtype=dtype),
    D: T.Tensor((M, N), (D0, D1), T.float32),
    C: T.Tensor((M, N), (C0, C1), T.float32, access="output"),
    Bias: T.Tensor((1, N), dtype=T.float32),
  ):
    a = T.cast(T.load(A) * 0.5 + 0.125, dtype) if transformed else T.load(A)
    if packing == "AB":
      a = T.pack(a, side="A", format=format_)
    b = T.packed_view(BP, (K, N), side="B", format=format_) if packing != "none" else T.load(B)
    value = (
      T.matmul(a, b, acc=T.load(D), packing="none", BK=3, implementation=implementation)
      if level == "blocked"
      else T.matmul(a, b, acc=T.load(D), packing="none", implementation=implementation)
      if level == "matmul"
      else T.dot(a, b, acc=T.load(D), implementation=implementation)
    )
    T.store(C, T.max((value + T.load(Bias)) * 0.5 + 0.125, 0) if epilogue else value)

  return kernel


def pack_b_template(dtype):
  K, N, PS = (T.dynamic(lower=0) for _ in range(3))

  @T.template
  def kernel(B: T.Tensor((K, N), (1, K), dtype), BP: T.Tensor((PS,), dtype=dtype, access="output")):
    T.pack_into(B, BP, side="B", format="auto")

  return kernel


def packed_row_capacity(*, machine=None, vector_state=None):
  """Capacity for N<=65/K<=257 with the actual public native pack geometry."""
  machine = (machine or platform.machine()).lower()
  if machine in {"aarch64", "arm64"}:
    svl = (vector_state or get_vector_state()).sme_bytes
    if svl is None:
      pytest.skip("single-packed-B row fixture requires a valid current SME vector length")
    panel, group = 2 * svl // 4, 2
  else:
    panel, group = 16, 32
  return ((65 + panel - 1) // panel) * panel * ((257 + group - 1) // group) * group


def strided_row(n, *, negative=False):
  backing = np.empty(max(1, 2 * n), dtype="float32")
  value = np.ndarray((1, n), dtype="float32", buffer=backing, strides=(2 * n * 4, 8))
  return value[:, ::-1] if negative else value


def check_native_row_cases(dtype, tmp_path, *, options):
  if dtype == "bfloat16":
    pytest.importorskip("ml_dtypes")
  compiler = make_compiler(jobs=4, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build")
  constant_shape = (1, 16 if dtype == "float16" else 64, 257)
  count = packed_row_capacity()
  pack = T.compile(pack_b_template(dtype), compiler=compiler, pass_options=options)
  kernels = {
    (dynamic, level): T.compile(
      packed_b_template(dtype, shape=None if dynamic else constant_shape, format_="auto", transformed=True, level=level),
      compiler=compiler,
      pass_options=options,
    )
    for dynamic in (False, True)
    for level in ("dot", "matmul", "blocked")
  }
  with vecops.collect_compile_requests() as collector:
    pack.operator(
      vecops.TensorMeta((257, 65), strides=(1, 257), dtype=dtype),
      vecops.TensorMeta((count,), dtype=dtype),
      **pack._core.specialization_values,
    )
    for (dynamic, _), kernel in kernels.items():
      n = 64 if dynamic else constant_shape[1]
      kernel.operator(
        vecops.TensorMeta((1, 257), strides=(519, 2), dtype="float32"),
        vecops.TensorMeta((257, n), strides=(1, 257), dtype=dtype),
        vecops.TensorMeta((count,), dtype=dtype),
        vecops.TensorMeta((1, n), strides=(2 * n, 2), dtype="float32"),
        vecops.TensorMeta((1, n), strides=(2 * n, 2), dtype="float32"),
        vecops.TensorMeta((1, n), dtype="float32"),
        **kernel._core.specialization_values,
      )
  assert len(collector.requests) == 7
  vecops.compile_batch(collector.requests, parallelism=4, execution_parallelism=1)
  rng = np.random.default_rng(441)
  for dynamic in (False, True):
    shapes = (
      (constant_shape,) if not dynamic else ((1, 0, 7), (1, 32, 0), (1, 16, 1), (1, 32, 5), (1, 64, 257), (1, 65, 9))
    )
    for m, n, k in shapes:
      b = np.ndarray(
        (k, n),
        dtype=dtype,
        buffer=np.empty(max(1, k * n), dtype=dtype),
        strides=(np.dtype(dtype).itemsize, k * np.dtype(dtype).itemsize),
      )
      b[:] = rng.integers(-3, 4, size=b.shape) / 8
      bp = np.empty(count, dtype=dtype)
      pack.operator.native(b, bp, **pack._core.specialization_values)
      for negative in (False, True):
        a = rng.integers(-4, 5, size=(m, 2 * k + 5)).astype("float32")
        a /= np.float32(16)
        a = a[:, : 2 * k : 2]
        if negative:
          a = a[:, ::-1]
        transformed = (a.copy() * np.float32(0.5) + np.float32(0.125)).astype(dtype).astype("float32")
        product = transformed @ b.astype("float32")
        for alias in (False, True):
          for level in ("dot", "matmul", "blocked"):
            d = strided_row(n, negative=negative)
            d[:] = rng.integers(-2, 3, size=d.shape) / 8
            c = d if alias else strided_row(n, negative=negative)
            bias = np.full((1, n), np.float32(0.125), dtype="float32")
            prior = d.copy()
            expected = np.maximum(((product + prior) + bias) * np.float32(0.5) + np.float32(0.125), 0)
            kernel = kernels[dynamic, level]
            kernel.operator.native(a, b, bp, d, c, bias, **kernel._core.specialization_values)
            np.testing.assert_array_equal(
              c, expected, err_msg=f"{dtype}/{level} {(m, n, k)} negative={negative} alias={alias}"
            )
