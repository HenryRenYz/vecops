# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Packing test templates, durable input views and independent layout oracle."""

from pathlib import Path

import numpy as np
import pytest
import vecops.language as T
from vecops.language._compiler.backends.cpu.backend import CPUBackend


def numpy_dtype(dtype):
  if dtype == "bfloat16":
    pytest.importorskip("ml_dtypes")
  return np.dtype(dtype)


def packed_reference(logical, panel, kp):
  s, k = logical.shape
  output = np.zeros(((s + panel - 1) // panel, (k + kp - 1) // kp, panel, kp), dtype=logical.dtype)
  for row in range(s):
    for column in range(k):
      output[row // panel, column // kp, row % panel, column % kp] = logical[row, column]
  return output.reshape(-1)


TRANSFORM_PIPELINES = ("convert", "affine", "rowstats", "params")


def transformed_pack_template(dtype, side, pipeline, parameter_dtype="float32", masked=False, reference=False):
  S, K, PS = (T.dynamic(lower=0) for _ in range(3))
  SS, KS = T.dynamic(), T.dynamic()
  shape, strides = ((S, K), (SS, KS)) if side == "A" else ((K, S), (KS, SS))
  row_shape = (S, 1) if side == "A" else (1, S)
  column_shape = (1, K) if side == "A" else (K, 1)

  if reference:
    Pipeline, SideB = T.Const(TRANSFORM_PIPELINES.index(pipeline)), T.Const(side == "B")
    Native = T.DType(dtype)

    @T.template(source=Path(__file__).with_name("dsl_sme_transformed_pack_reference.cpp"))
    def cpp(
      X: T.Tensor(shape, strides, T.float32),
      Mean: T.Tensor(row_shape, dtype=parameter_dtype),
      Rstd: T.Tensor(row_shape, dtype=T.float32),
      Weight: T.Tensor(column_shape, dtype=T.float32),
      Bias: T.Tensor(column_shape, dtype=T.float32),
      P: T.Tensor((PS,), dtype=dtype, access="output"),
    ):
      Pipeline, SideB, Native  # noqa: B018 -- C++ specialization captures

    return cpp

  @T.template
  def kernel(
    X: T.Tensor(shape, strides, T.float32),
    Mean: T.Tensor(row_shape, dtype=parameter_dtype),
    Rstd: T.Tensor(row_shape, dtype=T.float32),
    Weight: T.Tensor(column_shape, dtype=T.float32),
    Bias: T.Tensor(column_shape, dtype=T.float32),
    P: T.Tensor((PS,), dtype=dtype, access="output"),
  ):
    x = T.load(X)
    if masked:
      x = T.load(X, mask=x > 0, other=0.0)
    if pipeline == "affine":
      value = x * 0.5 + 7.0
    elif pipeline == "rowstats":
      value = (x - T.load(Mean, dtype=T.float32)) * T.load(Rstd) + 7.0
    elif pipeline == "params":
      normalized = (x - T.load(Mean, dtype=T.float32)) * T.load(Rstd)
      value = normalized * T.load(Weight) + T.load(Bias)
    else:
      value = x
    T.pack_into(value, P, dtype=dtype, side=side, format="sme")

  return kernel


def transform_inputs(spatial, k):
  rows = np.arange(spatial, dtype=np.float32).reshape(-1, 1)
  columns = np.arange(k, dtype=np.float32).reshape(1, -1)
  table = np.array(
    (-200, -128.75, -128, -7.5, -1.75, -0.0, 0, 0.25, 1.5, 7.75, 127, 127.75, 128, 255, 300),
    dtype=np.float32,
  )
  x = table[((rows * 3 + columns * 5) % len(table)).astype(np.int32)]
  mean = (rows % 3) - 1
  rstd = (rows % 2) + 1
  weight = ((columns % 2) + 1) * 0.5
  bias = (columns % 3) + 32
  return x, mean, rstd, weight, bias


def dense_matrix(values):
  """Honor exact annotation strides, including singleton and empty axes."""
  storage = np.empty(max(1, values.size), dtype=values.dtype)
  result = np.ndarray(
    values.shape,
    dtype=values.dtype,
    buffer=storage,
    strides=(values.shape[1] * values.dtype.itemsize, values.dtype.itemsize),
  )
  result[...] = values
  return result


def conditional_library_template(dtype="bfloat16", *, captured=False):
  M, N, K = (T.dynamic(lower=0) for _ in range(3))
  AS, AK, BKs, BS, CS, CN, DS, DN = (T.dynamic() for _ in range(8))

  @T.template
  def kernel(
    A: T.Tensor((M, K), (AS, AK), T.float32),
    B: T.Tensor((K, N), (BKs, BS), T.float32),
    C: T.Tensor((M, N), (CS, CN), T.float32, access="output"),
    D: T.Tensor((M, N), (DS, DN), T.float32),
  ):
    a = T.load(A)
    if captured:
      T.store(C, T.broadcast_to(T.expand_dims(T.reduce_add(a, axis=1), 1), (M, N)))
    left = T.cast(a * 0.5 + 0.125, dtype)
    right = T.cast(T.load(B), dtype)
    result = T.matmul(left, right, acc=T.load(D), BM=16, BN=4, BK=3, packing="AB")
    T.store(C, T.max(result * 0.5, 0.0))

  return kernel


def conditional_pack_template(dtype, side):
  S, K, PS = (T.dynamic(lower=0) for _ in range(3))
  SS, KS = T.dynamic(), T.dynamic()
  shape, strides = ((S, K), (SS, KS)) if side == "A" else ((K, S), (KS, SS))

  @T.template
  def kernel(
    X: T.Tensor(shape, strides, T.float32),
    Cached: T.Tensor(shape, strides, dtype),
    History: T.Tensor(shape, strides, T.float32),
    P: T.Tensor((PS,), dtype=dtype, access="output"),
    Probe: T.Tensor((1,), dtype=T.int32, access="output"),
    *,
    UseCache: bool = False,
    UseHistory: bool = False,
  ):
    if UseCache:
      T.pack_into(Cached, P, dtype=dtype, side=side, format="auto")
      T.store(Probe, 1)
    else:
      if UseHistory:
        T.pack_into(T.load(History) * 0.5 + 7.0, P, dtype=dtype, side=side, format="auto")
        T.store(Probe, 2)
      else:
        T.pack_into(T.load(X) * 0.5 + 7.0, P, dtype=dtype, side=side, format="auto")
        T.store(Probe, 3)

  return kernel


def conditional_pack_source(dtype, side):
  """Cross compilation uses the same source DSL as the native oracle."""
  return '#include "vecops/Kernel.h"\n' + CPUBackend().lower(conditional_pack_template(dtype, side).ir, (), target="SME").source


def mixed_spatial_pack_template(dtype, side):
  R, S, PS = (T.dynamic(lower=0) for _ in range(3))
  stride = (S, 1) if side == "A" else (1, R)

  @T.template
  def kernel(A: T.Tensor((R, S), stride, dtype), P: T.Tensor((PS,), dtype=dtype, access="output")):
    T.pack_into(A, P, side=side, format="auto")

  return kernel
