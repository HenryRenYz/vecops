# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Normalization geometry, affine values, and stable sigmoid boundaries."""

import numpy as np
import pytest
import vecops.language as T
from dsl_test_utils import make_compiler
from vecops.language._compiler.backends.cpu.backend import CPUBackend


@pytest.fixture(scope="module")
def compiler(tmp_path_factory):
  root = tmp_path_factory.mktemp("norm-values")
  return make_compiler(target="Native", jobs=4, cache_dir=root / "cache", build_dir=root / "build")


@pytest.mark.parametrize("dtype", ("float32", "float64"))
def test_sigmoid_and_silu_match_af3_precision_and_special_values(compiler, dtype):
  @T.template
  def kernel(A: T.Tensor((13,), dtype=dtype), R: T.Tensor((13,), dtype=dtype, access="output"),
             S: T.Tensor((13,), dtype=dtype, access="output"),
             G: T.Tensor((13,), dtype=dtype, access="output")):
    x = T.load(A)
    exponent = T.exp_neg(-T.abs(x), accuracy="fast")
    positive = 1.0 / (1.0 + exponent)
    T.store(R, T.where(x >= 0, positive, exponent * positive))
    T.store(S, T.library.sigmoid(x))
    T.store(G, T.library.silu(x))

  least = np.nextafter(np.dtype(dtype).type(0), np.dtype(dtype).type(1))
  x = np.array([-np.inf, -100, -90, -80, -5, -least, -0.0, 0.0, least, 5, 100, np.inf, np.nan], dtype=dtype)
  expected, sigmoid, silu = (np.empty_like(x) for _ in range(3))
  T.compile(kernel, compiler=compiler)(x, expected, sigmoid, silu)
  np.testing.assert_array_equal(sigmoid, expected)
  np.testing.assert_array_equal(sigmoid[[0, 6, 7, 11]], [0.0, 0.5, 0.5, 1.0])
  assert not np.signbit(sigmoid[0]) and np.isnan(sigmoid[-1])
  assert np.signbit(silu[6]) and not np.signbit(silu[7])
  assert np.isnan(silu[0]) and np.isposinf(silu[11]) and np.isnan(silu[12])
  with np.errstate(invalid="ignore"):
    np.testing.assert_array_equal(silu, x * expected)


@pytest.mark.parametrize("variance", ("centered", "moments"))
def test_rank_three_axis_and_affine_use_the_requested_compute_dtype(compiler, variance):
  shape = (3, 5, 7)

  @T.template
  def kernel(A: T.Tensor(shape, strides=(35, -7, 1), dtype=T.float32),
             S: T.Tensor((5,), dtype=T.float64), Y: T.Tensor(shape, dtype=T.float64, access="output")):
    T.store(Y, T.library.layernorm(A, axis=-2, scale=S, bias=0.25, compute_dtype=T.float64, variance=variance))

  x = (np.arange(105, dtype=np.float32).reshape(shape) / 15)[:, ::-1, :]
  scale = np.array([1.0, -2.0, 3.0, -0.5, 1.25], dtype=np.float64)
  actual = np.empty(shape, dtype=np.float64)
  T.compile(kernel, compiler=compiler)(x, scale, actual)
  wide = x.astype(np.float64)
  mean = wide.mean(axis=1, keepdims=True)
  centered = wide - mean
  expected = centered / np.sqrt((centered * centered).mean(axis=1, keepdims=True) + 1e-5)
  expected = expected * scale[None, :, None] + 0.25
  np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_cropped_two_dimensional_layernorm_streams_into_worker_storage(compiler):
  @T.template
  def kernel(A: T.Tensor((21, 9), dtype=T.float32), S: T.Tensor((6, 9), dtype=T.float32),
             Y: T.Tensor((21, 9), dtype=T.float32, access="output")):
    for tile in T.grid(T.ceildiv(21, 4)):
      scratch = T.alloc((4, 9), dtype=T.float32)
      start = tile * 4
      end = T.min(start + 4, 21)
      source = T.load(A[start:end, :])
      T.store(scratch[:end - start, :], T.library.layernorm(source, scale=S[tile, :]))
      T.copy(scratch[:end - start, :], Y[start:end, :])

  artifact = CPUBackend().lower(kernel.ir, ())
  assert any(note.startswith("row-map streaming:") for note in artifact.kernel.diagnostics)
  a = np.random.default_rng(19).standard_normal((21, 9)).astype(np.float32)
  s = np.linspace(1.0, 2.0, 54, dtype=np.float32).reshape(6, 9)
  out = np.empty_like(a)
  T.compile(kernel, compiler=compiler)(a, s, out)
  centered = a - a.mean(axis=1, keepdims=True)
  expected = centered / np.sqrt((centered * centered).mean(axis=1, keepdims=True) + 1e-5) * s[np.arange(21) // 4]
  np.testing.assert_allclose(out, expected, rtol=3e-6, atol=3e-6)
