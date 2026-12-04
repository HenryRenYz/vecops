# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Lane geometry keeps its logical domain across vector legalization."""

import numpy as np
import pytest
import vecops.language as T
from dsl_test_utils import make_compiler


@pytest.fixture(scope="module")
def compiler(tmp_path_factory):
  root = tmp_path_factory.mktemp("vec_geometry")
  return make_compiler(jobs=2, build_dir=root / "build", cache_dir=root / "cache")


def permutation_template(size):
  half = size // 2

  @T.template
  def kernel(
    A: T.Tensor((size,), dtype=T.int32),
    B: T.Tensor((size,), dtype=T.int32),
    E: T.Tensor((half,), dtype=T.int32, access="output"),
    O: T.Tensor((half,), dtype=T.int32, access="output"),
    C: T.Tensor((size,), dtype=T.int32, access="output"),
    D: T.Tensor((size,), dtype=T.int32, access="output"),
    H: T.Tensor((size,), dtype=T.int32, access="output"),
    I: T.Tensor((size,), dtype=T.int32, access="output"),
  ):
    a = T.load(A)
    b = T.load(B)
    T.store(E, T.even(a))
    T.store(O, T.odd(a))
    T.store(C, T.concat_even(a, b))
    T.store(D, T.concat_odd(a, b))
    T.store(H, T.interleave_even(a, b))
    T.store(I, T.interleave_odd(a, b))

  return kernel


@pytest.mark.parametrize("target", ["AVX512", "SVE"])
def test_permutation_complete_register_codegen(target):
  source = T.lower(permutation_template(4), target=target).artifact.source
  kernel = source.split("void __kernel__(", 1)[1]
  for name in ("even", "odd", "concat_even", "concat_odd", "interleave_even", "interleave_odd"):
    assert f"vecops::vec::{name}(" in kernel


@pytest.mark.parametrize("size", [4, 96])
def test_permutation_complete_and_virtual_extents(compiler, size):
  kernel = T.compile(permutation_template(size), compiler=compiler)
  a = np.arange(size, dtype=np.int32)
  b = -a - 100
  expected = [
    a[::2],
    a[1::2],
    np.concatenate((a[::2], b[::2])),
    np.concatenate((a[1::2], b[1::2])),
    np.stack((a[::2], b[::2]), axis=-1).ravel(),
    np.stack((a[1::2], b[1::2]), axis=-1).ravel(),
  ]
  output = [np.empty_like(x) for x in expected]
  kernel(a, b, *output)
  for observed, reference in zip(output, expected):
    np.testing.assert_array_equal(observed, reference)


def mask_template(size):
  @T.template
  def kernel(
    A: T.Tensor((size,), dtype=T.int32), B: T.Tensor((size,), dtype=T.bool_, access="output"), index: int
  ):
    predicate = T.load(A, vector=T.Vector(T.int32, N=size)) > 0
    reversed_halves = T.concat(T.upper_half(predicate), T.lower_half(predicate))
    T.store(B, T.set(reversed_halves, index, True))

  return kernel


@pytest.mark.parametrize("size", [4, 37 * 2])
def test_mask_halves_and_dynamic_set(compiler, size):
  kernel = T.compile(mask_template(size), compiler=compiler)
  a = np.arange(size, dtype=np.int32) % 3 - 1
  b = np.empty(size, dtype=np.bool_)
  for index in (0, size // 2, size - 1):
    kernel(a, b, index)
    expected = np.roll(a > 0, size // 2)
    expected[index] = True
    np.testing.assert_array_equal(b, expected)
  with pytest.raises(Exception, match="set index out of bounds"):
    kernel(a, b, size)


def test_dynamic_local_shuffle_zero_tail_and_arbitrary_slice(compiler):
  @T.template
  def kernel(
    A: T.Tensor((19,), dtype=T.int32),
    Ind: T.Tensor((19,), dtype=T.int32),
    B: T.Tensor((19,), dtype=T.int32, access="output"),
    S: T.Tensor((15,), dtype=T.int32, access="output"),
  ):
    value = T.local_shuf(T.load(A), T.load(Ind))
    T.store(B, value)
    T.store(S, value[1:16])

  compiled = T.compile(kernel, compiler=compiler)
  assert "vecops::vec::local_shuf(" in compiled.generated_source
  a = 1 + np.arange(19, dtype=np.int32)
  order = 3 - np.arange(19, dtype=np.int32) % 4
  b = np.empty_like(a)
  s = np.empty(15, dtype=np.int32)
  compiled(a, order, b, s)
  expected = np.pad(a, (0, 1)).reshape(-1, 4)[:, ::-1].ravel()[:19]
  np.testing.assert_array_equal(b, expected)
  np.testing.assert_array_equal(s, expected[1:16])
  inplace = a.copy()
  compiled(inplace, order, inplace, s)
  np.testing.assert_array_equal(inplace, expected)
  np.testing.assert_array_equal(s, expected[1:16])
  order[-1] = 4
  with pytest.raises(Exception, match="local_shuf index out of range"):
    compiled(a, order, b, s)


@pytest.mark.parametrize("dtype", ["int8", "int32", "float32"])
def test_iota_uses_global_ordinals_after_chunk_boundaries(compiler, dtype):
  @T.template
  def kernel(B: T.Tensor((129,), dtype=dtype, access="output")):
    value = T.iota(T.Vector(dtype, N=129), start=11, step=-3)
    T.store(B, value)

  result = np.empty(129, dtype=dtype)
  T.compile(kernel, compiler=compiler)(result)
  expected = (11 - 3 * np.arange(129, dtype=np.int64)).astype(dtype)
  np.testing.assert_array_equal(result, expected)


def test_mwhile_bounds_do_not_overflow(compiler):
  @T.template
  def kernel(
    Lt: T.Tensor((71,), dtype=T.bool_, access="output"),
    Le: T.Tensor((71,), dtype=T.bool_, access="output"),
    Ge: T.Tensor((71,), dtype=T.bool_, access="output"),
    Gt: T.Tensor((71,), dtype=T.bool_, access="output"),
    start: int,
    limit: int,
  ):
    tag = T.Vector(T.int32, N=71)
    T.store(Lt, T.mwhilelt(tag, start, limit))
    T.store(Le, T.mwhilele(tag, start, limit))
    T.store(Ge, T.mwhilege(tag, start, limit))
    T.store(Gt, T.mwhilegt(tag, start, limit))

  compiled = T.compile(kernel, compiler=compiler)
  result = [np.empty(71, dtype=np.bool_) for _ in range(4)]
  low, high = -(1 << 63), (1 << 63) - 1
  for start, limit in ((high - 2, high), (low, high), (high, low), (-33, 0)):
    compiled(*result, start, limit)
    expected = [[cmp(start + i, limit) for i in range(71)] for cmp in (
      lambda a, b: a < b, lambda a, b: a <= b, lambda a, b: a >= b, lambda a, b: a > b,
    )]
    for observed, reference in zip(result, expected):
      np.testing.assert_array_equal(observed, reference)


def test_runtime_local_shuffle_pattern_lowering():
  @T.template
  def kernel(
    A: T.Tensor((12,), dtype=T.float32), B: T.Tensor((12,), dtype=T.float32, access="output"), first: int
  ):
    T.store(B, T.local_shuf(T.load(A), (first, 1, 2, 3)))

  for target in ("AVX512", "SVE"):
    body = T.lower(kernel, target=target).artifact.source.split("void __kernel__(", 1)[1]
    assert "local_shuf index out of range" in body
    assert "vecops::vec::local_shuf(" in body
    assert "opt::LaneOrder" not in body


def test_floating_iota_reference_keeps_fractional_steps():
  @T.template
  def kernel(B: T.Tensor((71,), dtype=T.float32, access="output")):
    T.store(B, T.iota(T.Vector(T.float32, N=71), 0.3, -0.1))

  compiled = T.compile(kernel)
  output = np.empty(71, dtype=np.float32)
  compiled.interpret(output)
  expected = (np.arange(71, dtype=np.float64) * np.float32(-0.1) + np.float32(0.3)).astype(np.float32)
  np.testing.assert_array_equal(output, expected)


def test_scalar_mask_fill_reference_and_lowering():
  @T.template
  def kernel(B: T.Tensor((71,), dtype=T.bool_, access="output"), active: bool):
    tag = T.Vector(T.uint16, N=71)
    T.store(B, T.mfill(tag, active) & T.mtrue(tag) | T.mfalse(tag))

  compiled = T.compile(kernel)
  output = np.empty(71, dtype=np.bool_)
  for active in (False, True):
    compiled.interpret(output, active)
    np.testing.assert_array_equal(output, np.full(71, active))
  for target in ("AVX512", "SVE"):
    body = T.lower(kernel, target=target).artifact.source.split("void __kernel__(", 1)[1]
    assert "vecops::vec::mfill(" in body
