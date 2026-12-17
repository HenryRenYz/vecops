# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Executable numerical and storage boundaries of source-level DSL helpers."""

import numpy as np
import pytest

import vecops.language as T


def test_keepdim_uses_the_selected_axis_on_square_input(compiler):
  @T.template
  def kernel(A: T.Tensor((3, 3), dtype=T.float32), B: T.Tensor((3, 3), dtype=T.float32, access="output"),
             Total: T.Tensor((1, 1), dtype=T.float32, access="output")):
    value = T.load(A)
    T.store(B, value / T.reduce_add(value, axis=-1, keepdim=True))
    T.store(Total, T.reduce(value, axis=None, keepdim=True))

  source = np.arange(1, 10, dtype=np.float32).reshape(3, 3)
  result, total = np.empty_like(source), np.empty((1, 1), np.float32)
  T.compile(kernel, compiler=compiler)(source, result, total)
  np.testing.assert_array_equal(result, source / source.sum(axis=1, keepdims=True))
  np.testing.assert_array_equal(total, source.sum(keepdims=True))


def test_keepdim_retains_empty_axis_identity_and_rejects_scan(compiler):
  @T.template
  def kernel(A: T.Tensor((3, 0), dtype=T.float32), S: T.Tensor((3, 1), dtype=T.float32, access="output"),
             M: T.Tensor((3, 1), dtype=T.float32, access="output")):
    value = T.load(A)
    T.store(S, T.reduce_add(value, axis=-1, keepdim=True))
    T.store(M, T.reduce_max(value, axis=-1, keepdim=True))

  sums, maxima = np.empty((3, 1), np.float32), np.empty((3, 1), np.float32)
  T.compile(kernel, compiler=compiler)(np.empty((3, 0), np.float32), sums, maxima)
  np.testing.assert_array_equal(sums, 0)
  np.testing.assert_array_equal(maxima, -np.inf)

  @T.template
  def invalid(A: T.Tensor((3,), dtype=T.float32), B: T.Tensor((3,), dtype=T.float32, access="output")):
    T.store(B, T.scan(T.load(A), keepdim=True))

  with pytest.raises(TypeError, match="unsupported scan keyword.*keepdim"):
    T.lower(invalid)


def test_predicates_keep_nan_and_skip_invalid_inactive_indices(compiler):
  @T.template
  def kernel(A: T.Tensor((3,), dtype=T.float32), M: T.Tensor((5,), dtype=T.float32),
             I: T.Tensor((5,), dtype=T.int64), B: T.Tensor((5,), dtype=T.float32, access="output")):
    keep = T.as_predicate(M)
    T.store(B, T.gather(A, T.load(I), mask=keep, other=-10.0))

  source = np.asarray([7, 12, 4], dtype=np.float32)
  mask = np.asarray([0.0, -0.0, -3.0, np.nan, 1.0], dtype=np.float32)
  indices = np.asarray([1000, -1000, 2, 0, 1], dtype=np.int64)
  result = np.empty_like(mask)
  T.compile(kernel, compiler=compiler)(source, mask, indices, result)
  np.testing.assert_array_equal(result, [-10.0, -10.0, 4.0, 7.0, 12.0])


def test_shape_product_checks_dynamic_axes_before_writing(compiler):
  @T.template
  def kernel(m: int, n: int, B: T.Tensor((2,), dtype=T.int64, access="output")):
    product = T.shape_product((m, n))
    T.store(B[0], product)
    T.store(B[1], T.shape_product(()))

  compiled = T.compile(kernel, compiler=compiler)
  result = np.empty(2, np.int64)
  compiled(3, 7, result)
  np.testing.assert_array_equal(result, [21, 1])
  compiled(0, 7, result)
  np.testing.assert_array_equal(result, [0, 1])
  for m, n in ((0, -2), (-1, 0), (1 << 60, 8)):
    result.fill(-1)
    with pytest.raises((ValueError, RuntimeError), match="shape overflow"):
      compiled(m, n, result)
    np.testing.assert_array_equal(result, -1)

  @T.template
  def invalid(B: T.Tensor((1,), dtype=T.int64, access="output")):
    T.store(B[0], T.shape_product((T.cast(3, T.uint64),)))

  with pytest.raises(TypeError, match="signed scalar integers"):
    T.lower(invalid)


def test_as_value_captures_view_before_another_operand_writes(compiler):
  @T.func
  def overwrite(view):
    T.store(view, 9.0)
    return T.load(view)

  @T.func
  def difference(before, after):
    return before - after

  @T.template
  def kernel(A: T.Tensor((19,), dtype=T.float32, access="inout"),
             Output: T.Tensor((19,), dtype=T.float32, access="output")):
    T.store(Output, difference(T.as_value(A), overwrite(A)))

  source = np.arange(19, dtype=np.float32)
  want = source - 9.0
  result = np.empty_like(source)
  T.compile(kernel, compiler=compiler)(source, result)
  np.testing.assert_array_equal(result, want)
  np.testing.assert_array_equal(source, 9.0)


def test_exponential_scope_restores_defaults_and_explicit_option_wins(compiler):
  @T.func
  def gradual(value):
    return T.exp(value)

  @T.template
  def kernel(A: T.Tensor((17,), dtype=T.float32), B: T.Tensor((5, 17), dtype=T.float32, access="output")):
    x = T.load(A)
    with T.exp_options(preserve_subnormals=True):
      T.store(B[0, :], gradual(x))
      T.store(B[1, :], T.exp(x, preserve_subnormals=False))
      with T.exp_options(preserve_subnormals=False):
        T.store(B[2, :], T.exp(x))
      T.store(B[3, :], T.exp(x))
    T.store(B[4, :], T.exp(x))

  source = np.full((17,), -95.0, dtype=np.float32)
  result = np.empty((5, 17), dtype=np.float32)
  T.compile(kernel, compiler=compiler)(source, result)
  assert np.all((result[0] > 0) & (result[0] < np.finfo(np.float32).tiny))
  np.testing.assert_array_equal(result[0], result[3])
  np.testing.assert_array_equal(result[[1, 2, 4]], 0)


def test_canonical_nan_has_the_declared_storage_bits(compiler):
  @T.template
  def kernel(H: T.Tensor((3,), dtype=T.uint16, access="output"),
             B: T.Tensor((3,), dtype=T.uint16, access="output"),
             S: T.Tensor((3,), dtype=T.uint32, access="output"),
             D: T.Tensor((3,), dtype=T.uint64, access="output")):
    T.store(H, T.bitcast(T.canonical_nan(T.float16), T.uint16))
    T.store(B, T.bitcast(T.canonical_nan(T.bfloat16), T.uint16))
    T.store(S, T.bitcast(T.canonical_nan(T.float32), T.uint32))
    T.store(D, T.bitcast(T.canonical_nan(T.float64), T.uint64))

  h, b, s, d = (np.empty(3, dtype) for dtype in (np.uint16, np.uint16, np.uint32, np.uint64))
  T.compile(kernel, compiler=compiler)(h, b, s, d)
  np.testing.assert_array_equal(h, 0x7E00)
  np.testing.assert_array_equal(b, 0x7FC0)
  np.testing.assert_array_equal(s, 0x7FC00000)
  np.testing.assert_array_equal(d, 0x7FF8000000000000)


def test_pack_into_checks_backing_before_writing(compiler):
  width, stride = T.dynamic(lower=0), T.dynamic(lower=0)

  @T.template
  def kernel(A: T.Tensor((5, 19), dtype=T.float32),
             P: T.Tensor((width,), (stride,), T.float32, access="output")):
    T.pack_into(A, P, side="B", format="dense")

  source = np.arange(95, dtype=np.float32).reshape(5, 19)
  backing = np.full(190, -1.0, dtype=np.float32)
  compiled = T.compile(kernel, compiler=compiler)
  for bad in (backing[:94], backing[::2]):
    with pytest.raises((ValueError, RuntimeError), match="packed output buffer too small or invalid storage layout"):
      compiled(source, bad)
    np.testing.assert_array_equal(backing, -1)
  compiled(source, backing[:95])
  np.testing.assert_array_equal(backing[:95], source.T.reshape(-1))
  np.testing.assert_array_equal(backing[95:], -1)
  # Shifted overlap spans multiple vector stores and can overwrite future source reads.
  aliased = np.full(102, -1, dtype=np.float32)
  aliased[:95] = source.reshape(-1)
  compiled(aliased[:95].reshape(source.shape), aliased[4:99])
  np.testing.assert_array_equal(aliased[4:99], source.T.reshape(-1))
  np.testing.assert_array_equal(aliased[:4], source.reshape(-1)[:4])
  np.testing.assert_array_equal(aliased[99:], -1)


@pytest.mark.parametrize("shared", (False, True))
def test_attention_block_cache_binds_original_source_and_worker_scope(shared):
  @T.template
  def kernel(Q: T.Tensor((2, 3), dtype=T.float32), K: T.Tensor((2, 3), dtype=T.float32),
             Other: T.Tensor((2, 3), dtype=T.float32), V: T.Tensor((2, 3), dtype=T.float32),
             B: T.Tensor((2, 3), dtype=T.float32, access="output")):
    panels = T.library.pack_attention_blocks(K, V, block_k=1, lazy=True)
    if shared:
      for row in T.grid(2):
        T.library.scaled_dot_product_attention(Q[row:row+1, :], K, V, B[row:row+1, :],
                                               block_k=1, packed_blocks=panels)
    else:
      T.library.scaled_dot_product_attention(Q, Other, V, B, block_k=1, packed_blocks=panels)

  match = "shared by concurrent workers" if shared else "original K/V views"
  with pytest.raises(TypeError, match=match):
    T.lower(kernel)
