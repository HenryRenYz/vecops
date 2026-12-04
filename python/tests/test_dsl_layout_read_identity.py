# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Layout rewrites preserve lexical memory capture identities."""

import numpy as np
import pytest
import vecops.language as T
from dsl_test_utils import make_compiler


def test_reduction_layout_keeps_unrelated_historical_read(tmp_path):
  @T.template
  def kernel(a: T.Tensor((3, 2), (1, 3), dtype=T.float32),
             x: T.Tensor((2,), dtype=T.float32, access="inout"),
             y: T.Tensor((2,), dtype=T.float32, access="output")):
    captured = T.load(x)
    T.store(x, 100)
    T.store(y, T.reduce_add(T.load(a), axis=0) + captured)

  compiler = make_compiler(jobs=2, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build")
  compiled = T.compile(kernel, compiler=compiler)
  a = np.asfortranarray(np.arange(6, dtype=np.float32).reshape(3, 2))
  x = np.array([9, 8], dtype=np.float32)
  y = np.empty(2, dtype=np.float32)
  expected = a.sum(axis=0) + x
  compiled(a, x, y)
  np.testing.assert_array_equal(y, expected)


@T.func
def increment_row(value):
  return value + 1


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("streaming", [False, True])
def test_row_projection_preserves_both_index_axes(tmp_path, axis, streaming):
  @T.template
  def kernel(y: T.Tensor((3, 5), dtype=T.int64, access="output")):
    T.store(y, T.map_rows(increment_row, T.indices((3, 5), axis=axis)))

  compiler = make_compiler(jobs=2, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build")
  compiled = T.compile(kernel, compiler=compiler, pass_options={"row_map_streaming": streaming})
  y = np.empty((3, 5), dtype=np.int64)
  compiled(y)
  np.testing.assert_array_equal(y, np.indices(y.shape)[axis] + 1)


def test_scan_consumer_keeps_historical_read_and_coordinates(tmp_path):
  @T.template
  def kernel(a: T.Tensor((4,), dtype=T.float32),
             x: T.Tensor((4,), dtype=T.float32, access="inout"),
             y: T.Tensor((4,), dtype=T.float32, access="output")):
    captured = T.load(x)
    T.store(x, 100)
    T.store(y, T.scan(T.load(a)) + captured + T.cast(T.arange(4), T.float32))

  compiler = make_compiler(jobs=2, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build")
  compiled = T.compile(kernel, compiler=compiler)
  a = np.arange(4, dtype=np.float32)
  x = np.array([5, 6, 7, 8], dtype=np.float32)
  y = np.empty(4, dtype=np.float32)
  expected = a.cumsum() + x + np.arange(4)
  compiled(a, x, y)
  np.testing.assert_array_equal(y, expected)
