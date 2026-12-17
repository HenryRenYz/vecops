# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Executable coverage for shared byte spans and indexed coordinates."""

import numpy as np
import pytest
import vecops.language as T
from vecops.language._compiler.backends.cpu.backend import CPUBackend


def check_grid(kernel, *args):
  phases = kernel.analyze(*args)["phases"]
  assert [p["programs"] for p in phases if p["kind"] == "grid"] == [5]
  kernel(*args)


def test_grid_uses_same_partition_through_view_and_value_transforms(compiler):
  @T.template
  def kernel(A: T.Tensor((5, 4, 8), dtype=T.float32), C: T.Tensor((5, 4, 8), dtype=T.float32, access="inout")):
    for b in T.grid(5):
      tile = C[b, :, :]
      flat = T.reshape(tile, (32,))
      T.store(T.expand_dims(flat, 0), T.reshape(T.load(A[b, :, :]), (1, 32)))
      for row in T.serial(4, unroll=1):
        first = row * 8
        T.store(flat[first:first + 8], T.load(flat[first:first + 8]) + 2)
      T.store(T.transpose(tile), T.transpose(T.load(tile)) + 1)

  x = np.arange(160, dtype=np.float32).reshape(5, 4, 8)
  out = np.zeros_like(x)
  compiled = T.compile(kernel, compiler=compiler)
  check_grid(compiled, x, out)
  np.testing.assert_array_equal(out, x + 3)


def test_grid_same_owner_clipped_reads_and_writes(compiler):
  @T.template
  def kernel(C: T.Tensor((33,), dtype=T.float32, access="inout")):
    for task in T.grid(5):
      start = task * 8
      tile = C[start:T.min(start + 8, 33)]
      T.store(tile, T.load(tile) + 2)

  data = np.arange(33, dtype=np.float32)
  compiled = T.compile(kernel, compiler=compiler)
  check_grid(compiled, data)
  np.testing.assert_array_equal(data, np.arange(33, dtype=np.float32) + 2)


def test_grid_allows_exact_alias_with_same_owner_and_preserves_history(compiler):
  @T.template
  def kernel(A: T.Tensor((5, 32), dtype=T.float32), C: T.Tensor((5, 32), dtype=T.float32, access="inout")):
    for b in T.grid(5):
      history = T.load(A[b, :])
      T.store(C[b, :], history + 1)
      T.store(C[b, :], T.load(C[b, :]) + history)

  data = np.arange(160, dtype=np.float32).reshape(5, 32)
  expected = data * 2 + 1
  compiled = T.compile(kernel, compiler=compiler)
  check_grid(compiled, data, data)
  np.testing.assert_array_equal(data, expected)


def test_grid_preserves_shifted_alias_within_each_task(compiler):
  @T.template
  def kernel(A: T.Tensor((5, 31), strides=(32, 1), dtype=T.float32), C: T.Tensor((5, 31), strides=(32, 1), dtype=T.float32, access="output")):
    for b in T.grid(5):
      T.store(C[b, :], T.load(A[b, :]) + 1)

  rows = np.arange(160, dtype=np.float32).reshape(5, 32)
  expected = rows[:, :-1].copy() + 1
  T.compile(kernel, compiler=compiler)(rows[:, :-1], rows[:, 1:])
  np.testing.assert_array_equal(rows[:, 1:], expected)


def test_grid_reads_arbitrary_rows_of_a_separate_input(compiler):
  @T.template
  def kernel(A: T.Tensor((5, 32), dtype=T.float32), C: T.Tensor((5, 32), dtype=T.float32, access="output")):
    for b in T.grid(5):
      T.store(C[b, :], T.load(A[(b + 1) % 5, :]) + 1)

  data = np.arange(160, dtype=np.float32).reshape(5, 32)
  output = np.empty_like(data)
  compiled = T.compile(kernel, compiler=compiler)
  compiled(data, output)
  np.testing.assert_array_equal(output, np.roll(data, -1, axis=0) + 1)


def test_grid_pack_preserves_partition_and_capacity_padding(compiler):
  @T.template
  def kernel(A: T.Tensor((5, 3, 7), dtype=T.float32), C: T.Tensor((5, 32), dtype=T.float32, access="inout")):
    for b in T.grid(5):
      T.pack_into(A[b, :, :], C[b, :], side="B", format="dense")

  data = np.arange(105, dtype=np.float32).reshape(5, 3, 7)
  out = np.full((5, 32), -17.0, dtype=np.float32)
  compiled = T.compile(kernel, compiler=compiler)
  check_grid(compiled, data, out)
  np.testing.assert_array_equal(out[:, :21], data.transpose(0, 2, 1).reshape(5, 21))
  np.testing.assert_array_equal(out[:, 21:], -17.0)


def test_loop_fusion_alias_guard_uses_enclosing_reshape_origin(compiler):
  @T.template
  def kernel(A: T.Tensor((128,), dtype=T.int64, access="inout"), B: T.Tensor((64,), dtype=T.int64),
             C: T.Tensor((64,), dtype=T.int64, access="output")):
    window = T.reshape(A[64:128], (64,))
    for i in T.serial(64):
      T.store(window[i], i)
    for j in T.serial(64):
      T.store(C[j], T.load(B[(j + 1) % 64]))

  data = np.full(128, -17, dtype=np.int64)
  out = np.empty(64, dtype=np.int64)
  artifact = CPUBackend().lower(kernel.ir, ())
  assert "loop fusion: pointwise iteration domain with runtime root alias versioning" in artifact.kernel.diagnostics
  compiled = T.compile(kernel, compiler=compiler)
  compiled(data, data[64:], out)
  np.testing.assert_array_equal(out, np.roll(np.arange(64, dtype=np.int64), -1))


def test_scatter_broadcast_coordinates_masks_and_lexical_duplicates(compiler):
  @T.template
  def kernel(R: T.Tensor((2, 1), dtype=T.int32), K: T.Tensor((1, 19), dtype=T.int64),
             A: T.Tensor((2, 19), dtype=T.float32),
             C: T.Tensor((3, 4), strides=(-7, 1), dtype=T.int8, access="inout")):
    cols = T.load(K)
    T.scatter(C, (T.load(R), cols), T.load(A), mask=cols >= 0)

  rows = np.array([[1], [1]], dtype=np.int32)
  columns = np.array([[0, 1, 2, 3] * 4 + [np.iinfo(np.int64).min, 1, 1]], dtype=np.int64)
  values = np.arange(38, dtype=np.float32).reshape(2, 19) + 0.75
  values[1, -1] = 200.0
  storage = np.full((3, 7), -17, dtype=np.int8)
  output = storage[::-1, :4]
  expected = output.copy()
  for position in np.ndindex(values.shape):
    row, col = rows[position[0], 0], columns[0, position[1]]
    if col >= 0:
      expected[row, col] = int(min(values[position], 127))
  compiled = T.compile(kernel, compiler=compiler)
  compiled(rows, columns, values, output)
  np.testing.assert_array_equal(output, expected)
  np.testing.assert_array_equal(storage[:, 4:], -17)


def test_unique_scatter_and_gather_share_checked_grid_coordinates(compiler):
  @T.template
  def kernel(K: T.Tensor((9,), dtype=T.int64), C: T.Tensor((5, 2, 9), dtype=T.int16, access="inout"),
             O: T.Tensor((5, 9), dtype=T.int16, access="output")):
    for b in T.grid(5):
      keys = T.load(K)
      tile = C[b, :, :]
      T.scatter(tile, (1, keys), b, mask=keys >= 0, unique=True)
      T.store(O[b, :], T.gather(tile, (1, keys), mask=keys >= 0, other=-1))

  keys = np.array([8, 6, 7, -3, 5, 2, 3, 4, 0], dtype=np.int64)
  data = np.full((5, 2, 9), -17, dtype=np.int16)
  out = np.empty((5, 9), dtype=np.int16)
  compiled = T.compile(kernel, compiler=compiler)
  check_grid(compiled, keys, data, out)
  expected = np.broadcast_to(np.arange(5, dtype=np.int16)[:, None], out.shape).copy()
  expected[:, 3] = -1
  np.testing.assert_array_equal(out, expected)
  np.testing.assert_array_equal(data[:, 0, :], -17)
  np.testing.assert_array_equal(data[:, 1, 1], -17)


def test_disjoint_preserves_root_aliases_across_private_and_external_views(compiler):
  @T.template
  def kernel(A: T.Tensor((8,), dtype=T.float32), B: T.Tensor((8,), dtype=T.float32),
             C: T.Tensor((8,), dtype=T.float32, access="output")):
    scratch = T.alloc((8,), dtype=T.float32)
    T.store(scratch, T.load(A))
    assert T.view_disjoint(scratch, B)
    assert not T.view_disjoint(scratch[:5], scratch[4:])
    if T.view_disjoint(A, B):
      T.store(C, T.load(scratch) + 1)
    else:
      T.store(C, T.load(scratch) - 1)

  call = T.compile(kernel, compiler=compiler)
  data = np.arange(16, dtype=np.float32)
  output = np.empty(8, dtype=np.float32)
  for start in (0, 4, 8):
    call(data[:8], data[start:start + 8], output)
    np.testing.assert_array_equal(output, data[:8] + (1 if start == 8 else -1))
