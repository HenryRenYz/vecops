# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Regression coverage for storage, range and lowering ownership contracts."""

import numpy as np
import pytest
import vecops.language as T
from dsl_test_utils import make_compiler, matrix_test_target
from vecops.language._compiler import ir as I
from vecops.language._compiler.analysis.affine import interval
from vecops.language._compiler.backends.cpu.backend import CPUBackend


def test_affine_interval_bounds_independent_and_nested_inductions():
  independent = {f"i{index}": (I.literal(0), I.literal(index)) for index in range(24)}
  expression = I.literal(0)
  for name in independent:
    expression = I.binary("add", expression, I.Expr(I.ScalarType(T.int64), "local", data=name))
  assert tuple(I.constant(v) for v in interval(expression, independent)) == (0, sum(range(24)))

  outer = I.Expr(I.ScalarType(T.int64), "local", data="outer")
  inner = I.Expr(I.ScalarType(T.int64), "local", data="inner")
  bounds = {"outer": (I.literal(1), I.literal(7)), "inner": (I.literal(0), outer)}
  assert tuple(I.constant(v) for v in interval(I.binary("sub", outer, inner), bounds)) == (0, 7)
  quotient = I.binary("floordiv", outer, inner)
  assert interval(I.binary("mod", quotient, I.literal(4)), bounds) is None


def test_grid_writes_disjoint_elements_through_different_coordinate_roots(tmp_path):
  @T.template
  def kernel(Y: T.Tensor((2, 2), dtype=T.float32, access="inout")):
    flattened = T.reshape(Y, (4,))
    for row in T.grid(2):
      Y[row, 1] = 1.0
      flattened[2 * row] = 2.0

  compiler = make_compiler(target="Native", jobs=2, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build")
  output = np.zeros((2, 2), dtype=np.float32)
  T.compile(kernel, compiler=compiler)(output)
  np.testing.assert_array_equal(output, [[2, 1], [2, 1]])


def test_grid_rebases_each_program_to_its_own_storage(tmp_path):
  @T.template
  def kernel(Y: T.Tensor((4, 2), dtype=T.float32, access="inout")):
    for row in T.grid(2):
      window = T.reshape(Y[1 - row:3 - row, :], (4,))
      window[0] = 1.0

  compiler = make_compiler(target="Native", jobs=2, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build")
  output = np.zeros((4, 2), dtype=np.float32)
  T.compile(kernel, compiler=compiler)(output)
  np.testing.assert_array_equal(output, [[1, 0], [1, 0], [0, 0], [0, 0]])


def test_grid_uses_the_footprint_of_unrolled_inner_loops():
  @T.template
  def kernel(Y: T.Tensor((64, 16), dtype=T.float32, access="output")):
    for tile in T.grid(2):
      for row in T.serial(tile * 32, T.min(tile * 32 + 32, 64), unroll=2):
        T.store(Y[row, :], 1.0)

  source = T.lower(kernel, target="avx512").artifact.source
  assert "dsl_invocation.lanes" in source


def test_required_grid_proves_the_active_rows_of_stepped_stores(tmp_path):
  @T.template
  def kernel(Y: T.Tensor((24,), dtype=T.float32, access="output")):
    for tile in T.grid(2):
      start = tile * 12
      end = T.min(start + 12, 24)
      for row in T.serial(0, end - start, 4, unroll=1):
        for lane in T.unroll(4):
          if row + lane < end - start:
            T.store(Y[start + row + lane], start + row + lane)

  compiler = make_compiler(target="Native", jobs=2, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build")
  program = T.compile(kernel, compiler=compiler)
  output = np.empty(24, dtype=np.float32)
  program(output)
  np.testing.assert_array_equal(output, np.arange(24, dtype=np.float32))


@pytest.mark.parametrize("whole_root", [True, False])
def test_packed_capture_reuses_only_a_checked_whole_root(whole_root):
  @T.template
  def kernel(A: T.Tensor((16, 64), dtype=T.bfloat16), P: T.Tensor((1024,), dtype=T.bfloat16),
             Scratch: T.Tensor((1024,), dtype=T.bfloat16, access="output"),
             Y: T.Tensor((16, 16), dtype=T.float32, access="output")):
    if whole_root:
      assert T.view_disjoint(P, Scratch), "whole packed weight must be disjoint"
    else:
      assert T.view_disjoint(P[:1], Scratch), "slice must be disjoint"
    weight = T.packed_view(P, (64, 16), side="B", format="amx")
    T.store(Scratch, 0)
    T.store(Y, T.dot(T.load(A), weight))

  source = CPUBackend().lower(kernel.ir, (), target=matrix_test_target("AVX512")).source
  assert ("_packed_b_capacity" in source) == whole_root


def test_boolean_memory_uses_byte_storage_and_preserves_truth(tmp_path):
  @T.template
  def kernel(
      X: T.Tensor((37,), dtype=T.int16),
      M: T.Tensor((37,), dtype=T.bool_),
      Y: T.Tensor((37,), dtype=T.bool_, access="output"),
      Z: T.Tensor((37,), dtype=T.uint8, access="output"),
      P: T.Tensor((37,), dtype=T.bool_, access="output"),
  ):
    T.store(Y, T.load(X, dtype=T.bool_))
    T.store(Z, T.load(M, dtype=T.uint8))
    T.store(P, T.load(X) > 0)

  compiler = make_compiler(target="Native", jobs=2, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build")
  compiled = T.compile(kernel, compiler=compiler)
  source = compiled.generated_source
  assert "reinterpret_cast<unsigned char*>" in source
  assert "reinterpret_cast<const unsigned char*>" in source
  x = np.resize(np.array([0, -1, 1, -256, 256], dtype=np.int16), 37)
  mask = x >= 1
  y, z = np.empty(37, dtype=np.bool_), np.empty(37, dtype=np.uint8)
  predicates = np.empty(37, dtype=np.bool_)
  compiled(x, mask, y, z, predicates)
  np.testing.assert_array_equal(y, x != 0)
  np.testing.assert_array_equal(z, mask.astype(np.uint8))
  np.testing.assert_array_equal(predicates, x > 0)


def test_repeated_template_compilation_reuses_lowering(tmp_path):
  @T.template
  def kernel(Y: T.Tensor((17,), dtype=T.float32, access="output")):
    T.store(Y, 2.0)

  compiler = make_compiler(target="Native", jobs=2, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build")
  first = T.compile(kernel, compiler=compiler)
  second = T.compile(kernel, compiler=compiler)
  assert not first.get_cache_info()["lowering_hit"]
  assert second.get_cache_info()["lowering_hit"]
  assert second.get_cache_info()["core_hit"]
  assert first.generated_source == second.generated_source
  assert not second.get_pass_report()
