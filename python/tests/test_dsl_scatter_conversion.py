# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Executable converting scatter regression coverage, including ordered writes."""

import numpy as np
import pytest
import vecops.language as T
from dsl_test_utils import make_compiler
from vecops.language._compiler import ir as I
from vecops.language._compiler.backends.cpu.backend import CPUBackend
from vecops.language._compiler.ir.traversal import nodes


@pytest.fixture(scope="module")
def compiler(tmp_path_factory):
  root = tmp_path_factory.mktemp("scatter-conversion")
  return make_compiler(target="Native", jobs=4, cache_dir=root / "cache", build_dir=root / "build")


def guarded_indirect_fill(explicit):
  @T.func
  def fill(Idx, C, i):
    key = T.load(Idx[i])
    if key >= 0 and key < C.shape[0]:
      C[key] = 1

  @T.template
  def kernel(Idx: T.Tensor((12,), dtype=T.int64), C: T.Tensor((12,), dtype=T.int64, access="inout")):
    if explicit:
      for i in T.serial(12, unroll=3):
        fill(Idx, C, i)
    else:
      for i in T.serial(12):
        fill(Idx, C, i)

  return kernel


@pytest.mark.parametrize("explicit", [False, True])
def test_guarded_indirect_fill_retains_order_and_explicit_unroll(compiler, explicit):
  kernel = guarded_indirect_fill(explicit)
  artifact = CPUBackend().lower(kernel.ir, (1,), target="Scalar")
  assert [s.unroll for s in nodes(artifact.kernel.body) if isinstance(s, I.For)] == [3 if explicit else 1]
  try_fill = T.compile(kernel, compiler=compiler)
  original = np.array([6, -1, 3, 15, 6, -1, 7, 8, 9, 11, 3, 0], dtype=np.int64)
  for alias in (False, True):
    src = original.copy()
    dst = src if alias else np.zeros_like(src)
    keys = src.copy()
    expected = keys if alias else dst.copy()
    for i in range(len(keys)):
      if 0 <= keys[i] < len(keys):
        expected[keys[i]] = 1
    try_fill.operator.native(src, dst, **try_fill._core.specialization_values)
    np.testing.assert_array_equal(dst, expected)


@pytest.mark.parametrize("source", ["float32", "int32"])
@pytest.mark.parametrize("destination", ["int8", "uint8"])
@pytest.mark.parametrize("unique", [False, True])
@pytest.mark.parametrize("stride", [1, -2])
def test_scatter_default_conversion(compiler, source, destination, unique, stride):
  @T.jit(compiler=compiler)
  def factory():
    @T.template
    def kernel(A: T.Tensor((37,), dtype=source), Idx: T.Tensor((37,), dtype=T.int64),
               C: T.Tensor((41,), strides=(stride,), dtype=destination, access="inout")):
      indices = T.load(Idx)
      T.scatter(C, indices, T.load(A), mask=indices >= 0, unique=unique)
    return kernel

  values = [-1000, -129, -128, -127, -1, 0, 1, 126, 127, 128, 254, 255, 256, 1000]
  if source == "float32":
    values += [-1.9, 1.9, np.nan, -np.inf, np.inf]
  a = np.resize(np.asarray(values, dtype=source), 37)
  idx = np.arange(37, dtype=np.int64)
  if not unique:
    idx[1:10] = 2
    idx[35:] = 2  # duplicate across vector chunks, including the tail
  idx[10] = -1000  # masked invalid index must never be dereferenced
  bounds = np.iinfo(destination)
  converted = np.asarray([
    0 if np.isnan(v) else bounds.max if v >= bounds.max else bounds.min if v <= bounds.min else int(v)
    for v in a
  ], dtype=destination)
  backing = np.full(82, 17, dtype=destination)
  c = backing[:41] if stride == 1 else backing[::-2]
  expected = c.copy()
  for index, value in zip(idx, converted):
    if index >= 0:
      expected[index] = value
  kernel = factory()
  kernel(a, idx, c)
  np.testing.assert_array_equal(c, expected)
  if stride == -2:
    np.testing.assert_array_equal(backing[::2], 17)


def test_scatter_alias_snapshot(compiler):
  @T.jit(compiler=compiler)
  def factory():
    @T.template
    def kernel(A: T.Tensor((37,), dtype=T.int16, access="inout"),
               Idx: T.Tensor((37,), dtype=T.int64)):
      indices = T.load(Idx)
      T.scatter(A, indices, T.load(A), mask=indices >= 0)
    return kernel
  idx = np.arange(36, -1, -1, dtype=np.int64)
  idx[1:8] = 2
  idx[9] = -99
  original = np.arange(37, dtype=np.int16)
  expected = original.copy()
  for index, value in zip(idx, original):
    if index >= 0:
      expected[index] = value
  kernel = factory()
  actual = original.copy()
  kernel(actual, idx)
  np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("unique", [False, True])
def test_boolean_scatter_with_mask_and_tail(compiler, unique):
  @T.template
  def kernel(A: T.Tensor((37,), dtype=T.bool_), Idx: T.Tensor((37,), dtype=T.int32),
             C: T.Tensor((41,), dtype=T.bool_, access="inout")):
    indices = T.load(Idx)
    T.scatter(C, indices, T.load(A), mask=indices >= 0, unique=unique)

  values = np.arange(37) % 3 == 0
  indices = np.arange(37, dtype=np.int32)
  indices[13] = -1000
  if not unique:
    indices[1] = indices[-1] = 0
  result = np.ones(41, dtype=np.bool_)
  expected = result.copy()
  for index, value in zip(indices, values):
    if index >= 0:
      expected[index] = value
  T.compile(kernel, compiler=compiler)(values, indices, result)
  np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("fast_math", [False, True])
def test_public_float_integer_conversion_scalar_oracle(tmp_path, fast_math):
  import subprocess
  from pathlib import Path
  from dsl_test_utils import cpp_compile_command

  root = Path(__file__).resolve().parents[2]
  executable = tmp_path / "float-integer-conversion"
  flags = ["-std=c++20", "-O2", "-march=native", "-Wno-ignored-attributes",
           "-I", str(root / "include"), "-I", str(root / "include/vecops")]
  import platform
  if platform.machine().lower() in {"aarch64", "arm64"}:
    from vecops._arm_vector_state import get_vector_state
    # The oracle exercises multiword FixedTags, which require a fixed SVE
    # vector length matching the executing thread.
    flags.append(f"-msve-vector-bits={get_vector_state().sve_bytes * 8}")
  if fast_math:
    flags.append("-ffast-math")
  fixtures = root / "tests/vec/conversion/fixtures"
  command = cpp_compile_command(
    fixtures / "FloatIntegerSaturatingConversionProbe.cpp", executable,
    flags=[*flags, str(fixtures / "FloatIntegerSaturatingConversionFloat64.cpp")],
  )
  build = subprocess.run(command, capture_output=True, text=True)
  assert build.returncode == 0, build.stderr
  run = subprocess.run([str(executable)], capture_output=True, text=True)
  assert run.returncode == 0, run.stderr
