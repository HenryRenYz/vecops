# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Ordinary vector/state IR must support a source-level dot microtile."""

import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest
import vecops.language as T
from dsl_test_utils import (
  arm_cross_cxx_include_flags,
  assert_no_vec_mask_arrays,
  assert_source_algorithms_lowered,
  make_compiler,
)
from vecops._arm_vector_state import VectorState
from vecops.language._compiler.backends.cpu.backend import CPUBackend
from vecops.language._library.matmul import vector_tile_dot


def template(dtype="float32", *, seed=False, affine=False, columns=16):
  @T.template
  def kernel(
    A: T.Tensor((4, 17), dtype=dtype),
    B: T.Tensor((17, columns), dtype=dtype),
    D: T.Tensor((4, columns), dtype=T.float32),
    C: T.Tensor((4, columns), dtype=T.float32, access="output"),
  ):
    a, b = T.load(A), T.load(B)
    if affine:
      a = a * 2 + 1
      b = b * 2 + 1
    initial = T.load(D) if seed else None
    result = vector_tile_dot((a, b), acc=initial)
    T.store(C, T.max(result * 0.5 + 1, 0))

  return kernel


def test_vector_dot_uses_standard_register_state_and_fma_not_opaque_matmul():
  artifact = CPUBackend().lower(
    template().ir, (), target="AVX512", options={"cpu_ordered_loop_unroll": True, "cpu_state_vector_reuse": True}
  )
  assert_source_algorithms_lowered(artifact.backend_ir)
  states = tuple(artifact.backend_ir.states.values())
  assert states and all(plan.pieces for plan in states)
  source = artifact.source
  assert "vecops::vec::fmadd" in source
  assert "#pragma GCC unroll 2" in source
  assert "private scalar scratch" not in "\n".join(artifact.lowered.kernel.diagnostics)
  assert_no_vec_mask_arrays(source)


def dot_template(*, columns=8, k=17, historical=False, packed=False, affine=True, implementation="vector"):
  @T.template
  def kernel(
    A: T.Tensor((4, k), dtype=T.float32, access="inout"),
    B: T.Tensor((k, columns), dtype=T.float32),
    D: T.Tensor((1, columns), dtype=T.float32),
    C: T.Tensor((4, columns), dtype=T.float32, access="output"),
  ):
    a = T.load(A)
    if affine:
      a = a * 2 + 1
    if historical:
      T.store(A, T.full((4, k), 99, dtype=T.float32))
    if packed:
      b = T.pack(B, side="B", format="dense")
    else:
      b = T.load(B)
    result = T.dot(a, b, acc=T.load(D), acc_dtype=T.float32, implementation=implementation)
    T.store(C, T.max(result * 0.5 + 1, 0))

  return kernel


def test_default_dot_dispatch_stages_recipe_before_vector_lowering():
  backend = CPUBackend()
  staged = backend.lower(dot_template().ir, (), target="AVX512")
  assert_source_algorithms_lowered(staged.backend_ir)
  assert staged.backend_ir.states and all(plan.pieces for plan in staged.backend_ir.states.values())
  assert "cpu-expand-dot-recipes" in staged.lowered.kernel.pass_trace
  assert "staged 1 vector dot" in "\n".join(staged.lowered.kernel.diagnostics)
  assert_no_vec_mask_arrays(staged.source)
  # Larger rows and dense packed inputs use source recipes too. Physical
  # packed buffers retain their separate ABI validation before decoding.
  streaming = backend.lower(dot_template(columns=19).ir, (), target="AVX512")
  assert_source_algorithms_lowered(streaming.backend_ir) and streaming.backend_ir.states
  fallback = backend.lower(dot_template(packed=True).ir, (), target="AVX512")
  assert_source_algorithms_lowered(fallback.backend_ir)
  assert "packed input buffer too small" in fallback.source
  # This descriptor comes from T.pack: density is proven at construction.
  # The reusable cleanup removes its unconditional true density assertion.


def test_automatic_small_dot_uses_source_recipe_on_both_backends():
  kernel = dot_template(implementation="auto")
  x86 = CPUBackend().lower(kernel.ir, (), target="AVX512")
  arm = CPUBackend().lower(kernel.ir, (), target="SME")
  assert_source_algorithms_lowered(x86.backend_ir) and x86.backend_ir.states
  # This test includes an accumulator and epilogue, beyond the raw direct
  # SME source family's current envelope.
  assert_source_algorithms_lowered(arm.backend_ir) and arm.backend_ir.states
  assert_no_vec_mask_arrays(x86.source)


def streaming_template(*, historical=False, scalar_seed=False):
  m, n, k = (T.dynamic(lower=0) for _ in range(3))

  @T.func
  def affine(value):
    return value * 2 + 1

  @T.func
  def finish(value, bias):
    return T.max(value * 0.5 + bias, 0)

  @T.template
  def kernel(
    A: T.Tensor((m, k), (T.dynamic(), T.dynamic()), T.float32, access="inout"),
    B: T.Tensor((k, n), (T.dynamic(), T.dynamic()), T.float32),
    D: T.Tensor((1, n), (T.dynamic(), 1), T.float32),
    C: T.Tensor((m, n), (T.dynamic(), T.dynamic()), T.float32, access="output"),
  ):
    a = affine(T.load(A))
    if historical:
      T.store(A, 99)
    seed = 2.0 if scalar_seed else T.load(D)
    result = T.dot(a, T.load(B), acc=seed, implementation="vector")
    T.store(C, finish(result, T.load(D)))

  return kernel


@pytest.mark.parametrize("historical,scalar_seed", [(False, False), (True, False), (False, True)])
def test_streaming_dot_has_source_control_and_fused_value_helper(historical, scalar_seed):
  artifact = CPUBackend().lower(
    streaming_template(historical=historical, scalar_seed=scalar_seed).ir, (), target="AVX512"
  )
  assert_source_algorithms_lowered(artifact.backend_ir)
  assert artifact.backend_ir.states and all(plan.pieces for plan in artifact.backend_ir.states.values())
  assert "vecops::vec::fmadd" in artifact.source
  assert "private scalar scratch" not in "\n".join(artifact.lowered.kernel.diagnostics)
  assert_no_vec_mask_arrays(artifact.source)


@pytest.mark.parametrize("historical,scalar_seed", [(False, False), (True, False), (False, True)])
def test_native_streaming_dot_strides_aliases_and_broadcast_epilogue(historical, scalar_seed, tmp_path):
  compiler = make_compiler(jobs=4, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build")
  compiled = T.compile(streaming_template(historical=historical, scalar_seed=scalar_seed), compiler=compiler)
  for m, n, k in [(0, 19, 17), (7, 0, 17), (7, 19, 0), (1, 1, 17), (3, 8, 17), (7, 19, 17), (7, 257, 17)]:
    for reverse in (False, True):
      a = (np.arange(m * k, dtype=np.float32).reshape(m, k) % 7) / 16
      b = (np.arange(k * n, dtype=np.float32).reshape(k, n) % 11) / 16
      if reverse:
        a, b = a[::-1, ::-1], b[::-1, ::-1]
      bias = np.arange(n, dtype=np.float32).reshape(1, n) / 16
      expected = np.maximum(((a * 2 + 1) @ b + (2.0 if scalar_seed else bias)) * 0.5 + bias, 0)
      raw = np.full((m + 2, n + 3), -17, dtype=np.float32)
      output = raw[1 : m + 1, 1 : n + 1]
      if reverse:
        output = output[::-1, ::-1]
      compiled.operator.native(a, b, bias, output, **compiled._core.specialization_values)
      np.testing.assert_array_equal(output, expected)
      np.testing.assert_array_equal(raw[[0, -1]], -17)
      np.testing.assert_array_equal(raw[:, [0, -1]], -17)
      if historical:
        np.testing.assert_array_equal(a, np.full(a.shape, 99, np.float32))
  if not historical:
    # Whole producer snapshots must survive a writeback through another ABI
    # parameter, including a broadcast epilogue that aliases the first row.
    for aliased_bias in (False, True):
      a = (np.arange(7 * 23, dtype=np.float32).reshape(7, 23) % 7) / 16
      b = (np.arange(23 * 19, dtype=np.float32).reshape(23, 19) % 11) / 16
      output = a[:, :19]
      bias = output[:1] if aliased_bias else np.arange(19, dtype=np.float32).reshape(1, 19) / 16
      seed = 2.0 if scalar_seed else bias.copy()
      expected = np.maximum(((a.copy() * 2 + 1) @ b + seed) * 0.5 + bias.copy(), 0)
      compiled.operator.native(a, b, bias, output, **compiled._core.specialization_values)
      np.testing.assert_array_equal(output, expected)


def test_staged_value_helper_retains_original_read_identity():
  from vecops.language._compiler import ir as I
  from vecops.language._compiler.frontend.helpers import ValueFunction

  extent = I.Expr(I.ScalarType(T.int64), "region_argument")
  parameter = I.Expr(I.VectorType(T.float32, (extent,)), "region_argument")
  view = I.View("original", T.float32, (I.literal(1),), (I.literal(1),), I.literal(0))
  read = I.Expr(I.TileType(T.float32, view.shape), "load", data=view)
  function = ValueFunction((parameter,), I.binary("add", parameter, read))
  actual = I.Expr(I.VectorType(T.float32, (I.literal(7),)), "register_input")
  result = function.bind((actual,))
  assert result.args == (actual, read)
  assert I.constant(result.type.shape[0]) == 7


def integer_template(left="uint8", right="int8"):
  m, n, k = (T.dynamic(lower=0) for _ in range(3))

  @T.template
  def kernel(
    A: T.Tensor((m, k), (T.dynamic(), T.dynamic()), left),
    B: T.Tensor((k, n), (T.dynamic(), T.dynamic()), right),
    D: T.Tensor((1, n), (T.dynamic(), 1), T.int32),
    C: T.Tensor((m, n), (T.dynamic(), T.dynamic()), T.int32, access="output"),
  ):
    T.store(C, T.dot(A, B, acc=T.load(D), acc_dtype=T.int32, implementation="vector"))

  return kernel


@pytest.mark.parametrize("types", [("uint8", "int8"), ("int8", "int8"), ("int32", "int32")])
def test_integer_dot_uses_source_control_and_unsigned_modular_arithmetic(types):
  artifact = CPUBackend().lower(integer_template(*types).ir, (), target="AVX512")
  assert_source_algorithms_lowered(artifact.backend_ir)
  assert "ScalableTag<std::uint32_t" in artifact.source
  assert "vecops::vec::fmadd" not in artifact.source
  assert_no_vec_mask_arrays(artifact.source)


def packed_dot_template(*, capacity=None, stride=1, integer=False):
  m, n, k = 7, 19, 17
  dtype, acc_dtype = ("int8", "int32") if integer else ("float32", "float32")
  capacity = T.dynamic(lower=0) if capacity is None else capacity

  @T.template
  def kernel(
    A: T.Tensor((m, k), dtype=dtype),
    P: T.Tensor((capacity,), (stride,), dtype),
    C: T.Tensor((m, n), dtype=acc_dtype, access="output"),
  ):
    b = T.packed_view(P, (k, n), side="B", format="dense")
    T.store(C, T.dot(A, b, acc_dtype=acc_dtype, implementation="vector"))

  return kernel


@pytest.mark.parametrize("integer", [False, True])
def test_native_packed_source_dot_validates_abi_before_access(integer, tmp_path):
  compiler = make_compiler(jobs=4, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build")
  compiled = T.compile(packed_dot_template(integer=integer), compiler=compiler)
  dtype, output_dtype = (np.int8, np.int32) if integer else (np.float32, np.float32)
  a = (np.arange(7 * 17).reshape(7, 17) % 7).astype(dtype)
  b = (np.arange(17 * 19).reshape(17, 19) % 11).astype(dtype)
  packed = b.T.copy().reshape(-1)
  c = np.full((7, 19), 13, dtype=output_dtype)
  assert not compiled.vector_ir.kernel.materializations
  compiled.operator.native(a, packed, c, **compiled._core.specialization_values)
  np.testing.assert_array_equal(c, a.astype(output_dtype) @ b.astype(output_dtype))
  c.fill(13)
  with pytest.raises((ValueError, RuntimeError), match="packed input buffer too small"):
    compiled.operator.native(a, packed[:-1], c, **compiled._core.specialization_values)
  np.testing.assert_array_equal(c, 13)
  aliased = packed[: 7 * 19].reshape(7, 19) if not integer else None
  if aliased is not None:
    saved = packed.copy()
    with pytest.raises((ValueError, RuntimeError), match="may not overlap"):
      compiled.operator.native(a, packed, aliased, **compiled._core.specialization_values)
    np.testing.assert_array_equal(packed, saved)


@pytest.mark.parametrize("types", [("uint8", "int8"), ("int8", "int8"), ("int32", "int32")])
def test_native_integer_source_dot_overflow_and_layouts(types, tmp_path):
  compiler = make_compiler(jobs=4, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build")
  compiled = T.compile(integer_template(*types), compiler=compiler)
  for m, n, k in [(7, 19, 0), (7, 1, 73), (1, 19, 73), (7, 19, 73)]:
    for column_major in (False, True):
      a = (
        (((np.arange(m * k, dtype=np.int64) % 17) - 7) * (100003 if types[0] == "int32" else 1))
        .astype(types[0])
        .reshape(m, k)
      )
      b = (
        (((np.arange(k * n, dtype=np.int64) % 13) - 6) * (100019 if types[1] == "int32" else 1))
        .astype(types[1])
        .reshape(k, n)
      )
      if column_major:
        a, b = np.asfortranarray(a), np.asfortranarray(b)
      seed = (np.iinfo(np.int32).max - np.arange(n, dtype=np.int64)).astype(np.int32).reshape(1, n)
      expected = ((a.astype(np.int64) @ b.astype(np.int64)) + seed.astype(np.int64)).astype(np.int32)
      output = np.full((m, n + 3), 17, dtype=np.int32)
      compiled.operator.native(a, b, seed, output[:, :n], **compiled._core.specialization_values)
      np.testing.assert_array_equal(output[:, :n], expected)
      np.testing.assert_array_equal(output[:, n:], 17)


@pytest.mark.parametrize("k,historical", [(0, False), (17, False), (17, True)])
@pytest.mark.parametrize("implementation", ["auto", "vector"])
def test_native_dot_recipe_dispatch_broadcast_seed_and_history(k, historical, implementation, tmp_path):
  compiler = make_compiler(jobs=4, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build")
  compiled = T.compile(dot_template(k=k, historical=historical, implementation=implementation), compiler=compiler)
  if implementation == "vector" or os.uname().machine.lower() in {"x86_64", "amd64"}:
    assert "vector outer-product family" not in compiled.generated_source
  a = np.arange(4 * k, dtype=np.float32).reshape(4, k) / 16
  b = np.arange(k * 8, dtype=np.float32).reshape(k, 8) / 16
  seed = np.arange(8, dtype=np.float32).reshape(1, 8) / 16
  expected = np.maximum(((a * 2 + 1) @ b + seed) * 0.5 + 1, 0)
  output = np.empty((4, 8), np.float32)
  compiled.operator.native(a, b, seed, output, **compiled._core.specialization_values)
  np.testing.assert_array_equal(output, expected)
  if historical:
    np.testing.assert_array_equal(a, np.full(a.shape, 99, np.float32))


@pytest.mark.parametrize("dtype", ["float32", "float16"])
@pytest.mark.parametrize("seed,affine", [(False, False), (True, False), (True, True)])
def test_native_vector_dot_microtile(dtype, seed, affine, tmp_path):
  compiler = make_compiler(jobs=4, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build")
  compiled = T.compile(
    template(dtype, seed=seed, affine=affine),
    compiler=compiler,
    pass_options={"cpu_ordered_loop_unroll": True, "cpu_state_vector_reuse": True},
  )
  rng = np.random.default_rng(127)
  a = (rng.integers(-3, 4, size=(4, 17)) / 8).astype(dtype)
  b = (rng.integers(-3, 4, size=(17, 16)) / 8).astype(dtype)
  initial = (rng.integers(-3, 4, size=(4, 16)) / 8).astype(np.float32)
  output = np.empty((4, 16), np.float32)
  x, y = (a * 2 + 1).astype(dtype), (b * 2 + 1).astype(dtype)
  if not affine:
    x, y = a, b
  expected = x.astype(np.float32) @ y.astype(np.float32)
  if seed:
    expected += initial
  expected = np.maximum(expected * 0.5 + 1, 0)
  compiled.operator.native(a, b, initial, output, **compiled._core.specialization_values)
  np.testing.assert_array_equal(output, expected)


@pytest.mark.parametrize("vl", [16, 64, 128])
@pytest.mark.parametrize("affine", [False, True])
@pytest.mark.parametrize("staged", [False, True])
def test_vector_dot_arm_cross_has_register_fma_loop(vl, affine, staged, tmp_path):
  clang = os.environ.get("VECOPS_TEST_ARM_CROSS_CLANG")
  sysroot = os.environ.get("VECOPS_TEST_ARM_CROSS_SYSROOT")
  if not clang or not sysroot:
    pytest.skip("set VECOPS_TEST_ARM_CROSS_CLANG/SYSROOT for real SVE codegen")
  columns = vl // 4
  kernel = dot_template(columns=columns, affine=affine) if staged else template(columns=columns, affine=affine)
  seed_rows = 1 if staged else 4
  artifact = CPUBackend().lower(
    kernel.ir,
    (),
    target="SVE",
    options={
      "cpu_ordered_loop_unroll": True,
      "cpu_state_vector_reuse": True,
      "_vector_state": VectorState(vl, None),
    },
  )
  assert all(plan.pieces for plan in artifact.backend_ir.states.values())
  source = artifact.source
  wrapper = (
    '#include "vecops/Kernel.h"\nnamespace vecops::spec { inline constexpr auto Parallelism=vecops::meta::cint<1>; }\n'
    + source
    + '\nextern "C" void vector_tile(float* a,float* b,float* d,float* c) {\n'
    + "auto A=vecops::tensor::make_tensor(a,vecops::tensor::make_shape(vecops::meta::cint<4>,vecops::meta::cint<17>));\n"
    + f"auto B=vecops::tensor::make_tensor(b,vecops::tensor::make_shape(vecops::meta::cint<17>,vecops::meta::cint<{columns}>));\n"
    + f"auto D=vecops::tensor::make_tensor(d,vecops::tensor::make_shape(vecops::meta::cint<{seed_rows}>,vecops::meta::cint<{columns}>));\n"
    + f"auto C=vecops::tensor::make_tensor(c,vecops::tensor::make_shape(vecops::meta::cint<4>,vecops::meta::cint<{columns}>));\n__kernel__(A,B,D,C);\n}}\n"
  )
  root = Path(__file__).resolve().parents[2]
  cpp, assembly = tmp_path / "vector_dot.cpp", tmp_path / "vector_dot.s"
  cpp.write_text(wrapper)
  command = [
    clang,
    "--target=aarch64-linux-gnu",
    f"--sysroot={sysroot}",
    "-march=armv9-a+sve2",
    "-std=c++20",
    "-O3",
    "-S",
    "-DNDEBUG",
    "-ffp-contract=off",
    f"-DVECOPS_KERNEL_SVE_BYTES={vl}",
    "-I",
    str(root / "include"),
    "-I",
    str(root / "include/vecops"),
    *arm_cross_cxx_include_flags(sysroot),
    str(cpp),
    "-o",
    str(assembly),
  ]
  result = subprocess.run(command, capture_output=True, text=True, check=False)
  cpp.with_suffix(".log").write_text(result.stdout + result.stderr)
  assert result.returncode == 0, result.stderr[-6000:]
  code = assembly.read_text()
  assert re.search(r"^\s*fm(?:la|ad)\s+z", code, re.MULTILINE)
  assert not re.search(r"^\s*\w*mopa\b|^\s*smstart\b", code, re.MULTILINE)
  # LLVM annotates the actual backedge, which can be an unconditional `b`
  # after an early tail exit. Do not look only for conditional backedges.
  header = re.search(r"^(\.LBB\w+):.*Inner Loop Header", code, re.MULTILINE)
  assert header is not None
  backedge = re.search(rf"^\s*b(?:\.\w+)?\s+{re.escape(header[1])}\s*$", code[header.end() :], re.MULTILINE)
  assert backedge is not None
  hot = code[header.end() : header.end() + backedge.end()]
  assert not re.search(r"^\s*cnt[bhwd]\b", hot, re.MULTILINE)
  assert not re.search(r"^\s*cnt[bhwd]\b", code, re.MULTILINE)
  assert len(re.findall(r"^\s*ld1w\b", hot, re.MULTILINE)) == 2  # one shared B per unrolled K
  assert len(re.findall(r"^\s*ld1rw\b", hot, re.MULTILINE)) == 8  # four independent A broadcasts per K
  assert not re.search(r"^\s*(?:bl|st1w|str)\b", hot, re.MULTILINE)
  assert_no_vec_mask_arrays(source)
