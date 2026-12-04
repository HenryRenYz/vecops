# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Typed grouped-dot lowering, signedness and zero-padded K tails."""

import subprocess
from pathlib import Path

import numpy as np
import pytest
import vecops.language as T
from dsl_test_utils import assert_no_vec_mask_arrays, make_compiler
from vecops.language._compiler.backends.cpu.backend import CPUBackend


def grouped_template(a_dtype="bfloat16", b_dtype="bfloat16", dtype="float32", *, transformed=False):
  k = T.dynamic(lower=0)
  group = 2 if dtype == "float32" else 4

  @T.template
  def kernel(
    A: T.Tensor((k,), (T.dynamic(),), a_dtype),
    B: T.Tensor((k,), (T.dynamic(),), b_dtype),
    C: T.Tensor(((k + group - 1) // group,), dtype=dtype, access="output"),
  ):
    a, b = T.load(A), T.load(B)
    if transformed:
      a = T.cast(T.cast(a, T.float32) + 1, T.bfloat16)
      b = T.cast(T.cast(b, T.float32) + 2, T.bfloat16)
    T.store(C, T.widening_dot(a, b, dtype=dtype))

  return kernel


def test_grouped_dot_codegen_uses_public_typed_primitive():
  for target in ("AVX512", "SME"):
    artifact = CPUBackend().lower(grouped_template().ir, (), target=target)
    assert "vecops::vec::widening_dot" in artifact.source
    assert "vecops::vec::ViewAs<vecops::bfloat16_t" in artifact.source
    assert_no_vec_mask_arrays(artifact.source)


def test_same_type_dot_reuses_pointwise_fma():
  @T.template
  def kernel(
    a: T.Tensor((19,), dtype=T.float32),
    b: T.Tensor((19,), dtype=T.float32),
    c: T.Tensor((19,), dtype=T.float32, access="inout"),
  ):
    T.store(c, T.widening_dot(T.load(a), T.load(b), T.load(c)))

  for target in ("AVX512", "SVE"):
    source = T.lower(kernel, target=target).artifact.source
    assert "vecops::vec::fmadd(" in source
    assert "vecops::vec::widening_dot(" not in source


def test_bf16_subnormal_policy_is_local_to_grouped_dot():
  @T.template
  def kernel(
    a: T.Tensor((33,), dtype=T.bfloat16),
    b: T.Tensor((33,), dtype=T.bfloat16),
    c: T.Tensor((17,), dtype=T.float32, access="output"),
  ):
    T.store(c, T.widening_dot(T.load(a), T.load(b), preserve_subnormals=True))

  for target in ("AVX512", "SVE"):
    source = T.lower(kernel, target=target).artifact.source
    assert "vecops::vec::opt::fp::preserve_subnormals" in source


@pytest.mark.parametrize("a_dtype,b_dtype,dtype,group", (
  ("float16", "bfloat16", "float32", 2),
  ("int8", "uint8", "int64", 8),
))
def test_extended_grouped_dot_accumulates_partial_group(a_dtype, b_dtype, dtype, group, tmp_path):
  if b_dtype == "bfloat16":
    b_numpy = pytest.importorskip("ml_dtypes").bfloat16
  else:
    b_numpy = b_dtype
  n = T.dynamic(lower=0)
  m = (n + group - 1) // group

  @T.template
  def kernel(
    a: T.Tensor((n,), dtype=a_dtype),
    b: T.Tensor((n,), dtype=b_dtype),
    c: T.Tensor((m,), dtype=dtype, access="inout"),
  ):
    T.store(c, T.widening_dot(T.load(a), T.load(b), dtype=dtype, acc=T.load(c)))

  compiler = make_compiler(jobs=2, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build")
  compiled = T.compile(kernel, compiler=compiler)
  for count in (0, 1, group - 1, group, group + 1, 129):
    a = (np.arange(count) % 17 - 8).astype(a_dtype)
    b = (np.arange(count) % 31 + 1).astype(b_numpy)
    c = (np.arange((count + group - 1) // group) - 4).astype(dtype)
    expected = c + np.pad(a.astype(dtype) * b.astype(dtype), (0, (-count) % group)).reshape(-1, group).sum(axis=1)
    compiled.operator.native(a, b, c, **compiled._core.specialization_values)
    np.testing.assert_array_equal(c, expected)


@pytest.mark.parametrize(
  "memory_dtype,k",
  [("float32", k) for k in (0, 1, 63, 64, 65, 127, 128, 129)]
  + [("int8", k) for k in (127, 128, 255, 256, 257)],
)
def test_constant_grouped_dot_transformed_full_and_partial_groups(memory_dtype, k, tmp_path):
  """A full output vector may still end in an incomplete source group."""
  floating = memory_dtype == "float32"
  narrow_dtype, wide_dtype = ("bfloat16", "float32") if floating else ("int8", "int32")
  result_dtype = wide_dtype
  group = 2 if floating else 4

  @T.template
  def kernel(
    A: T.Tensor((k,), dtype=memory_dtype),
    B: T.Tensor((k,), dtype=memory_dtype),
    C: T.Tensor(((k + group - 1) // group,), dtype=result_dtype, access="output"),
  ):
    a = T.cast(T.cast(T.load(A), wide_dtype) + 1, narrow_dtype)
    b = T.cast(T.cast(T.load(B), wide_dtype) + 2, narrow_dtype)
    T.store(C, T.widening_dot(a, b, dtype=result_dtype))

  compiler = make_compiler(jobs=2, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build")
  compiled = T.compile(kernel, compiler=compiler)
  for poison in ((np.nan, 1e20) if floating else (-128, 127)):
    backing_a = np.full(k + 32, poison, dtype=memory_dtype)
    backing_b = backing_a.copy()
    a, b = backing_a[16 : 16 + k], backing_b[16 : 16 + k]
    a[:] = np.arange(k) % 7 / 16 if floating else np.arange(k) % 17 - 8
    b[:] = np.arange(k) % 11 / 16 if floating else np.arange(k) % 23 - 11
    aa, bb = a.astype(wide_dtype) + 1, b.astype(wide_dtype) + 2
    if floating:
      bf16 = pytest.importorskip("ml_dtypes").bfloat16
      aa, bb = aa.astype(bf16).astype(np.float32), bb.astype(bf16).astype(np.float32)
    expected = np.pad(aa * bb, (0, (-k) % group)).reshape(-1, group).sum(axis=1).astype(result_dtype)
    raw = np.full((k + group - 1) // group + 2, -99, dtype=result_dtype)
    compiled.operator.native(a, b, raw[1:-1], **compiled._core.specialization_values)
    np.testing.assert_array_equal(raw[1:-1], expected)
    np.testing.assert_array_equal(raw[[0, -1]], -99)


@pytest.mark.parametrize("transformed", (False, True))
def test_bf16_grouped_dot_odd_empty_and_strided_tails(transformed, tmp_path):
  bf16 = pytest.importorskip("ml_dtypes").bfloat16
  compiler = make_compiler(jobs=2, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build")
  compiled = T.compile(grouped_template(transformed=transformed), compiler=compiler)
  for k in (0, 1, 2, 3, 17, 31, 32, 33, 65):
    backing_a = np.full(k + 32, np.nan, dtype=bf16)
    backing_a[16 : 16 + k] = np.asarray(np.arange(k) % 7 / 16, dtype=bf16)
    a = backing_a[16 : 16 + k][::-1]
    backing_b = np.full(2 * k + 32, np.nan, dtype=bf16)
    backing_b[16 : 16 + 2 * k : 2] = np.asarray(np.arange(k) % 11 / 16, dtype=bf16)
    b = backing_b[16 : 16 + 2 * k : 2]
    aa, bb = a.astype(np.float32), b.astype(np.float32)
    if transformed:
      aa, bb = (aa + 1).astype(bf16).astype(np.float32), (bb + 2).astype(bf16).astype(np.float32)
    expected = np.pad(aa * bb, (0, k % 2)).reshape(-1, 2).sum(axis=1)
    raw = np.full((k + 1) // 2 + 2, -99, dtype=np.float32)
    output = raw[1:-1]
    compiled.operator.native(a, b, output, **compiled._core.specialization_values)
    np.testing.assert_array_equal(output, expected)
    np.testing.assert_array_equal(raw[[0, -1]], -99)
  cpuinfo = Path("/proc/cpuinfo")
  if cpuinfo.is_file() and "avx512_bf16" in cpuinfo.read_text() and not transformed:
    modules = tuple((tmp_path / "build").rglob("*.so"))
    assert modules
    assembly = "\n".join(subprocess.check_output(["objdump", "-d", str(module)], text=True) for module in modules)
    assert "vdpbf16ps" in assembly


@pytest.mark.parametrize(
  "a_dtype,b_dtype", (("int8", "int8"), ("uint8", "uint8"), ("int8", "uint8"), ("uint8", "int8"))
)
@pytest.mark.parametrize("dtype", ("int32", "uint32"))
def test_byte_grouped_dot_signedness_and_padding(a_dtype, b_dtype, dtype, tmp_path):
  compiler = make_compiler(jobs=2, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build")
  compiled = T.compile(grouped_template(a_dtype, b_dtype, dtype), compiler=compiler)
  for k in (0, 1, 3, 4, 5, 17, 63, 65):
    a = (np.arange(k, dtype=np.int64) * 131 + 127).astype(a_dtype)[::-1]
    b = (np.arange(k * 2, dtype=np.int64) * 127 + 255).astype(b_dtype)[::2]
    sums = np.pad(a.astype(np.int64) * b.astype(np.int64), (0, (-k) % 4)).reshape(-1, 4).sum(axis=1)
    expected = (sums & 0xFFFFFFFF).astype(np.uint32).view(dtype)
    output = np.empty((k + 3) // 4, dtype=dtype)
    compiled.operator.native(a, b, output, **compiled._core.specialization_values)
    np.testing.assert_array_equal(output, expected)
  cpuinfo = Path("/proc/cpuinfo")
  if (
    cpuinfo.is_file()
    and "avx512_vnni" in cpuinfo.read_text()
    and (a_dtype, b_dtype, dtype) == ("uint8", "int8", "int32")
  ):
    modules = tuple((tmp_path / "build").rglob("*.so"))
    assert modules
    assembly = "\n".join(subprocess.check_output(["objdump", "-d", str(module)], text=True) for module in modules)
    assert "vpdpbusd" in assembly


@pytest.mark.parametrize(
  "a_dtype,b_dtype,dtype",
  (("float16", "float32", "float64"), ("bfloat16", "bfloat16", "int32"), ("int8", "uint8", "float32")),
)
def test_grouped_dot_rejects_unsupported_type_combinations(a_dtype, b_dtype, dtype):
  with pytest.raises((TypeError, ValueError), match="widening_dot supports"):
    CPUBackend().lower(grouped_template(a_dtype, b_dtype, dtype).ir, (), target="AVX512")


def test_integer_inner_dot_reduction_wraps_without_signed_overflow(tmp_path):
  k = T.dynamic(lower=0)

  @T.template
  def kernel(
    A: T.Tensor((1, k), dtype=T.uint8),
    B: T.Tensor((k, 1), dtype=T.uint8),
    D: T.Tensor((1, 1), dtype=T.int32),
    C: T.Tensor((1, 1), dtype=T.int32, access="output"),
  ):
    T.store(C, T.dot(A, B, acc=T.load(D), acc_dtype=T.int32, implementation="vector"))

  compiler = make_compiler(jobs=2, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build")
  compiled = T.compile(kernel, compiler=compiler)
  seed = np.asarray([[2147483647]], dtype=np.int32)
  for count in (0, 1, 3, 17, 33029, 66053):
    a = np.full((1, count), 255, dtype=np.uint8)
    b = np.full((count, 1), 255, dtype=np.uint8)
    output = np.empty((1, 1), dtype=np.int32)
    compiled.operator.native(a, b, seed, output, **compiled._core.specialization_values)
    expected = np.asarray([(count * 255 * 255 + 2147483647) & 0xFFFFFFFF], dtype=np.uint32).view(np.int32)
    np.testing.assert_array_equal(output.ravel(), expected)


def test_independent_dynamic_lengths_are_checked_in_native_and_debug(tmp_path):
  k, l = T.dynamic(lower=0), T.dynamic(lower=0)

  @T.template
  def kernel(
    A: T.Tensor((k,), dtype=T.uint8),
    B: T.Tensor((l,), dtype=T.int8),
    C: T.Tensor(((k + 3) // 4,), dtype=T.int32, access="output"),
  ):
    T.store(C, T.widening_dot(T.load(A), T.load(B), dtype=T.int32))

  compiler = make_compiler(jobs=2, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build")
  compiled = T.compile(kernel, compiler=compiler)
  for count_a, count_b in ((3, 1), (1, 3), (0, 1), (1, 0)):
    a = np.full(count_a, 3, dtype=np.uint8)
    b = np.full(count_b, -2, dtype=np.int8)
    output = np.full((count_a + 3) // 4, 99, dtype=np.int32)
    with pytest.raises((ValueError, RuntimeError), match="length mismatch"):
      compiled.operator.native(a, b, output, **compiled._core.specialization_values)
    np.testing.assert_array_equal(output, 99)
    with pytest.raises((ValueError, AssertionError), match="length mismatch"):
      compiled.interpret(a, b, output)
  for count in (0, 1, 3, 4, 5):
    a, b = np.full(count, 3, dtype=np.uint8), np.full(count, -2, dtype=np.int8)
    output = np.empty((count + 3) // 4, dtype=np.int32)
    compiled.operator.native(a, b, output, **compiled._core.specialization_values)
    native = output.copy()
    compiled.interpret(a, b, output)
    np.testing.assert_array_equal(output, native)
