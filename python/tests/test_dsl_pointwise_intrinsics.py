# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT

import numpy as np
import pytest
from dsl_test_utils import make_compiler
from vecops import language as T
from vecops.language._compiler.backends.cpu.implementations import unregister_implementation
from vecops.language._compiler.environment import freeze
from vecops.language._compiler.frontend.diagnostics import DSLError
from vecops.language._compiler.operations import unregister_operation


@pytest.mark.parametrize("pi_scaled", [False, True])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_native_paired_principal_trig_keeps_outputs_bit_exact(tmp_path, pi_scaled, dtype):
  sine, cosine = (T.sinpi, T.cospi) if pi_scaled else (T.sin, T.cos)
  width = 0.25 if pi_scaled else 0.75
  assume = T.fp.interval(-width, width)
  different_assume = T.fp.interval(-width * 0.75, width)

  def template(pair):
    @T.template
    def kernel(A: T.Tensor((131,), dtype=dtype), C: T.Tensor((131,), dtype=dtype, access="output"),
               parity: T.int64):
      x = T.load(A)
      mask = x >= -width / 2
      s = sine(x, assume=assume, mask=mask, other=-2)
      if pair:
        c = cosine(x, assume=assume, mask=mask, other=-2)
      else:
        c = cosine(x, assume=different_assume, mask=mask, other=-2)
      T.store(C, T.where(T.indices((131,), axis=0) % 2 == parity, s, c))

    return kernel

  compiler = make_compiler(jobs=2, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build")
  paired = T.compile(template(True), compiler=compiler)
  separate = T.compile(template(False), compiler=compiler)
  pair_name = "vecops::vec::sincospi(" if pi_scaled else "vecops::vec::sincos("
  assert pair_name in paired.generated_source
  assert pair_name not in separate.generated_source
  a = np.linspace(-width, width, 131, dtype=dtype)
  a[64:68] = [-0.0, 0.0, np.finfo(dtype).tiny, np.nextafter(0., 1.)]
  expected, output = np.empty_like(a), np.empty_like(a)
  bits = np.uint32 if dtype == "float32" else np.uint64
  for parity in (0, 1):
    separate(a, expected, parity)
    paired(a, output, parity)
    np.testing.assert_array_equal(output.view(bits), expected.view(bits))


@pytest.fixture
def popcount_alias():
  operation = T.register_elementwise("test_count_bits", cpo="popcount", arity=1, domain="integer", cse=True)
  try:
    yield operation
  finally:
    unregister_implementation(operation.name)
    unregister_operation(operation.name)


def registered_kernel(operation):
  @T.template
  def kernel(A: T.Tensor((255,), dtype=T.uint32), Y: T.Tensor((255,), dtype=T.uint32, access="output")):
    value = T.load(A)
    head = T.as_vector(value[:16], T.Vector(T.uint32, N=16))
    T.store(Y[0], operation(T.load(A[0])))
    T.store(Y[1:16], operation(head)[1:16])
    T.store(Y[16:], operation(value[16:]))

  return kernel


@pytest.mark.parametrize("target", ["AVX512", "SVE"])
def test_registered_pointwise_cpo_uses_scalar_and_vector_mapping(popcount_alias, target):
  assert freeze().operations.get(popcount_alias.name).pointwise.domain == "integer"
  source = T.lower(registered_kernel(popcount_alias), target=target).artifact.source
  assert "vecops::vec::test_count_bits(" not in source
  assert "vecops::vec::popcount(vecops::vec::ScalableTag<std::uint32_t, 0>" in source
  assert source.count("vecops::vec::popcount(") >= 3


def test_registered_pointwise_executes_natively(tmp_path, popcount_alias):
  compiler = make_compiler(jobs=2, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build")
  kernel = T.compile(registered_kernel(popcount_alias), compiler=compiler)
  a = np.arange(255, dtype=np.uint32) * np.uint32(0x1020019)
  b = np.empty_like(a)
  kernel(a, b)
  np.testing.assert_array_equal(b, [int(v).bit_count() for v in a])


@T.template
def floating_kernel(A: T.Tensor((257,), dtype=T.float32), Y: T.Tensor((257,), dtype=T.float32, access="output")):
  x = T.load(A)
  good = T.isfinite(x) & ~T.signbit(x)
  domain = T.where(good, x, 0.0)
  y = T.sin(domain, assume=(T.fp.finite, T.fp.interval(0.0, 0.5)), mask=good, other=-17.0)
  T.store(Y, y + T.round_even(T.copysign(domain + 2.5, -1.0)))


@T.template
def integer_kernel(A: T.Tensor((19,), dtype=T.uint8), Y: T.Tensor((19,), dtype=T.uint8, access="output"), shift: int):
  x = T.load(A)
  rotated = T.rotl(x, shift)
  valid = x > 100
  saturated = T.add(rotated, 100, overflow="saturate", mask=valid, zero=True)
  T.store(Y, saturated ^ T.countr_zero(x))


@pytest.mark.parametrize("target", ["AVX512", "SVE"])
def test_builtin_pointwise_options_are_typed(target):
  floating = T.lower(floating_kernel, target=target).artifact.source
  assert "vecops::vec::sin(" in floating
  assert "vecops::vec::fp::interval<" in floating
  assert "vecops::vec::opt::masked(" in floating
  assert "vecops::vec::opt::merge(" in floating
  assert "vecops::vec::isfinite(" in floating
  assert "vecops::vec::copysign(" in floating
  integer = T.lower(integer_kernel, target=target).artifact.source
  assert "vecops::vec::rotl(" in integer
  assert "vecops::vec::opt::saturate" in integer


@pytest.mark.parametrize("factory", [floating_kernel, integer_kernel])
def test_builtin_pointwise_native_tail_and_mask(factory, tmp_path):
  compiler = make_compiler(jobs=2, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build")
  kernel = T.compile(factory, compiler=compiler)
  if factory is floating_kernel:
    source = np.resize(np.array([0.0, -0.0, 0.25, 0.5, -0.25, np.inf, np.nan], dtype=np.float32), 257)
    expected = []
    for x in source:
      good = bool(np.isfinite(x) and not np.signbit(x))
      domain = float(x) if good else 0.0
      expected.append((np.sin(domain) if good else -17.0) + np.rint(-(domain + 2.5)))
    actual = np.full_like(source, 123)
    kernel(source, actual)
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)
  else:
    source = np.resize(np.array([0, 1, 15, 127, 128, 200, 255], dtype=np.uint8), 19)
    actual = np.full_like(source, 123)
    kernel(source, actual, -1)
    expected = []
    for value in map(int, source):
      rotated = (value >> 1) | ((value & 1) << 7)
      trailing = (value & -value).bit_length() - 1 if value else 8
      expected.append((min(rotated + 100, 255) if value > 100 else 0) ^ trailing)
    np.testing.assert_array_equal(actual, expected)


def test_pointwise_rejects_incompatible_result_and_domain():
  @T.template
  def invalid(A: T.Tensor((5,), dtype=T.float32), B: T.Tensor((5,), dtype=T.float32, access="output")):
    T.store(B, T.mul_hi(T.load(A), 3))

  @T.template
  def invalid_merge(A: T.Tensor((5,), dtype=T.float32), B: T.Tensor((5,), dtype=T.bool_, access="output")):
    x = T.load(A)
    T.store(B, T.isnan(x, mask=x > 0.0, other=7))

  with pytest.raises(DSLError, match="requires integer"):
    T.lower(invalid, target="AVX512")
  with pytest.raises(DSLError, match="other must match"):
    T.lower(invalid_merge, target="AVX512")


def test_pointwise_prefix_uses_logical_row_coordinates(tmp_path):
  @T.template
  def kernel(
    A: T.Tensor((2, 137), dtype=T.uint32),
    Y: T.Tensor((2, 137), dtype=T.uint32, access="output"),
    B: T.Tensor((2, 137), dtype=T.uint32, access="output"),
    limit: int,
  ):
    T.store(Y, T.popcount(T.load(A), first=limit, zero=True))
    singleton = T.popcount(T.load(A[:, :1]), first=1, other=100)
    T.store(B, T.broadcast_to(singleton, (2, 137)))

  compiler = make_compiler(jobs=2, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build")
  compiled = T.compile(kernel, compiler=compiler)
  a = np.full((2, 137), 7, dtype=np.uint32)
  y = np.empty_like(a)
  b = np.empty_like(a)
  for limit in (-1, 0, 67, 136, 180):
    compiled(a, y, b, limit)
    expected = np.broadcast_to(np.where(np.arange(137) < limit, 3, 0), (2, 137))
    np.testing.assert_array_equal(y, expected)
    np.testing.assert_array_equal(b, np.full_like(a, 3))


@pytest.mark.parametrize("dtype", ["int32", "uint64"])
def test_masked_builtin_reductions_share_the_native_reduction_path(tmp_path, dtype):
  @T.template
  def kernel(A: T.Tensor((19,), dtype=dtype), Y: T.Tensor((4,), dtype=dtype, access="output")):
    value = T.load(A)
    active = (value > 0) & (value < 6)
    T.store(Y[0], T.reduce_add(value, mask=active))
    T.store(Y[1], T.reduce_min(value, mask=active))
    T.store(Y[2], T.reduce(value, "max", mask=active))
    T.store(Y[3], T.reduce_min(value, mask=False))

  compiler = make_compiler(jobs=2, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build")
  compiled = T.compile(kernel, compiler=compiler)
  source = np.arange(19, dtype=dtype)
  output = np.empty((4,), dtype=dtype)
  compiled(source, output)
  np.testing.assert_array_equal(output, np.array([15, 1, 5, np.iinfo(dtype).max], dtype=dtype))
  assert "vecops::vec::reduce_add" in compiled.generated_source


@T.template
def sme_addha_kernel(A: T.Tensor((4,), dtype=T.int32), Y: T.Tensor((3, 4), dtype=T.int32, access="output")):
  with T.sme.region():
    T.sme.zero_za()
    rows = T.sme.mask(2, dtype=T.int32)
    columns = T.sme.mask(3, dtype=T.int32)
    T.sme.addha(0, rows, columns, T.sme.load(A))
    T.sme.store_tile(0, Y)


def test_sme_addha_uses_proven_owner_and_column_prefix():
  source = T.lower(sme_addha_kernel, target="SME").artifact.source
  assert "vecops::vec::sme::addha<0, std::int32_t>" in source
  assert "za_active_columns" in source
  assert "vecops::vec::mask_and" in source

  @T.template
  def invalid(A: T.Tensor((4,), dtype=T.int32)):
    with T.sme.region():
      rows = T.sme.mask(2, dtype=T.uint16)
      columns = T.sme.mask(3)
      T.sme.addha(0, rows, columns, T.sme.load(A))

  with pytest.raises(DSLError, match="requires a 32-bit"):
    T.lower(invalid, target="SME")


def test_masked_multi_result_calls_share_lane_population(tmp_path):
  @T.template
  def kernel(
    A: T.Tensor((19,), dtype=T.uint32),
    X: T.Tensor((19,), dtype=T.float32),
    Lo: T.Tensor((19,), dtype=T.uint32, access="output"),
    Hi: T.Tensor((19,), dtype=T.uint32, access="output"),
    S: T.Tensor((19,), dtype=T.float32, access="output"),
    C: T.Tensor((19,), dtype=T.float32, access="output"),
  ):
    a = T.load(A)
    lo, hi = T.mul_lohi(a, a, first=7, other=5)
    x = T.load(X)
    s, c = T.sincospi(x, mask=x >= 0.0, zero=True)
    T.store(Lo, lo)
    T.store(Hi, hi)
    T.store(S, s)
    T.store(C, c)

  compiler = make_compiler(jobs=2, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build")
  compiled = T.compile(kernel, compiler=compiler)
  a = np.arange(19, dtype=np.uint32) + np.uint32(0xC0000200)
  x = np.tile(np.array([0, -0.5, 0.5, 1], dtype=np.float32), 5)[:19].copy()
  lo, hi = np.empty_like(a), np.empty_like(a)
  s, c = np.empty_like(x), np.empty_like(x)
  compiled(a, x, lo, hi, s, c)
  wide = a.astype(np.uint64) ** 2
  logical = np.arange(a.size) < 7
  np.testing.assert_array_equal(lo, np.where(logical, wide.astype(np.uint32), 5))
  np.testing.assert_array_equal(hi, np.where(logical, (wide >> 32).astype(np.uint32), 5))
  np.testing.assert_array_equal(s, np.where(x == 0.5, 1, 0))
  np.testing.assert_array_equal(c, np.where(x == 0, 1, np.where(x == 1, -1, 0)))


def test_masked_operations_do_not_use_unmasked_algebra(tmp_path):
  @T.template
  def kernel(A: T.Tensor((19,), dtype=T.int8), B: T.Tensor((19,), dtype=T.int8, access="output")):
    x = T.load(A)
    smallest = T.min(x, x, first=15, other=11)
    y = T.add(smallest, 100, overflow="saturate")
    T.store(B, T.shl(y, 1, mask=T.lt(x, 0, first=17, zero=True), other=6))

  compiler = make_compiler(jobs=2, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build")
  compiled = T.compile(kernel, compiler=compiler)
  x = np.arange(-18, 1, dtype=np.int8)
  y = np.empty_like(x)
  compiled(x, y)
  minimum = np.where(np.arange(x.size) < 15, x, 11)
  summed = np.clip(minimum.astype(np.int32) + 100, -128, 127)
  expected = np.where(np.arange(x.size) < 17, (2 * summed).astype(np.int8), 6)
  np.testing.assert_array_equal(y, expected)
  assert "vecops::vec::opt::saturate" in compiled.generated_source


def test_open_assumed_interval_excludes_padding(tmp_path):
  @T.template
  def kernel(A: T.Tensor((37,), dtype=T.float32), B: T.Tensor((37,), dtype=T.float32, access="output")):
    domain = T.fp.or_nan(T.fp.interval(0, T.fp.dyadic(1, -1), lower_open=True))
    x = T.assume(T.load(A), domain)
    T.store(B, T.sin(x))

  compiler = make_compiler(jobs=2, cflags=("-UNDEBUG",), cache_dir=tmp_path / "cache", build_dir=tmp_path / "build")
  compiled = T.compile(kernel, compiler=compiler)
  x = np.linspace(0.01, 0.5, 37, dtype=np.float32)
  x[-1] = np.nan
  actual = np.empty_like(x)
  compiled(x, actual)
  np.testing.assert_allclose(actual, np.sin(x), rtol=2e-7, atol=0, equal_nan=True)
  assert "Endpoints::LeftOpen" in compiled.generated_source
  assert "vecops::vec::fp::or_nan" in compiled.generated_source


def test_shift_wide_runtime_count_does_not_wrap_before_native_dispatch(tmp_path):
  @T.template
  def kernel(A: T.Tensor((21,), dtype=T.int32), S: T.Tensor((1,), dtype=T.uint64),
             L: T.Tensor((21,), dtype=T.int32, access="output"),
             R: T.Tensor((21,), dtype=T.int32, access="output")):
    x = T.load(A)
    count = T.load(S[0])
    T.store(L, T.shl(x, count))
    T.store(R, T.shr(x, count, first=20, other=17))

  compiler = make_compiler(jobs=2, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build")
  compiled = T.compile(kernel, compiler=compiler)
  source = np.arange(-10, 11, dtype=np.int32)
  left, right = np.empty_like(source), np.empty_like(source)
  count = np.array([1 << 32], dtype=np.uint64)
  compiled(source, count, left, right)
  np.testing.assert_array_equal(left, 0)
  np.testing.assert_array_equal(right[:-1], np.where(source[:-1] < 0, -1, 0))
  assert right[-1] == 17

  from vecops.language._compiler.frontend.parser import lower
  from vecops.language._debug.interpreter import Interpreter

  ref_left, ref_right = np.empty_like(left), np.empty_like(right)
  ir = lower(kernel.ir)
  Interpreter(ir, dict(A=source, S=count, L=ref_left, R=ref_right)).block(ir.body)
  np.testing.assert_array_equal(ref_left, left)
  np.testing.assert_array_equal(ref_right, right)
