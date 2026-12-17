# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Native register calls share results across vector slots and preserve block geometry."""

import re

import numpy as np
import pytest
import vecops.language as T
from dsl_test_utils import assert_no_vec_mask_arrays
from vecops.language._compiler import ir as I
from vecops.language._compiler.backends.cpu.backend import CPUBackend
from vecops.language._compiler.backends.cpu.cpp.emitter import CPUEmitter
from vecops.language._compiler.frontend.diagnostics import DSLError
from vecops.language._compiler.ir.traversal import nodes
from vecops.language._compiler.lowering.tile_to_vector import lower_region


@T.template
def wide_product(
  A: T.Tensor((33,), dtype=T.uint64),
  B: T.Tensor((33,), dtype=T.uint64),
  L: T.Tensor((33,), dtype=T.uint64, access="output"),
  H: T.Tensor((33,), dtype=T.uint64, access="output"),
):
  lo, hi = T.mul_lohi(T.load(A), T.load(B))
  T.store(L, lo)
  T.store(H, hi)


@pytest.mark.parametrize("target", ["AVX512", "SVE"])
@pytest.mark.parametrize("full", [False, True])
def test_register_outputs_share_one_native_call(target, full):
  artifact = CPUBackend().lower(wide_product.ir, (), target=target)
  results = {}
  for expr in nodes(artifact.kernel.body):
    if isinstance(expr, I.Expr) and expr.op == "intrinsic_result":
      results.setdefault(expr.data.index, expr)
  lo, hi = results[0], results[1]
  region = lower_region(lo.type.shape, lo.type.dtype, (lo, hi), unroll=1, manager=artifact.lowered.manager)
  emitter = CPUEmitter(artifact.backend_ir)
  tag = emitter.state_tag(lo.type.dtype, True, 0)
  names = emitter.emit_operations(region, (tag,), (("0",),), ("3",), full=full)
  source = "\n".join(emitter.lines)
  assert source.count("vecops::vec::mul_lohi(") == 1
  assert names[0] != names[1]
  assert_no_vec_mask_arrays(artifact.source)


def test_native_mul_lohi_tail(compiler):
  kernel = T.compile(wide_product, compiler=compiler)
  a = np.array([2**64 - n * 33 - 1 for n in range(33)], dtype=np.uint64)
  b = a[::-1].copy()
  lo, hi = np.empty_like(a), np.empty_like(a)
  kernel(a, b, lo, hi)
  expected = [int(x) * int(y) for x, y in zip(a, b)]
  np.testing.assert_array_equal(lo, np.array([x & (2**64 - 1) for x in expected], dtype=np.uint64))
  np.testing.assert_array_equal(hi, np.array([x >> 64 for x in expected], dtype=np.uint64))


def test_native_trig_and_random_register_calls(compiler):
  @T.template
  def kernel(
    A: T.Tensor((33,), dtype=T.float32),
    Z: T.Tensor((33,), dtype=T.uint32),
    S: T.Tensor((33,), dtype=T.float32, access="output"),
    C: T.Tensor((33,), dtype=T.float32, access="output"),
    P: T.Tensor((33,), dtype=T.uint32, access="output"),
    U: T.Tensor((33,), dtype=T.float64, access="output"),
    G: T.Tensor((33,), dtype=T.float64, access="output"),
  ):
    s, c = T.sincospi(T.load(A), accuracy="strict", assume=T.fp.interval(-0.5, 0.5))
    z = T.load(Z)
    r0, r1 = T.threefry2(z, z, 0, 0)
    x, y = T.box_muller(z, z, dtype=T.float64)
    T.store(S, s)
    T.store(C, c)
    T.store(P, r0)
    T.store(U, T.uniform_closed_open(r1, dtype=T.float64))
    T.store(G, T.gaussian_inverse_cdf(z, dtype=T.float64) + x + y)

  compiled = T.compile(kernel, compiler=compiler)
  a = np.linspace(-0.5, 0.5, 33, dtype=np.float32)
  z = np.zeros(33, dtype=np.uint32)
  s, c = np.empty_like(a), np.empty_like(a)
  p, u, g = np.empty_like(z), np.empty(33), np.empty(33)
  compiled(a, z, s, c, p, u, g)
  np.testing.assert_allclose(s, np.sin(np.pi * a), atol=1e-7)
  np.testing.assert_allclose(c, np.cos(np.pi * a), atol=1e-7)
  np.testing.assert_array_equal(p, np.uint32(0x6B200159))
  np.testing.assert_array_equal(u, 0x99BA4EFE * 2.0**-32)
  assert np.isfinite(g).all()


def test_native_aes_block_projection_and_tail(compiler):
  @T.template
  def kernel(A: T.Tensor((2, 48), dtype=T.uint8), O: T.Tensor((2, 46), dtype=T.uint8, access="output")):
    a = T.load(A)
    b = T.aes.inv_mix_columns(T.aes.mix_columns(a))
    T.store(O, b[:, 1:47])

  compiled = T.compile(kernel, compiler=compiler)
  a = np.arange(96, dtype=np.uint8).reshape(2, 48)
  o = np.empty((2, 46), dtype=np.uint8)
  compiled(a, o)
  np.testing.assert_array_equal(o, a[:, 1:47])


def test_native_aes_shifted_in_place_blocks(compiler):
  @T.template
  def kernel(A: T.Tensor((49,), dtype=T.uint8, access="inout")):
    a = T.load(A[:48])
    restored = T.aes.inv_mix_columns(T.aes.mix_columns(a))
    T.store(A[1:], restored)

  compiled = T.compile(kernel, compiler=compiler)
  a = np.arange(49, dtype=np.uint8) * 7
  original = a.copy()
  compiled(a)
  np.testing.assert_array_equal(a[1:], original[:-1])
  assert a[0] == original[0]


def test_sve_block_snapshot_selects_invariant_base():
  @T.template
  def kernel(
    A: T.Tensor((48,), dtype=T.uint8),
    K: T.Tensor((48,), dtype=T.uint8),
    O: T.Tensor((48,), dtype=T.uint8, access="output"),
  ):
    T.store(O, T.aes.enc_round(T.load(A), T.load(K)))

  source = CPUBackend().lower(kernel.ir, (), target="SVE").source
  bases = re.findall(r"const auto\* (dsl_c_snapshot_base_\d+) = .*;", source)
  assert len(bases) == 2
  for name in bases:
    assert re.search(rf"vecops::vec::load_convert\([^;]*\({name} \+", source)


def test_philox_fixed_vector_result_geometry():
  @T.template
  def kernel(A: T.Tensor((8,), dtype=T.uint32), O: T.Tensor((8,), dtype=T.uint32, access="output")):
    x = T.load(A, vector=T.Vector(T.uint32, N=8))
    a, b, c, d = T.philox4(x, x, x, x, 0, 0)
    T.store(O, a ^ b ^ c ^ d)

  for target in ("AVX512", "SVE"):
    artifact = CPUBackend().lower(kernel.ir, (), target=target)
    projections = [
      e
      for e in nodes(artifact.kernel.body)
      if isinstance(e, I.Expr) and e.op == "intrinsic_result" and e.data.call.signature.name == "philox4"
    ]
    assert {e.data.index for e in projections} == {0, 1, 2, 3}
    assert all(isinstance(e.type, I.VectorType) and e.type.tag.N == 8 for e in projections)
    assert_no_vec_mask_arrays(artifact.source)


def test_reject_incomplete_aes_block():
  @T.template
  def kernel(A: T.Tensor((17,), dtype=T.uint8), O: T.Tensor((17,), dtype=T.uint8, access="output")):
    T.store(O, T.aes.mix_columns(T.load(A)))

  with pytest.raises(DSLError, match="complete 16-byte blocks"):
    T.lower(kernel)


@pytest.mark.parametrize(
  "key_bytes,expected",
  [
    (16, "69c4e0d86a7b0430d8cdb78070b4c55a"),
    (24, "dda97ca4864cdfe06eaf70a0ec0d7191"),
    (32, "8ea2b7ca516745bfeafc49904b496089"),
  ],
)
def test_native_aes_key_schedule_and_counter(compiler, key_bytes, expected):
  @T.template
  def kernel(
    A: T.Tensor((16,), dtype=T.uint8),
    K: T.Tensor((key_bytes,), dtype=T.uint8),
    O: T.Tensor((16,), dtype=T.uint8, access="output"),
  ):
    expanded = T.aes.expand_key(T.load(K))
    T.store(O, T.aes_counter(T.load(A), expanded, shared_key=True))

  source = CPUBackend().lower(kernel.ir, (), target="AVX512").source
  assert source.count("vecops::vec::aes::expand_key(") == 1
  assert_no_vec_mask_arrays(source)
  compiled = T.compile(kernel, compiler=compiler)
  a = np.arange(16, dtype=np.uint8) * 17
  k = np.arange(key_bytes, dtype=np.uint8)
  o = np.empty_like(a)
  compiled(a, k, o)
  assert o.tobytes().hex() == expected


def test_scalar_multi_result_uses_native_options(compiler):
  @T.template
  def kernel(A: T.Tensor((1,), dtype=T.float32), Y: T.Tensor((2,), dtype=T.float32, access="output")):
    x = T.load(A[0])
    s, c = T.sincospi(x, mask=x >= 0, other=-3, assume=T.fp.interval(0, 0.5))
    T.store(Y[0], s)
    T.store(Y[1], c)

  compiled = T.compile(kernel, compiler=compiler)
  assert compiled.generated_source.count("vecops::vec::sincospi(") == 1
  out = np.empty(2, dtype=np.float32)
  for value, expected in ((0.5, (1, 0)), (-5.0, (-3, -3))):
    compiled(np.asarray([value], dtype=np.float32), out)
    np.testing.assert_array_equal(out, expected)
