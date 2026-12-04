# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Per-row quantization preserves conversion and modular matrix sums."""

import numpy as np
import vecops.language as T
from dsl_test_utils import make_compiler
from vecops.language._compiler.backends.cpu.backend import CPUBackend


def template():
  m, n, k, capacity = (T.dynamic(lower=0) for _ in range(4))
  a0, a1 = T.dynamic(), T.dynamic()

  @T.template
  def kernel(A: T.Tensor((m, k), (a0, a1), T.float32), BP: T.Tensor((capacity,), dtype=T.int8),
             R: T.Tensor((m, 1), dtype=T.float32), Z: T.Tensor((1,), dtype=T.int32),
             D: T.Tensor((1, n), dtype=T.int32), C: T.Tensor((m, n), dtype=T.int32, access="output")):
    q = T.library.quantize_per_row_u8(T.load(A), T.load(R), T.element_at(T.load(Z), (0,)))
    b = T.packed_view(BP, (k, n), side="B", format="dense")
    T.store(C, T.dot(q, b, acc=T.load(D)))

  return kernel


def test_runtime_quantization_can_feed_a_portable_grouped_dot():
  source = CPUBackend().lower(template().ir, (), target="AVX512").source
  assert "vecops::vec::widening_dot" in source
  assert ".with_resources(" not in source
  assert "packed input buffer too small" in source


def test_native_runtime_quant_tail_poison_nonfinite_modulo_and_alias(tmp_path):
  compiler = make_compiler(target="Native", jobs=2, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build")
  compiled = T.compile(template(), compiler=compiler)
  for m, n, k in [(2, 35, 7), (3, 5, 0), (1, 1, 1), (1, 17, 9)]:
    a = np.resize(np.asarray([-np.inf, -300.5, -0.5, 0.5, 12.9, 255.9, np.inf, np.nan], np.float32), m * k).reshape(m, k)
    scales = np.ones((m, 1), np.float32)
    zp = np.asarray([3], np.int32)
    weights = ((np.arange(k * n).reshape(k, n) % 11) - 5).astype(np.int8)
    packed = np.concatenate((weights.T.copy().ravel(), np.full((32,), 127, dtype=np.int8)))
    initial = np.full((1, n), 0x7FFFFFFF, np.int32)
    output = np.empty((m, n), np.int32)
    output[0] = initial[0]
    seed_alias = output[:1]
    with np.errstate(invalid="ignore"):
      affine = a * scales + zp.astype(np.float32)
      q = np.clip(np.where(np.isnan(affine), 0, affine), 0, 255).astype(np.uint8)
    expected = q.astype(np.int64) @ weights.astype(np.int64) + initial.astype(np.int64)
    expected = (expected & 0xFFFFFFFF).astype(np.uint32).view(np.int32)
    compiled.operator.native(a, packed.reshape(-1), scales, zp, seed_alias, output,
                             **compiled._core.specialization_values)
    np.testing.assert_array_equal(output, expected)
