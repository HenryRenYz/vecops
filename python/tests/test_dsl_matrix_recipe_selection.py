# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Matrix recipe and alias preservation coverage."""

import pytest
import vecops.language as T
from vecops.language._compiler import ir as I
from vecops.language._compiler.backends.cpu.backend import CPUBackend
from vecops.language._compiler.ir.traversal import children


def template(tiled=False, implementation="auto"):
  m, n, k = T.Dynamic(name="m"), T.Dynamic(name="n"), T.Dynamic(name="k")

  @T.template
  def kernel(
    A: T.Tensor((m, k), (T.dynamic(), T.dynamic()), T.bfloat16),
    B: T.Tensor((k, n), (T.dynamic(), T.dynamic()), T.bfloat16),
    C: T.Tensor((m, n), (T.dynamic(), T.dynamic()), T.float32, access="output"),
  ):
    if tiled:
      value = T.matmul(A, B, implementation=implementation)
    else:
      value = T.dot(A, B, implementation=implementation)
    T.store(C, value)

  return kernel


def nodes(block):
  for node in block.statements:
    yield node
    for child in children(node):
      yield from nodes(child)


def numeric_template():
  m, n, k = T.Dynamic(name="m"), T.Dynamic(name="n"), T.Dynamic(name="k")

  @T.template
  def kernel(
    A: T.Tensor((m, k), (T.dynamic(), T.dynamic()), T.bfloat16),
    B: T.Tensor((k, n), (T.dynamic(), T.dynamic()), T.bfloat16),
    Prior: T.Tensor((1, n), (T.dynamic(), T.dynamic()), T.float32),
    C: T.Tensor((m, n), (T.dynamic(), T.dynamic()), T.float32, access="output"),
  ):
    result = T.dot(A, B, acc=T.load(Prior))
    T.store(C, result * 2 + T.indices((m, n), axis=0) + T.indices((m, n), axis=1))

  return kernel


def check_native_tail_seed_epilogue_and_alias(native, m, n, k, alias):
  import numpy as np

  bf16 = pytest.importorskip("ml_dtypes").bfloat16
  a = np.empty((m, k), dtype=bf16)
  b = np.empty((k, n), dtype=bf16)
  c = np.empty((m, n), dtype=np.float32)
  backing = None
  if alias in {"A", "B"}:
    shape = (m, k) if alias == "A" else (k, n)
    backing = np.full(max(m * n * 4, shape[0] * shape[1] * 2) + 64, 0xA5, dtype=np.uint8)
    source = np.ndarray(shape, dtype=bf16, buffer=backing)
    c = np.ndarray((m, n), dtype=np.float32, buffer=backing)
    if alias == "A":
      a = source
    else:
      b = source
  a[:] = (np.arange(m * k).reshape(m, k) % 7 - 3) / 8
  b[:] = (np.arange(k * n).reshape(k, n) % 9 - 4) / 8
  prior = c[:1]
  prior[:] = np.arange(n) / 8
  expected = (
    (a.astype(np.float64) @ b.astype(np.float64) + prior.copy()) * 2 + np.arange(m)[:, None] + np.arange(n)[None, :]
  )
  before = backing.copy() if backing is not None else None
  native.operator.native(a, b, prior, c, **native._core.specialization_values)
  np.testing.assert_allclose(c, expected.astype(np.float32), rtol=2e-6, atol=1e-7)
  if backing is not None:
    np.testing.assert_array_equal(backing[m * n * 4 :], before[m * n * 4 :])


@pytest.mark.parametrize("target", ["AVX512", "SME"])
def test_explicit_vector_recipe_retains_inline_dispatch(target):
  artifact = CPUBackend().lower(
    template(implementation="vector").ir, (), target=target
  )
  assert not any(isinstance(node, I.ExitRegion) and node.outlined for node in nodes(artifact.kernel.body))


@pytest.mark.parametrize("target", ["AVX512", "SME"])
def test_pointwise_kernel_keeps_default_mask_normalization(target):
  @T.template
  def pointwise(
    A: T.Tensor((17,), dtype=T.float32),
    C: T.Tensor((17,), dtype=T.float32, access="output"),
  ):
    T.store(C, T.load(A) + 1)

  artifact = CPUBackend().lower(pointwise.ir, (), target=target)
