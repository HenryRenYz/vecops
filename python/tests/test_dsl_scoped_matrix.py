# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Native matrix planning uses bounded coordinates and lexical read versions."""

import numpy as np
import pytest
import vecops.language as T
from dsl_test_utils import matrix_test_target, amx_available_for_test, make_compiler
from vecops._arm_vector_state import VectorState
from vecops.language._compiler import ir as I
from vecops.language._compiler.backends.cpu.backend import CPUBackend
from vecops.language._compiler.ir.traversal import nodes


def _panels(implementation, relation):
  matrix = T.Tensor((17, 32), dtype=T.bfloat16)
  weights = T.Tensor((32, 32), dtype=T.bfloat16)
  planes = T.Tensor((17, 33), dtype=T.bfloat16, access="inout")

  @T.template
  def kernel(a: matrix, b: weights, c: planes):
    for panel in T.serial(2, unroll=1):
      begin = panel * 16
      end = T.min(begin + 16, 32)
      if relation == "shifted":
        prior = T.load(c[:, begin + 1 : begin + 17], dtype=T.float32)
      else:
        prior = T.load(c[:, begin : begin + 16], dtype=T.float32)
      target = c[:, T.max(0, begin) : end]
      if relation == "historical":
        T.store(target, 0)
      value = T.dot(a, b[:, begin:end], implementation=implementation)
      rounded = T.cast(T.cast(value, T.bfloat16), T.float32)
      T.store(target, rounded * prior)

  return kernel


@pytest.mark.parametrize("family,target", (("amx", "AVX512"), ("sme", "SME")))
@pytest.mark.parametrize("relation", ("same", "shifted", "historical"))
def test_native_writeback_needs_coordinates_and_current_version(family, target, relation):
  lowered = CPUBackend().lower(
    _panels(family, relation).ir, (), target=matrix_test_target(target), options={"_vector_state": VectorState(64, 64)}
  )
  selected = f"{family.upper()} matrix writeback reads its current destination lanes"
  assert (selected in lowered.kernel.diagnostics) == (relation == "same")
  if family == "sme":
    assert any(
      isinstance(node, I.ArchitectureCall) and node.operation == "sme.apply"
      for node in nodes(lowered.kernel.body)
    ) == (relation == "same")


@pytest.mark.skipif(not amx_available_for_test(), reason="native AMX BF16 hardware is required")
@pytest.mark.parametrize("implementation,target", (("amx", "Native"), ("auto", "AVX512")))
@pytest.mark.parametrize("relation", ("same", "shifted", "historical"))
def test_writeback_preserves_bfloat16_rounding_and_aliases(tmp_path, relation, implementation, target):
  bf16 = pytest.importorskip("ml_dtypes").bfloat16
  rng = np.random.default_rng(50)
  a = rng.uniform(-1, 1, size=(17, 32)).astype(bf16)
  b = rng.uniform(-1, 1, size=(32, 32)).astype(bf16)
  c = rng.uniform(-1, 1, size=(17, 33)).astype(bf16)
  prior = c[:, 1:].astype(np.float32) if relation == "shifted" else c[:, :32].astype(np.float32)
  rounded = (a.astype(np.float32) @ b.astype(np.float32)).astype(bf16).astype(np.float32)
  expected = (rounded * prior).astype(bf16)
  compiler = make_compiler(target=target, jobs=2, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build")
  T.compile(_panels(implementation, relation), compiler=compiler)(a, b, c)
  np.testing.assert_array_equal(c[:, :32], expected)


@pytest.mark.parametrize("shape", [(41, 1, 33), (1, 37, 33)])
def test_raw_matmul_uses_scalar_gemv_writeback(tmp_path, shape):
  m, n, k = shape

  @T.template
  def kernel(a: T.Tensor((m, k), dtype=T.float32),
             b: T.Tensor((k, n), (1, k), dtype=T.float32),
             c: T.Tensor((m, n), dtype=T.float32, access="inout")):
    T.store(c, T.matmul(a, b) * 0.5 + T.load(c) * 0.25)

  compiler = make_compiler(jobs=2, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build")
  compiled = T.compile(kernel, compiler=compiler)
  assert "raw FP32 matrix uses a scalar GEMV writeback" in compiled.kernel_ir.diagnostics
  rng = np.random.default_rng(52)
  a = rng.uniform(-1, 1, size=(m, k)).astype(np.float32)
  b = rng.uniform(-1, 1, size=(n, k)).astype(np.float32).T
  c = rng.uniform(-1, 1, size=(m, n)).astype(np.float32)
  expected = a @ b * 0.5 + c * 0.25
  compiled(a, b, c)
  np.testing.assert_allclose(c, expected, atol=1e-6, rtol=1e-5)


def test_gemv_reads_old_operand_when_output_overlaps_later_rows(tmp_path):
  m, k = 17, 33

  @T.template
  def kernel(a: T.Tensor((m, k), dtype=T.float32),
             b: T.Tensor((k, 1), (1, k), dtype=T.float32),
             c: T.Tensor((m, 1), (k, 1), dtype=T.float32, access="output")):
    T.store(c, T.matmul(a, b))

  compiler = make_compiler(jobs=2, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build")
  compiled = T.compile(kernel, compiler=compiler)
  a = np.arange((m + 1) * k, dtype=np.float32).reshape(m + 1, k) / 64
  b = (np.arange(k, dtype=np.float32) / 128).reshape(1, k).T
  expected = a[:-1] @ b
  compiled(a[:-1], b, a[1:, :1])
  np.testing.assert_allclose(a[1:, :1], expected, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("shape", [(41, 3, 3), (3, 41, 3)])
def test_raw_matmul_vectorizes_short_k_along_both_axes(tmp_path, shape):
  m, n, k = shape

  @T.template
  def kernel(a: T.Tensor((m, k), dtype=T.float32),
             b: T.Tensor((k, n), dtype=T.float32),
             c: T.Tensor((m, n), dtype=T.float32, access="inout"),
             bias: T.Tensor((n,), dtype=T.float32)):
    T.store(c, T.matmul(a, b) * 0.5 + T.load(c) * 0.25 + T.load(bias))

  compiler = make_compiler(jobs=2, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build")
  compiled = T.compile(kernel, compiler=compiler)
  assert "raw FP32 matrix uses unrolled short-K vector writeback" in compiled.kernel_ir.diagnostics
  rng = np.random.default_rng(53)
  a = rng.uniform(-1, 1, size=(m, k)).astype(np.float32)
  b = rng.uniform(-1, 1, size=(k, n)).astype(np.float32)
  c = rng.uniform(-1, 1, size=(m, n)).astype(np.float32)
  bias = rng.uniform(-1, 1, size=n).astype(np.float32)
  expected = a @ b * 0.5 + c * 0.25 + bias
  compiled(a, b, c, bias)
  np.testing.assert_allclose(c, expected, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("shape", [(65, 513, 65), (513, 65, 65)])
def test_sme_selects_bounded_raw_panels_for_both_resident_roles(shape):
  m, n, k = shape

  @T.template
  def kernel(a: T.Tensor((m, k), dtype=T.float32),
             b: T.Tensor((k, n), (1, k), dtype=T.float32),
             c: T.Tensor((m, n), dtype=T.float32, access="output"), alpha: T.float32):
    T.store(c, T.matmul(a, b) * alpha)

  lowered = CPUBackend().lower(kernel.ir, (), target="SME", options={"_vector_state": VectorState(64, 64)})
  assert "SME matrix has a bounded full-K cache candidate" in lowered.kernel.diagnostics
