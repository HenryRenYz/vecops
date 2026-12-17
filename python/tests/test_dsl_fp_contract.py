# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""The generated DSL target, not source C++ or global flags, owns FP policy."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import vecops
import vecops.language as T
from dsl_test_utils import make_compiler
from vecops._arm_vector_state import VectorState
from vecops._compiler import Compiler
from vecops.language._compiler import driver
from vecops.language._compiler.cache import _compiler_key
from vecops.language._debug.report import DebugInfo


@pytest.mark.parametrize("state", (VectorState(None, None), VectorState(32, 64)))
def test_strict_dsl_target_is_an_independent_frozen_compiler(monkeypatch, state):
  monkeypatch.setattr("vecops._arm_vector_state.get_vector_state", lambda: state)
  # This policy unit supplies synthetic ARM state even on x86. Compatibility
  # probing belongs to the native toolchain tests, not this frozen-copy check.
  monkeypatch.setattr("vecops._compiler_compat.scalable_sink_flags", lambda _: ())
  original = Compiler(cflags=("-O3", "-ffp-contract=fast"), environment={"CXXFLAGS": "-fno-math-errno"})
  frozen = original.snapshot()
  handle = object()
  frozen._native_compiler = handle
  before = _compiler_key(frozen)
  strict = driver._strict_dsl_compiler(frozen)
  assert strict is not frozen and strict.snapshot() is strict
  assert strict.cflags == ("-O3", "-ffp-contract=fast", "-ffp-contract=off")
  assert strict._configuration_policy().cflags == frozen.cflags
  assert strict._translation_unit_cflags == ("-ffp-contract=off",)
  assert original.cflags == frozen.cflags == ("-O3", "-ffp-contract=fast")
  assert strict.environment == frozen.environment
  assert strict.environment is not frozen.environment
  assert strict.vector_state == frozen.vector_state == state
  assert strict.build_events is frozen.build_events is original.build_events
  assert strict._native_compiler is None and frozen._native_compiler is handle
  assert _compiler_key(strict) != before == _compiler_key(frozen)


@pytest.mark.parametrize("generated", (False, True))
def test_compile_policy_only_applies_to_generated_dsl(monkeypatch, tmp_path, generated):
  """Exercise the driver branch while keeping this policy test build-free."""
  from vecops.language._debug import report

  source = tmp_path / "source.cpp"
  source.write_text("// C++ reference, untouched FP policy\n")

  def kernel():
    pass

  template = T.template(kernel) if generated else T.template(source=source)(kernel)
  compiler = Compiler(cflags=("-ffp-contract=on",), cache_dir=tmp_path / "cache")
  # Snapshot may add a target/compiler compatibility flag on ARM. Strict DSL
  # rounding appends its policy after that existing, shared configuration.
  source_flags = compiler.snapshot().cflags
  monkeypatch.setattr(driver, "_source_identity", lambda _ir: "fp-policy-source")
  monkeypatch.setattr(driver, "_build_definition", lambda *_args, **_kwargs: (object(), {}, ()))
  monkeypatch.setattr(driver, "CompiledKernel", lambda _core, _template: SimpleNamespace())
  monkeypatch.setattr(driver, "Operator", lambda *_args, **_kwargs: SimpleNamespace())
  monkeypatch.setattr(
    report,
    "lower",
    lambda *_args, **_kwargs: SimpleNamespace(
      artifact=SimpleNamespace(
        kernel=SimpleNamespace(diagnostics=()), lowered=None, backend_ir=None, source="// generated DSL\n"
      ),
      debug=DebugInfo(),
    ),
  )
  import vecops._identity as identity

  monkeypatch.setattr(identity, "compiler_identity", lambda selected: repr(selected.cflags))
  monkeypatch.setattr(identity, "implementation_identity", lambda: "fp-policy-implementation")
  monkeypatch.setattr(identity, "include_roots", lambda _compiler: ())
  monkeypatch.setattr(identity, "source_inputs", lambda *_args, **_kwargs: (("source", "same"),))
  driver._compile_cache.clear()
  result = driver.compile(template, compiler=compiler, _declare=True)
  expected_flags = (*source_flags, "-ffp-contract=off") if generated else source_flags
  assert result.debug.compiler.cflags == expected_flags
  assert compiler.cflags == ("-ffp-contract=on",)
  assert result.debug._validate_cache()
  compiler.cflags = ("-O2",)
  assert not result.debug._validate_cache()


def _pointwise(*, path, fma, output):
  descriptor = T.Vector(T.float32, N=37)

  @T.template
  def kernel(
    A: T.Tensor((37,), dtype=T.float64),
    Scale: T.Tensor((37,), dtype=T.float32),
    Bias: T.Tensor((37,), dtype=T.float32),
    C: T.Tensor((37,), dtype=output, access="output"),
  ):
    if path == "scalar":
      for i in T.serial(37, unroll=2):
        x = T.load(A[i], dtype=T.float32)
        scale, bias = T.load(Scale[i]), T.load(Bias[i])
        C[i] = T.fmadd(x, scale, bias) if fma else x * scale + bias
    elif path == "vector":
      x = T.load(A, dtype=T.float32, vector=descriptor)
      scale = T.load(Scale, vector=descriptor)
      bias = T.load(Bias, vector=descriptor)
      T.store(C, T.fmadd(x, scale, bias) if fma else x * scale + bias)
    else:
      x, scale, bias = T.load(A, dtype=T.float32), T.load(Scale), T.load(Bias)
      T.store(C, T.fmadd(x, scale, bias) if fma else x * scale + bias)

  return kernel


@pytest.fixture(scope="module")
def pointwise_kernels(tmp_path_factory):
  root = tmp_path_factory.mktemp("dsl-fp-contract")
  compiler = make_compiler(
    target="Native", jobs=4, cache_dir=root / "cache", build_dir=root / "build", cflags=("-ffp-contract=fast",)
  )
  result = {}
  with vecops.collect_compile_requests() as collector:
    for path in ("scalar", "vector", "tile"):
      for fma in (False, True):
        for output in ("float32", "uint8"):
          compiled = T.compile(_pointwise(path=path, fma=fma, output=output), compiler=compiler)
          result[path, fma, output] = compiled
          compiled.operator(
            vecops.TensorMeta((37,), dtype=vecops.float64),
            vecops.TensorMeta((37,), dtype=vecops.float32),
            vecops.TensorMeta((37,), dtype=vecops.float32),
            vecops.TensorMeta((37,), dtype=getattr(vecops, output)),
            **compiled._core.specialization_values,
          )
  vecops.compile_batch(collector.requests, parallelism=4, execution_parallelism=1)
  return result


@pytest.mark.parametrize("path", ("scalar", "vector", "tile"))
@pytest.mark.parametrize("fma", (False, True))
@pytest.mark.parametrize("output", ("float32", "uint8"))
def test_pointwise_native_strict_and_explicit_fma(pointwise_kernels, path, fma, output):
  compiled = pointwise_kernels[path, fma, output]
  # Exactly representable F32 inputs, including a separating rounding case.
  a = np.resize(np.array([-1.0000001192092896, np.nan, np.inf, -np.inf, 0, 126, 127, 128, -4], dtype="float64"), 37)
  scale = np.full(37, 1.9999998807907104, dtype="float32")
  bias = np.full(37, 3, dtype="float32")
  if output == "uint8":
    # Keep this FP-contraction oracle independent of backend nonfinite float-
    # to-integer conventions. F32 output still probes NaN and both infinities.
    # Scalar C++ casts additionally require their result in the integer range;
    # vector/tile output exercises finite saturating narrowing as well.
    values = (
      [-1.0000001192092896, 0, 1, 2, 8, 16, 63, 64, 126]
      if path == "scalar"
      else [-1.0000001192092896, -1000, -4, 0, 126, 127, 128, 255, 1000]
    )
    a = np.resize(np.array(values, dtype="float64"), 37)
  with np.errstate(invalid="ignore", over="ignore"):
    x = a.astype("float32")
    expected = (
      np.float32(x.astype("float64") * scale.astype("float64") + bias.astype("float64"))
      if fma
      else np.float32(np.float32(x * scale) + bias)
    )
    assert int(expected[0]) == (0 if fma else 1)
    if output == "uint8":
      expected = np.clip(np.trunc(np.nan_to_num(expected, nan=0, posinf=255, neginf=0)), 0, 255).astype("uint8")
  c = np.empty(37, dtype=output)
  compiled.operator.native(a, scale, bias, c, **compiled._core.specialization_values)
  np.testing.assert_array_equal(c, expected)
  commands = compiled.debug.artifacts()
  assert commands, "retain the actual per-kernel compile command, not a source-only assertion"
  assert all("-ffp-contract=off" in command["command"]["command"] for command in commands)
  assert compiled.operator.compiler.cflags[-1] == "-ffp-contract=off"


@T.func
def _fused_family(a, b, c, out, enabled):
  T.store(out[0], T.fmadd(a, b, c))
  T.store(out[1], T.fmsub(a, b, c))
  T.store(out[2], T.fnmadd(a, b, c))
  T.store(out[3], T.fnmsub(a, b, c))
  T.store(out[4], T.fmadd(a, b, c, mask=enabled))
  T.store(out[5], T.fmsub(a, b, c, mask=enabled, other=b))
  T.store(out[6], T.fnmadd(a, b, c, mask=enabled, zero=True))


def fused_family_template(dtype, path, extent=19):
  @T.template
  def kernel(
    A: T.Tensor((extent,), dtype=dtype),
    B: T.Tensor((extent,), dtype=dtype),
    C: T.Tensor((extent,), dtype=dtype),
    M: T.Tensor((extent,), dtype=T.bool_),
    Out: T.Tensor((7, extent), dtype=dtype, access="output"),
  ):
    if path == "scalar":
      for i in T.serial(extent, unroll=1):
        _fused_family(T.load(A[i]), T.load(B[i]), T.load(C[i]), Out[:, i], T.load(M[i]))
    else:
      _fused_family(T.load(A), T.load(B), T.load(C), Out, T.load(M))

  return kernel


@pytest.fixture(scope="module")
def software_fma_compiler(tmp_path_factory):
  root = tmp_path_factory.mktemp("fused-software")
  return make_compiler(target="Scalar", jobs=4, cache_dir=root / "cache", build_dir=root / "build")


@pytest.mark.parametrize("path,target", [("scalar", "Native"), ("tile", "Native"), ("tile", "Scalar")])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_fused_family_interprets_and_executes_with_single_rounding(path, target, dtype, compiler, software_fma_compiler):
  extent = 19
  # (1+eps)*(1-eps) is exactly 1-eps^2. An intermediate rounding
  # would produce 1, losing the nonzero residual for each sign variant.
  epsilon = np.finfo(dtype).eps.item()
  residue = epsilon**2
  midpoint_bias = -(2.0**-90) if dtype == "float32" else -(2.0**-140)
  a = np.resize(np.array([1 + epsilon, 1 + epsilon, -0.0, 0.0, np.inf, np.nan, 1 + epsilon], dtype=dtype), extent)
  b = np.resize(np.array([1 - epsilon, 1 - epsilon, 1, 1, 0, 1, 1.5], dtype=dtype), extent)
  c = np.resize(np.array([-1, 1, -0.0, 0.0, 2, 1, midpoint_bias], dtype=dtype), extent)
  midpoint_lo = 1.5 + epsilon
  midpoint_hi = 1.5 + 2 * epsilon
  oracle = np.array([
    [-residue, 2, -0.0, 0.0, np.nan, np.nan, midpoint_lo],
    [2, -residue, 0.0, 0.0, np.nan, np.nan, midpoint_hi],
    [-2, residue, 0.0, 0.0, np.nan, np.nan, -midpoint_hi],
    [residue, -2, 0.0, -0.0, np.nan, np.nan, -midpoint_lo],
  ], dtype=dtype)
  expected = oracle[:, np.arange(extent) % oracle.shape[1]]
  enabled = np.arange(extent) % 3 != 1
  expected = np.vstack((
    expected,
    np.where(enabled, expected[0], a),
    np.where(enabled, expected[1], b),
    np.where(enabled, expected[2], 0),
  )).astype(dtype)
  selected = software_fma_compiler if target == "Scalar" else compiler
  compiled = T.compile(fused_family_template(dtype, path), compiler=selected)
  for run in (compiled.interpret, compiled):
    actual = np.empty((7, extent), dtype=dtype)
    run(a, b, c, enabled, actual)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(np.signbit(actual[expected == 0]), np.signbit(expected[expected == 0]))


@pytest.mark.parametrize("name", ["fmadd", "fmsub", "fnmadd", "fnmsub"])
@pytest.mark.parametrize("dtype", [T.int32, T.float16, T.bfloat16, T.bool_])
def test_fused_family_rejects_unsupported_operand_types(name, dtype):
  operation = getattr(T, name)
  assert not hasattr(T, "fma")

  with pytest.raises(TypeError, match=rf"T\.{name} requires (float32 or float64|numeric) operands"):
    @T.template
    def kernel(A: T.Tensor((17,), dtype=dtype), C: T.Tensor((17,), dtype=T.float32, access="output")):
      value = T.load(A)
      T.store(C, operation(value, value, value))

    kernel.lower()
