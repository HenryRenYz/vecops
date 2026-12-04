# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Static small products must be pruned before native/cache recipe expansion."""

import pytest
import vecops.language as T
from dsl_test_utils import matrix_test_target
from vecops.language._compiler.backends.cpu import recipes
from vecops.language._compiler.backends.cpu.backend import CPUBackend


def template(*, m=1, n=8, k=64, tiled=True, implementation="auto", configured=False, packing="auto"):
  @T.template
  def kernel(
    A: T.Tensor((m, k), dtype=T.bfloat16),
    B: T.Tensor((k, n), (1, k), T.bfloat16),
    C: T.Tensor((m, n), dtype=T.float32, access="output"),
  ):
    if tiled:
      T.store(C, T.matmul(A, B, implementation=implementation, BM=4 if configured else None, packing=packing))
    else:
      T.store(C, T.dot(A, B, implementation=implementation))

  return kernel


def expanded(monkeypatch, kernel, target):
  calls = []
  original = recipes.expand_helper

  def record(helper, *args, **kwargs):
    calls.append((helper.function.__name__, helper.function.__module__))
    return original(helper, *args, **kwargs)

  monkeypatch.setattr(recipes, "expand_helper", record)
  artifact = CPUBackend().lower(kernel.ir, (), target=matrix_test_target(target))
  return calls, artifact


@pytest.mark.parametrize("target", ("SME", "AVX512"))
@pytest.mark.parametrize("tiled", (False, True))
def test_static_small_auto_never_expands_native_or_cache_wrapper(monkeypatch, target, tiled):
  calls, artifact = expanded(monkeypatch, template(tiled=tiled), target)
  assert [name for name, _ in calls] == ["vector_dot_into"]
  assert "staged SME matrix" not in "\n".join(artifact.lowered.kernel.diagnostics)
  assert "staged AMX matrix" not in "\n".join(artifact.lowered.kernel.diagnostics)


@pytest.mark.parametrize("target,implementation", (("SME", "sme"), ("AVX512", "amx")))
def test_explicit_native_keeps_small_instruction_recipe(monkeypatch, target, implementation):
  calls, _ = expanded(monkeypatch, template(tiled=False, implementation=implementation), target)
  assert any(name == "dot_into" and implementation in module for name, module in calls)


def test_explicit_block_geometry_keeps_cache_wrapper(monkeypatch):
  calls, _ = expanded(monkeypatch, template(configured=True), "AVX512")
  assert [name for name, _ in calls] == ["blocked_dot_into"]


def test_one_static_small_extent_prunes_native_with_dynamic_other_extent(monkeypatch):
  calls, _ = expanded(monkeypatch, template(n=T.dynamic(lower=1)), "SME")
  assert [name for name, _ in calls] == ["blocked_dot_into"]


def test_fully_dynamic_shape_expands_one_native_recipe(monkeypatch):
  calls, _ = expanded(monkeypatch, template(m=T.dynamic(lower=1), n=T.dynamic(lower=1)), "SME")
  assert [name for name, _ in calls] == ["blocked_matrix"]


@pytest.mark.parametrize("packing", ("A", "none"))
def test_explicit_packing_keeps_cache_wrapper(monkeypatch, packing):
  calls, _ = expanded(monkeypatch, template(packing=packing), "AVX512")
  assert [name for name, _ in calls] == ["blocked_dot_into"]


@pytest.mark.parametrize("m,n,k", ((0, 8, 64), (1, 0, 64), (1, 8, 0), (1, 8, 4096)))
def test_empty_and_long_reduction_keep_existing_wrapper(monkeypatch, m, n, k):
  calls, _ = expanded(monkeypatch, template(m=m, n=n, k=k), "AVX512")
  assert [name for name, _ in calls] == ["blocked_dot_into"]


def test_explicit_dynamic_vector_keeps_grouped_dot(monkeypatch):
  _, artifact = expanded(
    monkeypatch,
    template(m=T.dynamic(lower=1), n=T.dynamic(lower=1), implementation="vector"),
    "AVX512",
  )
  assert "vecops::vec::widening_dot" in artifact.source


def test_missing_matrix_feature_selects_vector_before_expansion():
  from dataclasses import replace

  actual = matrix_test_target("AVX512")
  target = replace(actual, matrix_features=tuple(f for f in actual.matrix_features if f != "HAS_AMX_BF16"))
  compiled = CPUBackend().lower(template(m=32, n=32, tiled=False).ir, (), target=target)
  assert not compiled.backend_ir.hardware
  with pytest.raises(TypeError, match="HAS_AMX_BF16"):
    CPUBackend().lower(template(m=32, n=32, implementation="amx").ir, (), target=target)


def test_compiler_flags_remove_amx_before_lowering(tmp_path):
  import platform
  from dsl_test_utils import make_compiler

  if platform.machine() != "x86_64":
    pytest.skip("requires the x86 compiler target")
  compiler = make_compiler(
    target="Native", cache_dir=tmp_path / "cache", build_dir=tmp_path / "build",
    cflags=("-mno-amx-bf16",),
  )
  kernel = T.compile(template(m=32, n=32, tiled=False), compiler=compiler)
  assert not kernel.backend_ir.hardware
  assert "dsl_recipe_dot_fallback" not in kernel.generated_source


@pytest.mark.parametrize("target", ["AVX512", "SME"])
def test_metadata_bound_prunes_native_for_either_spatial_axis(monkeypatch, target):
  short, wide = T.dynamic(lower=1, upper=8), T.dynamic(lower=32)
  for m, n in ((short, wide), (wide, short)):
    with monkeypatch.context() as context:
      calls, _ = expanded(context, template(m=m, n=n, tiled=False), target)
    assert [name for name, _ in calls] == ["vector_dot_into"]
