# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Additional C++ translation units are linked and attested as recipe inputs."""
import json
import subprocess
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import vecops
import vecops.language as T
from vecops import _prepare_cache
from vecops._precompile import CompileRequestCollector, collect_compile_requests


def _compiled_sources(build_dir):
  graph = next(build_dir.glob("kernel-batch-*/build/build.ninja"))
  commands = subprocess.check_output(["ninja", "-C", str(graph.parent), "-t", "compdb", "compile"], text=True)
  return {Path(item["file"]).name for item in json.loads(commands)}


def test_translation_unit_attested_and_restored(tmp_path):
  entry = tmp_path / "entry.cpp"
  stage = tmp_path / "stage.cpp"
  entry.write_text(
    """float companion(float);
void __kernel__(auto x, auto y) {
  for (vecops::nint_t i = 0; i < vecops::spec::N; ++i)
    y.data()[i] = companion(x.data()[i]);
}
#ifndef VECOPS_SOURCE_HAS_TRANSLATION_UNITS
#include "stage.cpp"
#endif
"""
  )
  stage.write_text(
    """#include "vecops_spec.h"
float companion(float x) { return x + static_cast<float>(vecops::spec::N); }
"""
  )
  # Exercise Clang's split linker argument even with a GNU host compiler.
  shared = tmp_path / "shared.d"
  compiler = vecops.Compiler(target="Scalar", cache_dir=tmp_path / "cache",
                             build_dir=tmp_path / "build", jobs=2,
                             ldflags=("-Xlinker", f"--dependency-file={shared}"))

  @T.jit(out_idx=[1])
  def factory(N):
    @T.template(source=entry, translation_units=("stage.cpp",), compiler=compiler)
    def kernel(x: T.Tensor((N,), (1,), vecops.float32), y: T.Tensor((N,), (1,), vecops.float32)):
      N

    return kernel

  x = np.arange(5, dtype=np.float32)
  operation = factory(x.size)
  with collect_compile_requests() as captured:
    operation(x)
  saved = json.loads(json.dumps(_prepare_cache.export_requests(captured)))
  assert saved["operators"][0]["translation_units"] == [str(stage)]
  _prepare_cache.restore_requests(CompileRequestCollector(), saved)

  np.testing.assert_array_equal(operation(x), x + 5)
  names = _compiled_sources(tmp_path / "build")
  assert {"vecops_adapter.cpp", "stage.cpp"} <= names
  assert not shared.exists()
  assert list((tmp_path / "build").glob("kernel-batch-*/build/tasks/*/link.d"))

  stage.write_text(stage.read_text().replace("return x +", "return x -"))
  with pytest.raises(ValueError, match="source inputs changed"):
    _prepare_cache.restore_requests(CompileRequestCollector(), saved)
  np.testing.assert_array_equal(factory(x.size)(x), x - 5)


def test_lowered_translation_units_enter_native_batch(tmp_path, monkeypatch):
  from vecops.language._compiler import _worker

  original = _worker.lower

  def lower(inputs):
    artifact, debug, seconds = original(inputs)
    units = (("helper.cpp", "int batch_companion() { return 3; }\n"),)
    return replace(artifact, translation_units=units), debug, seconds

  monkeypatch.setattr(_worker, "lower", lower)
  compiler = vecops.Compiler(target="Scalar", cache_dir=tmp_path / "cache", build_dir=tmp_path / "build", jobs=1)

  @T.jit(out_idx=[1])
  def factory():
    @T.template(compiler=compiler)
    def kernel(x: T.Tensor((4,), dtype=T.float32), y: T.Tensor((4,), dtype=T.float32)):
      T.store(y, T.load(x))
    return kernel

  x = np.arange(4, dtype=np.float32)
  with collect_compile_requests() as captured:
    op = factory()
    op(x)
  assert op.operator.source is None
  vecops.compile_batch(captured.requests, parallelism=1)
  np.testing.assert_array_equal(op(x), x)
  names = _compiled_sources(tmp_path / "build")
  assert {"vecops_adapter.cpp", "helper.cpp"} <= names
