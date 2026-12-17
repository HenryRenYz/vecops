# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Relocate an actual DSL artifact and restore it without invoking a compiler."""

import os
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import textwrap

import pytest


def test_logical_torch_registration_keeps_same_process_cache_roots_isolated(tmp_path, monkeypatch):
  import vecops
  from vecops import _schema_bridge as bridge

  monkeypatch.setattr(bridge, "_registrations", {})
  source = tmp_path / "kernel.cpp"
  source.write_text("void __kernel__(auto x) {}")
  definition = vecops.KernelDef("placement", [vecops.TensorDef("x", [1], [1], dtype=vecops.float32)])

  def register(root):
    compiler = vecops.Compiler(target="Scalar", cache_dir=root, cache_mode="cache-only")
    operation = vecops.Operator(source, definition, compiler, build_identity="test")
    return bridge.register_torch_operator("vecops_relocation_test", "operator",
        operation.native, definition._native(), compiler=compiler, _separate_cache_roots=True)

  first = register(tmp_path / "first")
  second = register(tmp_path / "second")
  assert first is not second
  assert register(tmp_path / "second") is second
  assert ("vecops_relocation_test", "operator") in bridge._registrations


def test_generated_identity_revalidates_resolved_external_headers(tmp_path):
  import vecops
  from vecops._generated_sources import GeneratedSources
  from vecops._identity import operator_inputs

  first, second = tmp_path / "first", tmp_path / "second"
  headers = tmp_path / "headers"
  headers.mkdir()
  external = headers / "dependency.h"
  external.write_text("constexpr int value = 1;")
  first.mkdir()
  source = first / "kernel.cpp"
  source.write_text('#include "dependency.h"\n')
  (first / "sources.json").write_text(json.dumps({
      "version": 1, "files": [[source.name, hashlib.sha256(source.read_bytes()).hexdigest()]]}))
  shutil.copytree(first, second)
  compiler = vecops.Compiler(target="Scalar", include_dirs=[headers])

  def attest(directory):
    bundle = GeneratedSources.load(directory)
    return bundle.identity(operator_inputs(compiler, bundle.paths[0], (), ()))

  original = attest(first)
  assert attest(second) == original
  (second / "dependency.h").write_bytes(external.read_bytes())
  # Even identical bytes at a newly shadowing, foreign include location have
  # their own dependency identity, including any path-sensitive semantics.
  assert attest(second) != original
  external.write_text("constexpr int value = 2;")
  assert attest(first) != original
  (second / "kernel.cpp").write_text("#include <another_header>\n")
  with pytest.raises(ValueError, match="does not match its manifest"):
    attest(second)


_PROGRAM = """
import ctypes
import json
import os
from pathlib import Path
import subprocess
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import torch
import vecops
from vecops import language as T
from vecops._prepare_cache import export_requests, restore_requests
from vecops._precompile import CompileRequestCollector, _load_cached_requests
from vecops._schema_bridge import compile_pending_torch_bridges, prepare_replay_plan
from vecops.graph.torch import tensor_metadata
from vecops.language._compiler import _worker

cache = Path(os.environ["VECOPS_CACHE_DIR"])
compiler = vecops.Compiler(target="Scalar", jobs=1)
torch.set_num_threads(1)
baseline = torch.arange(4, dtype=torch.float32)

if os.environ["MULTI"] == "1":
    original = _worker.lower

    def with_companion(inputs):
        source, session, seconds = original(inputs)
        companion = 'extern "C" __attribute__((visibility("default"))) const char* source_file() { return __FILE__; }'
        return replace(source, translation_units=(("companion.cpp", companion),)), session, seconds

    _worker.lower = with_companion

@T.jit(compiler=compiler, out_idx=[1])
def copy():
    @T.template(inplace=(("x", "y"),))
    def kernel(x: T.Tensor((4,), dtype=T.float32), y: T.Tensor((4,), dtype=T.float32)):
        T.store(y, T.load(x))
    return kernel

def values(operation):
    np.testing.assert_array_equal(operation(baseline.numpy()), baseline.numpy())
    torch.testing.assert_close(operation(baseline), baseline, rtol=0, atol=0)
    function, specializations = operation.explicit_torch_binding()
    lease, _, _, _ = prepare_replay_plan(function, (baseline, torch.empty_like(baseline), *specializations),
                                          tensor_metadata, describe_only=True)
    assert lease.inplace_contracts == [(0, 1)]

requests = cache / "requests.json"
if os.environ["WARM"] == "0":
    with vecops.collect_compile_requests() as collector:
        operation = copy()
        operation(baseline)
    vecops.compile_batch(collector.requests, parallelism=1, execution_parallelism=1)
    compile_pending_torch_bridges()
    requests.write_text(json.dumps(export_requests(collector)))
    values(operation)
else:
    assert not Path(os.environ["ORIGINAL_ROOT"]).exists()
    with patch.object(subprocess, "Popen", side_effect=AssertionError("native tool executed")), vecops.cached_artifact_execution():
        restored = CompileRequestCollector()
        restore_requests(restored, json.loads(requests.read_text()))
        assert not _load_cached_requests(restored.requests, 1)
        assert all(str(item.source).startswith(str(cache)) for item in restored._restored_declarations)
        operation = copy()
        values(operation)
        assert not compiler.build_dir.exists()
    if os.environ["MULTI"] == "1":
        library, = compiler.cache_dir.glob("*/*/kernel.so")
        source_file = ctypes.CDLL(str(library)).source_file
        source_file.restype = ctypes.c_char_p
        assert source_file() == b"/vecops/generated/companion.cpp", source_file()
"""


@pytest.mark.parametrize("multi", [False, True])
def test_relocated_generated_source_restores_and_runs_cache_only(tmp_path, multi):
  pytest.importorskip("torch")
  if not shutil.which("gcc") or not shutil.which("g++") or not shutil.which("cmake"):
    pytest.skip("requires the native compiler toolchain")
  cold, warm = tmp_path / "first", tmp_path / "second"
  work = tmp_path / "new-working-directory"
  work.mkdir()
  script = tmp_path / "run.py"
  script.write_text(textwrap.dedent(_PROGRAM))
  environment = dict(os.environ, CC=shutil.which("gcc"), CXX=shutil.which("g++"),
                     MULTI=str(int(multi)), ORIGINAL_ROOT=str(cold), OMP_NUM_THREADS="1")
  # An implicit cwd search path has semantic significance and is not part
  # of the independent bundle relocation exercised here.
  for name in ("CPATH", "CPLUS_INCLUDE_PATH", "C_INCLUDE_PATH"):
    environment.pop(name, None)
  subprocess.run([sys.executable, script], cwd=tmp_path,
                 env={**environment, "WARM": "0", "VECOPS_CACHE_DIR": str(cold / "cache"),
                      "VECOPS_BUILD_DIR": str(cold / "build")}, check=True, timeout=2400)
  shutil.copytree(cold / "cache", warm / "cache")
  cold.rename(tmp_path / "inaccessible-old-location")
  subprocess.run([sys.executable, script], cwd=work,
                 env={**environment, "WARM": "1", "VECOPS_CACHE_DIR": str(warm / "cache"),
                      "VECOPS_BUILD_DIR": str(warm / "must-not-exist")}, check=True, timeout=2400)
