# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Configured target, input snapshot and read-only publication boundaries."""

import os
from types import SimpleNamespace

import pytest
import vecops
from vecops import _C, _compiler, _identity
from vecops.language._compiler.backends.cpu import target
from vecops.language._compiler.driver import _strict_dsl_compiler


def test_native_target_matches_probe_and_reuses_rules(tmp_path, monkeypatch):
  monkeypatch.setattr("vecops._installation._directory", lambda: tmp_path / "isolated-sdk")
  monkeypatch.setenv("VECOPS_CACHE_DIR", str(tmp_path))
  compiler = _strict_dsl_compiler(vecops.Compiler(pch="always").snapshot())
  directory = tmp_path / "reference"
  directory.mkdir()
  expected = target._probe(compiler, directory)
  native = compiler.build_backend
  native.prepare(False)
  rules = list(tmp_path.glob("kernel-toolchains-v1/*/ready"))
  assert len(rules) == 1
  stamp = rules[0].stat().st_mtime_ns
  features = native.target_features()
  assert sorted(set(features).intersection(target.FEATURES)) == expected
  assert rules[0].stat().st_mtime_ns == stamp
  assert not list(tmp_path.rglob("prefix.h"))

  key = _identity.compiler_identity(compiler)
  assert target.compiler_target(compiler, key).matrix_features == tuple(expected)
  readonly = _strict_dsl_compiler(vecops.Compiler(cache_mode="cache-only").snapshot())
  monkeypatch.setattr(_compiler.Compiler, "_native_config", lambda *_: pytest.fail("read-only probe"))
  assert target.compiler_target(readonly, key).matrix_features == tuple(expected)
  with pytest.raises(ImportError, match="capability attestation"):
    target.compiler_target(readonly, "missing")


def test_shadow_header_and_same_mtime_changes_are_observed(tmp_path, monkeypatch):
  monkeypatch.setenv("VECOPS_CACHE_DIR", str(tmp_path / "cache"))
  include = tmp_path / "include"
  path = include / "vecops/platform/Features.h"
  path.parent.mkdir(parents=True)
  compiler = vecops.Compiler(include_dirs=(include,)).snapshot()
  key = _identity.compiler_identity(compiler)
  initial = target._target_key(compiler, key)
  path.write_text("#include_next <vecops/platform/Features.h>\n#undef HAS_AMX_BF16\n#define HAS_AMX_BF16 1\n")
  before = target._target_key(compiler, key)
  assert initial != before
  assert "HAS_AMX_BF16" in target.compiler_target(compiler, key).matrix_features
  stamp = path.stat()
  path.write_text(path.read_text().replace("#define HAS_AMX_BF16 1", "#undef  HAS_AMX_BF16  "))
  os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
  assert path.stat().st_size == stamp.st_size
  assert target._target_key(compiler, key) != before
  assert "HAS_AMX_BF16" not in target.compiler_target(compiler, key).matrix_features
  path.unlink()
  assert target._target_key(compiler, key) == initial


@pytest.mark.parametrize("session", [False, True])
def test_mutation_during_probe_cannot_publish(tmp_path, monkeypatch, session):
  from contextlib import nullcontext

  monkeypatch.setenv("VECOPS_CACHE_DIR", str(tmp_path / "cache"))
  include = tmp_path / "include"
  include.mkdir()
  compiler = vecops.Compiler(include_dirs=(include,)).snapshot()
  def mutate():
    (include / "late.h").write_text("#define X 1\n")
    return []
  monkeypatch.setattr(target, "_sdk", lambda: (tmp_path, _C.SdkLayout.package))
  with pytest.raises(RuntimeError, match="inputs changed"):
    with vecops.BuildSession() if session else nullcontext():
      key = _identity.compiler_identity(compiler)
      compiler._native_compiler = SimpleNamespace(target_features=mutate)
      target.compiler_target(compiler, key)
  assert not list(compiler.cache_dir.glob("target-capabilities/*.json"))


def test_identity_inventory_is_local_to_one_observation(monkeypatch):
  calls = []
  real = _identity.tree_identity
  def observe(path, suffixes=None, **options):
    if suffixes == {".py"}:
      calls.append(path)
    return real(path, suffixes, **options)
  monkeypatch.setattr(_identity, "tree_identity", observe)
  for _ in range(2):
    with _compiler.sdk_observation():
      _identity.implementation_identity()
      _identity.binary_implementation_identity()
  assert len(calls) == 2
