# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Standalone compiler preparation is tied to the actual compiler and SDK."""

import os
from pathlib import Path

import pytest
import vecops
from vecops import _C, _compiler, _installation, _prepared_toolchain
from vecops._identity import compiler_identity
from vecops.language._compiler.backends.cpu import target
from vecops.language._compiler.driver import _strict_dsl_compiler


def test_preparation_rejects_unmodelled_inputs_and_readonly(tmp_path):
  with pytest.raises(ValueError, match="header search"):
    vecops.Compiler(include_dirs=[tmp_path]).prepare(shared=True)
  with pytest.raises(ImportError, match="cache-only"):
    vecops.Compiler(cache_mode="cache-only").prepare(shared=True)


def test_shared_compiler_generation(tmp_path, monkeypatch):
  if _compiler._sdk()[1] != _C.SdkLayout.package:
    pytest.skip("requires a current installed SDK")
  monkeypatch.setattr(_installation, "_directory", lambda: tmp_path / "prepared")
  monkeypatch.setenv("VECOPS_CACHE_DIR", str(tmp_path / "writer"))
  for key in ("CPATH", "C_INCLUDE_PATH", "CPLUS_INCLUDE_PATH", "CMAKE_TOOLCHAIN_FILE",
              "CXXFLAGS", "CPPFLAGS", "GCC_EXEC_PREFIX", "COMPILER_PATH"):
    monkeypatch.delenv(key, raising=False)
  compiler = vecops.Compiler(pch="always").snapshot()
  root = compiler.prepare(shared=True, common_headers=True)
  identity = compiler_identity(compiler)
  assert compiler.prepare(shared=True, common_headers=True) == root
  monkeypatch.setenv("VECOPS_CACHE_DIR", str(tmp_path / "reader"))
  reader = _strict_dsl_compiler(vecops.Compiler().snapshot())
  config = reader._native_config().toolchain
  assert Path(config.installed_configuration_cache) == root / "toolchain"
  key = target._target_key(reader, compiler_identity(reader))
  assert _prepared_toolchain.prepared_features(reader, compiler_identity(reader), key) is not None
  assert _prepared_toolchain.prepared_features(reader, compiler_identity(reader), "other") is None
  assert _prepared_toolchain.prepared_rules(compiler_identity(vecops.Compiler(cflags=["-DOTHER"]))) is None
  selected = _prepared_toolchain.prepared_rules(identity)
  assert selected is not None
  assert _prepared_toolchain.prepared_rules(identity, {"CXX": "different"}) is None
  assert _prepared_toolchain.generation_valid(selected)
  record = next((root / "toolchain").glob("*/COMPILER.argv"))
  stamp = record.stat()
  data = record.read_bytes()
  record.write_bytes(bytes([data[0] ^ 1]) + data[1:])
  os.utime(record, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
  assert _prepared_toolchain.prepared_rules(identity) is None
  assert not _prepared_toolchain.generation_valid(selected)
  record.write_bytes(data)
  assert _prepared_toolchain.generation_valid(selected)
  for path in (root / "toolchain").rglob("prefix.*"):
    if path.suffix in {".gch", ".pch"}:
      with path.open("r+b") as stream:
        stream.truncate(128)
      assert _prepared_toolchain.prepared_rules(identity) is None
      break
  (root / "receipt.json").write_text("{}")
  assert _prepared_toolchain.prepared_features(reader, identity, key) is None
