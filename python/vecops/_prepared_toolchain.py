# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Publish compiler-only SDK generations without requiring Torch or model kernels."""

import json
import os
from copy import copy

from . import _C, _installation
from ._cache_lock import file_lock
from ._watch import _block_content_hash, content_hash


def _slot(identity, environment=None):
  # The native rule also compares the literal compiler environment,
  # even when discovery resolves the same executables.
  env = os.environ if environment is None else environment
  key = identity, env.get("CC"), env.get("CXX")
  return _installation._directory() / "compiler-v1" / _installation._identifier(key)


def _inventory(root):
  # These are the files the native consumer reads. Include new candidates
  # too: a prefix added after publication must not become trusted.
  from ._identity import reader_budget

  width, cpus = reader_budget()
  workers = sorted(cpus or ())[:width]
  records = {}
  for path in (root / "toolchain").rglob("*"):
    if path.is_symlink():
      raise ValueError("unexpected link in prepared toolchain")
    if path.name not in {"ready", "COMPILER.argv", "LINKER.argv", "CXX.id",
                          "inputs", "prefix.h", "prefix.h.gch", "prefix.pch"}:
      continue
    checksum = (_block_content_hash(path, workers) if path.suffix in {".gch", ".pch"}
                else content_hash(path))
    if len(checksum) != 64:
      raise ValueError("unreadable prepared toolchain input")
    records[str(path.relative_to(root))] = checksum
  if not any(name.endswith("/ready") for name in records):
    raise ValueError("missing prepared compiler rules")
  return records


def _read(identity, slot, *, check_files):
  selected = _installation._published_root(slot)
  if selected is None:
    return None
  root, generation = selected
  try:
    receipt = json.loads((root / "receipt.json").read_text())
    if (receipt["identity"] != identity or receipt["path"] != str(root)
        or _installation._identifier(receipt) != generation
        or check_files and _inventory(root) != receipt["required"]):
      return None
    return root, receipt
  except (OSError, ValueError, TypeError, KeyError):
    return None


def prepared_rules(identity, environment=None):
  if _installation.preparing_root() is not None:
    return None
  from ._build_session import snapshot_value

  slot = _slot(identity, environment)
  return snapshot_value("prepared-compiler", (identity, slot),
                        lambda: _read(identity, slot, check_files=True),
                        leaf=True, late_observation=True)


def generation_valid(selected):
  """Recheck the pinned inputs, even if another writer has advanced current."""
  if selected is None:
    return True
  root, receipt = selected
  try:
    return receipt["required"] == _inventory(root)
  except (ValueError, OSError):
    return False


def prepared_features(compiler, identity, key):
  # The macro result is independently authenticated by the generation
  # digest. Looking up a target does not need to read a large PCH.
  if _installation.preparing_root() is None and (_installation._directory() / "compiler-v1").is_dir():
    if compiler._translation_unit_cflags:
      from ._identity import compiler_identity

      identity = compiler_identity(compiler._configuration_policy())
    selected = _read(identity, _slot(identity, compiler._effective_environment()), check_files=False)
    if selected is not None and selected[1]["target_key"] == key:
      return selected[1]["features"]
  return None


def prepare(compiler, common_headers):
  """Publish only after a fresh SDK, toolchain and target check."""
  from ._build_session import current_build_session
  from ._compiler import _sdk, sdk_observation
  from ._identity import compiler_identity, include_roots
  from .language._compiler.backends.cpu.target import FEATURES, _target_key
  from .language._compiler.driver import _strict_dsl_compiler

  if _C._artifact_read_only() or compiler.cache_mode == _C.ArtifactCacheMode.cache_only:
    raise ImportError("cache-only execution cannot prepare a toolchain")
  if _installation.preparing_root() is not None:
    raise RuntimeError("cannot nest installation preparation")
  env = compiler._effective_environment()
  if (include_roots(compiler) or compiler._translation_unit_cflags or
      any(env.get(name) for name in ("CMAKE_TOOLCHAIN_FILE", "CXXFLAGS", "CPPFLAGS",
                                     "GCC_EXEC_PREFIX", "COMPILER_PATH"))):
    raise ValueError("shared preparation requires standard SDK header search and toolchain")
  compiler = copy(compiler)
  compiler._native_compiler = None
  with sdk_observation():
    if _sdk()[1] != _C.SdkLayout.package:
      raise RuntimeError("shared preparation requires a current installed SDK")
    identity = compiler_identity(compiler)
    dsl = _strict_dsl_compiler(compiler)
    key = _target_key(dsl, compiler_identity(dsl))
  headers = common_headers and compiler.pch != "never"
  slot = _slot(identity, env)
  slot.mkdir(parents=True, exist_ok=True)
  with file_lock(slot / "lock"):
    prior = _read(identity, slot, check_files=True)
    if prior and prior[1]["target_key"] == key and (not headers or prior[1]["headers"]):
      return prior[0]
    # CMake and the compiler encode physical paths. Create at the final
    # location, switch just the pointer, and never mutate a live generation.
    with _installation._unpublished_generation(slot) as (root, publish):
      token = _installation._preparing.set(root)
      try:
        compiler.build_dir = root / "work"
        compiler.cache_dir = root / "artifacts"
        config = compiler._native_config()
        if config.toolchain.configuration_identity != identity:
          raise RuntimeError("compiler inputs changed before preparation")
        backend = _C.Compiler(config)
        backend.prepare(headers)
        dsl = _strict_dsl_compiler(compiler)
        features = sorted(set(dsl.build_backend.target_features()).intersection(FEATURES))
        receipt = {"identity": identity, "target_key": key, "features": features, "path": str(root),
                   "headers": headers, "required": _inventory(root)}
        if (session := current_build_session()) is not None:
          session.checkpoint()
        with sdk_observation():
          if (compiler_identity(compiler) != identity or _target_key(dsl, compiler_identity(dsl)) != key
              or _slot(identity, compiler._effective_environment()) != slot):
            raise RuntimeError("compiler inputs changed during preparation")
        (root / "receipt.json").write_text(json.dumps(receipt, sort_keys=True))
        publish({"generation": _installation._identifier(receipt)})
        return root
      finally:
        _installation._preparing.reset(token)
