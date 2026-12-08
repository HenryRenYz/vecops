# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Cold preparation for explicit native kernel artifact consumers."""
from contextlib import nullcontext
import ctypes
import os


def artifact_lock(operator, call):
  """Serialize identical cold artifact requests across ranks sharing a cache."""
  from vecops import _C
  from vecops._cache_lock import file_lock
  from vecops._prepare_exchange import _artifact_request_key

  compiler = operator.compiler
  if compiler.cache_mode != _C.ArtifactCacheMode.read_write:
    return nullcontext()
  locks = compiler.cache_dir / '.compile-locks'
  locks.mkdir(parents=True, exist_ok=True)
  key = _artifact_request_key(operator, call)
  return file_lock(locks / (key + '.lock'))


def resolve_artifact(operator, call, parallelism):
  with artifact_lock(operator, call):
    return operator.native._resolve_artifact(call, parallelism)


def resolve_lane(operator, call, parallelism, symbol):
  """Resolve a lane under its execution context and retain the loaded image."""
  artifact = resolve_artifact(operator, call, parallelism)
  library = ctypes.CDLL(os.fspath(artifact.artifact_path))
  address = ctypes.cast(getattr(library, symbol), ctypes.c_void_p).value
  return address, (artifact, library)
