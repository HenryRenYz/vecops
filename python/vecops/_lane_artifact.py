# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Cold preparation for explicit native kernel artifact consumers."""
import ctypes
import os


def resolve_artifact(operator, call, parallelism):
  # ArtifactExecutableProvider owns the specialization lease and rechecks on miss.
  return operator.native._resolve_artifact(call, parallelism)


def resolve_lane(operator, call, parallelism, symbol):
  """Resolve a lane under its execution context and retain the loaded image."""
  return export_lane(resolve_artifact(operator, call, parallelism), symbol)


def export_lane(artifact, symbol):
  library = ctypes.CDLL(os.fspath(artifact.artifact_path))
  address = ctypes.cast(getattr(library, symbol), ctypes.c_void_p).value
  return address, (artifact, library)
