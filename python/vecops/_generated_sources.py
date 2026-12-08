# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Attested, relocatable source sets emitted by the built-in DSL compiler."""

from dataclasses import dataclass
import json
from pathlib import Path
import re

from ._identity import digest, file_identity


@dataclass(frozen=True)
class GeneratedSources:
  directory: Path
  files: tuple[tuple[str, str], ...]

  @classmethod
  def load(cls, directory):
    directory = Path(directory).absolute()
    record = json.loads((directory / "sources.json").read_text())
    if record["version"] != 1:
      raise ValueError("unsupported generated source manifest")
    files = tuple((name, fingerprint) for name, fingerprint in record["files"])
    names = tuple(name for name, _ in files)
    if (not names or names[0] != "kernel.cpp" or len(set(names)) != len(names)
        or any(not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*\.cpp", name) for name in names)
        or any(not re.fullmatch(r"[0-9a-f]{64}", fingerprint) for _, fingerprint in files)):
      raise ValueError("invalid generated source manifest")
    result = cls(directory, files)
    result.verify()
    return result

  @property
  def paths(self):
    return tuple(self.directory / name for name, _ in self.files)

  @property
  def location(self):
    """Source-store relative location, portable across job-local cache roots."""
    return self.directory.name

  def verify(self):
    for path, (_, fingerprint) in zip(self.paths, self.files):
      if path.is_symlink() or file_identity(path)[1] != fingerprint:
        raise ValueError(f"generated source does not match its manifest: {path}")

  def identity(self, inputs):
    """Canonicalize the owned translation units, preserving foreign paths.

    The dependency walker still observes every actual include search location
    and external input under the compiler policy. A sibling user header,
    include-shadowing or changes in explicit dependencies change this digest.
    """
    records, inventories = inputs
    owned = {str(path.resolve()): (name, value)
             for path, (name, value) in zip(self.paths, self.files)}
    found = {}
    dependencies = []
    for path, value in records:
      if path in owned:
        found[path] = value
      else:
        dependencies.append((path, value))
    if found != {path: value for path, (_, value) in owned.items()}:
      raise ValueError("generated source inputs changed after reading the manifest")
    return digest(("generated-source-set-v1", self.files, tuple(dependencies), inventories))
