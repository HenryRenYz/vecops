# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Match editable native inputs to the SDK and extension installed together."""

import hashlib
import json
import os
import sys
from pathlib import Path

if __name__ == "__main__":
  from _watch import content_hash, tree_hash
else:
  from ._watch import content_hash, tree_hash


_SOURCE = ("include", "src", "cmake", "third_party", "python/bindings")
_SDK = ("include", "lib")


def _inventory(root, directories, read):
  """Attest each component by relative name and content, independent of its staging prefix."""
  components = {}
  prefix = str(root.absolute()) + "/"
  for directory in directories:
    entries = []
    for name, checksum in read(root / directory):
      if len(checksum) != 64:
        raise OSError(f"cannot attest {name}")
      entries.append((name.removeprefix(prefix), checksum))
    components[directory] = hashlib.sha256(repr(entries).encode()).hexdigest()
  return components


def source_digest(root, **readers):
  components = _inventory(root, _SOURCE, lambda path: tree_hash(path, **readers))
  components["CMakeLists.txt"] = content_hash(root / "CMakeLists.txt")
  return components


def _batch_receipt(source, package, extension, workers):
  """One bounded queue for the extension, SDK archives and small source trees."""
  from ._content_hash_native import hash_files, regular_files

  files = [extension, source / "CMakeLists.txt"]
  trees = {}
  for root, dirs in ((package, _SDK), (source, _SOURCE)):
    for directory in dirs:
      path = root / directory
      trees[path] = sorted(regular_files(os.fsencode(path.absolute()), "__pycache__", ""))
      files.extend(trees[path])
  # Schedule large independent streams first. Restore lexical order when
  # building each component, exactly as the portable install-time walk does.
  files.sort(key=lambda path: not str(path).endswith((".a", ".so", ".dylib")))
  hashes = dict(zip(files, hash_files([os.fsencode(path) for path in files], workers), strict=True))
  if any(len(value) != 64 for value in hashes.values()):
    raise OSError("incomplete SDK input inventory")

  def read(path):
    return ((name, hashes[name]) for name in trees[path])

  components = _inventory(source, _SOURCE, read)
  components["CMakeLists.txt"] = hashes[source / "CMakeLists.txt"]
  return {"version": 2, "source": components, "extension": hashes[extension], "sdk": _inventory(package, _SDK, read)}


def _receipt(source, package, extension, *, parallelism=1, cpus=None):
  workers = sorted(cpus or ())[:min(8, parallelism)]
  if len(workers) >= 2 and __name__ != "__main__":
    from ._watch import _SCANDIR
    if os.scandir is _SCANDIR:
      try:
        return _batch_receipt(source, package, extension, workers)
      except (ImportError, RuntimeError, OSError, UnicodeError):
        pass  # Preserve portable traversal and per-path failure diagnostics.
  return {"version": 2, "source": source_digest(source), "extension": content_hash(extension),
              "sdk": _inventory(package, _SDK, tree_hash)}


def verified_contents(source, package, extension):
  """Check current bytes, including additions and same-mtime edits."""
  try:
    expected = json.loads((package / "editable.json").read_text())
    from ._identity import reader_budget
    parallelism, cpus = reader_budget()
    current = _receipt(source, package, extension, parallelism=parallelism, cpus=cpus)
    if expected == current:
      return current["extension"], tuple(sorted(current["sdk"].items()))
  except (OSError, ValueError):
    pass
  return None


if __name__ == "__main__":
  source, manifest = map(Path, sys.argv[1:3])
  if len(sys.argv) == 3:
    manifest.write_text(json.dumps(source_digest(source)))
  else:
    extension = Path(sys.argv[3])
    package = extension.parent / "_sdk"
    receipt = _receipt(source, package, extension)
    if receipt["source"] != json.loads(manifest.read_text()) or not extension.is_file():
      raise RuntimeError("VecOps native inputs changed during build, reconfigure before installing")
    (package / "editable.json").write_text(json.dumps(receipt, sort_keys=True) + "\n")
