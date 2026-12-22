# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Content identities read current bytes on every call.

Filesystem notifications cannot observe every write (for example an existing
writable shared mapping), so file and directory content hashes are never
persistently memoized. Metadata probes preserve explicit identity diagnostics;
they are not substitutes for reading content. A scan is not an atomic snapshot
of a concurrently mutating filesystem.
"""

import errno
import hashlib
import os
import stat
from pathlib import Path

_SCANDIR = os.scandir
_READ_FLAGS = os.O_RDONLY | getattr(os, "O_BINARY", 0)
_BULK_FILE_COUNT = 256
_BLOCK_BYTES = 8 << 20


def content_hash(path):
  return _content_hash(path, check_parent=True)


def _content_hash(path, *, check_parent, raw=False):
  if check_parent:
    path = Path(path)
    try:
      path.parent.resolve()
    except FileNotFoundError:
      return "missing"
    except OSError as error:
      return f"unreadable:resolve_parent:{error.errno}"
  if check_parent:
    try:
      path.is_symlink()
    except FileNotFoundError:
      return "missing"
    except OSError as error:
      return f"unreadable:lstat_symlink:{error.errno}"
  try:
    if raw:
      # Most headers fit in one read. Seed the digest with that chunk and
      # keep reading through short reads until the descriptor reaches EOF.
      descriptor = os.open(path, _READ_FLAGS)
      try:
        hasher = hashlib.sha256(os.read(descriptor, 64 << 10))
        while chunk := os.read(descriptor, 64 << 10):
          hasher.update(chunk)
        return hasher.hexdigest()
      finally:
        os.close(descriptor)
    with (path.open("rb") if check_parent else open(path, "rb")) as stream:
      prefix_size = 64 << 10
      initial = stream.read(prefix_size)
      hasher = hashlib.sha256(initial)
      # A short read from this blocking buffered file already reached EOF.
      # Avoid a second read for the common case of small compiler headers.
      if len(initial) == prefix_size:
        for chunk in iter(lambda: stream.read(1048576), b""):
          hasher.update(chunk)
      return hasher.hexdigest()
  except FileNotFoundError:
    return "missing"
  except OSError as error:
    # Unrelated inaccessible headers must remain explicit in the identity.
    return f"unreadable:open:{error.errno}"


def _block_content_hash(path, workers):
  if workers:
    try:
      from ._content_hash_native import hash_file_blocks
      return hash_file_blocks(os.fsencode(path), workers)
    except (ImportError, RuntimeError):
      # Older extensions or unavailable worker affinities retain the same
      # content identity. The portable reader also reads to EOF on a size race.
      pass

  def open_regular(name, flags):
    return os.open(name, flags | getattr(os, "O_NONBLOCK", 0))

  try:
    with open(path, "rb", opener=open_regular) as stream:
      if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
        return f"unreadable:open:{errno.EINVAL}"
      length, blocks = 0, []
      while chunk := stream.read(_BLOCK_BYTES):
        length += len(chunk)
        blocks.append(hashlib.sha256(chunk).digest())
    digest = hashlib.sha256(b"vecops-sha256-blocks-v1\0" + length.to_bytes(8, "little"))
    for block in blocks:
      digest.update(block)
    return digest.hexdigest()
  except FileNotFoundError:
    return "missing"
  except OSError as error:
    return f"unreadable:open:{error.errno}"


def tree_hash(root, suffixes=None, *, parallelism=1, cpus=None, block_hash=False,
              file_digests=None):
  root = Path(root).absolute()
  try:
    root.resolve()
  except FileNotFoundError:
    return ((str(root), "missing"),)
  except OSError as error:
    return ((str(root), f"unreadable:resolve_root:{error.errno}"),)
  records = []
  large_files = []
  bulk_files = []
  # Use a bounded reader group for independent SHA-256 streams. Keep
  # one CPU per reader on isolated Linux cores and within the build grant.
  bulk_cpus = sorted(cpus)[:min(parallelism, 8)] if cpus is not None else []
  can_batch = len(bulk_cpus) >= 2
  # Enumerate every root, including overlapping ones. Deduplicate only
  # the byte reads within this observation. Non-UTF8 paths and directory
  # failures use the portable path for precise per-entry diagnostics.
  pending = [root]
  if can_batch and os.scandir is _SCANDIR and not block_hash and (suffixes is None or suffixes == {".py"}):
    try:
      from ._content_hash_native import regular_files
      files = regular_files(os.fsencode(root), "__pycache__", ".py" if suffixes else "")
    except (ImportError, RuntimeError, OSError, UnicodeError):
      pass
    else:
      pending.clear()
      if file_digests:
        for path in files:
          if path in file_digests:
            records.append((path, file_digests[path]))
          else:
            bulk_files.append(path)
      else:
        bulk_files = files
  while pending:
    directory = pending.pop()
    try:
      with os.scandir(directory) as entries:
        # The final record sort defines identity. Avoid sorting every directory twice.
        children = list(entries)
    except FileNotFoundError:
      records.append((str(directory), "missing"))
      continue
    except OSError as error:
      records.append((str(directory), f"unreadable:scandir:{error.errno}"))
      continue
    for entry in children:
      if entry.name == "__pycache__":
        continue
      try:
        # Directory links are never followed; file links retain content semantics.
        if entry.is_dir(follow_symlinks=False):
          pending.append(entry.path)
        elif entry.is_file():
          if suffixes is not None and Path(entry.name).suffix not in suffixes:
            continue
          if not block_hash and file_digests is not None and entry.path in file_digests:
            records.append((entry.path, file_digests[entry.path]))
            continue
          # scandir already classified the leaf. A fresh open follows a file
          # symlink and reads its current target without another metadata probe.
          # Large Torch libraries are independent SHA256 streams. Parallelize
          # their reads, retaining the exact serial identity and a fresh scan
          # on every call.
          size = 0
          if parallelism > 1 and entry.name.endswith((".so", ".a", ".dylib")):
            try:
              size = entry.stat().st_size
            except OSError:
              pass
          if block_hash:
            workers = bulk_cpus if can_batch and size >= 16 << 20 else []
            records.append((entry.path, _block_content_hash(entry.path, workers)))
          elif size >= 16 << 20:
            large_files.append(entry.path)
          elif can_batch:
            bulk_files.append(entry.path)
          else:
            records.append((entry.path, _content_hash(entry.path, check_parent=False, raw=True)))
      except OSError as error:
        records.append((entry.path, f"unreadable:stat:{error.errno}"))
  if bulk_files:
    digests = None
    if (len(bulk_files) >= _BULK_FILE_COUNT or
        len(bulk_files) > 1 and any(path.endswith((".a", ".so", ".dylib")) for path in bulk_files)):
      try:
        from ._content_hash_native import hash_files
        digests = hash_files([os.fsencode(path) for path in bulk_files], bulk_cpus)
      except (ImportError, RuntimeError):
        # Wheels without the optional reader and hosts that cannot run its
        # workers still read and hash the same bytes via the portable path.
        pass
    if digests is None:
      digests = (_content_hash(path, check_parent=False, raw=True) for path in bulk_files)
    records.extend(zip(bulk_files, digests))
  if large_files:
    def read(path):
      return path, _content_hash(path, check_parent=False)
    if len(large_files) == 1 or parallelism <= 1:
      records.extend(map(read, large_files))
    else:
      from concurrent.futures import ThreadPoolExecutor
      def initialize():
        if cpus is not None and hasattr(os, "sched_setaffinity"):
          os.sched_setaffinity(0, cpus)
      with ThreadPoolExecutor(max_workers=min(parallelism, len(large_files)),
                              initializer=initialize, thread_name_prefix="vecops-hash") as pool:
        records.extend(pool.map(read, large_files))
  if not block_hash and file_digests is not None:
    file_digests.update((path, value) for path, value in records if len(value) == 64)
  return tuple(sorted(records))
