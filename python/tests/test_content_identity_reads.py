# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Every identity call observes bytes, including unobservable filesystem writes."""

import hashlib
import mmap
import os
from pathlib import Path
import sys

import pytest
import vecops._watch as watch


def digest(path):
  return hashlib.sha256(path.read_bytes()).hexdigest()


def check(root, file):
  assert watch.content_hash(file) == digest(file)
  expected = tuple(sorted((str(p.absolute()), digest(p)) for p in root.rglob("*") if p.is_file()))
  assert watch.tree_hash(root) == expected


def create(root):
  root.mkdir(parents=True)
  file = root / "a.h"
  file.write_bytes(b"AAAA")
  check(root, file)
  return file


@pytest.mark.parametrize("flush", [False, True], ids=["dirty-page", "flushed-page"])
def test_shared_mapping_changes_without_close_events(tmp_path, flush):
  file = create(tmp_path / "root")
  with file.open("r+b") as stream:
    with mmap.mmap(stream.fileno(), 0) as mapping:
      check(file.parent, file)
      mapping[:] = b"CCCC"
      if flush:
        mapping.flush()
      check(file.parent, file)
      mapping[:] = b"DDDD"
      # With the page still dirty, this store can leave mtime and ctime
      # unchanged even though readers immediately see the new bytes.
      if flush:
        mapping.flush()
      check(file.parent, file)


@pytest.mark.parametrize("kind", ["directory", "symlink"])
def test_ancestor_rebinding_reads_current_content(tmp_path, kind):
  root = tmp_path / "container/root"
  file = create(root)
  metadata = file.stat()
  if kind == "directory":
    root.parent.rename(tmp_path / "original-container")
    root.mkdir(parents=True)
  else:
    other = tmp_path / "other/root"
    other.mkdir(parents=True)
    root.parent.rename(tmp_path / "original-container")
    root.parent.symlink_to(other.parent, target_is_directory=True)
  file.write_bytes(b"CCCC")
  os.utime(file, ns=(metadata.st_atime_ns, metadata.st_mtime_ns))
  (root / "new.h").write_bytes(b"NEW")
  check(root, file)


@pytest.mark.parametrize("transient", [False, True])
def test_outside_hardlink_writes_preserve_identity_correctness(tmp_path, transient):
  file = create(tmp_path / "root")
  metadata = file.stat()
  other = tmp_path / "outside.h"
  os.link(file, other)
  other.write_bytes(b"CCCC")
  os.utime(other, ns=(metadata.st_atime_ns, metadata.st_mtime_ns))
  if transient:
    other.unlink()
    assert file.stat().st_nlink == 1
  check(file.parent, file)


def test_same_size_mtime_rewrite_is_rehashed(tmp_path):
  file = create(tmp_path / "root")
  metadata = file.stat()
  file.write_bytes(b"CCCC")
  os.utime(file, ns=(metadata.st_atime_ns, metadata.st_mtime_ns))
  assert file.stat().st_size == metadata.st_size
  assert file.stat().st_mtime_ns == metadata.st_mtime_ns
  check(file.parent, file)


def test_symlink_and_inventory_filtering_semantics(tmp_path):
  root = tmp_path / "root"
  file = create(root)
  outside = tmp_path / "outside"
  outside.mkdir()
  target = outside / "target.h"
  target.write_bytes(b"TARGET")
  (root / "file.h").symlink_to(target)
  (root / "directory").symlink_to(outside, target_is_directory=True)
  (root / "__pycache__").mkdir()
  (root / "__pycache__/ignored.h").write_bytes(b"IGNORED")
  (root / "ignored.txt").write_bytes(b"NO")
  records = watch.tree_hash(root, suffixes={".h"})
  assert records == tuple(
    sorted([(str(file.absolute()), digest(file)), (str((root / "file.h").absolute()), digest(target))])
  )
  alias = tmp_path / "alias"
  alias.symlink_to(root, target_is_directory=True)
  assert dict(watch.tree_hash(alias, suffixes={".h"}))[str((alias / "a.h").absolute())] == digest(file)
  target.write_bytes(b"CHANGED")
  assert dict(watch.tree_hash(root, suffixes={".h"}))[str((root / "file.h").absolute())] == digest(target)


def test_identity_does_not_depend_on_native_watch_events(tmp_path, monkeypatch):
  from vecops import _C

  def unavailable(*args):
    pytest.fail("content identity consulted optional event facility")

  monkeypatch.setattr(_C, "content_watch_directory", unavailable)
  monkeypatch.setattr(_C, "content_watch_epoch", unavailable)
  file = create(tmp_path / "root")
  file.write_bytes(b"CCCC")
  check(file.parent, file)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="POSIX fork")
def test_child_process_reads_current_bytes(tmp_path):
  file = create(tmp_path / "root")
  file.write_bytes(b"CCCC")
  reader, writer = os.pipe()
  pid = os.fork()
  if pid == 0:
    try:
      os.close(reader)
      check(file.parent, file)
      os.write(writer, b"PASS")
    finally:
      os._exit(0)
  os.close(writer)
  result = os.read(reader, 16)
  os.close(reader)
  actual_pid, status = os.waitpid(pid, 0)
  assert actual_pid == pid and status == 0 and result == b"PASS"


def test_each_call_opens_content_again(tmp_path, monkeypatch):
  file = create(tmp_path / "root")
  opening = Path.open
  open_descriptor = os.open
  calls = []

  def open_current(path, *args, **kwargs):
    if path == file and args and args[0] == "rb":
      calls.append(path)
    return opening(path, *args, **kwargs)

  monkeypatch.setattr(Path, "open", open_current)
  def open_scanned(path, flags, *args, **kwargs):
    if path == str(file):
      calls.append(Path(path))
    return open_descriptor(path, flags, *args, **kwargs)

  monkeypatch.setattr(os, "open", open_scanned)
  watch.content_hash(file)
  watch.content_hash(file)
  watch.tree_hash(file.parent)
  assert calls == [file, file, file]


def test_tree_hash_reads_past_short_raw_chunks(tmp_path, monkeypatch):
  file = create(tmp_path / "root")
  expected = digest(file)
  read_descriptor = os.read
  chunk_sizes = []

  def short_reads(descriptor, size):
    chunk = read_descriptor(descriptor, min(size, 1))
    chunk_sizes.append(len(chunk))
    return chunk

  monkeypatch.setattr(os, "read", short_reads)
  assert watch.tree_hash(file.parent) == ((str(file), expected),)
  assert chunk_sizes == [1, 1, 1, 1, 0]


def test_native_batch_preserves_fresh_tree_identity(tmp_path, monkeypatch):
  native = pytest.importorskip("vecops._content_hash_native")
  cpus = sorted(os.sched_getaffinity(0))[:2]
  if len(cpus) < 2:
    pytest.skip("requires two CPUs")
  root = tmp_path / "headers"
  file = create(root)
  (root / "file-link.h").symlink_to(file)
  (root / "dangling.h").symlink_to(tmp_path / "absent")
  (root / "directory").symlink_to(tmp_path, target_is_directory=True)
  with open(os.fsencode(root) + b"/raw-\xff.h", "wb") as stream:
    stream.write(b"raw filename")
  for index in range(3):
    (root / f"{index}.h").write_bytes(bytes([index]) * (index * 65_537))
  (root / "excluded.txt").write_text("excluded by suffix")
  monkeypatch.setattr(watch, "_BULK_FILE_COUNT", 2)
  calls = []
  hash_files = native.hash_files

  def record(paths, workers):
    digests = hash_files(paths, workers)
    calls.append((paths, workers))
    return digests

  monkeypatch.setattr(native, "hash_files", record)

  def batch():
    return watch.tree_hash(root, {".h"}, parallelism=4, cpus=set(cpus))

  before = batch()
  assert before == watch.tree_hash(root, {".h"})
  info = file.stat()
  with file.open("r+b") as stream, mmap.mmap(stream.fileno(), 0) as mapping:
    mapping[:] = b"CHNG"
    mapping.flush()
    os.utime(file, ns=(info.st_atime_ns, info.st_mtime_ns))
    after = batch()
    assert after == watch.tree_hash(root, {".h"})
    assert after != before
  assert len(calls) == 2
  assert all(workers == cpus for _, workers in calls)
  assert all(len(paths) == len(before) for paths, _ in calls)
  assert sorted(os.sched_getaffinity(0))[:2] == cpus

  def worker_failure(*args):
    raise RuntimeError("worker unavailable")

  monkeypatch.setattr(native, "hash_files", worker_failure)
  assert batch() == after

  monkeypatch.setitem(sys.modules, "vecops._content_hash_native", None)
  assert batch() == after


def test_native_file_error_records_match_portable_reader(tmp_path):
  native = pytest.importorskip("vecops._content_hash_native")
  missing = tmp_path / "missing"
  paths = [missing, tmp_path, tmp_path / "dangling"]
  paths[-1].symlink_to(missing)
  expected = [watch._content_hash(path, check_parent=False, raw=True) for path in paths]
  assert native.hash_files(list(map(os.fsencode, paths)), []) == expected


def test_block_tree_is_worker_independent_and_reads_dirty_mappings(tmp_path, monkeypatch):
  suffixes = {".so"}
  source = tmp_path / "payload"
  library = tmp_path / "kernel.so"
  library.symlink_to(source)
  empty = tmp_path / "empty.so"
  empty.touch()
  body = b"a" * (2 * (8 << 20) + 17)
  source.write_bytes(body)

  def expected(data):
    block_size = 8 << 20
    blocks = [hashlib.sha256(data[start:start + block_size]).digest()
              for start in range(0, len(data), block_size)]
    return hashlib.sha256(b"vecops-sha256-blocks-v1\0"
                          + len(data).to_bytes(8, "little") + b"".join(blocks)).hexdigest()

  def scan(**options):
    return dict(watch.tree_hash(tmp_path, suffixes, block_hash=True, **options))

  first = scan()
  assert first == {str(library): expected(body), str(empty): expected(b"")}
  assert dict(watch.tree_hash(tmp_path, suffixes))[str(library)] == digest(source)
  try:
    from vecops._content_hash_native import hash_file_blocks
  except ImportError:
    hash_file_blocks = None
  cpus = sorted(os.sched_getaffinity(0))[:4] if hasattr(os, "sched_getaffinity") else []
  with source.open("r+b") as stream, mmap.mmap(stream.fileno(), 0) as mapping:
    for value in (b"b", b"c"):
      mapping[-1:] = value
      current = scan(parallelism=4, cpus=cpus)
      assert current == scan()
      assert current[str(library)] == expected(body[:-1] + value)
      if hash_file_blocks is not None and cpus:
        assert all(hash_file_blocks(os.fsencode(library), cpus[:count]) == current[str(library)]
                   for count in range(1, len(cpus) + 1))
  assert current != first

  monkeypatch.setitem(sys.modules, "vecops._content_hash_native", None)
  assert scan(parallelism=4, cpus=cpus) == current


def test_build_session_rejects_mutated_batch_before_publication(tmp_path, monkeypatch):
  from vecops import BuildSession
  from vecops._identity import tree_identity

  file = create(tmp_path / "headers")
  other = file.parent / "other.h"
  other.write_bytes(b"other")
  monkeypatch.setattr(watch, "_BULK_FILE_COUNT", 2)
  with pytest.raises(RuntimeError, match="build inputs changed during preparation"):
    with BuildSession(parallelism=2, concurrent=False):
      original = tree_identity(file.parent)
      file.write_bytes(b"CHNG")
      assert tree_identity(file.parent) is original
