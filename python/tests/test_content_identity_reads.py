# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Every identity call observes bytes, including unobservable filesystem writes."""

import hashlib
import mmap
import os
import sys
from pathlib import Path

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
  with file.open("r+b") as stream, mmap.mmap(stream.fileno(), 0) as mapping:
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
  with (
    pytest.raises(RuntimeError, match="build inputs changed during preparation"),
    BuildSession(parallelism=2, concurrent=False),
  ):
    original = tree_identity(file.parent)
    file.write_bytes(b"CHNG")
    assert tree_identity(file.parent) is original


def test_inventory_native_matches_portable_and_rechecks_content(tmp_path, monkeypatch):
  native = pytest.importorskip("vecops._content_hash_native")
  cpus = sorted(os.sched_getaffinity(0))[:2]
  if len(cpus) < 2:
    pytest.skip("requires two CPUs")
  root = tmp_path / "tree"
  file = create(root)
  (root / "source.py").symlink_to(file)
  (root / ".py").write_bytes(b"no suffix")
  (root / "parent").symlink_to(tmp_path, target_is_directory=True)
  (root / "__pycache__").mkdir()
  (root / "__pycache__" / "ignored.py").write_bytes(b"ignored")

  def check_inventory():
    for suffixes in (None, {".py"}):
      assert watch.tree_hash(root, suffixes, cpus=cpus, parallelism=2) == watch.tree_hash(root, suffixes)

  check_inventory()
  with file.open("r+b") as stream, mmap.mmap(stream.fileno(), 0) as mapping:
    mapping[:] = b"BBBB"
    check_inventory()
    assert watch.tree_hash(root, {".py"}, cpus=cpus, parallelism=2) == (
      (str(root / "source.py"), digest(file)),
    )
  (root / "new.h").write_bytes(b"new")
  check_inventory()

  def fail(*args):
    raise RuntimeError("no reader")

  monkeypatch.setattr(native, "regular_files", fail)
  check_inventory()


def test_large_driver_identity_independent_of_reader_count_and_fresh(tmp_path, monkeypatch):
  from vecops import BuildSession, _identity

  path = tmp_path / "cc1plus"
  with path.open("wb") as stream:
    stream.truncate(16 << 20)
  before = _identity.binary_identities([path, path])
  assert before[0] == before[1]
  assert before[0][1].startswith("sha256-blocks-v1:")
  monkeypatch.setattr(_identity, "reader_budget", lambda: (1, set()))
  assert before == _identity.binary_identities([path, path])
  with path.open("r+b") as stream, mmap.mmap(stream.fileno(), 0) as mapping:
    with pytest.raises(RuntimeError, match="build inputs changed"), BuildSession(reuse_sdk=False) as session:
      assert _identity.binary_identities([path])[0] == before[0]
      mapping[-1] = 99
      session.checkpoint()
    assert _identity.binary_identities([path])[0] != before[0]


def test_system_inventory_matches_portable_and_expires_between_lookups(tmp_path, monkeypatch):
  from vecops import _identity
  from vecops._compiler import sdk_observation

  native = pytest.importorskip("vecops._content_hash_native")
  cpus = sorted(os.sched_getaffinity(0))[:2]
  if len(cpus) < 2:
    pytest.skip("two inventory workers required")
  monkeypatch.setattr(_identity, "reader_budget", lambda: (2, cpus))
  nested = tmp_path / "child"
  header = create(nested)
  (tmp_path / "引用").symlink_to(header)
  (nested / "loop").symlink_to(tmp_path)
  roots = tmp_path, nested, tmp_path
  original = native.hash_inventories
  calls = []

  def observe(paths, *args):
    calls.append(paths)
    return original(paths, *args)

  monkeypatch.setattr(native, "hash_inventories", observe)
  with sdk_observation():
    first = _identity._system_components(roots)
    assert first == _identity._system_components(roots)
  assert calls == [[os.fsencode(tmp_path), os.fsencode(nested)]]
  assert first == _identity._system_components(roots)
  timestamp = header.stat().st_mtime_ns
  header.write_bytes(b"BBBB")
  os.utime(header, ns=(timestamp, timestamp))
  with sdk_observation():
    second = _identity._system_components(roots)
  assert all(a != b for a, b in zip(first, second))
  (tmp_path / "shadow.h").write_bytes(b"")
  with sdk_observation():
    third = _identity._system_components(roots)
  assert second[1] == third[1] and second[0] != third[0]
  (tmp_path / "broken").symlink_to(tmp_path / "missing")
  with sdk_observation():
    fallback = _identity._system_components(roots)
  assert fallback == _identity._system_components(roots)


@pytest.mark.skipif(not hasattr(os, "sched_getaffinity"), reason="requires CPU affinity")
def test_overlap_keeps_order_affinity_and_live_content(tmp_path, monkeypatch):
  from vecops import _identity
  from vecops._compiler import sdk_observation

  cpus = os.sched_getaffinity(0)
  if len(cpus) < 6:
    pytest.skip("requires at least six CPUs")
  monkeypatch.setattr(_identity, "reader_budget", lambda: (8, cpus))
  root = tmp_path / "include"
  root.mkdir()
  header, driver = root / "header.h", tmp_path / "driver"
  header.write_bytes(b"one")
  driver.write_bytes(b"abc")

  def discover():
    return (("include", root),), (driver,), ()

  def observe(jobs):
    with sdk_observation():
      return _identity._driver_dependencies(discover, jobs, configuration=lambda: None)

  initial = observe(1)
  assert observe(8) == initial
  header.write_bytes(b"two")
  changed = observe(8)
  assert changed[0] != initial[0] and changed[1:] == initial[1:]
  driver.write_bytes(b"def")
  assert observe(8)[2] != changed[2]
  assert os.sched_getaffinity(0) == cpus


@pytest.mark.skipif(not hasattr(os, "sched_getaffinity"), reason="requires CPU affinity")
def test_driver_observation_joins_only_complete_inventories(tmp_path, monkeypatch):
  from vecops import _identity
  from vecops._compiler import sdk_observation

  if len(os.sched_getaffinity(0)) < 6:
    pytest.skip("requires six readers")
  monkeypatch.delenv("VECOPS_BUILD_CPU_LIST", raising=False)
  first, second = tmp_path / "a", tmp_path / "b"
  first.mkdir()
  second.mkdir()
  (first / "a.h").write_text("1")
  (second / "b.h").write_text("2")
  roots = first, second, first
  spellings = ("a", "b", "./a")

  def discover():
    return tuple(zip(spellings, roots, strict=True)), (), ()

  def failed_probe():
    raise RuntimeError("incomplete driver probe")

  expected = tuple(zip(spellings, _identity._system_components(roots), strict=True))
  width, cpus = _identity.reader_budget()

  def fail():
    assert _identity.reader_budget()[0] < width
    raise RuntimeError("incomplete SDK")

  with sdk_observation() as observation:
    _identity._system_components((first,))
    initial = observation.copy()
    with pytest.raises(RuntimeError, match="incomplete driver probe"):
      _identity._driver_dependencies(failed_probe, width, configuration=lambda: "ready")
    assert observation == initial
    with pytest.raises(RuntimeError, match="incomplete SDK"):
      _identity._driver_dependencies(discover, width, configuration=fail)
    assert _identity.reader_budget() == (width, cpus)
    assert ("system", second) not in observation
    result = _identity._driver_dependencies(discover, width, configuration=lambda: "ready")
    assert result == (expected, [], [], "ready")
    assert observation["system", second] == expected[1][1]
    assert _identity.reader_budget() == (width, cpus)


@pytest.mark.skipif(not hasattr(os, "sched_getaffinity"), reason="requires CPU affinity")
def test_parallel_implementation_walk_is_fresh_and_transactional(tmp_path, monkeypatch):
  from vecops import _compiler, _identity

  cpus = sorted(os.sched_getaffinity(0))[:8]
  if len(cpus) < 6:
    pytest.skip("requires six readers")
  monkeypatch.setenv("VECOPS_BUILD_CPU_LIST", ",".join(map(str, cpus)))
  source = tmp_path / "kernel.py"
  source.write_bytes(b"one")
  timestamp = source.stat().st_mtime_ns
  key = "python", tmp_path
  worker = []
  read = _identity.tree_identity

  def inspect(*args):
    worker.append(set(_identity.reader_budget()[1]))
    return read(*args)

  def sdk():
    return set(_identity.reader_budget()[1])

  monkeypatch.setattr(_identity, "tree_identity", inspect)
  monkeypatch.setattr(_compiler, "sdk_identity_inputs", sdk)
  with _compiler.sdk_observation() as values:
    owned, initial = _identity._implementation_inputs(tmp_path)
    assert initial == values[key]
    assert owned.isdisjoint(worker[0]) and owned | worker[0] == set(cpus)
    assert _identity._implementation_inputs(tmp_path)[1] == initial
    assert len(worker) == 1

  source.write_bytes(b"two")
  os.utime(source, ns=(timestamp, timestamp))
  with _compiler.sdk_observation():
    assert _identity._implementation_inputs(tmp_path)[1] != initial

  def fail(*args):
    raise RuntimeError("incomplete source inventory")

  monkeypatch.setattr(_identity, "tree_identity", fail)
  with _compiler.sdk_observation() as values:
    with pytest.raises(RuntimeError, match="incomplete source inventory"):
      _identity._implementation_inputs(tmp_path)
    assert key not in values and "reader-grant" not in values
