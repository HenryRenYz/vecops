# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Exercise SDK selection, native misses, and in-place invalidation."""

import json
import os

import numpy as np
import pytest
import vecops
from vecops import _compiler, _sdk_receipt


@pytest.fixture
def editable(tmp_path, monkeypatch):
  source = tmp_path / "checkout"
  installed = tmp_path / "package"
  sdk = installed / "_sdk"
  extension = installed / "_C.so"
  for path in (source / "CMakeLists.txt", source / "include/vecops/Kernel.h",
               source / "third_party/vendor.h", source / "src/core.cpp", source / "python/bindings/module.cpp", source / "cmake/options.cmake",
               sdk / "lib/libvecops.a", sdk / "include/vecops/Kernel.h",
               sdk / "lib/cmake/Vecops/VecopsConfig.cmake", extension):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_bytes(b"first")
  monkeypatch.setattr(_compiler, "__file__", str(source / "python/vecops/_compiler.py"))
  monkeypatch.setattr(vecops._C, "__file__", str(extension))
  (sdk / "editable.json").write_text(json.dumps(_sdk_receipt._receipt(source, sdk, extension)))
  assert _compiler._sdk() == (sdk, vecops._C.SdkLayout.package)
  return source, installed


@pytest.mark.parametrize("relative", [
    "checkout/include/vecops/Kernel.h", "checkout/third_party/vendor.h", "checkout/src/core.cpp", "checkout/python/bindings/module.cpp",
    "checkout/CMakeLists.txt", "checkout/cmake/options.cmake", "package/_C.so",
    "package/_sdk/include/vecops/Kernel.h", "package/_sdk/lib/libvecops.a",
    "package/_sdk/lib/cmake/Vecops/VecopsConfig.cmake",
])
def test_editable_same_stat_change_invalidates_package(editable, relative):
  source, installed = editable
  path = source.parent / relative
  stamp = path.stat()
  path.write_bytes(b"other")
  os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
  assert _compiler._sdk() == (source, vecops._C.SdkLayout.source_tree)
  path.write_bytes(b"first")
  assert _compiler._sdk()[0] == installed / "_sdk"


def test_new_input_and_missing_archive(editable):
  source, installed = editable
  new = source / "src/new.cpp"
  new.touch()
  assert _compiler._sdk()[0] == source
  new.unlink()
  (installed / "_sdk/lib/libvecops.a").unlink()
  assert _compiler._sdk()[0] == source


def test_selection_is_revalidated_at_checkpoint(editable):
  source, installed = editable
  with pytest.raises(RuntimeError, match="editable-sdk"), vecops.BuildSession(concurrent=False):
    assert _compiler._sdk()[0] == installed / "_sdk"
    (source / "include/vecops/Kernel.h").write_text("changed")


def test_empty_path_is_also_removed_from_effective_environment(tmp_path, monkeypatch):
  for name in ("CC", "CXX", "CMAKE", "CMAKE_TOOLCHAIN_FILE"):
    monkeypatch.delenv(name, raising=False)
  compiler = vecops.Compiler()
  before = compiler._effective_environment()["PATH"]
  extra = tmp_path / "new-directory"
  extra.mkdir()
  monkeypatch.setenv("PATH", str(extra) + os.pathsep + before)
  assert compiler._effective_environment()["PATH"] == before
  assert vecops.Compiler(cxx="g++")._effective_environment()["PATH"].startswith(str(extra))
  (extra / "g++").touch(mode=0o755)
  env = compiler._effective_environment()
  assert env["PATH"].startswith(str(extra))
  assert _compiler._tool("g++", "CXX", (), environ=env) == extra / "g++"


def test_persistent_eager_and_batch_hits_never_request_backend(tmp_path, monkeypatch):
  source = tmp_path / "copy.cpp"
  source.write_text("void __kernel__(auto x, auto y) { y.data()[0] = x.data()[0]; }")
  definition = vecops.KernelDef("lazy_copy", [
      vecops.TensorDef("x", [1], [1], dtype=vecops.float32),
      vecops.TensorDef("y", [1], [1], dtype=vecops.float32, access=vecops.TensorAccess.output)],
      runtime_parallelism=True)
  def operator():
    return vecops.Operator(source, definition, vecops.Compiler(cache_dir=tmp_path / "artifacts",
                                                              build_dir=tmp_path / "build"))
  x = np.array([17], dtype=np.float32)
  y = np.empty_like(x)
  operator()(x, y)
  np.testing.assert_array_equal(x, y)
  def unexpected(*args):
    pytest.fail("cache hit requested a native compiler")
  monkeypatch.setattr(_compiler.Compiler, "_native_config", unexpected)
  with vecops.BuildSession():
    y.fill(0)
    operator()(x, y)
    np.testing.assert_array_equal(x, y)
    batch = operator()
    with vecops.collect_compile_requests() as collector:
      batch(x, y)
    vecops.compile_batch(collector.requests, parallelism=1)


def test_standalone_and_scoped_observations_agree():
  from vecops._identity import binary_implementation_identity
  expected = binary_implementation_identity()
  with _compiler.sdk_observation():
    assert binary_implementation_identity() == expected
    assert binary_implementation_identity() == expected
  assert binary_implementation_identity() == expected


def test_receipt_components_and_old_schema(editable):
  source, installed = editable
  sdk = installed / "_sdk"
  receipt = sdk / "editable.json"
  manifest = json.loads(receipt.read_text())
  assert set(manifest["sdk"]) == {"include", "lib"}
  assert set(manifest["source"]) == {"src", "include", "cmake", "third_party", "python/bindings", "CMakeLists.txt"}
  receipt.write_text(json.dumps(dict(manifest, version=1)))
  assert _compiler._sdk()[0] == source


def test_overlapping_roots_only_reuse_reads_within_one_lookup(tmp_path, monkeypatch):
  import hashlib

  from vecops import _identity, _watch

  child = tmp_path / "nested"
  child.mkdir()
  path = child / "header.h"
  path.write_bytes(b"first")
  original = _watch._content_hash
  reads = []

  def read(name, **options):
    reads.append(name)
    return original(name, **options)

  monkeypatch.setattr(_watch, "_content_hash", read)
  for data in (b"first", b"other"):
    info = path.stat()
    path.write_bytes(data)
    os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns))
    with _compiler.sdk_observation():
      expected = ((str(path), hashlib.sha256(data).hexdigest()),)
      assert _identity.tree_identity(child) == _identity.tree_identity(tmp_path) == expected
  assert reads == [str(path), str(path)]


def test_batch_receipt_matches_serial_and_recovers_from_reader_failure(editable, monkeypatch):
  native = pytest.importorskip("vecops._content_hash_native")
  if not hasattr(os, "sched_getaffinity") or len(os.sched_getaffinity(0)) < 2:
    pytest.skip("requires two readers")
  cpus = sorted(os.sched_getaffinity(0))[:2]
  source, installed = editable
  args = source, installed / "_sdk", installed / "_C.so"
  serial = _sdk_receipt._receipt(*args)
  assert _sdk_receipt._batch_receipt(*args, cpus) == serial
  header = source / "include/vecops/Kernel.h"
  stamp = header.stat()
  header.write_bytes(b"other")
  os.utime(header, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
  updated = _sdk_receipt._batch_receipt(*args, cpus)
  assert updated != serial and updated == _sdk_receipt._receipt(*args)

  def unavailable(*args):
    raise RuntimeError("reader unavailable")

  monkeypatch.setattr(native, "hash_files", unavailable)
  assert _sdk_receipt._receipt(*args, parallelism=2, cpus=cpus) == updated
