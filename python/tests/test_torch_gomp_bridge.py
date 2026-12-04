# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Verify Torch OpenMP runtime discovery and exact GNU symbol ownership."""
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize('numa_copy', [False, True])
def test_gomp_symbol_verification_requires_already_loaded_runtime(monkeypatch, tmp_path: Path, numa_copy):
  from vecops import _torch_openmp

  runtime = tmp_path / "libgomp.so.1"
  runtime.write_bytes(b"runtime")
  mapped = runtime
  if numa_copy:
    import hashlib
    cache = tmp_path / 'cache'
    digest = hashlib.sha256(runtime.read_bytes()).hexdigest()
    mapped = cache / 'v1/host/0' / ('identity-' + digest) / 'root' / str(runtime)[1:]
    mapped.parent.mkdir(parents=True)
    mapped.write_bytes(runtime.read_bytes())
    mapped.chmod(0o500)
    monkeypatch.setenv('VECOPS_NUMA_RULES', 'basename\t^libgomp\t0')
    monkeypatch.setenv('VECOPS_NUMA_CACHE_DIR', str(cache))
  symbols = {
    name: object()
    for name in (
      "GOMP_parallel",
      "omp_get_max_threads",
      "omp_get_num_threads",
      "omp_get_thread_num",
      "omp_in_parallel",
    )
  }
  symbols["omp_get_max_threads"] = lambda: 3
  monkeypatch.setattr(_torch_openmp.os, "RTLD_NOLOAD", 4, raising=False)
  monkeypatch.setattr(_torch_openmp.os, "RTLD_LOCAL", 0, raising=False)
  monkeypatch.setattr(_torch_openmp.os, "RTLD_NOW", 2, raising=False)
  monkeypatch.setattr(_torch_openmp, "_mapped_openmp_runtime_paths", lambda: {mapped.resolve()})
  def noload(path, *, mode):
    assert path == str(mapped.resolve())
    assert mode & _torch_openmp.os.RTLD_NOLOAD
    return SimpleNamespace(**symbols)
  monkeypatch.setattr(_torch_openmp.ctypes, "CDLL", noload)
  addresses = {symbol: index + 100 for index, symbol in enumerate(symbols.values())}
  monkeypatch.setattr(_torch_openmp.ctypes, "cast", lambda symbol, _type: SimpleNamespace(value=addresses[symbol]))
  monkeypatch.setattr(_torch_openmp, "_dladdr_library", lambda _address: mapped.resolve())
  monkeypatch.setitem(__import__("sys").modules, "torch", SimpleNamespace(get_num_threads=lambda: 3))

  handle, functions = _torch_openmp._verify_gomp_runtime(runtime)
  assert handle.omp_get_max_threads() == 3
  assert functions == tuple(addresses.values())


def test_openmp_maps_recognizes_hashed_torch_runtimes_and_deleted_mappings(tmp_path: Path):
  from vecops import _torch_openmp

  torch_gomp = tmp_path / "libgomp-a49a47f9.so.1.0.0"
  torch_omp = tmp_path / "libomp-1234abcd.so.1"
  deleted = tmp_path / "libiomp5.so.5 (deleted)"
  lines = [
    f"7f000000-7f001000 r-xp 00000000 08:01 123 {torch_gomp}",
    f"7f001000-7f002000 r-xp 00000000 08:01 124 {torch_omp}",
    f"7f002000-7f003000 r-xp 00000000 08:01 125 {deleted}",
    f"7f003000-7f004000 r-xp 00000000 08:01 126 {tmp_path / 'libgomp_helper.so'}",
    f"7f004000-7f005000 r-xp 00000000 08:01 127 {tmp_path / 'libgompper.so.1'}",
    f"7f005000-7f006000 r-xp 00000000 08:01 128 {tmp_path / 'libgomp.a'}",
    f"7f006000-7f007000 r-xp 00000000 08:01 129 {tmp_path / 'libgomp_runtime.txt'}",
  ]

  paths = {_torch_openmp._openmp_runtime_path_from_maps_line(line) for line in lines}

  assert paths == {torch_gomp.resolve(), torch_omp.resolve(), (tmp_path / "libiomp5.so.5").resolve(), None}


def test_torch_gomp_discovery_accepts_hash_only_wheel_name_and_deduplicates_symlink(tmp_path: Path):
  from vecops import _torch_openmp

  torch_libs = tmp_path / "torch.libs"
  torch_libs.mkdir()
  runtime = torch_libs / "libgomp-a49a47f9.so.1.0.0"
  runtime.write_bytes(b"runtime")
  (torch_libs / "libgomp.so.1").symlink_to(runtime.name)
  (torch_libs / "libgomp_helper.so").write_bytes(b"not an OpenMP runtime")
  (torch_libs / "libgomp.a").write_bytes(b"not a shared runtime")

  assert _torch_openmp._torch_gomp_library((torch_libs,)) == runtime.resolve()
  assert _torch_openmp._torch_openmp_runtime((torch_libs,), "ATen parallel backend: OpenMP") == "gomp"


def test_source_built_torch_uses_one_loaded_openmp_runtime(monkeypatch, tmp_path):
  from vecops import _torch_openmp
  libs=tmp_path/'torch-lib'
  libs.mkdir()
  (libs/'libtorch_cpu.so').touch()
  runtime=tmp_path/'external/libomp.so'
  monkeypatch.setattr(_torch_openmp,'_mapped_openmp_runtime_paths',lambda:{runtime})
  assert _torch_openmp._torch_openmp_runtime((libs,), 'ATen parallel backend: OpenMP')=='omp'
  monkeypatch.setattr(_torch_openmp,'_mapped_openmp_runtime_paths',lambda:{runtime,tmp_path/'other/libomp.so'})
  with pytest.raises(RuntimeError,match='one loaded'):
    _torch_openmp._torch_openmp_runtime((libs,), 'ATen parallel backend: OpenMP')
