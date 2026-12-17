# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Identify Torch's OpenMP runtime and select compatible C++ settings."""

from __future__ import annotations

import ctypes
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path


def _torch_openmp_runtime(torch_libraries: tuple[Path, ...], torch_parallel_info: str) -> str | None:
  if "ATen parallel backend: OpenMP" not in torch_parallel_info:
    return None
  detected = {
    "gomp" if runtime == "gomp" else "omp"
    for directory in torch_libraries
    for path in directory.iterdir()
    if path.is_file() and (runtime := _openmp_runtime_kind(path.name)) is not None
  }
  if not detected and any((path / "libtorch_cpu.so").is_file() for path in torch_libraries):
    # Source-built Torch need not bundle its runtime. Torch is already loaded
    # here; require an unambiguous mapped runtime rather than guessing a
    # compiler/system installation and introducing a second worker pool.
    loaded = _mapped_openmp_runtime_paths()
    if len(loaded) != 1:
      raise RuntimeError(f"OpenMP runtime could not be identified unambiguously: source-built Torch requires one loaded OpenMP runtime, found {sorted(map(str, loaded))}")
    detected = {"gomp" if _openmp_runtime_kind(path.name) == "gomp" else "omp" for path in loaded}
  if len(detected) != 1:
    detail = ", ".join(sorted(detected)) or "none"
    raise RuntimeError(
      "Torch reports its OpenMP backend, but its packaged/loaded OpenMP runtime "
      f"could not be identified unambiguously (found: {detail})"
    )
  return detected.pop()


def _torch_gomp_library(torch_libraries: tuple[Path, ...]) -> Path:
  candidates = {
    path.resolve()
    for directory in torch_libraries
    for path in directory.iterdir()
    if _is_openmp_runtime_basename(path.name, "gomp") and path.is_file()
  }
  if len(candidates) != 1:
    found = ", ".join(map(str, sorted(candidates))) or "none"
    raise RuntimeError(
      "Torch's GNU OpenMP backend requires exactly one packaged libgomp runtime; "
      f"found: {found}. Install a Torch build with an unambiguous packaged runtime."
    )
  return next(iter(candidates))


def torch_openmp_library(torch_libraries: tuple[Path, ...]) -> Path:
  """Find the OpenMP symbol provider in the loaded libtorch_cpu dependency scope."""
  candidates = [root / name for root in torch_libraries
                for name in ("libtorch_cpu.so", "libtorch_cpu.dylib") if (root / name).is_file()]
  for path in candidates:
    try:
      handle = ctypes.CDLL(str(path))
      symbol = ctypes.cast(handle.omp_get_max_threads, ctypes.c_void_p).value
      runtime = _dladdr_path(symbol)
      if _is_openmp_runtime_basename(runtime.name):
        return runtime
    except (OSError, AttributeError, RuntimeError):
      continue
  packaged = {path.resolve() for root in torch_libraries for path in root.iterdir()
              if path.is_file() and _is_openmp_runtime_basename(path.name)}
  if len(packaged) == 1:
    return packaged.pop()
  if sys.platform.startswith("linux"):
    loaded = _mapped_openmp_runtime_paths()
    if len(loaded) == 1:
      return loaded.pop()
  raise RuntimeError("OpenMP runtime could not be identified unambiguously for libtorch_cpu")


def _is_openmp_runtime_basename(name: str, family: str | None = None) -> bool:
  return _openmp_runtime_kind(name) in ({family} if family is not None else {"gomp", "omp", "iomp5"})


def _openmp_runtime_kind(name: str) -> str | None:
  # A wheel may add a hash before the shared-library suffix, while platform
  # sonames may add numeric version components after it. Reject archives and
  # merely similar prefixes instead of treating any matching filename as a
  # candidate runtime.
  for family in ("gomp", "omp", "iomp5"):
    if re.fullmatch(rf"lib{family}(?:-[a-z0-9_]+)?(?:\.so(?:\.\d+)*|\.dylib)", name.lower()):
      return family
  return None


def _openmp_runtime_path_from_maps_line(line: str) -> Path | None:
  fields = line.split(maxsplit=5)
  if len(fields) != 6 or not fields[5].startswith("/"):
    return None
  candidate = Path(fields[5].removesuffix(" (deleted)"))
  # PyTorch wheels hash bundled DSOs into names such as
  # ``libgomp-a49a47f9.so.1.0.0``. Match only a library basename followed by
  # a conventional soname/hash delimiter; don't accept similarly prefixed
  # application libraries (for example ``libgomp_helper.so``).
  if not _is_openmp_runtime_basename(candidate.name):
    return None
  return candidate.resolve()


def _mapped_openmp_runtime_paths() -> set[Path]:
  maps = Path("/proc/self/maps")
  if not maps.is_file():
    raise RuntimeError("cannot verify the loaded Torch OpenMP runtime: /proc/self/maps is unavailable")
  return {
    path for line in maps.read_text().splitlines() if (path := _openmp_runtime_path_from_maps_line(line)) is not None
  }


def _dladdr_path(address: int) -> Path:
  class DlInfo(ctypes.Structure):
    _fields_ = [
      ("dli_fname", ctypes.c_char_p),
      ("dli_fbase", ctypes.c_void_p),
      ("dli_sname", ctypes.c_char_p),
      ("dli_saddr", ctypes.c_void_p),
    ]

  try:
    dladdr = ctypes.CDLL(None).dladdr
  except AttributeError as exc:
    raise RuntimeError("cannot verify OpenMP symbol provenance: dladdr is unavailable") from exc
  dladdr.argtypes = [ctypes.c_void_p, ctypes.POINTER(DlInfo)]
  dladdr.restype = ctypes.c_int
  info = DlInfo()
  if not dladdr(ctypes.c_void_p(address), ctypes.byref(info)) or not info.dli_fname:
    raise RuntimeError("cannot determine the shared library providing a Torch OpenMP symbol")
  return Path(os.fsdecode(info.dli_fname)).resolve()


def _dladdr_library(address: int) -> Path:
  logical = _dladdr_path(address)
  # glibc can retain the requested/original l_name after audit redirection.
  # The VMA containing the FUNCTION ADDRESS proves which inode was mapped.
  from ._numa_loader import is_loader_copy, placement_configured

  if placement_configured():
    for line in Path('/proc/self/maps').read_text().splitlines():
      fields = line.split(maxsplit=5)
      if len(fields) != 6 or 'x' not in fields[1] or not fields[5].startswith('/'):
        continue
      start, end = (int(value, 16) for value in fields[0].split('-'))
      if start <= address < end:
        mapped = Path(fields[5]).resolve()
        if mapped == logical or is_loader_copy(logical, mapped):
          return mapped
        raise RuntimeError(f'OpenMP symbol mapping {mapped} differs from dladdr provenance {logical}')
  return logical


def _verify_gomp_runtime(path: Path) -> tuple[str, str]:
  """Require the already-loaded packaged GOMP ABI and record its exact file identity."""
  if os.name != "posix" or not hasattr(os, "RTLD_NOLOAD"):
    raise RuntimeError("Clang's direct Torch GOMP adapter is currently supported only on ELF/Linux")
  path = path.resolve()
  loaded_runtimes = _mapped_openmp_runtime_paths()
  mapped_path = path
  if path not in loaded_runtimes:
    from ._numa_loader import is_loader_copy

    aliases = [candidate for candidate in loaded_runtimes if is_loader_copy(path, candidate)]
    if len(aliases) == 1:
      mapped_path = aliases[0]
  if mapped_path not in loaded_runtimes:
    found = ", ".join(map(str, sorted(loaded_runtimes))) or "none"
    raise RuntimeError(f"Torch's packaged GNU runtime {path} is not loaded (found OpenMP runtimes: {found})")
  try:
    handle = ctypes.CDLL(str(mapped_path), mode=os.RTLD_LOCAL | os.RTLD_NOW | os.RTLD_NOLOAD)
  except OSError as exc:
    raise RuntimeError(
      f"Torch's packaged OpenMP runtime {path} is not already loaded; refusing to load a second runtime"
    ) from exc
  required = ("GOMP_parallel", "omp_get_max_threads", "omp_get_num_threads", "omp_get_thread_num", "omp_in_parallel")
  missing = [symbol for symbol in required if not hasattr(handle, symbol)]
  if missing:
    raise RuntimeError(
      f"Torch's packaged OpenMP runtime {path} lacks required GNU/standard OpenMP symbols: " + ", ".join(missing)
    )
  addresses = {symbol: ctypes.cast(getattr(handle, symbol), ctypes.c_void_p).value for symbol in required}
  foreign = {symbol: _dladdr_library(address) for symbol, address in addresses.items() if address}
  if len(foreign) != len(required) or any(symbol_path != mapped_path for symbol_path in foreign.values()):
    detail = ", ".join(f"{symbol}={symbol_path}" for symbol, symbol_path in sorted(foreign.items())) or "no symbols"
    raise RuntimeError(f"Torch GOMP symbols do not all resolve to packaged runtime {path}: {detail}")
  import torch

  configured_threads = int(torch.get_num_threads())
  runtime_threads = int(handle.omp_get_max_threads())
  if runtime_threads != configured_threads:
    raise RuntimeError(
      f"Torch reports {configured_threads} intra-op threads but packaged libgomp reports {runtime_threads}; "
      "the OpenMP runtime binding is inconsistent"
    )
  return handle, tuple(addresses[name] for name in required)


def _torch_compiler_family(path):
  """Recognize executable wrappers as well as conventional compiler names."""
  import subprocess
  name=Path(path).name.lower()
  if 'clang' in name:return True,False
  if 'g++' in name or 'gcc' in name:return False,True
  try:
    version=subprocess.run([str(path),'--version'],capture_output=True,text=True,
                           check=True,timeout=10).stdout.lower()
  except (OSError,subprocess.SubprocessError):
    return False,False
  clang='clang version' in version
  gnu=not clang and ('free software foundation' in version or 'gcc version' in version)
  return clang,gnu


def _openmp_compile_flags(compiler, runtime):
  if runtime is None:
    return (), False
  clang, gnu = _torch_compiler_family(compiler)
  if runtime == 'omp' and clang:
    return ('-fopenmp=libomp',), False
  if runtime == 'gomp' and gnu:
    return ('-fopenmp',), False
  if runtime == 'gomp' and clang:
    return (), True
  raise RuntimeError(f'compiler {compiler} is incompatible with Torch OpenMP runtime {runtime}')


def torch_cxx(environment, runtime):
  compiler = shlex.split(environment.get('CXX') or ('clang++' if runtime == 'omp' else 'g++'))
  executable = shutil.which(compiler[0]) if compiler else None
  if executable is not None:
    compiler[0] = str(Path(executable).absolute())
  return compiler, executable
