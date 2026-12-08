# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Cold, opt-in shared Torch/OpenMP resident provider; no native workers.

Requires a compiler that can emit OpenMP for Torch's actual runtime. The
packaged-GOMP function-table bridge remains available without this extension.
The CDLL owner is retained for the interpreter lifetime, like Torch bridges.
"""
import ctypes
import hashlib
import os
from pathlib import Path
import shlex
import subprocess
from threading import Lock

_lock = Lock()
_owner = None
_address = None


def address():
  global _owner, _address
  with _lock:
    if _address is not None:
      return _address
    import torch
    from . import _C, _torch_openmp as omp
    if _C._artifact_read_only():
      raise ImportError("cache-only execution requires a prepared Torch resident thread pool")
    from ._compiler import _sdk, default_cache_dir
    from ._cache_lock import file_lock
    from ._installed_torch import torch_installation
    includes, libraries, parallel, torch_identity = torch_installation(torch)
    environment = dict(os.environ)
    runtime = omp._torch_openmp_runtime(libraries, parallel)
    compiler, executable = omp.torch_cxx(environment, runtime)
    if executable is None:
      raise RuntimeError('set CXX to the Torch resident pool C++ compiler')
    flags, _ = omp._openmp_compile_flags(executable, runtime)
    if not flags:
      raise RuntimeError('Torch resident teams require a compiler targeting the active Torch OpenMP runtime')
    source = Path(__file__).with_name('_TorchPool.cpp')
    sdk, _ = _sdk()
    cxxflags = shlex.split(environment.get('CXXFLAGS', ''))
    ldflags = shlex.split(environment.get('LDFLAGS', ''))
    version = subprocess.check_output([*compiler, '--version'], env=environment)
    search_environment = tuple((key, environment.get(key, '')) for key in
        ('CPATH', 'CPLUS_INCLUDE_PATH', 'C_INCLUDE_PATH', 'LIBRARY_PATH'))
    runtimes = omp._mapped_openmp_runtime_paths()
    if len(runtimes) != 1:
      raise RuntimeError('Torch resident teams require exactly one loaded OpenMP runtime')
    from ._identity import file_identity
    runtime_identity = tuple(file_identity(path) for path in sorted(runtimes))
    core_library = sdk/'lib/libvecops.a'
    memory_library = sdk/'lib/libvecops_memory.a'
    memory_archives = [memory_library] if memory_library.is_file() else []
    headers = tuple((sdk/'include/vecops'/name).read_bytes() for name in
                    ('runtime/CallAbi.h', 'runtime/detail/ResidentBarrier.h', 'platform/Isolation.h'))
    identity = (source.read_bytes(), headers, file_identity(core_library),
                tuple(file_identity(path) for path in memory_archives),
                torch_identity, file_identity(executable), tuple(compiler), version, flags,
                tuple(cxxflags), tuple(ldflags), search_environment, runtime_identity)
    key = hashlib.sha256(repr(identity).encode()).hexdigest()[:24]
    root = default_cache_dir()/'torch-resident-pool'/key
    root.mkdir(parents=True, exist_ok=True)
    library = root/'provider.so'
    with file_lock(root/'build.lock'):
      if not library.exists():
        temporary = root/f'provider-{os.getpid()}.so'
        command = [*compiler, '-std=c++20', '-O2', '-shared', '-fPIC', '-pthread',
                   *cxxflags, *flags, f'-D_GLIBCXX_USE_CXX11_ABI={int(torch.compiled_with_cxx11_abi())}',
                   '-I'+str(sdk/'include'), *['-I'+str(p) for p in includes],
                   str(source), str(core_library), *map(str, memory_archives),
                   '-o', str(temporary), *['-L'+str(p) for p in libraries],
                   *['-Wl,-rpath,'+str(p) for p in libraries], *ldflags, '-ltorch_cpu', '-lc10']
        (root/'build-command.txt').write_text(shlex.join(command)+'\n')
        try:
          result = subprocess.run(command, capture_output=True, text=True, env=environment, timeout=1800)
          if result.returncode:
            raise RuntimeError('Torch resident provider build failed:\n'+result.stdout+result.stderr)
          temporary.replace(library)
        finally:
          temporary.unlink(missing_ok=True)
    _owner = ctypes.CDLL(str(library))
    if omp._mapped_openmp_runtime_paths() != runtimes:
      raise RuntimeError('Torch resident provider loaded a different OpenMP runtime; use a matching compiler')
    query = _owner.vecops_torch_resident_pool_v1
    query.restype = ctypes.c_void_p
    _address = ctypes.c_void_p(query())
    return _address
