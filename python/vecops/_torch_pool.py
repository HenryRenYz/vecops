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
    from ._torch_openmp import _mapped_openmp_runtime_paths

    library, runtimes = _resident_pool_artifact(torch)
    _owner = ctypes.CDLL(str(library))
    if _mapped_openmp_runtime_paths() != runtimes:
      raise RuntimeError('Torch resident provider loaded a different OpenMP runtime; use a matching compiler')
    query = _owner.vecops_torch_resident_pool_v1
    query.restype = ctypes.c_void_p
    _address = ctypes.c_void_p(query())
    return _address


def _external_preprocessor_state(flags):
  """Use the complete SDK proof for non-textual frontend inputs."""
  return any(arg.startswith(('@', '-fmodule', '-fno-module', '-fcxx-module', '-fprebuilt-module',
                             '-fimplicit-module', '-fplugin', '-include-pch', '-include-pth', '-fpch',
                             '-Xclang', '-Xpreprocessor', '-specs', '--specs', '--config', '-save-temps',
                             '-M', '-x'))
             or arg in ('-frewrite-includes', '-fdirectives-only') for arg in flags)


def _preprocessed_driver_flags(version):
  # Clang diagnoses normal include flags when compiling .ii and normal linker
  # flags when preprocessing. Preserve the user's warning policy in each pass.
  return ['-Qunused-arguments'] if b'clang' in version.lower() else []


def _preprocess(command, source, environment, *, output=None):
  from ._build_session import budgeted_command, build_frontier, current_build_session
  from ._watch import content_hash

  session = current_build_session()
  if session is not None and session._validating and 'VECOPS_BUILD_CPU_LIST' in environment:
    # A checkpoint can run after the caller has entered its execution affinity.
    # Keep the compiler budget while inheriting that thread's current grant.
    environment = environment.copy()
    del environment['VECOPS_BUILD_CPU_LIST']
  with build_frontier('torch-resident-preprocess', validate=False):
    result = subprocess.run(
        budgeted_command([*command, str(source), '-E', '-o', str(output) if output else '-']),
        capture_output=True, env=environment, timeout=1800)
  if result.returncode:
    raise RuntimeError('Torch resident provider preprocessing failed:\n'+result.stderr.decode(errors='replace'))
  if output is None:
    return hashlib.sha256(result.stdout).hexdigest()
  return content_hash(output)


def _resident_pool_artifact(torch):
  """Locate or build the provider for the OpenMP runtime already in use."""
  from . import _C, _torch_openmp as omp
  from ._installation import prepared_resident_pool, preparing_root
  installed = prepared_resident_pool(torch)
  if installed is not None:
    return installed
  if _C._artifact_read_only():
    raise ImportError("cache-only execution requires a prepared Torch resident thread pool")
  from ._build_session import budgeted_command, snapshot_value
  from ._compiler import _sdk, default_cache_dir
  from ._cache_lock import library_writer
  from ._installed_torch import torch_header_identity, torch_include_roots, torch_runtime_identity
  includes = torch_include_roots()
  torch_identity = torch_runtime_identity(torch)
  _, libraries, _, _ = torch_identity
  parallel = torch.__config__.parallel_info()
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
  from ._identity import digest, file_identity
  runtime_identity = tuple(file_identity(path) for path in sorted(runtimes))
  core_library = sdk/'lib/libvecops.a'
  memory_library = sdk/'lib/libvecops_memory.a'
  memory_archives = [memory_library] if memory_library.is_file() else []
  headers = tuple((sdk/'include/vecops'/name).read_bytes() for name in
                  ('runtime/CallAbi.h', 'runtime/detail/ResidentBarrier.h', 'platform/Isolation.h'))
  frontend = [*compiler, '-std=c++20', '-O2', '-shared', '-fPIC', '-pthread',
              *cxxflags, *flags, f'-D_GLIBCXX_USE_CXX11_ABI={int(torch.compiled_with_cxx11_abi())}',
              '-I'+str(sdk/'include'), *['-I'+str(p) for p in includes]]
  linker = [str(core_library), *map(str, memory_archives), *['-L'+str(p) for p in libraries],
            *['-Wl,-rpath,'+str(p) for p in libraries], *ldflags, '-ltorch_cpu', '-lc10']
  driver_flags = _preprocessed_driver_flags(version)
  preprocess = [*frontend, *driver_flags, *ldflags]
  external_state = _external_preprocessor_state((*cxxflags, *flags, *ldflags))
  if external_state:
    build_inputs = ('header-inventory', torch_header_identity(includes))
  else:
    # Evaluate actual include selection, conditional directives and expanded
    # tokens, including inputs reached through compiler defaults. The validated
    # .ii is also what we compile on a cache miss.
    probe_key = (str(source), digest((preprocess, sorted(environment.items()), os.getcwd())))
    build_inputs = ('preprocessed-cxx-v1', snapshot_value('torch-resident-source', probe_key,
        lambda: _preprocess(preprocess, source, environment), leaf=True))
  identity = (source.read_bytes(), headers, file_identity(core_library),
              tuple(file_identity(path) for path in memory_archives),
              torch_identity, build_inputs, file_identity(executable), tuple(compiler), version, flags,
              tuple(cxxflags), tuple(ldflags), search_environment, runtime_identity)
  key = hashlib.sha256(repr(identity).encode()).hexdigest()[:24]
  root = (preparing_root() or default_cache_dir())/'torch-resident-pool'/key
  root.mkdir(parents=True, exist_ok=True)
  library = root/'libvecops_torch_pool.so'
  with library_writer(library) as temporary:
    if temporary is not None:
      compile_source = source if external_state else temporary.with_suffix('.ii')
      try:
        if not external_state:
          if _preprocess(preprocess, source, environment, output=compile_source) != build_inputs[1]:
            raise RuntimeError('Torch resident provider inputs changed during preparation')
        invocation = [*frontend, str(compile_source), *linker, '-o', str(temporary)]
        if not external_state:
          invocation.extend(driver_flags)
        (root/'build-command.txt').write_text(shlex.join(invocation)+'\n')
        result = subprocess.run(budgeted_command(invocation), capture_output=True, text=True,
                                env=environment, timeout=1800)
        if result.returncode:
          raise RuntimeError('Torch resident provider build failed:\n'+result.stdout+result.stderr)
      finally:
        if not external_state:
          compile_source.unlink(missing_ok=True)
  return library, runtimes
