# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Build and attest the shared runtime against the active Torch installation."""

from __future__ import annotations

import json
import os
import platform
import shlex
import subprocess
import sysconfig
import tempfile
from pathlib import Path

from ._build_session import build_frontier, compiler_launcher_command, current_build_session
from ._cache_lock import file_lock
from ._compiler import default_cache_dir
from ._identity import digest, file_identity, tree_identity
from ._installed_torch import installed_cpu_libraries, installed_extension, torch_installation
from ._torch_openmp import (
  _is_openmp_runtime_basename,
  _openmp_compile_flags,
  _verify_gomp_runtime,
  torch_cxx,
  torch_openmp_library,
)
from ._watch import content_hash

_SOURCE = Path(__file__).with_name('_torch_bridge.cpp')
_REPLAY = _SOURCE.parent / 'graph/_replay.cpp'
_LIBRARY_NAME = 'libvecops_torch_rt.so'


def _bridge_include_root() -> Path:
  package = Path(__file__).resolve().parent
  configured = os.environ.get('VECOPS_SOURCE_ROOT')
  include = Path(configured).expanduser().resolve() / 'include' if configured else package.parents[1] / 'include'
  if (include / 'vecops/runtime/OperatorBridgeAbi.h').is_file():
    return include
  include = package / '_sdk/include'
  if (include / 'vecops/runtime/OperatorBridgeAbi.h').is_file():
    return include
  raise RuntimeError('VecOps Torch bridge headers were not found')


def _bridge_sources(include):
  return (file_identity(_SOURCE), file_identity(_REPLAY), file_identity(include / 'vecops/graph/Relocation.h'),
          file_identity(include / 'vecops/graph/Shape.h'),
          *(file_identity(include / 'vecops/runtime' / file)
            for file in ('OperatorBridgeAbi.h', 'KernelPlanAbi.h', 'CallAbi.h')))


def _python_headers():
  paths = tuple(dict.fromkeys(Path(sysconfig.get_path(key)).resolve()
                              for key in ("include", "platinclude")))
  identity = (sysconfig.get_config_var("SOABI"),
              tuple((str(path), tree_identity(path, {".h"})) for path in paths))
  return paths, identity


def runtime_artifact(torch, *, build):
  """Return the shared library, replay namespace, and bridge runtime table."""
  if (installed := installed_extension(_LIBRARY_NAME, torch)):
    library, info = installed
    if info.get("replay_abi") != 3:
      raise ImportError("reinstall the VecOps Torch runtime with replay ABI v3")
    if info.get("tensor_metadata_abi") != 1:
      raise ImportError("reinstall the VecOps Torch runtime with tensor metadata ABI v1")
    table = None
    if info['direct_gomp']:
      table = _verify_gomp_runtime(torch_openmp_library(installed_cpu_libraries(torch)))
    return library, info['executor_namespace'], table, False
  include = _bridge_include_root()
  headers, libraries, parallel, torch_identity = torch_installation(torch)
  sources = _bridge_sources(include)
  python_headers, python_identity = _python_headers()
  environment = dict(os.environ)
  compile_flags = tuple(shlex.split(environment.get('CXXFLAGS', '')))
  link_flags = tuple(shlex.split(environment.get('LDFLAGS', '')))
  tool_environment = tuple((name, environment.get(name)) for name in
                           ('CPATH', 'CPLUS_INCLUDE_PATH', 'LIBRARY_PATH', 'COMPILER_PATH', 'GCC_EXEC_PREFIX', 'SDKROOT'))
  openmp = (torch_openmp_library(libraries) if 'ATen parallel backend: OpenMP' in parallel else None)
  kind = ('gomp' if _is_openmp_runtime_basename(openmp.name, 'gomp') else 'omp') if openmp else None
  openmp_identity = file_identity(openmp) if openmp is not None else None
  abi = int(torch.compiled_with_cxx11_abi())
  def gomp_table():
    return _verify_gomp_runtime(openmp)

  compiler, executable = torch_cxx(environment, kind)
  runtime_key = digest(('torch-runtime-v3', sources, torch_identity, python_identity,
                        platform.system(), platform.machine(),
                        kind, openmp_identity, compile_flags, link_flags, tool_environment))
  root = default_cache_dir() / 'torch-runtime-v3' / runtime_key

  def artifact(directory):
    output = directory / _LIBRARY_NAME
    receipt = directory / 'build.json'
    if not receipt.is_file() or not output.is_file():
      return None
    try:
      data = json.loads(receipt.read_text())
      if isinstance(data, dict) and data.get('runtime_key') == runtime_key and data['output'] == content_hash(output):
        return output, data['namespace'], data['direct_gomp']
    except (OSError, ValueError, KeyError):
      pass
    return None

  if executable is None:
    if build:
      raise RuntimeError('set CXX to the Torch bridge C++ compiler')
    matches = [cached for directory in root.glob('*') if (cached := artifact(directory))]
    if len(matches) > 1:
      raise RuntimeError('multiple compatible Torch bridges are cached; select the compiler with CXX')
    if not matches:
      return None
    library, namespace, direct_gomp = matches[0]
    return library, namespace, gomp_table() if direct_gomp else None, False

  tool = file_identity(Path(executable))
  tool_key = digest((compiler, tool))
  directory = root / tool_key
  namespace = 'vecops_graph_replay_' + digest((runtime_key, tool_key))[:24]
  if cached := artifact(directory):
    library, namespace, direct_gomp = cached
    return library, namespace, gomp_table() if direct_gomp else None, False
  if not build:
    return None

  if not any((path / "Python.h").is_file() for path in python_headers):
    raise RuntimeError("building the VecOps Torch runtime requires this interpreter's Python development headers")
  omp, direct_gomp = _openmp_compile_flags(executable, kind)
  runtime_table = gomp_table() if direct_gomp else None
  if any(((flag.startswith('-fopenmp') and flag != '-fopenmp-simd') or flag in {'-openmp', '-qopenmp'})
         and flag not in omp for flag in (*compile_flags, *link_flags)):
    raise RuntimeError('CXXFLAGS/LDFLAGS select an OpenMP runtime incompatible with the Torch bridge')

  directory.mkdir(parents=True, exist_ok=True)
  with build_frontier('torch-bridge-lock', validate=False), file_lock(
      directory / 'build.lock', ready=lambda: artifact(directory)):
    if cached := artifact(directory):
      library, namespace, direct_gomp = cached
      return library, namespace, runtime_table, False
    with tempfile.TemporaryDirectory(dir=directory, prefix='build-') as staging:
      staging = Path(staging)
      bridge = staging / 'bridge.o'
      replay = staging / 'replay.o'
      output = staging / _LIBRARY_NAME

      session = current_build_session()
      launcher = compiler_launcher_command() if session is not None and session.concurrent else []
      launch_compile = tuple(environment.get('CMAKE_CXX_COMPILER_LAUNCHER', '').split(';'))
      launch_link = tuple(environment.get('CMAKE_CXX_LINKER_LAUNCHER', '').split(';'))

      def run(phase, command_launcher, *arguments):
        argv = [*launcher, *filter(None, command_launcher), *compiler, *map(str, arguments)]
        with build_frontier(phase, validate=False):
          try:
            subprocess.run(argv, env=environment, timeout=1800, check=True, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True)
          except subprocess.CalledProcessError as error:
            raise RuntimeError(f'Torch bridge failed during {phase}:\n{error.stdout}') from error

      base = (*compile_flags, '-std=c++20', '-DNDEBUG', '-fPIC',
              '-fvisibility=hidden', '-fvisibility-inlines-hidden', f'-D_GLIBCXX_USE_CXX11_ABI={abi}',
              *(f'-I{path}' for path in (include, *headers)))
      tasks = (
          lambda: run('torch-bridge-compile', launch_compile, *base,
                                             *(f'-I{path}' for path in python_headers), *omp, '-O3', '-c', _SOURCE, '-o', bridge),
          lambda: run('torch-replay-compile', launch_compile, *base, '-O2',
              f'-DVECOPS_GRAPH_REPLAY_NAMESPACE={namespace}', '-c', _REPLAY, '-o', replay),
      )
      if session is not None and session.concurrent:
        # Local siblings share this session's launcher budget. Do not submit
        # to its frontier executor: this builder may already be one of its tasks.
        from concurrent.futures import ThreadPoolExecutor
        from contextvars import copy_context

        with ThreadPoolExecutor(max_workers=min(session.parallelism, len(tasks))) as pool:
          futures = [pool.submit(copy_context().run, fn) for fn in tasks]
          for future in futures:
            future.result()
      else:
        for fn in tasks:
          fn()
      omp_link = (openmp,) if openmp is not None and not direct_gomp else ()
      run('torch-runtime-link', launch_link, '-shared', bridge, replay,
          *(flag for flag in link_flags if flag not in omp), *omp_link,
          *(f'-L{path}' for path in libraries), *(f'-Wl,-rpath,{path}' for path in libraries),
          '-ltorch', '-ltorch_cpu', '-lc10', '-ltorch_python', '-o', output)
      if session is not None:
        session.checkpoint()
      elif (torch_installation(torch)[-1] != torch_identity or _bridge_sources(include) != sources
            or _python_headers()[1] != python_identity):
        raise RuntimeError('Torch bridge inputs changed during compilation')
      if file_identity(Path(executable)) != tool:
        raise RuntimeError('Torch bridge compiler changed during compilation')
      if openmp is not None and file_identity(openmp) != openmp_identity:
        raise RuntimeError('Torch OpenMP runtime changed during compilation')
      receipt = staging / 'build.json'
      receipt.write_text(json.dumps({
        "runtime_key": runtime_key, "direct_gomp": direct_gomp, "output": content_hash(output),
        "compiler": compiler, "namespace": namespace,
      }))
      os.replace(output, directory / output.name)
      os.replace(receipt, directory / receipt.name)
  return directory / output.name, namespace, runtime_table, True


def bridge_artifact(torch, *, build):
  result = runtime_artifact(torch, build=build)
  if result is None:
    return None
  library, _, table, built = result
  return library, table, built
