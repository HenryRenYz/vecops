# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Build and attest the shared adapter against the active Torch installation."""

from __future__ import annotations

import json
import os
import platform
import shlex
import subprocess
import tempfile
from pathlib import Path

from ._build_session import build_frontier, compiler_launcher_command, current_build_session
from ._cache_lock import file_lock
from ._compiler import default_cache_dir
from ._identity import digest, file_identity
from ._installed_torch import torch_installation
from ._watch import content_hash
from ._torch_openmp import (
  _openmp_compile_flags, _torch_gomp_library, _torch_openmp_runtime, _verify_gomp_runtime, torch_cxx,
)

_SOURCE = Path(__file__).with_name('_torch_bridge.cpp')
_LIBRARY_NAME = 'libvecops_torch_bridge.so'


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
  return (file_identity(_SOURCE), *(file_identity(include / 'vecops/runtime' / file)
          for file in ('OperatorBridgeAbi.h', 'CallAbi.h')))


def bridge_artifact(torch, *, build):
  """Find or publish the environment's adapter, and return its runtime table."""
  include = _bridge_include_root()
  headers, libraries, parallel, torch_identity = torch_installation(torch)
  sources = _bridge_sources(include)
  environment = dict(os.environ)
  compile_flags = tuple(shlex.split(environment.get('CXXFLAGS', '')))
  link_flags = tuple(shlex.split(environment.get('LDFLAGS', '')))
  tool_environment = tuple((name, environment.get(name)) for name in
                           ('CPATH', 'CPLUS_INCLUDE_PATH', 'LIBRARY_PATH', 'COMPILER_PATH', 'GCC_EXEC_PREFIX', 'SDKROOT'))
  kind = _torch_openmp_runtime(libraries, parallel)
  abi = int(torch.compiled_with_cxx11_abi())
  def gomp_table():
    return _verify_gomp_runtime(_torch_gomp_library(libraries))

  compiler, executable = torch_cxx(environment, kind)
  runtime_key = digest(('torch-bridge-v3', sources, torch_identity, platform.system(), platform.machine(),
                        kind, compile_flags, link_flags, tool_environment))
  root = default_cache_dir() / 'torch-bridge-v3' / runtime_key

  def artifact(directory):
    output = directory / _LIBRARY_NAME
    receipt = directory / 'build.json'
    if not receipt.is_file() or not output.is_file():
      return None
    try:
      data = json.loads(receipt.read_text())
      if isinstance(data, dict) and data.get('runtime_key') == runtime_key and data['output'] == content_hash(output):
        return output, data['direct_gomp']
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
    library, direct_gomp = matches[0]
    return library, gomp_table() if direct_gomp else None, False

  tool = file_identity(Path(executable))
  tool_key = digest((compiler, tool))
  directory = root / tool_key
  if cached := artifact(directory):
    library, direct_gomp = cached
    return library, gomp_table() if direct_gomp else None, False
  if not build:
    return None

  omp, direct_gomp = _openmp_compile_flags(executable, kind)
  runtime_table = gomp_table() if direct_gomp else None
  if any(((flag.startswith('-fopenmp') and flag != '-fopenmp-simd') or flag in {'-openmp', '-qopenmp'})
         and flag not in omp for flag in (*compile_flags, *link_flags)):
    raise RuntimeError('CXXFLAGS/LDFLAGS select an OpenMP runtime incompatible with the Torch bridge')

  directory.mkdir(parents=True, exist_ok=True)
  with build_frontier('torch-bridge-lock', validate=False), file_lock(directory / 'build.lock'):
    if cached := artifact(directory):
      library, direct_gomp = cached
      return library, runtime_table, False
    with tempfile.TemporaryDirectory(dir=directory, prefix='build-') as staging:
      staging = Path(staging)
      obj = staging / 'bridge.o'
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

      run('torch-bridge-compile', launch_compile, *compile_flags, *omp, '-std=c++20', '-O3', '-DNDEBUG', '-fPIC',
          '-fvisibility=hidden', '-fvisibility-inlines-hidden', f'-D_GLIBCXX_USE_CXX11_ABI={abi}',
          *(f'-I{path}' for path in (include, *headers)), '-c', _SOURCE, '-o', obj)
      run('torch-bridge-link', launch_link, '-shared', obj, *link_flags, *omp, *(f'-L{path}' for path in libraries),
          *(f'-Wl,-rpath,{path}' for path in libraries), '-ltorch', '-ltorch_cpu', '-lc10', '-o', output)
      if session is not None:
        session.checkpoint()
      elif torch_installation(torch)[-1] != torch_identity or _bridge_sources(include) != sources:
        raise RuntimeError('Torch bridge inputs changed during compilation')
      if file_identity(Path(executable)) != tool:
        raise RuntimeError('Torch bridge compiler changed during compilation')
      receipt = staging / 'build.json'
      receipt.write_text(json.dumps(dict(runtime_key=runtime_key, direct_gomp=direct_gomp,
                                         output=content_hash(output), compiler=compiler)))
      os.replace(output, directory / output.name)
      os.replace(receipt, directory / receipt.name)
  return directory / output.name, runtime_table, True
