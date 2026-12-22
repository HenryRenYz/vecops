# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Compatibility checks for optional CMake-built Torch extensions."""

import json
import sysconfig
from pathlib import Path

from . import _C
from ._build_session import snapshot_value

TORCH_BRIDGE_ABI = 5


def installed_extension(name, torch):
  directory = Path(_C.__file__).absolute().parent / '_sdk' / 'torch'
  manifest = directory / 'runtime.json'
  def read():
    try:
      return json.loads(manifest.read_text())
    except FileNotFoundError:
      return None
  config = snapshot_value('torch-runtime-receipt', str(manifest), read, leaf=True)
  if config is None:
    return None
  installed = config['torch'], config['git'], config['cxx11_abi'], config.get('python_soabi')
  active = (str(torch.__version__), torch.version.git_version, int(torch.compiled_with_cxx11_abi()),
            sysconfig.get_config_var('SOABI'))
  if (installed != active or config.get('bridge_abi') != TORCH_BRIDGE_ABI
      or name == 'libvecops_torch_comm.so' and not config['communication']):
    return None
  library = directory / name
  return (library, config) if library.is_file() else None


def installed_cpu_libraries(torch):
  """Find a packaged CPU runtime without importing the extension build stack."""
  if origin := getattr(torch, "__file__", None):
    root = Path(origin).resolve().parent / "lib"
    if any((root / name).is_file() for name in ("libtorch_cpu.so", "libtorch_cpu.dylib")):
      return (root,)
  from torch.utils.cpp_extension import library_paths

  return tuple(map(Path, library_paths("cpu")))


def torch_include_roots():
  from torch.utils.cpp_extension import include_paths

  return tuple(Path(path).resolve() for path in include_paths('cpu'))


def torch_header_identity(headers):
  from ._identity import digest, tree_identity

  return snapshot_value('torch-headers', headers,
      lambda: digest(tuple(tree_identity(root) for root in headers)))


def torch_installation(torch):
  """Resolve and attest Torch inputs for compiling a C++ extension."""
  headers = torch_include_roots()
  abi, libraries, configuration, library_identity = torch_runtime_identity(torch)
  return headers, libraries, torch.__config__.parallel_info(), (
      abi, headers, libraries, configuration, torch_header_identity(headers), library_identity)


def torch_runtime_identity(torch):
  """Attest the compiled Torch runtime required by an execution recipe."""
  from torch.utils.cpp_extension import library_paths

  from ._identity import digest, file_identity, tree_identity

  libraries = tuple(Path(path).resolve() for path in library_paths('cpu'))
  abi = (str(torch.__version__), torch.version.git_version, int(torch.compiled_with_cxx11_abi()))

  def versioned_libraries():
    return tuple(sorted({path.resolve() for root in libraries for path in root.glob('*.so.*')
                         if path.is_file() and path.resolve().suffix != '.so'}))

  def attest():
    versioned = snapshot_value('versioned-torch-libraries', libraries, versioned_libraries, leaf=True)
    return digest((tuple(tree_identity(root, {'.so', '.a', '.dylib'}, block_hash=True) for root in libraries),
                   tuple(file_identity(path) for path in versioned)))

  return abi, libraries, torch.__config__.show(), snapshot_value('torch-libraries', libraries, attest)
