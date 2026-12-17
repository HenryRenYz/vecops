# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Publish and bind external Torch communication operators."""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import shlex
import subprocess
from threading import Lock

from .._artifact_identity import verify
from .._build_session import budgeted_command, build_frontier, current_build_session
from .._cache_lock import library_writer
from .._compiler import default_cache_dir
from .._identity import digest, file_identity
from .._installed_torch import torch_installation
from .._torch_openmp import torch_cxx


@dataclass(frozen=True)
class TensorTransfer:
  """Live dispatcher functions backed by one verified extension generation."""

  library: Path
  implementation: str
  launch: object
  wait: object
  binding: TransferBinding | None = None


@dataclass(frozen=True)
class TransferBinding:
  """Relocate one launch argument between live communicator generations."""

  argument: str
  version: str
  describe: object
  resolve: object


_loaded = {}
_operators = {}
_load_lock = Lock()


def _cached_library(path):
  try:
    checksum = path.with_suffix('.sha256').read_text()
    return verify(path, checksum)
  except (OSError, UnicodeError, ValueError):
    return None


def _transfer_effects(launch, wait):
  def argument(param):
    alias = param.alias_info
    return str(param.type), None if alias is None else alias.is_write

  if (tuple(map(argument, launch.arguments[:2])) != (('List[Tensor]', True), ('List[Tensor]', None))
      or tuple(map(argument, launch.returns)) != (('Tensor', None),)
      or tuple(map(argument, wait.arguments)) != (('Tensor', True), ('List[Tensor]', True), ('List[Tensor]', None))
      or wait.returns):
    raise ValueError('tensor transfer schema must declare writable outputs, read-only inputs and a fresh ticket')
  if any(arg.kwarg_only or arg.alias_info is not None
         or str(arg.type) not in {'str', 'int', 'float', 'bool', 'List[int]'}
         for arg in launch.arguments[2:]):
    raise ValueError('tensor transfer launch parameters after the payload must be positional scalar metadata')


def prepare_tensor_transfer(source, launch_schema, wait_schema, *, dependencies=(),
                            binding=None) -> TensorTransfer:
  """Build or recover a CPU/Meta Torch transfer pair and register its effects.

  Schemas contain the complete qualified dispatcher names. Source and include
  dependencies, the Torch C++ installation, compiler and flags contribute to
  the receipt. A TransferBinding identifies the launch parameter whose value
  is local to a process. The application supplies the logical description and
  resolves it against the currently owned group when a template is restored.
  """
  import torch

  from .. import _C
  from ..distributed._graph_contracts import register_tensor_transfer

  schemas = tuple(map(torch._C.parse_schema, (launch_schema, wait_schema)))
  _transfer_effects(*schemas)
  names = tuple(schema.name for schema in schemas)
  if names[0] == names[1] or any(schema.overload_name for schema in schemas):
    raise ValueError('tensor transfer requires two different default Torch overloads')
  namespaces = {name.split('::', 1)[0] for name in names}
  if len(namespaces) != 1:
    raise ValueError('tensor transfer operators must share their extension namespace')
  namespace, = namespaces
  launch_args = schemas[0].arguments
  if binding is not None and (not isinstance(binding, TransferBinding)
      or not isinstance(binding.version, str) or not binding.version
      or not all(map(callable, (binding.describe, binding.resolve)))
      or not any(a.name == binding.argument and str(a.type) in {'str', 'int'} for a in launch_args)):
    raise ValueError('tensor transfer binding requires a versioned launch scalar argument')
  source = Path(source).resolve(strict=True)
  dependencies = tuple(Path(path).resolve(strict=True) for path in dependencies)
  source_identity = tuple(file_identity(path) for path in (source, *dependencies))
  headers, libraries, _, torch_identity = torch_installation(torch)
  environment = dict(os.environ)
  compile_flags = tuple(shlex.split(environment.get('CXXFLAGS', '')))
  link_flags = tuple(shlex.split(environment.get('LDFLAGS', '')))
  include_env = tuple((key, environment.get(key)) for key in (
      'CPATH', 'CPLUS_INCLUDE_PATH', 'LIBRARY_PATH', 'COMPILER_PATH', 'GCC_EXEC_PREFIX', 'SDKROOT'))
  binding_identity = None if binding is None else (binding.argument, binding.version)
  recipe = digest(('torch-tensor-transfer-v1', tuple(map(str, schemas)), source_identity, binding_identity,
                   torch_identity, compile_flags, link_flags, include_env))
  root = default_cache_dir() / 'torch-tensor-transfer-v1' / recipe
  compiler, executable = torch_cxx(environment, None)
  tool = file_identity(executable) if executable is not None else None
  if tool is None:
    choices = [(path, proof) for path in root.glob('*/transfer.so')
               if (proof := _cached_library(path)) is not None]
    if len(choices) != 1:
      raise ImportError(f'{namespace} requires one cached transfer extension or a C++ compiler')
    (library, proof), = choices
  else:
    library = root / digest((compiler, tool)) / 'transfer.so'
    proof = _cached_library(library)
  if proof is None:
    if _C._artifact_read_only():
      raise ImportError(f'cache-only execution requires the prepared {namespace} transfer extension')
    library.parent.mkdir(parents=True, exist_ok=True)
    with build_frontier('torch-extension-lock', validate=False, namespace=namespace), library_writer(library) as pending:
      if pending is not None:
        argv = [*compiler, *compile_flags, '-shared', '-fPIC', '-O2', '-std=c++20',
                f'-D_GLIBCXX_USE_CXX11_ABI={int(torch.compiled_with_cxx11_abi())}',
                *(f'-I{header}' for header in headers), str(source), '-o', str(pending),
                *(f'-L{path}' for path in libraries), *(f'-Wl,-rpath,{path}' for path in libraries),
                '-ltorch_cpu', '-lc10', *link_flags]
        with build_frontier('torch-extension-compile', validate=False, namespace=namespace):
          try:
            subprocess.run(budgeted_command(argv), env=environment, timeout=2400, check=True,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
          except subprocess.CalledProcessError as error:
            raise RuntimeError(f'{namespace} transfer extension build failed:\n{error.stdout}') from error
        if session := current_build_session():
          session.checkpoint()
        if (tuple(file_identity(path) for path in (source, *dependencies)) != source_identity
            or file_identity(executable) != tool or torch_installation(torch)[-1] != torch_identity):
          raise RuntimeError(f'{namespace} transfer extension inputs changed during compilation')
    proof = _cached_library(library)
    if proof is None:
      raise ImportError(f'invalid {namespace} transfer extension receipt')
  identity = digest((recipe, str(library.parent.name), proof.checksum))

  with _load_lock:
    if previous := _loaded.get(namespace):
      if previous.implementation != identity or previous.binding != binding:
        raise RuntimeError(f'{namespace} transfer extension changed; start a new process')
      return previous
    if any(torch._C._dispatch_dump(name) for name in names):
      raise RuntimeError(f'{namespace} transfer schemas already have another dispatcher owner')
    proof.check_path(library)
    torch.ops.load_library(str(library))
    proof.check_path(library)
    functions = tuple(getattr(getattr(torch.ops, namespace), name.split('::', 1)[1]).default for name in names)
    for schema, function in zip(schemas, functions, strict=True):
      if schema != function._schema or not all(torch._C._dispatch_has_kernel_for_dispatch_key(schema.name, key)
                                               for key in ('CPU', 'Meta')):
        raise ImportError(f'{schema.name} transfer dispatcher schema or implementations have changed')
    register_tensor_transfer(*names)
    prepared = TensorTransfer(library, identity, *functions, binding)
    _loaded[namespace] = prepared
    _operators.update((function, prepared) for function in functions)
    return prepared


def _binding_index(transfer):
  return next(i for i, arg in enumerate(transfer.launch._schema.arguments)
              if arg.name == transfer.binding.argument)


def _template_description(function, arguments):
  transfer = _operators.get(function)
  if transfer is None or transfer.binding is None or function is not transfer.launch:
    return arguments, None
  index = _binding_index(transfer)
  value = arguments[index]
  descriptor = transfer.binding.describe(value)
  if descriptor is None:
    from ._template import TemplateUnsupported
    raise TemplateUnsupported(f'{function._schema.name} captured an unrecognized transport binding')
  return (*arguments[:index], None, *arguments[index+1:]), descriptor


def _template_rebind(function, arguments, descriptor):
  transfer = _operators.get(function)
  bound = transfer is not None and transfer.binding is not None and function is transfer.launch
  if bound != (descriptor is not None):
    raise ValueError(f'{function._schema.name} template transport binding changed')
  if not bound:
    return arguments
  index = _binding_index(transfer)
  if arguments[index] is not None:
    raise ValueError('template retained a process-local transport handle')
  value = transfer.binding.resolve(descriptor)
  argument = transfer.launch._schema.arguments[index]
  if type(value) is not {'str': str, 'int': int}[str(argument.type)]:
    raise ValueError(f'{function._schema.name} needs a matching live transport group')
  return (*arguments[:index], value, *arguments[index+1:])
