# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Prepare native infrastructure under the installed SDK, independent of JIT."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import tempfile
import time

from . import _C
from ._arm_vector_state import get_vector_state
from ._cache_lock import file_lock
from ._watch import content_hash

_preparing = ContextVar('vecops_installation', default=None)
_schema = 4


@dataclass(frozen=True, slots=True)
class InstallationGeneration:
  root: Path
  identity: str
  generation: str
  implementation: str
  build_policy: str
  byte_copy_workers: tuple[int, ...]
  communication: bool
  resident_pool: str | None
  openmp: tuple[tuple, ...]
  kernels: tuple[tuple[str, str], ...]

  def kernel(self, name):
    return next((payload for key, payload in self.kernels if key == name), None)


def _stamp(path):
  path = Path(path)
  stat = path.stat()
  return [str(path.resolve()), stat.st_size, stat.st_mtime_ns]


def _cpu_features():
  # A compiler targeting Native must not consume artifacts built on a CPU
  # with a different feature set. Ignore CPU enumeration, MHz and topology.
  features = set()
  path = Path('/proc/cpuinfo')
  if path.is_file():
    for line in path.read_text().splitlines():
      name, _, value = line.partition(':')
      if name.strip().lower() in ('flags', 'features', 'cpu implementer', 'cpu part', 'vendor_id', 'model name'):
        features.add((name.strip(), value.strip()))
  return json.loads(json.dumps(sorted(features)))


@lru_cache(maxsize=1)
def _cpu():
  return [platform.machine(), platform.system(), _cpu_features()]


def _key(torch, vector_token):
  from ._installed_torch import TORCH_BRIDGE_ABI

  target = os.environ.get('VECOPS_TARGET_ARCH') or 'Native'
  return {
    'schema': _schema, 'cpu': _cpu(), 'vectors': vector_token,
    'target': target.lower(),
    'vecops': _stamp(_C.__file__), 'torch': _stamp(torch._C.__file__),
    'setup': _stamp(__file__),
    'torch_abi': [str(torch.__version__), torch.version.git_version, torch.compiled_with_cxx11_abi(), TORCH_BRIDGE_ABI],
  }


def _build_policy():
  """Record normalized installation inputs for rebuilds, outside runtime lookup."""
  from ._compiler import Compiler, _toolchain_environment_key
  from ._identity import cmake_toolchain_inputs, file_identity

  compiler = Compiler()
  environment = compiler._effective_environment()
  tools = compiler._build_tools(environment)
  inputs = cmake_toolchain_inputs(compiler, environment, tools)
  return dict(tools=[list(file_identity(tool)) for tool in tools],
      environment=[list(pair) for pair in _toolchain_environment_key(environment)],
      generator=compiler._cmake_generator(environment),
      toolchain_inputs=json.loads(json.dumps(inputs)),
      ninja=_stamp(ninja) if (ninja := shutil.which('ninja', path=environment.get('PATH', os.defpath))) else None)


def _directory():
  return Path(_C.__file__).absolute().parent / '_sdk' / 'prepared'


def _identifier(key):
  return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:32]


def _read(root, key):
  try:
    receipt = json.loads((root / 'receipt.json').read_text())
    if receipt['identity'] != key or receipt['generation'] != _generation(receipt):
      return None
    resolved_root = root.resolve()
    if not isinstance(receipt['required'], dict):
      return None
    for directory, inventory in ((resolved_root, receipt['required']), (_directory().parent, receipt['runtime'])):
      for relative, checksum in inventory.items():
        path = (directory / relative).resolve()
        if (not isinstance(checksum, str) or len(checksum) != 64 or not path.is_relative_to(directory)
            or not path.is_file() or content_hash(path) != checksum):
          return None
    for record in receipt['kernels'].values():
      if any(receipt['required'].get(relative) != checksum for relative, checksum in record['libraries'].values()):
        return None
    return InstallationGeneration(
        root, _identifier(key), receipt['generation'], receipt['implementation'],
        _identifier(receipt['build_policy']), tuple(receipt['byte_copy_workers']), receipt['communication'],
        receipt['resident_pool'], tuple(map(tuple, receipt['openmp'])),
        tuple((name, json.dumps(record, sort_keys=True, separators=(',', ':')))
              for name, record in receipt['kernels'].items()))
  except (OSError, TypeError, ValueError, KeyError, AttributeError):
    return None


def _generation(receipt):
  fields = ('identity', 'implementation', 'build_policy', 'communication',
            'resident_pool', 'openmp', 'kernels', 'byte_copy_workers', 'required', 'runtime')
  payload = {field: receipt[field] for field in fields}
  return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _published_root(slot):
  try:
    pointer = json.loads((slot / 'current.json').read_text())
    name = pointer['directory']
    if not isinstance(name, str) or not name.startswith('generation-') or Path(name).name != name:
      return None
    root = slot / name
    if root.is_symlink():
      return None
    return root, pointer['generation']
  except (OSError, TypeError, ValueError, KeyError):
    pass
  return None


def _published(slot, key):
  selection = _published_root(slot)
  if selection is None:
    return None
  root, expected = selection
  result = _read(root, key)
  return result if result is not None and result.generation == expected else None


@contextmanager
def _unpublished_generation(slot):
  root = Path(tempfile.mkdtemp(prefix='generation-', dir=slot))
  publishing = published = False

  def publish(receipt):
    nonlocal publishing, published
    pending = slot / 'current.pending'
    pending.write_text(json.dumps({'directory': root.name, 'generation': receipt['generation']}) + '\n')
    publishing = True
    pending.replace(slot / 'current.json')
    published = True

  try:
    yield root, publish
  finally:
    if not published:
      selection = _published_root(slot) if publishing else None
      if not publishing or selection is not None and selection[0] != root:
        shutil.rmtree(root, ignore_errors=True)


def installed_preparation(vector_token=None):
  """Return a compatible complete preparation, or leave JIT policy in effect."""
  if _preparing.get() is not None or 'torch' not in sys.modules or not _directory().is_dir():
    return None
  try:
    key = _key(sys.modules['torch'], vector_token or get_vector_state().env_token)
  except (AttributeError, OSError):
    return None
  from ._build_session import snapshot_value

  policy = _identifier(key)
  selection = snapshot_value('installed-preparation-selection', policy,
                             lambda: _published_root(_directory() / policy))
  if selection is None:
    return None
  root, expected = selection
  result = snapshot_value('installed-preparation', (root, expected), lambda: _read(root, key),
                          leaf=True, late_observation=True)
  if result is None or result.generation != expected:
    return None
  # An editable install can change independently of an otherwise intact
  # installed generation, including without a new extension timestamp.
  if (_directory().parent == Path(_C.__file__).absolute().parent / "_sdk" and
      (Path(__file__).parents[2] / "CMakeLists.txt").is_file()):
    from ._identity import implementation_identity
    if result.implementation != implementation_identity():
      return None
  return result


def runtime_target():
  """Thread-local vector geometry and installation target for session snapshots."""
  return get_vector_state().env_token, (os.getenv('VECOPS_TARGET_ARCH') or 'Native').lower()


def runtime_cache_identity():
  """Identify an installed generation without rebuilding its toolchain snapshot."""
  from ._build_session import snapshot_value

  return snapshot_value('installed-runtime', runtime_target(), _runtime_cache_identity)


def _runtime_cache_identity():
  prepared = installed_preparation()
  if prepared is None or not prepared.implementation:
    return None
  try:
    torch = sys.modules['torch']
    torch_lib = Path(torch.__file__).parent / 'lib'
    sdk_torch = _directory().parent / 'torch'
    dependencies = [torch_lib / name for name in ('libtorch_cpu.so', 'libtorch_python.so', 'libc10.so')]
    dependencies += [sdk_torch / 'runtime.json', sdk_torch / 'libvecops_torch_rt.so']
    if prepared.communication:
      dependencies.append(sdk_torch / 'libvecops_torch_comm.so')
    if prepared.resident_pool:
      dependencies.append(prepared.root / prepared.resident_pool)
    from ._identity import binary_identities

    runtime = binary_identities(dependencies)
    return ('vecops-installed-runtime-v4', prepared.identity, prepared.implementation, prepared.generation,
            runtime)
  except (OSError, ValueError):
    return None


def configuration_caches(writable, vector_token):
  root = _preparing.get()
  if root is not None:
    return root / 'toolchain', None
  prepared = installed_preparation(vector_token)
  return writable, (prepared.root / 'toolchain' if prepared else None)


def installed_compiler_artifacts(vector_token):
  prepared = installed_preparation(vector_token)
  return prepared.root / 'artifacts' if prepared is not None else None


def preparation_compiler():
  """Build common kernels in the installation instead of the model cache."""
  root = _preparing.get()
  return _kernel_compiler(root) if root is not None else None


@lru_cache(maxsize=32)
def _kernel_compiler(root):
  from ._compiler import Compiler

  return Compiler(cache_dir=root / 'artifacts', build_dir=root / 'work')


def prepared_resident_pool(torch):
  prepared = installed_preparation()
  if prepared is None:
    return None
  from ._torch_openmp import _mapped_openmp_runtime_paths

  library = prepared.resident_pool
  if not library:
    return None
  runtimes = _mapped_openmp_runtime_paths()
  try:
    if tuple(map(tuple, sorted(_stamp(path) for path in runtimes))) == prepared.openmp:
      return prepared.root / library, runtimes
  except OSError:
    pass
  return None


def preparing_root():
  return _preparing.get()


def prepare_installation(*, parallelism=None, workers=None):
  """Finalize the Torch-enabled developer install at its final prefix."""
  import torch

  from . import BuildSession, prepare_torch_runtime
  from ._byte_transfer import record_byte_copy
  from ._thread_pool import deployment_widths
  from ._compiler import _sdk, require_native_build_api
  from ._identity import implementation_identity
  from ._installed_torch import installed_extension
  from ._torch_openmp import _mapped_openmp_runtime_paths
  from ._torch_pool import _resident_pool_artifact
  from ._weight_pack import record_weight_packs

  require_native_build_api()
  sdk, layout = _sdk()
  if layout != _C.SdkLayout.package or sdk != _directory().parent:
    raise RuntimeError('installation preparation requires the installed VecOps SDK')
  if not installed_extension('libvecops_torch_rt.so', torch):
    raise RuntimeError('install VecOps with VECOPS_BUILD_TORCH_RUNTIME=ON for the active Torch ABI')
  key = _key(torch, get_vector_state().env_token)
  build_policy = _build_policy()
  worker_counts = deployment_widths(workers)
  destination = _directory()
  destination.mkdir(parents=True, exist_ok=True)
  slot = destination / _identifier(key)
  with file_lock(destination / (slot.name + '.lock')):
    prior = _published(slot, key)
    # Reinstallations may replace only Python sources at the same prefix.
    # Observe their contents here, never on the manifest runtime path.
    with BuildSession(parallelism=parallelism):
      implementation = implementation_identity()
    if (prior is not None and prior.implementation == implementation and prior.build_policy == _identifier(build_policy)
        and prior.byte_copy_workers == tuple(worker_counts)):
      return prior.root
    slot.mkdir(exist_ok=True)
    with _unpublished_generation(slot) as (root, publish):
      token = _preparing.set(root)
      started = time.perf_counter()
      timing = {}
      try:
        with BuildSession(parallelism=parallelism):
          communication = bool(installed_extension('libvecops_torch_comm.so', torch))
          for name in ('runtime', 'communication', 'cmake', 'kernels'):
            if name == 'communication' and not communication:
              continue
            options = dict.fromkeys(('runtime', 'communication', 'cmake', 'kernels', 'resident_pool'), False)
            options[name] = True
            begin = time.perf_counter()
            prepare_torch_runtime(options, parallelism=parallelism)
            timing[name] = time.perf_counter() - begin
          kernels = dict(byte_rows=record_byte_copy(root, worker_counts))
          kernels.update(record_weight_packs(root, worker_counts))
          library = None
          runtimes = _mapped_openmp_runtime_paths()
          if runtimes:
            begin = time.perf_counter()
            library, runtimes = _resident_pool_artifact(torch)
            timing['resident_pool'] = time.perf_counter() - begin
        required = {str(path.relative_to(root)): content_hash(path) for subtree, pattern in (
          ('artifacts', '*.so'), ('dsl-sources', 'sources.json'), ('toolchain', 'ready'),
          ('toolchain', 'prefix.h.gch'), ('toolchain', 'prefix.h'), ('toolchain', 'inputs'),
          ('toolchain', 'prefix.pch'), ('artifacts', '*.json'), ('artifacts', '*.cpp'),
          ('artifacts', '*.h'), ('toolchain', '*.ninja'), ('toolchain', '*.txt'),
        ) for path in sorted((root / subtree).rglob(pattern)) if path.is_file()}
        if library is not None:
          library = str(library.relative_to(root))
          required[library] = content_hash(root / library)
        runtime_paths = ['torch/runtime.json', 'torch/libvecops_torch_rt.so']
        if communication:
          runtime_paths.append('torch/libvecops_torch_comm.so')
        runtime = {path: content_hash(sdk / path) for path in runtime_paths}
        receipt = {'identity': key, 'implementation': implementation, 'required': required, 'runtime': runtime,
                   'communication': communication,
                   'resident_pool': library, 'openmp': sorted(_stamp(path) for path in runtimes),
                   'byte_copy_workers': worker_counts, 'build_policy': build_policy, 'kernels': kernels,
                   'seconds': timing, 'elapsed': time.perf_counter() - started}
        receipt['generation'] = _generation(receipt)
        (root / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
        if _read(root, key) is None:
          raise RuntimeError('cannot publish an incomplete VecOps installation generation')
        publish(receipt)
        return root
      finally:
        _preparing.reset(token)


if __name__ == '__main__':
  import argparse

  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--parallelism', type=int)
  parser.add_argument('--workers', type=int, nargs='+', help='Deployment kernel widths (not compilation jobs)')
  args = parser.parse_args()
  # Use the canonical module so the compiler and artifact providers see the
  # same preparation context when invoked through python -m.
  from ._installation import prepare_installation

  print(prepare_installation(parallelism=args.parallelism, workers=args.workers))
