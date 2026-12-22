# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Explicit DSL calls during metadata discovery, scoped to a validated SDK."""
import sys
from types import FunctionType

from .._identity import callable_identity, digest
from ._dtype import DType
from .expr import _TorchTensorSpecialization


def _argument(value):
  if type(value) in (tuple, _TorchTensorSpecialization):
    return tuple(map(_argument, value))
  if type(value) is DType:
    return 'dsl', value.canonical()
  if type(value) is sys.modules['torch'].dtype:
    return 'torch', str(value)
  if value is None or type(value) in (bool, int, str):
    return value
  if type(value) is float:
    return 'float', value.hex()
  raise TypeError('not an immutable explicit specialization')


def _factory(watch, outputs, generation):
  from .jit import _global_names
  from ._compiler.pipeline import uses_builtin_passes
  from ._compiler.environment import registry_fingerprint
  if not uses_builtin_passes():
    return None
  # Include each transitive Python helper with its own captures. An opaque
  # plugin, mutable dependency or nested JIT requires normal elaboration.
  owners, names, _ = watch.members
  helpers = []
  for owner, name in zip(owners, names):
    if name == '_binding_generation':
      return None
    if name == '__code__':
      if type(owner) is not FunctionType:
        return None
      globals_ = _global_names(owner.__code__)
      callable_identity(owner, include_state=False, global_names=globals_)
      helpers.append(callable_identity(owner, global_names=globals_))
  return digest(('explicit-dsl-v2', generation, registry_fingerprint(), outputs, helpers))


class DiscoveryBindings:
  """One recording. Persist only the verified declarations actually used."""

  def __init__(self, store):
    from .._prepare_cache import DeclarationPool
    self.pool = DeclarationPool()
    self.store = store
    self.generation = digest(store.runtime_installation)
    self.factories = {}
    self.functions = {}
    self.pending = {}
    self.declarations = []
    self.hits = 0

    self._trace = digest(('declarations', self.generation, store.identity)) if store.identity else None
    self._loaded = set()
    self._ready = {}
    self._used = {}
    self._groups = {}
    self._published = set()
    self.restores = 0

  def _load(self, group, ambient):
    """Validate the complete projection, then atomically expose its registrations."""
    from .. import _schema_bridge as bridge, _C
    from .._prepare_cache import restore_requests
    from .._precompile import CompileRequestCollector
    from .._dtype import framework_dtype
    from ._compiler.cache import _compiler_policy_key
    from ._compiler.driver import _strict_dsl_compiler
    from .._compiler import Compiler
    from .._build_session import snapshot_value

    if not group or (group, ambient) in self._loaded:
      return
    self._loaded.add((group, ambient))
    packet = self.store.load('declarations-' + group)
    if not packet or packet['generation'] != self.generation:
      return
    rows = packet['rows']
    if not rows or len(rows) != len(packet['requests']) or len(rows) != len(packet['operators']):
      raise ValueError('incomplete declaration batch')
    for index, (row, op, request) in enumerate(zip(rows, packet['operators'], packet['requests'])):
      if (request['operator'] != index or 'generated' not in op or len(op['bridges']) != 1
          or op['bridges'][0]['library'] != 'vecops_language'
          or op['bridges'][0]['name'] != row['name'] or len(row['token']) != 64):
        raise ValueError('declaration batch index mismatch')
    local, staged = CompileRequestCollector(), {}
    requests = restore_requests(local, packet, staged=staged, pool=self.pool)
    default = snapshot_value('dsl-default-policy', ambient, lambda: _compiler_policy_key(
        _strict_dsl_compiler(Compiler().snapshot()), placement=False))
    if any(default != _compiler_policy_key(d.compiler, placement=False)
           for d in local._restored_declarations):
      return
    functions = {}
    for row, request in zip(rows, requests, strict=True):
      registration = staged['vecops_language', row['name']][1]
      values = request.call.values
      bound = tuple(framework_dtype(values[s], 'torch') if isinstance(values[s], _C.DType)
                    else values[s] for s in registration.spec_order)
      key = row['token'], ambient
      if key in functions:
        raise ValueError('duplicate declaration token')
      functions[key] = _bind(registration.wrapper, bound), row['name'], dict(values)
    bridge.publish_restored_registrations(staged)
    self.declarations.extend(local._restored_declarations)
    self._ready.update(functions)
    if group == self._trace:
      self._published.update(token for token, _ in functions)
    self.restores += 1

  def lookup(self, table, key, outputs, specs):
    from .._compiler import _toolchain_environment_key
    import os

    ambient = (os.getcwd(), _toolchain_environment_key(os.environ),
               tuple(os.getenv(k) for k in ('CC', 'CXX', 'CMAKE', 'HOME', 'VECOPS_TOOLCHAIN_BASE',
                                             'VECOPS_TARGET_ARCH', 'VECOPS_CACHE_DIR', 'VECOPS_BUILD_DIR')))
    call = table, key, ambient
    if call in self.functions:
      return self.functions[call], None
    receipt = None
    try:
      if table not in self.factories:
        self.factories[table] = _factory(table.generation[2], outputs, self.generation)
      factory = self.factories[table]
      if not factory:
        return None, None
      token = digest((factory, key[:2], _argument(specs)))
      receipt = call, token
      self._groups[token] = factory
      for group in (self._trace, factory):
        if (token, ambient) not in self._ready:
          try:
            self._load(group, ambient)
          except (TypeError, ValueError, RuntimeError, KeyError, IndexError, OSError, AttributeError):
            continue
      if (token, ambient) not in self._ready:
        return None, receipt
      invoke, name, values = self._ready[token, ambient]
      self._used[token] = (('vecops_language', name), values)
      self.functions[call] = invoke
      self.hits += 1
      return invoke, None
    except (TypeError, ValueError, RuntimeError, KeyError, IndexError, OSError, AttributeError):
      return None, receipt

  def remember(self, receipt, candidate, function):
    from ._runtime.kernel import CompiledKernel
    if receipt is None or type(candidate) is not CompiledKernel or candidate.template.ir.source is not None:
      return
    if candidate.template.compiler is not None:
      return
    call, token = receipt
    self.functions[call] = function
    name = 'vecops_language', 'k_' + candidate._core.registration_digest[:24]
    self.pending[token] = name, candidate._core.specialization_values

  def publish(self, requests):
    """Write declaration groups once per observed trace and explicit factory."""
    if not self.pending and (not self._trace or self._used.keys() <= self._published):
      return
    dirty = {self._groups[token] for token in self.pending}
    by_name = {}
    for token, (name, spec) in {**self._used, **self.pending}.items():
      by_name.setdefault(name, {})[token] = {k: int(v) for k, v in spec.items()}
    groups = {}
    for request in requests['requests']:
      operator = requests['operators'][request['operator']]
      if 'generated' not in operator:
        continue
      for row in operator['bridges']:
        name = row['library'], row['name']
        values = {key: value for key, (_, value) in request['values']}
        if set(row['spec_order'] or ()) != values.keys():
          continue
        for token, expected in by_name.get(name, {}).items():
          if values != expected:
            continue
          for group in (self._trace, self._groups[token]):
            if group and (group == self._trace or group in dirty):
              groups.setdefault(group, {})[token] = (row, operator, request)
    for group, entries in groups.items():
      packet = dict(version=requests['version'], generation=self.generation,
                    rows=[], operators=[], requests=[])
      for index, (token, (row, operator, request)) in enumerate(entries.items()):
        packet['rows'].append(dict(token=token, name=row['name']))
        packet['operators'].append(dict(operator, bridges=[row]))
        packet['requests'].append(dict(request, operator=index))
      self.store.save('declarations-' + group, packet)


def _bind(wrapper, bound):
  def invoke(*args):
    return wrapper(*args, *bound)
  return invoke
