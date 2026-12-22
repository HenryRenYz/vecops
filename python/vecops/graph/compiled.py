# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Worker-local inference functions. Only prepare can materialize a new variant."""
from contextlib import contextmanager
from dataclasses import dataclass
import os
import threading
import time

from ._variants import Variant, Variants


@dataclass(frozen=True)
class Dim:
  """A named, inclusive integer interval scoped to one compiled function."""
  name: str
  alignment: int = 1
  min: int = 0
  max: int = 2**63 - 1
  buckets: tuple[int, ...] = ()

  def __post_init__(self):
    from vecops.language.expr import Const
    if not isinstance(self.name, str) or not self.name.isascii() or not self.name.isidentifier():
      raise ValueError('Dim requires an identifier')
    for key in ('min', 'max', 'alignment'):
      value = getattr(self, key)
      if isinstance(value, Const):
        value = value.value
      if type(value) is not int or not -(2**63) <= value < 2**63:
        raise TypeError(f'{key} must be a signed 64-bit integer or integer T.Const')
      object.__setattr__(self, key, value)
    if self.alignment <= 0 or self.alignment & (self.alignment - 1):
      raise ValueError('alignment must be a positive power of two')
    if self.first > self.last:
      raise ValueError(f'{self.name} has no aligned nonnegative size in [{self.min}, {self.max}]')

    caps = tuple(self.buckets)
    if any(type(n) is not int or not self.accepts(n) for n in caps) or any(
        a >= b for a, b in zip(caps, caps[1:])):
      raise ValueError('buckets require strictly increasing aligned capacities within the axis bounds')
    object.__setattr__(self, 'buckets', caps)

  def specialize(self, size):
    """Select an inclusive capacity interval without padding the actual input."""
    if not self.accepts(size):
      raise ValueError(f'{size} violates {self}')
    if not self.buckets:
      return self
    from bisect import bisect_left
    index = bisect_left(self.buckets, size)
    low = self.min if not index else self.buckets[index - 1] + 1
    high = self.buckets[index] if index < len(self.buckets) else self.max
    if high == 2**63 - 1:
      # Beyond the declared buckets grow geometrically, without reserving
      # the entire unbounded domain or rounding the actual invocation size.
      base = max(low - 1, self.alignment)
      shift = ((size - 1) // base).bit_length()
      if shift:
        low = (base << (shift - 1)) + 1
      high = min(self.last, base << shift)
    return Dim(self.name, self.alignment, low, high)

  @property
  def first(self):
    return -(-max(self.min, 0) // self.alignment) * self.alignment

  @property
  def last(self):
    return self.max // self.alignment * self.alignment

  def accepts(self, n):
    return self.first <= n <= self.last and n % self.alignment == 0


def _static(function, args, kwargs, owner):
  import torch
  from torch.utils._pytree import tree_map_only
  from . import GraphCapture
  from .torch import metadata_mode

  capture = GraphCapture(getattr(function, '__qualname__', type(function).__qualname__))
  with metadata_mode() as mode:
    positional, keywords = tree_map_only(torch.Tensor, mode.from_tensor, (args, kwargs))
    capture.capture_torch_metadata(function, *positional, state_owner=owner, **keywords)
  capture.bind_torch_metadata(args, kwargs)
  return capture.prepare_torch(native_pointwise=True, borrow_readonly_state=True)


class _Executable:
  def __init__(self, worker):
    self.worker = worker

  def __call__(self, *args, **kwargs):
    with self.worker._exclusive():
      return self.worker._invoke(args, kwargs, self)


def _scalar_fields(module):
  # Tensor bindings are versioned independently. Observe direct configuration
  # without invoking descriptors, user equality or recursively walking caches.
  return tuple((name, type(value), value.hex() if type(value) is float else value)
               for name, value in vars(module).items()
               if not name.startswith('_') and type(value) in (bool, int, float, str, type(None)))


class Compiled:
  """Bounded LRU of CPU programs specialized on guarded input contracts."""

  def __init__(self, function, *, dynamic_shapes=None, max_variants=1):
    import torch
    self._variants = Variants(max_variants)
    self.function = function
    owner = getattr(function, '__self__', function)
    self.owner = owner if isinstance(owner, torch.nn.Module) else None
    self._profile = None
    if dynamic_shapes:
      from ._dynamic import ShapeProfile
      self._profile = ShapeProfile(function, dynamic_shapes)
    self._lock = threading.Lock()
    self._handle = self._program = self._contract = None
    self._closed = False
    self._stats = dict(loads=0, hits=0, invocations=0, prepare_seconds=0.)

  @contextmanager
  def _exclusive(self):
    if not self._lock.acquire(blocking=False):
      raise RuntimeError('concurrent calls to a compiled worker are unsupported')
    try:
      if self._closed:
        raise RuntimeError('compiled worker is closed')
      yield
    finally:
      self._lock.release()

  def _observe(self, args, kwargs):
    import torch
    from vecops import memory
    from .state_contract import input_contract, named_tensor_state, tensor_bindings
    state = () if self.owner is None else tuple(named_tensor_state(self.owner))
    named = ((kind + ':' + name, t) for kind, name, t in state)
    if self._profile is None:
      geometry = input_contract((args, kwargs), state=named)
    else:
      geometry = self._profile.contract(args, kwargs, named)
    runtime = memory.current_runtime() or memory.default_runtime()
    return dict(inputs=geometry, bindings=tuple(tensor_bindings(state)),
                modules=() if self.owner is None else tuple(
                    (id(module), module.training, _scalar_fields(module)) for module in self.owner.modules()),
                worker=(os.getpid(), threading.get_ident(), torch.get_num_threads(),
                        torch.get_float32_matmul_precision(), id(runtime), runtime.contract_fingerprint()))

  def _reason(self, current):
    if self._contract is None:
      return 'empty'
    reason = next((key for key in current if key != 'inputs' and current[key] != self._contract[key]), None)
    if reason is not None:
      return reason
    if self._contract != current and self._variants.match(current['inputs']) is None:
      return 'inputs'
    return None

  def _switch(self, index):
    target = self._variants.take(index) if index is not None else None
    if self._program is not None:
      self._variants.retain(Variant(self._contract, self._program, handle=self._handle))
    if target is None:
      self._handle = self._program = self._contract = None
    else:
      self._contract, self._program, self._handle = target.contract, target.program, target.handle

  def _select_handle(self, handle, args, kwargs):
    index = None
    expected = self._contract
    if handle is not self._handle:
      index = next((i for i, v in enumerate(self._variants.entries) if v.handle is handle), None)
      if index is None:
        raise RuntimeError('this executable has been retired')
      expected = self._variants.entries[index].contract
    current = self._observe(args, kwargs)
    if current != expected:
      reason = next(k for k in expected if expected[k] != current[k])
      raise ValueError('executable guard failed: ' + reason)
    if index is not None:
      self._switch(index)

  def explain(self, *args, **kwargs):
    """Observe guards and counters without executing or preparing the function."""
    with self._exclusive():
      try:
        current = self._observe(args, kwargs)
        reason = self._reason(current)
      except (TypeError, ValueError) as error:
        reason = str(error)
      program = self._program
      if reason is None and self._contract != current:
        program = self._variants.entries[self._variants.match(current['inputs'])].program
      specialization = None if self._profile else 'static'
      if self._profile and reason is None:
        from ._dynamic import Specialization
        path = current['inputs'][-1]
        if isinstance(path, Specialization):
          specialization = ', '.join(path.reasons)
      return dict(self._stats, hit=reason is None, reason=reason,
                  specialization=specialization,
                  exports=self._profile.exports if self._profile else 0,
                  framework_outputs=getattr(getattr(program, 'program', None), 'framework_outputs', ()),
                  workspace_bytes=getattr(program, 'workspace_bytes', None))

  def _retire(self):
    self._variants.close()
    if self._profile:
      self._profile.templates.clear()
    if self._program is not None:
      self._program.close()
    self._handle = self._program = self._contract = None

  def _prepare(self, args, kwargs):
    import torch
    from vecops import BuildSession
    started = time.perf_counter()
    contract = self._observe(args, kwargs)
    reason = self._reason(contract)
    if reason is None:
      if contract != self._contract:
        self._switch(self._variants.match(contract['inputs']))
      self._stats['hits'] += 1
    else:
      if reason == 'inputs':
        self._switch(None)
      else:
        self._retire()
      with torch.inference_mode():
        def lower():
          nonlocal contract
          if self._profile is None:
            return _static(self.function, args, kwargs, self.owner)
          plan = self._profile.lower(self.function, args, kwargs, self._variants.capacity, self.owner)
          # Tracing may have introduced a new guarded control-flow path.
          contract = self._observe(args, kwargs)
          return plan
        from .._build_session import build_frontier, profile_phase
        with profile_phase('lower-bind', 'compiled'), build_frontier('graph-lower-bind', validate=False):
          self._program = self._variants.admit(lower)
      self._contract = contract
      self._handle = _Executable(self)
      self._stats['loads'] += 1
    if session := BuildSession.current():
      session.seal()
    self._stats['prepare_seconds'] += time.perf_counter() - started
    return self._handle

  def prepare(self, *args, **kwargs):
    with self._exclusive():
      return self._prepare(args, kwargs)

  def _invoke(self, args, kwargs, handle=None):
    import torch
    groups = None
    from ._dynamic import _DynamicBinding
    if isinstance(self._program, _DynamicBinding):
      groups = self._program.program.groups
    try:
      if handle is None:
        self._prepare(args, kwargs)
      else:
        self._select_handle(handle, args, kwargs)
      symbolic = isinstance(self._program, _DynamicBinding)
      if symbolic:
        groups = self._program.program.groups
        values = self._program.validate(args, kwargs)
    except Exception:
      if groups:
        from ..distributed._symbolic import agree
        agree(groups, None)
      raise
    with torch.inference_mode():
      if symbolic:
        if groups:
          from ..distributed._symbolic import agree
          agree(groups, values)
        result = self._program.execute(values)
      else:
        result = self._program(*args, **kwargs)
    self._stats['invocations'] += 1
    return result

  def __call__(self, *args, **kwargs):
    with self._exclusive():
      return self._invoke(args, kwargs)

  def close(self):
    if not self._closed:
      with self._exclusive():
        self._retire()
        self._closed = True

  def __enter__(self):
    return self

  def __exit__(self, *exc):
    self.close()


def compile(function, *, dynamic_shapes=None, max_variants=1):
  """Compile a pure CPU inference function with immutable configuration."""
  return Compiled(function, dynamic_shapes=dynamic_shapes, max_variants=max_variants)
