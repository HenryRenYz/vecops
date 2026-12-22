# SPDX-FileCopyrightText: 2026 HenryRenYz and af3-torchneo contributors
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""Short-lived region executables for standalone inference and recurrent loops."""
from __future__ import annotations

from copy import copy
from dataclasses import dataclass, field
import time
import re
from collections import Counter
from typing import Any, Callable
from collections.abc import Mapping
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar

import torch

from .region import is_projecting


def _metadata(tensor: torch.Tensor):
  if type(tensor) not in (torch.Tensor, torch.nn.Parameter):
    raise TypeError('native recurrent replay requires plain Torch tensors')
  if tensor.device.type != 'cpu' or tensor.layout != torch.strided:
    raise ValueError('native recurrent replay requires strided CPU tensors')
  return tuple(tensor.shape), tuple(tensor.stride()), tensor.dtype, tensor.device


@dataclass
class _State:
  static: tuple[Any, ...]
  kwargs: dict[str, Any]
  calls: int = 0
  executable: Any = None
  source_metadata: tuple[Any, ...] = ()
  clone_output: bool = False
  setup: dict[str, Any] = field(default_factory=dict)
  scans: dict[int, Callable] = field(default_factory=dict)
  scan_calls: int = 0
  scan_steps: int = 0


class RecurrentRegion:
  """One CPU graph per loop invocation.

  Dynamic loop inputs are read-only and independent of conditioning.
  Runtime-owned graph slots retain their physical bindings through
  escaped output views and never borrow another graph's allocator arena.
  Unsupported capture/guard errors propagate; there is no eager fallback.
  """
  execution_context = staticmethod(nullcontext)
  names = ()
  invariants = ()

  def __init__(self):
    self._state: _State | None = None
    self._bound_call = None
    self._last_stats: dict[str, Any] | None = None
    self._native_operators: dict[str, Any] = {}

  @property
  def native_operators(self):
    """A copy of the native operator owners configured for this inference."""
    return copy(self._native_operators)

  def set_native_operators(self, native_operators: Mapping[str, Any] | None):
    """Retain native owners until finalization, and pass them to compilation.

    Call within the loop scope before the first loop step.
    Scope exit and run errors release these owners, so every new inference
    must configure them again. An active inference cannot change its operators.
    The executable retains its own owners until it is also released.
    """
    if self._state is not None or self._bound_call is not None:
      raise RuntimeError('set native operators before the first loop step')
    # VecOps declares its graph preparation group on the owner mapping.
    # Preserve it when taking a private copy for this inference.
    operators = (copy(native_operators) if isinstance(native_operators, dict)
                 else dict(native_operators or ()))
    if any(not isinstance(name, str) or '::' not in name for name in operators):
      raise ValueError('native operator names must be qualified schemas, such as namespace::name')
    self._native_operators = operators
    return self

  def _discard(self):
    self._state = None
    self._bound_call = None
    self._last_stats = None
    self._native_operators.clear()

  def release(self, owner):
    from .prepared import current_session
    try:
      if (session := current_session()) is not None:
        for name in self.names:
          session.release_region_cache(name, owner)
    finally:
      self.finalize()

  def finalize(self):
    """Release executable/arena owners at the end of the loop forward.

    Only plain diagnostic metadata survives. Borrowed step outputs have already
    been cloned by ``run``, so outputs remain valid after the loop.
    """
    self._last_stats = {**self.stats(), 'released': True}
    self._state = None
    self._bound_call = None
    self._native_operators.clear()

  def stats(self):
    from .prepared import current_session
    session = current_session()
    if session is not None and (program := next(
        (session.programs[name] for name in self.names if name in session.programs), None)) is not None:
      return dict(enabled=True, compiled=True, prepared=True, steps=program.calls,
                  native_replays=program.calls, inference_captures=0,
                  scan_calls=program.scan_calls, scan_steps=program.scan_steps)
    state = self._state
    if state is None:
      return dict(self._last_stats) if self._last_stats is not None else {'steps': 0, 'compiled': False}
    return {'steps': state.calls, 'compiled': state.executable is not None,
            'native_replays': max(0, state.calls - 2),
            'scan_calls': state.scan_calls, 'scan_steps': state.scan_steps,
            'borrowed_output_cloned': state.clone_output, **state.setup}

  def step(self, region, body, varying, invariants):
    from vecops.graph.region import Region
    from vecops.graph.prepared import current_session
    session = current_session()
    args = (*varying, *invariants)
    if session is not None and not (session.preparing or session.metadata_preparing):
      bound = self._bind_prepared(session, region, body, args, len(varying))
      return bound(*varying)
    return Region(region, body, invariants=self.invariants,
                  native_operators=self.native_operators, cache_read_only=True, auto_cache=True)(
        *args, fallback=lambda: self.run(body, *args, dynamic_count=len(varying)))

  def trajectory(self, region, body, step, carry, rows, invariants):
    import vecops
    from vecops.graph.prepared import current_session
    from vecops.graph.metadata_regions import current_regions
    from ._scan import scan

    if not rows.rows:
      return carry
    session = current_session()
    if session is None and current_regions() is None and not vecops.is_precompiling():
      with self.execution_context():
        return self.run_scan(body, carry, rows, invariants)

    def replay():
      first = rows.rows[0]
      bound = self._bind_prepared(session, region, body, (carry, *first, *invariants), 1 + len(first))
      return bound.scan(carry, rows)

    return scan(step, carry, rows, region=region, replay=replay,
                sample_limit=2 if vecops.is_precompiling() and not is_projecting() else None)

  def _bind_prepared(self, session, region, body, args, dynamic_count):
    static = args[dynamic_count:]
    if self._bound_call is None:
      bound = session.bind_call(region, body.__self__, body, *args,
                                dynamic_args=tuple(range(dynamic_count)),
                                native_operators=self.native_operators, cache_read_only=True,
                                auto_cache=session.preparation_mode == 'metadata')
      self._bound_call = session, region, static, bound
    session_owner, bound_region, invariants, bound = self._bound_call
    if session is not session_owner or region != bound_region or any(
        before is not after for before, after in zip(invariants, static, strict=True)):
      raise ValueError('prepared loop binding changed within an invocation')
    return bound

  def _bind_standalone(self, static, kwargs):
    if not torch.is_inference_mode_enabled():
      raise RuntimeError('native recurrent replay requires torch.inference_mode()')
    state = self._state
    if state is None:
      self._last_stats = None
      state = self._state = _State(static, dict(kwargs))
    elif (len(static) != len(state.static)
          or any(a is not b for a, b in zip(static, state.static))
          or kwargs.keys() != state.kwargs.keys()
          or any(kwargs[k] is not state.kwargs[k] for k in kwargs)):
      raise ValueError('recurrent conditioning changed within the loop invocation')
    return state

  def run_scan(self, eager, carry, rows, invariants):
    """Initialize conditioning once and replay the remaining steps in C++."""
    from vecops.graph import ScanRows

    if not rows.rows:
      return carry
    try:
      state = self._bind_standalone(invariants, {})
      warmup = min(len(rows.rows), max(0, 2 - state.calls))
      for row in rows.rows[:warmup]:
        carry = self.run(eager, carry, *row, *invariants, dynamic_count=1 + len(row))
      if warmup == len(rows.rows):
        return carry
      remaining = ScanRows(rows.rows[warmup:])
      length = len(remaining.rows)
      if length not in state.scans:
        state.scans[length] = state.executable.prepare_scan(carry, remaining)
      carry = state.scans[length](carry, remaining)
      state.calls += length
      state.scan_calls += 1
      state.scan_steps += length
      return carry
    except BaseException:
      self._discard()
      raise

  def run(self, eager: Callable, *args, dynamic_count=2, **kwargs):
    import vecops
    dynamic, static = args[:dynamic_count], args[dynamic_count:]
    if vecops.is_precompiling():
      from ._discovery import collect_region
      return collect_region(eager, *args, **kwargs)
    try:
      state = self._bind_standalone(static, kwargs)
      metadata = tuple(_metadata(x) for x in dynamic)
      if state.calls == 0:
        result = eager(*args, **kwargs)
      else:
        if state.executable is None:
          state.source_metadata = metadata
        if metadata != state.source_metadata:
          raise ValueError('native recurrent input shape/stride/dtype/device changed')
        if state.executable is None:
          from vecops.graph import GraphCapture
          from vecops.graph.torch import metadata_mode

          capture = GraphCapture(getattr(eager, '__qualname__', 'recurrent-step'))
          begin = time.perf_counter_ns()
          owner = getattr(eager, '__self__', None)
          with metadata_mode() as mode:
            capture.capture_torch_metadata(lambda *values: eager(*values, *static, **kwargs),
                *(mode.from_tensor(value) for value in dynamic), state_owner=owner)
          capture.bind_torch_metadata(dynamic)
          capture_ns = time.perf_counter_ns() - begin
          begin = time.perf_counter_ns()
          # Borrowed external tensors keep their owners; owned graph storage
          # uses the active resource runtime's explicit memory program.
          state.executable = capture.compile_torch(
              borrow_readonly_state=True, native_operators=self._native_operators,
              native_pointwise=True)
          compile_ns = time.perf_counter_ns() - begin
          execution = state.executable.graph
          state.clone_output = any(
              execution.storages[execution.tensors[t].storage_id].external
              or execution.storages[execution.tensors[t].storage_id].persistent
              for t in execution.outputs)
          state.setup = {'capture_ns': capture_ns, 'lower_compile_ns': compile_ns,
                         'capture_rng_policy': 'advance during native execution',
                         'native_islands': getattr(getattr(state.executable, '_executor', None), 'native_islands', lambda:0)(),
                         'prologue_views': getattr(getattr(state.executable, '_executor', None), 'prologue_views', lambda:0)(),
                         'remaining_aten': dict(Counter(re.findall(r'aten::[A-Za-z_0-9]+', getattr(state.executable, 'ir', '')))),
                         'allocator_policy': state.executable.allocator_policy}
        result = state.executable(*dynamic)
        if state.clone_output:
          result = result.clone()
      state.calls += 1
      return result
    except BaseException:
      self._discard()
      raise


class _LocalPrograms:
  """Own local compute executables and their allocator leases for one inference."""

  def __init__(self, context):
    self.context = context
    self.programs = {}
    self.captures = self.replays = 0
    self.capture_seconds = self.lowering_seconds = 0.

  def run(self, name, function, *inputs, clone_output=True, owner=None):
    import vecops
    if vecops.is_precompiling():
      return function(*inputs)
    if not torch.is_inference_mode_enabled():
      return function(*inputs)
    # Match the executor's complete static guard. Equal logical shapes can
    # arrive as different views/tail allocations of a parent tensor.
    from .state_contract import input_contract
    layout, bindings, aliases = input_contract(inputs)
    key = (owner, name, repr(layout), bindings, repr(aliases))
    executable = self.programs.get(key)
    if executable is None:
      from vecops.graph import GraphCapture
      capture = GraphCapture(name)
      started = time.perf_counter()
      result = capture.capture_torch(function, *inputs, preserve_rng_state=False)
      self.capture_seconds += time.perf_counter() - started
      started = time.perf_counter()
      executable = capture.compile_torch(borrow_readonly_state=True, native_pointwise=True)
      self.lowering_seconds += time.perf_counter() - started
      execution = executable.graph
      executable._region_clone_output = any(
          execution.storages[execution.tensors[t].storage_id].external
          or execution.storages[execution.tensors[t].storage_id].persistent
          for t in execution.outputs)
      self.programs[key] = executable
      self.captures += 1
      return result
    self.replays += 1
    result = executable(*inputs)
    if executable._region_clone_output and clone_output:
      from torch.utils._pytree import tree_map
      result = tree_map(lambda x: x.clone() if isinstance(x, torch.Tensor) else x, result)
    return result


_programs = ContextVar('vecops_local_regions', default=None)


@contextmanager
def local_regions(*, context=nullcontext):
  """Own shared pure-compute programs for exactly one model inference."""
  existing = _programs.get()
  if existing is not None:
    yield existing
    return
  cache = _LocalPrograms(context)
  token = _programs.set(cache)
  try:
    yield cache
  finally:
    _programs.reset(token)
    programs = tuple(cache.programs.values())
    cache.programs.clear()
    for program in reversed(programs):
      program.close()


def local_call(name, function, *inputs, owner=None, logical_views=False):
  """Invoke a pure tensor region in the enclosing inference, if enabled."""
  import vecops
  from .capture import current_capture
  cache = _programs.get()
  if (cache is None or current_capture() is not None or vecops.is_precompiling()
      or not torch.is_inference_mode_enabled()):
    return function(*inputs)
  with cache.context():
    if logical_views:
      # DLPack retains the physical owner but exposes only the logical slice.
      inputs = tuple(torch.utils.dlpack.from_dlpack(x.detach()) for x in inputs)
    result = cache.run(name, function, *inputs, clone_output=not logical_views, owner=owner)
    if logical_views:
      from torch.utils._pytree import tree_map_only
      return tree_map_only(torch.Tensor, torch.clone, result)
    return result
