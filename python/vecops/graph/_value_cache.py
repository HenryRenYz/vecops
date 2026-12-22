# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Invocation-scoped memoization during eager execution and graph capture."""

from __future__ import annotations

import contextlib
import contextvars
import functools
import inspect
import struct
import sys
from dataclasses import dataclass, field, fields, is_dataclass
from types import ModuleType
from typing import Any

from .capture import GraphCapture, current_capture
from .._shape_trace import current_metadata_trace


@dataclass(eq=False, slots=True)
class _Scope:
  name: str | None
  capture: GraphCapture | None
  entries: dict[tuple[Any, ...], _Entry] = field(default_factory=dict)
  bindings: CacheBindings | None = None
  active: bool = True
  lowering: Any = None


@dataclass(slots=True)
class _Entry:
  key: tuple[Any, ...]
  value: Any


@dataclass(eq=False, slots=True)
class _TensorKey:
  tensor: Any
  storage: Any
  state: tuple[Any, ...]
  revision: tuple[object, int] | None = None

  def __eq__(self, other: object) -> bool:
    return (type(other) is _TensorKey and self.tensor is other.tensor
            and self.storage is other.storage and self.state == other.state
            and self.revision == other.revision)


class _UnsupportedKey(Exception):
  pass


class CacheBindings:
  """Read-only cache values carried between linear captures by their caller.

  The caller owns the lifetime and may rebind tensor results and dependencies
  to the output slots of a materialized producer graph before the next capture.
  """

  def __init__(self):
    self._entries = {}

  def values(self):
    return (entry.value for entry in self._entries.values())

  def clear(self):
    self._entries.clear()

  def bind(self, producer, value, /, *args, **kwargs):
    """Bind a prepared read-only result to the producer's actual dependencies."""
    contract = getattr(producer, '_cache_site', None)
    if contract is None:
      raise TypeError('bind requires a cacheable producer')
    site, dependencies = contract
    capture = current_capture()
    try:
      key = tuple(_snapshot(item, capture) for item in dependencies(args, kwargs))
    except (_UnsupportedKey, RecursionError) as error:
      raise ValueError('cannot bind a producer with unsupported cache dependencies') from error
    self._entries[site] = _Entry(key, value)

  def rebind_tensors(self, replacements, transform):
    def rebind(key):
      if isinstance(key, _TensorKey) and id(key.tensor) in replacements:
        return _snapshot(replacements[id(key.tensor)], None)
      if isinstance(key, tuple):
        return tuple(map(rebind, key))
      return key

    rebound = {site: _Entry(rebind(entry.key), transform(entry.value))
               for site, entry in self._entries.items()}
    self._entries.update(rebound)

  def _invalidate_written_dependencies(self, epoch, written):
    def changed(key):
      if isinstance(key, _TensorKey):
        version = written.get(key.storage._cdata)
        return version is not None and key.revision != (epoch, version)
      if isinstance(key, tuple):
        return any(map(changed, key))
      return False

    for site, entry in tuple(self._entries.items()):
      if changed(entry.key):
        del self._entries[site]


_scopes: contextvars.ContextVar[tuple[_Scope, ...]] = contextvars.ContextVar(
  "vecops_value_cache_scopes", default=()
)
_lowering = contextvars.ContextVar("vecops_cache_lowering", default=None)
_producer_trace = contextvars.ContextVar("vecops_cache_producer_trace", default=None)


def current_cache_bindings():
  scopes = _scopes.get()
  return scopes[-1].bindings if scopes else None


def finish_cache_bindings(capture, failed):
  """Retire dependencies changed by a capture, even when their site was skipped."""
  bindings = capture._transfer_cache_bindings
  bindings.update(frame.bindings for frame in _scopes.get() if frame.bindings is not None)
  if bindings:
    if failed:
      for state in bindings:
        state.clear()
    else:
      written = {key[1]: capture._storage_versions[storage]
                 for key, storage in capture._storage_keys.items()
                 if (isinstance(key, tuple) and len(key) == 2 and key[0] == "torch-storage"
                     and capture._storage_versions[storage])}
      if written:
        for state in bindings:
          state._invalidate_written_dependencies(capture._cache_epoch, written)
  bindings.clear()


@contextlib.contextmanager
def trace_cache_producers(capture):
  """Record the event ranges and values of misses in a metadata trace."""
  records = []
  capture._torch_replay_tape.cache_trace_values = {}
  token = _producer_trace.set((capture, records, frozenset(_scopes.get())))
  try:
    yield records
  finally:
    _producer_trace.reset(token)


def _run_cache_producer(owner, function, args, kwargs):
  trace = _producer_trace.get()
  if trace is None or current_capture() is not trace[0]:
    return function(*args, **kwargs)
  capture, records, entering_scopes = trace
  if owner not in entering_scopes:
    # A scope entered by the region body must be recreated on each replay.
    return function(*args, **kwargs)
  start = len(capture.events)
  value = function(*args, **kwargs)
  records.append((start, len(capture.events), value))
  return value


@contextlib.contextmanager
def cache_scope(name: str | None = None, *, bindings: CacheBindings | None = None):
  """Own cache slots until this invocation of the context or decorator exits."""
  if name is not None and (not isinstance(name, str) or not name):
    raise ValueError("cache scope name must be a nonempty string or None")
  scope = _Scope(name, current_capture())
  if bindings is not None:
    scope.entries = bindings._entries
    scope.bindings = bindings
    if scope.capture is not None:
      scope.capture._transfer_cache_bindings.add(bindings)
  builder = _lowering.get()
  if builder is not None:
    scope.lowering = builder.open_cache_scope()
  token = _scopes.set((*_scopes.get(), scope))
  try:
    yield
  finally:
    try:
      if scope.capture is not None:
        for entry in scope.entries.values():
          scope.capture._keep_cache_result_live(entry.value)
    finally:
      if scope.lowering is not None:
        builder.close_cache_scope(scope.lowering)
      scope.active = False
      if scope.bindings is None:
        scope.entries.clear()
      _scopes.reset(token)


def _snapshot(value: Any, capture: GraphCapture | None) -> Any:
  value_type = type(value)
  if value is None or value_type in (bool, int, str, bytes):
    return value_type, value
  if value_type is float:
    return value_type, struct.pack(">d", value)
  if value_type is tuple:
    return value_type, tuple(_snapshot(item, capture) for item in value)
  if value_type is ModuleType:
    return value_type, value
  torch = sys.modules.get("torch")
  if torch is not None and value_type in (torch.dtype, torch.device, torch.layout, torch.memory_format):
    return value_type, value
  if torch is None:
    raise _UnsupportedKey
  if not isinstance(value, torch.Tensor):
    if (isinstance(value, type) or not is_dataclass(value)
        or not value_type.__dataclass_params__.frozen):
      raise _UnsupportedKey
    return value_type, tuple(_snapshot(getattr(value, member.name), capture)
                             for member in fields(value))

  # The executable capture intercepts Python tensor data access. Reading
  # metadata here is part of recording the dependency, outside the producer.
  with torch._C.DisableTorchFunction():
    if value.layout != torch.strided or value.is_nested:
      raise _UnsupportedKey
    shape, strides = tuple(value.shape), tuple(value.stride())
    if any(type(dim) is not int for dim in (*shape, *strides)):
      raise _UnsupportedKey
    version = None if value.is_inference() else value._version
    offset = value.storage_offset()
    if type(offset) is not int:
      raise _UnsupportedKey
    storage = value.untyped_storage()
    state = (offset, shape, strides, value.dtype, value.device,
             value.is_conj(), value.is_neg(), value.requires_grad, version)
  revision = None
  if capture is not None:
    from .torch import register_tensor
    tensor_id = capture._object_entry(value)
    if tensor_id is None:
      tensor_id = register_tensor(capture, value, external=True)
    _, version = capture._cache_storage_version(tensor_id)
    # A captured write can only qualify a hit inside that capture. An
    # unchanged external value keeps the same key across a caller's handoff.
    if version:
      revision = (capture._cache_epoch, version)
  return _TensorKey(value, storage, state, revision)


def _instantiate(function, scope, key, namespace, args, kwargs):
  return cacheable(function, scope=scope, key=key, namespace=namespace)(*args, **kwargs)


def cacheable(function=None, /, *, scope: str | None = None, key=None, namespace=None):
  """Memoize a synchronous pure producer in the selected cache scope.

  The default key includes bound arguments, closure cells and known globals.
  An explicit key declares that the remaining state is fixed or immaterial
  within the scope. Unsupported dependencies bypass caching. Treat cached
  results as read-only. Use a hashable namespace to give different owners or
  fixed configurations of one function their own slots in the same scope.
  An inferred `self` that is the namespace is already fixed by that slot.
  """
  if function is None:
    return functools.partial(cacheable, scope=scope, key=key, namespace=namespace)
  if scope is not None and (not isinstance(scope, str) or not scope):
    raise ValueError("cacheable scope must be a nonempty string or None")
  if (not inspect.isfunction(function) or inspect.iscoroutinefunction(function)
      or inspect.isgeneratorfunction(function) or inspect.isasyncgenfunction(function)):
    raise TypeError("cacheable requires a synchronous Python function")

  signature = inspect.signature(function, follow_wrapped=False)
  cells = dict(zip(function.__code__.co_freevars, function.__closure__ or ()))
  if key is None:
    names = (*signature.parameters, *cells)
    # Globals referenced by the producer are included when known at
    # decoration time. Module attributes are part of the fixed environment.
    globals_ = tuple(name for name in function.__code__.co_names
                     if name in function.__globals__ and name not in names)
  else:
    names = (key,) if isinstance(key, str) else tuple(key)
    if any(not isinstance(name, str) for name in names):
      raise TypeError("cacheable key entries must be names")
    unknown = set(names).difference(signature.parameters, cells, function.__globals__)
    if unknown or len(set(names)) != len(names):
      raise ValueError(f"invalid cacheable key names {names!r}")
    globals_ = ()

  # Recreating a decorated nested function does not create another cache slot.
  # The selected names are part of the slot, and their values are checked below.
  dependency_names = (*names, *globals_)
  site = (function.__code__, dependency_names, namespace)
  hash(site)

  def dependencies(args, kwargs):
    bound = signature.bind(*args, **kwargs)
    bound.apply_defaults()
    values = []
    for name in dependency_names:
      if name in bound.arguments:
        value = bound.arguments[name]
        if signature.parameters[name].kind == inspect.Parameter.VAR_KEYWORD:
          value = tuple(value.items())
      elif name in cells:
        try:
          value = cells[name].cell_contents
        except ValueError as exc:
          raise _UnsupportedKey from exc
      else:
        try:
          value = function.__globals__[name]
        except KeyError as exc:
          raise _UnsupportedKey from exc
      if key is None and name == 'self' and namespace is not None and value is namespace:
        torch = sys.modules.get("torch")
        if torch is None or not isinstance(value, torch.Tensor):
          continue
      values.append(value)
    return tuple(values)

  @functools.wraps(function)
  def wrapped(*args, **kwargs):
    if (trace := current_metadata_trace.get()) is not None:
      return trace.call(_instantiate, (function, scope, key, namespace, args, kwargs), {})
    owner = next((frame for frame in reversed(_scopes.get())
                  if frame.active and (scope is None or frame.name == scope)), None)
    if owner is None:
      if scope is not None:
        raise RuntimeError(f"cache scope {scope!r} is not active")
      return function(*args, **kwargs)
    if owner.lowering is not None and (builder := _lowering.get()) is not None:
      return builder.lower_cache(
          owner.lowering, site, function, args, kwargs, dependencies(args, kwargs))
    capture = current_capture()
    entries = owner.entries
    if capture is not None and capture is not owner.capture and owner.bindings is None:
      entries = capture._external_scope_cache_entries.setdefault(owner, {})
    entry = entries.get(site)
    try:
      dependency = tuple(_snapshot(value, capture) for value in dependencies(args, kwargs))
    except (_UnsupportedKey, RecursionError):
      return function(*args, **kwargs)
    # An empty slot forces a miss. A linear capture records only the selected
    # path, so the comparison is absent from native replay.
    if entry is not None and entry.key == dependency:
      return entry.value
    result = _run_cache_producer(owner, function, args, kwargs)
    if capture is not None and capture is owner.capture:
      previous = entries.get(site)
      if previous is not None:
        capture._keep_cache_result_live(previous.value)
    entries[site] = _Entry(dependency, result)
    if capture is not None and capture is not owner.capture:
      # The owning Python scope may extend beyond the recorded invocation.
      capture.mark_retained(result, reason="vecops.graph.cacheable")
    return result

  wrapped._cache_site = site, dependencies
  return wrapped
