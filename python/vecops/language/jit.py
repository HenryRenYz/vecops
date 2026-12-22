# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Python-metaprogram JIT wrapper with immutable call normalization."""

from __future__ import annotations

import dis
import functools
import inspect
from itertools import count, repeat
from operator import is_
import struct
import sys
import threading
import time
from types import CodeType, FunctionType
from typing import Any, Callable
from weakref import WeakSet

from .. import _build_session, _precompile
from ._dtype import DType
from ._runtime.kernel import _eager_tensor_guard, torch_tensor_specializations
from .compile import compile
from .expr import _TorchTensorSpecialization, _jit_value
from .template import TemplateFunction

_VAR_POSITIONAL = inspect.Parameter.VAR_POSITIONAL
_VAR_KEYWORD = inspect.Parameter.VAR_KEYWORD
_ABSENT = object()
_TENSOR_SPEC = object()


_wait_lock = threading.Lock()
_waiting = {}


class _Elaboration:
  def __init__(self, lock):
    self.owner = threading.get_ident()
    self.condition = threading.Condition(lock)
    self.finished = False

  def wait(self, factory_name):
    waiter = threading.get_ident()
    with _wait_lock:
      flight = self
      while flight is not None and not flight.finished:
        if flight.owner == waiter:
          raise RuntimeError(f"recursive T.jit elaboration cycle in {factory_name}")
        flight = _waiting.get(flight.owner)
      _waiting[waiter] = self
    try:
      self.condition.wait()
    finally:
      with _wait_lock:
        del _waiting[waiter]

  def finish(self):
    with _wait_lock:
      self.finished = True
    self.condition.notify_all()


class _BindingTable:
  def __init__(self, generation):
    self.generation = generation
    self.cache = {}
    self.explicit = {}
    self.prepared_tensor = None
    self.in_flight = {}
    self.retired = False

  def retire(self):
    self.retired = True
    self.cache.clear()
    self.explicit.clear()
    self.prepared_tensor = None
    for flight in self.in_flight.values():
      flight.finish()


def _is_dtype_parameter(annotation, namespace):
  # Read simple postponed annotations such as "T.DType" without evaluating
  # unrelated type hints or invoking arbitrary annotation code.
  if isinstance(annotation, str):
    parts = annotation.split(".")
    if not all(part.isidentifier() for part in parts):
      return False
    annotation = namespace.get(parts[0])
    for part in parts[1:]:
      annotation = inspect.getattr_static(annotation, part, None)
  return annotation is DType


def _global_names(code):
  names = {instruction.argval: None for instruction in dis.get_instructions(code)
           if instruction.opname == "LOAD_GLOBAL"}
  for constant in code.co_consts:
    if isinstance(constant, CodeType):
      names.update(dict.fromkeys(_global_names(constant)))
  return tuple(names)


def _normalized_binding(signature, parameters, args, kwargs):
  bound = signature.bind(*args, **kwargs)
  bound.apply_defaults()
  key = []
  for name, kind, dtype in parameters:
    value = bound.arguments[name]
    if kind is _VAR_POSITIONAL:
      items = tuple(_jit_value(item, f"{name}_{index}", dtype=dtype) for index, item in enumerate(value))
      bound.arguments[name] = tuple(item for item, _ in items)
      key.append(tuple(item_key for _, item_key in items))
    elif kind is _VAR_KEYWORD:
      items = tuple((label, _jit_value(item, label, dtype=dtype)) for label, item in value.items())
      bound.arguments[name] = {label: item for label, (item, _) in items}
      key.append(tuple((label, item_key) for label, (_, item_key) in items))
    else:
      bound.arguments[name], item_key = _jit_value(value, name, dtype=dtype)
      key.append(item_key)
  return bound, tuple(key)


class _BindingReference:
  __slots__ = ("value",)

  def __init__(self, value):
    self.value = value

  def __hash__(self):
    return id(self.value)

  def __eq__(self, other):
    return isinstance(other, _BindingReference) and self.value is other.value


def _binding_value(value):
  kind = type(value)
  if value is None or kind in {str, bool, int, bytes}:
    return kind, value
  if kind is float:
    return kind, struct.pack(">d", value)
  if kind is tuple:
    if all(type(item) is int for item in value):
      return kind, value
    return tuple(map(_binding_value, value))
  if kind is DType:
    return kind, value
  token = getattr(value, "__vecops_cache_token__", None)
  if kind is FunctionType:
    return (_BindingReference(value), _BindingReference(value.__code__), _binding_value(token))
  return (_BindingReference(value), _binding_value(token))


def _explicit_key(value):
  if type(value) is _TorchTensorSpecialization:
    return _TENSOR_SPEC, value
  if type(value) is not tuple:
    return _binding_value(value)
  if len(value) == 3:
    shape, strides, dtype = value
    kind = type(dtype)
    torch = sys.modules.get('torch')
    if (type(shape) is tuple and type(strides) is tuple
        and (kind is DType or (torch is not None and kind is torch.dtype))):
      for dimension in shape + strides:
        if type(dimension) is not int:
          break
      else:
        return (_TENSOR_SPEC, value)
  return tuple(map(_explicit_key, value))


class _FactoryWatch:
  """Record reachable Python binding references once, then check the flat observations."""

  def __init__(self, target):
    from .dsl import DSLFunction

    self.names = _global_names(target.__code__)
    self.signature = inspect.signature(target)
    self.parameters = tuple((parameter.name, parameter.kind, _is_dtype_parameter(parameter.annotation, target.__globals__))
                            for parameter in self.signature.parameters.values())
    globals_by_module = {}
    attributes = {}
    cells_by_id = {}
    keywords_by_function = {}
    tokens = {}
    pending = [target]
    seen = set()
    while pending:
      function = pending.pop()
      if id(function) in seen:
        continue
      seen.add(id(function))
      if hasattr(function, '_binding_snapshot'):
        attributes.setdefault('_binding_generation', {})[id(function)] = (function, function._binding_generation)
        pending.append(function.__wrapped__)
        continue
      code = function.__code__
      names = self.names if function is target else _global_names(code)
      namespace = function.__globals__
      globals_ = {name: namespace.get(name, _ABSENT) for name in names}
      globals_by_module.setdefault(id(namespace), (namespace, {}))[1].update(globals_)
      cells = tuple((cell, cell.cell_contents) for cell in function.__closure__ or ())
      cells_by_id.update((id(cell), (cell, value)) for cell, value in cells)
      defaults = function.__defaults__
      keywords = tuple((function.__kwdefaults__ or {}).items())
      attributes.setdefault('__code__', {})[id(function)] = (function, code)
      attributes.setdefault('__defaults__', {})[id(function)] = (function, defaults)
      attributes.setdefault('__kwdefaults__', {})[id(function)] = (function, function.__kwdefaults__)
      if function.__kwdefaults__ is not None:
        keywords_by_function[function] = dict(keywords)
      captured = (*globals_.values(), *(value for _, value in cells), *(defaults or ()),
                  *(value for _, value in keywords))
      for value in captured:
        token = getattr(value, '__vecops_cache_token__', None)
        if token is not None:
          tokens[id(value)] = (value, _binding_value(token))
        if isinstance(value, DSLFunction):
          attributes.setdefault('function', {})[id(value)] = (value, value.function)
          attributes.setdefault('inline', {})[id(value)] = (value, value.inline)
          pending.append(value.function)
        elif type(value) is FunctionType:
          pending.append(value)
    globals_ = [(namespace, name, value) for namespace, observations in globals_by_module.values()
                for name, value in observations.items()]
    self.globals = tuple(zip(*globals_)) if globals_ else None
    attributes.setdefault('cell_contents', {}).update(cells_by_id)
    members = [(owner, name, value) for name, items in attributes.items() for owner, value in items.values()]
    self.members = tuple(zip(*members))
    self.keywords = tuple((function, tuple(expected), tuple(expected.values()))
                          for function, expected in keywords_by_function.items())
    self.tokens = tuple(tokens.values())

  def current(self):
    owners, names, expected = self.members
    try:
      if not all(map(is_, map(getattr, owners, names), expected)):
        return False
      if self.globals is not None:
        namespaces, names, expected = self.globals
        if not all(map(is_, map(dict.get, namespaces, names, repeat(_ABSENT)), expected)):
          return False
    except (AttributeError, ValueError, KeyError):
      return False
    for function, names, expected in self.keywords:
      current = function.__kwdefaults__
      if tuple(current) != names or not all(map(is_, current.values(), expected)):
        return False
    for value, expected in self.tokens:
      if _binding_value(getattr(value, '__vecops_cache_token__', None)) != expected:
        return False
    return True


def jit(
  function: Callable[..., Any] | None = None,
  *,
  out_idx: int | list[int] | tuple[int, ...] | None = None,
  compiler=None,
  pipeline=None,
  pass_options=None,
  debug=None,
):
  """Cache a Python kernel factory and compile only returned TemplateFunctions.

  Bind parameters in signature order and retain the caller's ``**kwargs`` order.
  Normalize recursively for both elaboration and lookup. ``T.DType`` parameters
  also accept dtype inputs at the call boundary. Specialization must depend only
  on those arguments and immutable captured values. Dynamic observations are
  excluded from elaboration. ``cache_clear()`` starts a fresh decorator generation.
  ``pipeline`` and ``pass_options`` are forwarded to :func:`T.compile` only
  for returned templates. Pass options are copied at decoration time; their
  values, like a compile pipeline, must remain immutable for the decorator.
  """
  selected_outputs = tuple(out_idx) if isinstance(out_idx, list) else out_idx
  selected_options = None if pass_options is None else dict(pass_options)

  def decorate(target: Callable[..., Any]):
    from .._arm_vector_state import get_vector_state
    from .._identity import callable_identity
    from ._debug.report import DebugInfo, InspectionMixin

    lock = threading.RLock()
    local = threading.local()
    generations = count(1)
    tables = WeakSet()
    process_table = None
    watch = None

    def factory_watch():
      nonlocal watch
      if watch is None or not watch.current():
        watch = _FactoryWatch(target)
        wrapped.__signature__ = watch.signature
      return watch

    def binding_table():
      nonlocal process_table
      session = _build_session.current_build_session()
      generation = _build_session._binding_generation, wrapped._binding_generation, factory_watch()
      current = process_table if session is None else session._kernel_bindings.get(wrapped)
      if current is not None and current.generation == generation and not current.retired:
        return current
      if current is not None:
        current.retire()
      current = _BindingTable(generation)
      tables.add(current)
      if session is None:
        process_table = current
      else:
        session._kernel_bindings[wrapped] = current
      return current

    @functools.wraps(target)
    def wrapped(*args, **kwargs):
      active = getattr(local, "active", None)
      # A clear can race with fingerprinting or wake a waiter while an old
      # factory is still running. Only work associated with the current
      # flight table can claim or publish a result in the current cache.
      while True:
        vector_state = get_vector_state()
        with lock:
          table = binding_table()
          binding = table.generation[2]
          bound, arguments = _normalized_binding(binding.signature, binding.parameters, args, kwargs)
          if active is not None and arguments in active:
            raise RuntimeError(f"recursive T.jit elaboration cycle in {target.__qualname__}")
          key = arguments, vector_state.env_token
          while not table.retired and table.generation[0] == _build_session._binding_generation:
            if key in table.cache:
              candidate = table.cache[key]
              info = getattr(candidate, "debug", None)
              if info is None or info._validate_binding(vector_state):
                if info is not None:
                  info._cache["decorator_hit"] = True
                  wrapped.debug = info
                return candidate
              del table.cache[key]
            flight = table.in_flight.get(key)
            if flight is None:
              table.in_flight[key] = _Elaboration(lock)
              break
            flight.wait(target.__qualname__)
          else:
            continue
          break
      local.active = {arguments} if active is None else active | {arguments}
      try:
        callable_identity(target, include_state=False, global_names=table.generation[2].names)
        collector = _precompile.current_collector()
        if collector is not None:
          start = time.perf_counter()
        result = target(*bound.args, **bound.kwargs)
        if collector is not None:
          collector.factory_calls += 1
          collector.factory_seconds += time.perf_counter() - start
        if isinstance(result, TemplateFunction):
          result = compile(
            result,
            out_idx=selected_outputs,
            compiler=compiler,
            pipeline=pipeline,
            pass_options=selected_options,
            debug=debug,
            _declare=True,
          )
        elif callable(result):
          from ._debug.report import attach_composite

          attach_composite(result)
        with lock:
          if table is binding_table():
            table.cache[key] = result
            if hasattr(result, "debug"):
              wrapped.debug = result.debug
        return result
      finally:
        local.active = active
        with lock:
          table.in_flight.pop(key).finish()

    def explicit_binding(specializations):
      vector_state = get_vector_state()
      key = vector_state.sve_bytes, vector_state.sme_bytes, _explicit_key(specializations)
      with lock:
        table = binding_table()
        if (entry := table.explicit.get(key)) is not None:
          candidate, function = entry
          info = getattr(candidate, "debug", None)
          if info is None or info._validate_binding(vector_state):
            return function
          del table.explicit[key]
      collector = _precompile.current_collector()
      recipes = collector.bindings if collector is not None else None
      receipt = None
      if (recipes is not None and compiler is None and pipeline is None and selected_options is None
          and debug is None and wrapped._binding_generation == "factory-binding-0"):
        restored, receipt = recipes.lookup(table, key, selected_outputs, specializations)
        if restored is not None:
          return restored
      candidate = wrapped(*specializations)
      function = candidate.explicit_torch_function()
      if receipt is not None:
        recipes.remember(receipt, candidate, function)
      with lock:
        if table is binding_table():
          table.explicit[key] = (candidate, function)
      return function

    def explicit_tensor_binding(parameters, arguments):
      vector_state = get_vector_state()
      key = vector_state.sve_bytes, vector_state.sme_bytes, _explicit_key(parameters)
      with lock:
        table = binding_table()
        if table.prepared_tensor is not None:
          previous, count, matches, compiled, function = table.prepared_tensor
          if previous == key and count == len(arguments) and matches(arguments):
            info = getattr(compiled, "debug", None)
            if info is None or info._validate_binding(vector_state):
              return function
      specs = (torch_tensor_specializations(arguments), *parameters)
      function = explicit_binding(specs)
      matches = _eager_tensor_guard(arguments)
      if matches is not None:
        full_key = key[0], key[1], _explicit_key(specs)
        with lock:
          if table is binding_table() and (entry := table.explicit.get(full_key)) is not None and entry[1] is function:
            table.prepared_tensor = key, len(arguments), matches, entry[0], function
      return function

    def binding_snapshot():
      if compiler is None:
        policy = None
      else:
        from ._compiler.cache import _compiler_policy_key

        policy = _compiler_policy_key(compiler)
      with lock:
        return wrapped._binding_generation, policy, factory_watch()

    def cache_clear():
      with lock:
        wrapped._binding_generation = f"factory-binding-{next(generations)}"
        wrapped.debug = DebugInfo(name=target.__qualname__)
        for table in tables:
          table.retire()

    def cache_info():
      with lock:
        table = binding_table()
        return {"size": len(table.cache), "in_flight": len(table.in_flight)}

    wrapped.__signature__ = inspect.signature(target)
    wrapped.cache_clear = cache_clear
    wrapped.cache_info = cache_info
    wrapped._binding_generation = "factory-binding-0"
    wrapped._explicit_binding = explicit_binding
    wrapped._explicit_tensor_binding = explicit_tensor_binding
    wrapped._binding_snapshot = binding_snapshot
    wrapped.debug = DebugInfo(name=target.__qualname__)
    for method in (
      "get_kernel_source",
      "get_host_source",
      "get_ir",
      "get_pass_report",
      "get_cache_info",
      "get_build_report",
      "get_assembly",
      "explain",
      "export_debug",
    ):
      setattr(wrapped, method, getattr(InspectionMixin, method).__get__(wrapped))
    return wrapped

  if function is not None:
    return decorate(function)
  return decorate


__all__ = ["jit"]
