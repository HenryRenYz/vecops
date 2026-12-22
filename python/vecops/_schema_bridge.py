# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Register VecOps operators in the shared Torch dispatcher adapter."""

from __future__ import annotations

import ctypes
import keyword
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from importlib.util import module_from_spec, spec_from_file_location
from threading import Lock
from typing import Any

from . import _C as native
from ._dtype import dtype_name as _dtype_name
from ._dtype import normalize_dtype
from ._operator import DeferredOperator, Operator, declaration_for, native_operator
from ._schema import _ACCESS_FLAGS


@dataclass
class _BridgeRegistration:
  library: str
  name: str
  operator: native.Operator
  kernel_def: native.KernelDef
  compiler: Any
  spec_order: tuple[str, ...] | None = None
  source: str | None = None
  implementation: str | None = None
  wrapper: Any = None
  materialized: bool = False
  execution_pool: int | None = None
  adapter: _Adapter | None = None
  ready: list[bool] = field(default_factory=lambda: [False])
  torch_op: list[Any] = field(default_factory=lambda: [None])
  declaration: Any = None
  manifest_artifacts: tuple = ()
  manifest_contract: tuple | None = None
  preparation_operator: Any = None
  _replay_contract: Any = field(default=None, init=False, repr=False, compare=False)


_registrations: dict[tuple[str, str], _BridgeRegistration] = {}
_manifest_bindings: set[tuple[str, str]] = set()
_registration_lock = Lock()
_materialize_lock = Lock()
_adapter = None

# Replaced by `vecops.workspace_observer` at import; returns a ctypes
# c_void_p to the active VecopsAllocationObserverV1, or NULL.
_workspace_observer_factory: Any = lambda: ctypes.c_void_p(None)
_native_thread_pool: Any = None
_replay_plan_providers: dict[str, Any] = {}
_replay_action_pairs: dict[str, tuple[str, bool, Any, bool, Any]] = {}


def register_replay_plan_provider(name, provider):
  """Register a cold prepared-effect adapter; it never runs during replay.

  Return the ordinary (lease, flags, dtypes, outputs) tuple, or None to keep
  the native opaque call. A lease may expose argument_paths for statically
  flattening TensorList inputs before resident-island formation.
  """
  if name in _replay_plan_providers and _replay_plan_providers[name] is not provider:
    raise ValueError('replay plan provider already registered: '+name)
  _replay_plan_providers[name] = provider


def register_replay_action_pair(submit, await_, provider, *, describe_window=False, candidate=None):
  """Register a cold provider for a Tensor ticket submit/await pair.

  Submit produces the capture ticket; await consumes it as its first argument.
  The provider may return two prepared out-style plans sharing a native token.
  Their runtime ABI does not allocate or dereference a ticket Tensor.
  A window-aware provider receives the intervening instructions as a keyword
  argument and can decide whether to admit the pair before it binds resources.
  A candidate callback can separate local readiness from group agreement and
  lease creation when the graph's preparation cohort owns the action.
  """
  if submit == await_:
    raise ValueError('graph action submit and await must have different operators')
  pair = {submit:(submit,False,provider,describe_window,candidate),
          await_:(submit,True,provider,describe_window,candidate)}
  if any(_replay_action_pairs.get(name,value) != value for name,value in pair.items()):
    raise ValueError(f'conflicting graph action registration for {submit} and {await_}')
  _replay_action_pairs.update(pair)


def _workspace_observer_pointer() -> Any:
  return _workspace_observer_factory()


class PreparedEagerKernel:
  """A described kernel registered for ordinary native calls during its owner.

  The model compiler supplies buffers before any real invocation. Select the
  owning graph when multiple programs retain identical native signatures; their
  physical instances and offset plans remain independent. The registry retains
  no Python callback and never constructs another kernel instance.
  """
  def __init__(self, lease, registration):
    self.lease, self.registration = lease, registration
    self.model_retained = False

  @property
  def buffer_requirements(self):
    return [dict(row, retained=True) if self.model_retained else row
            for row in self.lease.buffer_requirements]

  def __getattr__(self, name):
    return getattr(self.lease, name)

  def select(self):
    """Route ordinary calls to this owner's already prepared native instance."""
    self.registration.select()

  def unselect(self):
    self.registration.unselect()

  def activate_buffers(self,*args,**kwargs):
    self.lease.activate_buffers(*args,**kwargs)
    self.select()

  def suspend_buffers(self):
    self.lease.suspend_buffers()
    self.unselect()

  def close(self):
    self.suspend_buffers()
    self.registration.close()


def _argument_contract(definition):
  return tuple((_ACCESS_FLAGS[parameter.access], 0) if isinstance(parameter, native.TensorDef)
               else (0, parameter.dtype) for parameter in definition.inputs)


def _replay_bridge_contract(registration):
  definition = registration.kernel_def
  values = definition.values
  specializations = tuple((name, int if values[name] == native.ConstInt else normalize_dtype)
                          for name in _ordered_values(definition, registration.spec_order))
  return _argument_contract(definition), specializations


def _update_workspace_observer():
  # The materializer installs the latest pointer before publishing an adapter.
  with _materialize_lock:
    if _adapter is not None:
      _adapter.set_observer(_workspace_observer_pointer())


def prepare_replay_plan(function, arguments, describe_tensor, *, describe_only=False, for_eager=False,
                        graph_executables=None):
  """Prepare grids from captured metadata, without executing the operator.

  Produced intermediates need no capture-time storage owner: the graph supplies
  metadata and replay binds their actual addresses before entering any grid.
  """
  if for_eager and not describe_only:
    raise ValueError('managed eager plans must be described before their buffers are materialized')
  name = function._schema.name
  if provider := _replay_plan_providers.get(name):
    if for_eager:
      raise ValueError('collective eager adapters require their explicit communication control contract')
    return provider(function, arguments, describe_tensor, describe_only=describe_only)
  registration = _registrations.get(tuple(name.split('::', 1)))
  if registration is None or not registration.materialized:
    return None
  if registration._replay_contract is None:
    registration._replay_contract = _replay_bridge_contract(registration)
  parameters, specializations = registration._replay_contract
  # Eager leases must use the pool pinned by their dispatcher registration.
  # An explicit graph provider belongs to this binding, regardless of which
  # application first registered the operator in this process.
  pool = registration.execution_pool
  if not for_eager:
    import torch
    pool = _thread_pool_pointer(torch).value or pool
  records, flags, dtypes = [], [], []
  for (flag, dtype), value in zip(parameters, arguments):
    if flag:
      flags.append(flag); dtypes.append(0)
      if value is None:
        records.append(None)
      else:
        metadata = describe_tensor(value)
        record = dict(kind='tensor', data=0, dtype=normalize_dtype(metadata.dtype.removeprefix('torch.')),
                      sizes=metadata.shape, strides=metadata.strides, flags=flag)
        # Torch CPU tensors use the generic device ordinal -1. Graph replay
        # supplies its own ABI metadata; ordinary eager calls use Torch's.
        if for_eager:
          record['device_index'] = -1
        records.append(record)
    else:
      records.append(dict(kind='scalar', dtype=dtype, value=value))
      flags.append(0); dtypes.append(int(dtype))
  values = {}
  for (name, convert), value in zip(specializations, arguments[len(parameters):]):
    if value is not None:
      values[name] = convert(value)
  describe_graph = None
  if describe_only and not for_eager:
    describe_graph = (graph_executables.describe if graph_executables is not None
                      else native._describe_graph_operator_plan)
  if describe_graph is None:
    prepared = native.prepare_operator_plan(registration.operator._handle, records, values, pool,
                                            describe_only=describe_only)
  else:
    prepared = describe_graph(registration.operator._handle, records, values, pool)
  if prepared is None:
    return None
  if for_eager:
    eager = native.register_prepared_operator_plan(prepared, registration.operator._handle, records, values, pool)
    prepared = PreparedEagerKernel(prepared, eager)
  return prepared, flags, dtypes, []


def _thread_pool_pointer(torch: Any) -> ctypes.c_void_p:
  """Resolve the configured process-local execution provider."""
  global _native_thread_pool
  mode = os.environ.get("VECOPS_THREAD_POOL", "torch").strip().lower()
  if mode in ("", "torch"):
    return ctypes.c_void_p(None)
  if mode == "torch-resident":
    from ._torch_pool import address
    return address()
  if mode != "native":
    raise RuntimeError(f"VECOPS_THREAD_POOL must be 'torch', 'torch-resident', or 'native', got {mode!r}")
  if _native_thread_pool is None:
    configured = os.environ.get("VECOPS_NUM_THREADS")
    threads = int(configured) if configured else int(torch.get_num_threads())
    if threads < 1:
      raise RuntimeError("VECOPS_NUM_THREADS must be a positive integer")
    _native_thread_pool = ctypes.c_void_p(native.native_thread_pool_address(threads))
  return _native_thread_pool


_identifier = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _require_identifier(value: str, what: str) -> None:
  """Reject names that cannot safely become generated C++ identifiers."""
  if not _identifier.fullmatch(value) or keyword.iskeyword(value):
    raise ValueError(f"{what} must be a C++ identifier, got {value!r}")


def _scalar_schema(dtype: native.DType) -> str:
  name = _dtype_name(dtype)
  if name == "bool":
    return "bool"
  if name.startswith("float") or name == "bfloat16":
    return "float"
  return "int"


def _schema_default(value: Any) -> str:
  if isinstance(value, bool):
    return "True" if value else "False"
  return repr(value)


def _ordered_values(definition: native.KernelDef, spec_order: Sequence[str] | None) -> list[str]:
  """Return spec names in declaration order, validating completeness."""
  if spec_order is None:
    return list(definition.values)
  declared = dict(definition.values)
  if set(spec_order) != set(declared) or len(spec_order) != len(declared):
    raise ValueError(f"spec_order must be a permutation of the kernel definition values: {sorted(declared)}")
  return list(spec_order)


def _torch_schema(
  name: str,
  definition: native.KernelDef,
  *,
  spec_order: Sequence[str] | None = None,
) -> str:
  """Lower a KernelDef to a mutable out-style Torch dispatcher schema.

  ``spec_order`` controls the positional order of the trailing
  ``__spec_*`` arguments; the native KernelDef stores values in a
  name-ordered map, so the declaration order must be threaded explicitly
  to keep positional spec passing aligned with the kernel definition.
  """
  arguments: list[str] = []
  alias = 0
  parameters = definition.inputs
  for parameter in parameters:
    _require_identifier(parameter.name, "kernel parameter name")
    if isinstance(parameter, native.TensorDef):
      if parameter.access != native.TensorAccess.input:
        if parameter.optional:
          raise ValueError("Torch bridge output tensors must be present and caller-allocated")
        name_letter = chr(ord("a") + alias) if alias < 26 else f"a{alias}"
        tensor_type = f"Tensor({name_letter}!)"
        alias += 1
      else:
        tensor_type = "Tensor"
      if parameter.optional:
        tensor_type += "?"
      arguments.append(f"{tensor_type} {parameter.name}")
    else:
      item = f"{_scalar_schema(parameter.dtype)} {parameter.name}"
      if parameter.default is not None:
        item += f"={_schema_default(parameter.default.value)}"
      arguments.append(item)
  for symbol in _ordered_values(definition, spec_order):
    symbol_type = definition.values[symbol]
    _require_identifier(symbol, "specialization value name")
    torch_type = "int?" if symbol_type == native.ConstInt else "ScalarType?"
    arguments.append(f"{torch_type} __spec_{symbol}=None")
  return f"{name}({', '.join(arguments)}) -> ()"


def _public_wrapper(
  library: str,
  name: str,
  definition: native.KernelDef,
  operator: native.Operator,
  compiler: Any,
  registration: _BridgeRegistration,
  ready: list[bool],
  torch_op_holder: list[Any],
  spec_order: Sequence[str] | None = None,
):
  """Wrap raw ``torch.ops`` positional specializations in the public call form.

  ``spec_order`` is the kernel-definition declaration order of the spec
  values; it defines the positional order of the trailing spec arguments
  of both the generated Torch op schema and this wrapper.
  """
  from . import _precompile as _precompile_mod

  parameters = list(definition.inputs)
  symbols = _ordered_values(definition, spec_order)
  output_indices = [
    index for index, parameter in enumerate(parameters)
    if isinstance(parameter, native.TensorDef) and parameter.access != native.TensorAccess.input
  ]
  n_parameters = len(parameters)
  n_specs = len(symbols)
  spec_names = frozenset(symbols)
  single_output_index = output_indices[0] if len(output_indices) == 1 else -1

  def invoke(*args, **kwargs):
    # Hot inference path: bridge ready and no collector or graph capture
    # active. Two calling conventions avoid the per-call import, dict
    # build, string formatting and output generator of the general path:
    # inputs only, or inputs followed by every spec value positionally in
    # declaration order.
    if (
      ready[0]
      and _precompile_mod.current_collector() is None
      and not kwargs
      and len(args) in (n_parameters, n_parameters + n_specs)
    ):
      torch_op_holder[0](*args)
      if single_output_index >= 0:
        return args[single_output_index]
      return tuple(args[index] for index in output_indices)

    if (
      ready[0]
      and _precompile_mod.current_collector() is None
      and len(args) == n_parameters
      and all(keyword in spec_names for keyword in kwargs)
    ):
      torch_op_holder[0](*args, *(kwargs.get(name, None) for name in symbols))
      if single_output_index >= 0:
        return args[single_output_index]
      return tuple(args[index] for index in output_indices)

    positional_specs = None
    if len(args) > len(parameters):
      if len(args) != n_parameters + n_specs:
        raise TypeError(
          f"{library}.{name} expected {n_parameters} kernel arguments "
          f"with at most {n_specs} trailing specialization values"
        )
      args, positional_specs = args[:n_parameters], list(args[n_parameters:])
    ordered = list(args)
    for parameter in parameters[len(ordered) :]:
      if parameter.name in kwargs:
        ordered.append(kwargs.pop(parameter.name))
      elif isinstance(parameter, native.TensorDef) and parameter.optional:
        ordered.append(None)
      elif isinstance(parameter, native.ValueDef) and parameter.default is not None:
        ordered.append(parameter.default.value)
      else:
        raise TypeError(f"missing required argument: {parameter.name}")
    if positional_specs is None:
      spec_values = [kwargs.pop(symbol, None) for symbol in symbols]
    else:
      if any(symbol in kwargs for symbol in symbols):
        raise TypeError("specialization values were passed both positionally and by keyword")
      spec_values = positional_specs
    if kwargs:
      unexpected = next(iter(kwargs))
      raise TypeError(f"unexpected keyword argument: {unexpected}")
    outputs = tuple(ordered[index] for index in output_indices)
    collected = _precompile_mod.maybe_collect_call(
      getattr(registration, 'preparation_operator', None) or operator,
      definition,
      ordered,
      dict(zip(symbols, spec_values)),
      name=f"{library}::{name}",
      source=registration.source,
    )
    if collected:
      observer = _precompile_mod.current_collector().torch_call_observer
      if observer is not None:
        # Metadata observers retain descriptors, never execute a native call.
        # The bridge may still be unmaterialized on a cold trace.
        observer(registration, (*ordered, *spec_values))
    if not collected:
      if not ready[0]:
        native_operator(operator)
        if compiler.cache_mode == native.ArtifactCacheMode.cache_only or native._artifact_read_only():
          _materialize((registration,), build=False)
        else:
          compile_pending_torch_bridges()
      torch_op = torch_op_holder[0]
      torch_op(*ordered, *spec_values)
    if len(outputs) == 1:
      return outputs[0]
    return outputs

  invoke.__name__ = name
  invoke.__qualname__ = f"vecops._schema_bridge.{library}.{name}"
  invoke.__doc__ = f"Generated mutable vecops wrapper for {library}::{name}."
  invoke._vecops_operator = operator
  invoke._vecops_torch_op_holder = torch_op_holder
  invoke._vecops_ready = ready
  invoke._vecops_prepare = lambda: _materialize((registration,), build=True)
  return invoke


class _Argument(ctypes.Structure):
  _fields_ = [('dtype', ctypes.c_uint32), ('flags', ctypes.c_uint32)]


class _Specialization(ctypes.Structure):
  _fields_ = [('name', ctypes.c_char_p), ('kind', ctypes.c_uint32)]


class _AdapterRegistration(ctypes.Structure):
  _fields_ = [
    ('struct_size', ctypes.c_uint32),
    ('library', ctypes.c_char_p), ('name', ctypes.c_char_p), ('schema', ctypes.c_char_p),
    ('handle', ctypes.c_uint64), ('invoke', ctypes.c_void_p),
    ('arguments', ctypes.POINTER(_Argument)), ('argument_count', ctypes.c_uint32),
    ('specs', ctypes.POINTER(_Specialization)), ('spec_count', ctypes.c_uint32),
    ('pool', ctypes.c_void_p),
    ('gomp', ctypes.c_void_p * 5),
  ]


def _fake_kernel(definition, spec_order, torch):
  from ._precompile import _scalar_request, _tensor_request

  parameters = definition.inputs
  kinds = definition.values

  def invoke(*args):
    values = []
    symbolic = False
    for parameter, value in zip(parameters, args):
      if isinstance(parameter, native.TensorDef):
        if value is None and not parameter.optional:
          raise RuntimeError(f'{parameter.name}: this tensor is required by the kernel definition')
        if value is not None:
          if value.device.type not in ('cpu', 'meta') or value.layout != torch.strided:
            raise RuntimeError(f'{parameter.name}: Torch bridge requires a strided CPU tensor')
          if value.ndim != len(parameter.shape):
            raise RuntimeError(f'{parameter.name}: tensor rank does not match the kernel definition')
          if parameter.dtype.dtype is not None and normalize_dtype(value.dtype) != parameter.dtype.dtype:
            raise RuntimeError(f'{parameter.name}: tensor dtype does not match the kernel definition')
          for label, rule, axis in zip(('shape',) * value.ndim + ('stride',) * value.ndim,
                                      (*parameter.shape, *parameter.strides), (*value.shape, *value.stride())):
            if rule.kind == native.DimensionKind.fixed:
              torch._check(axis == rule.fixed_value,
                           lambda: f'{parameter.name}: {label} does not match the fixed kernel dimension')
            symbolic |= isinstance(axis, torch.SymInt)
      elif isinstance(value, (torch.SymInt, torch.SymFloat, torch.SymBool)):
        symbolic = True
    specializations = {}
    for name, value in zip(spec_order, args[len(parameters):]):
      if value is not None:
        symbolic |= isinstance(value, torch.SymInt)
        specializations[name] = normalize_dtype(value) if kinds[name] == native.DTypeValue else value
    # A raw void operator never allocates from symbolic sizes. Defer concrete
    # stride/dimension binding until these values reach the CPU dispatcher.
    if symbolic:
      return
    for parameter, value in zip(parameters, args):
      if isinstance(parameter, native.TensorDef):
        values.append(_tensor_request(value, parameter)[0])
      else:
        values.append(_scalar_request(value, parameter))
    native.bind_kernel_call(definition, native.KernelCall(values, specializations))

  return invoke


def _tensor_metadata_guard(torch, arguments):
  adapter = _adapter
  if adapter is None:
    return None
  return adapter.python_bindings.tensor_metadata_guard(torch.Tensor, arguments)


class _Adapter:
  def __init__(self, artifact, gomp, torch):
    self.artifact = artifact
    self.library = ctypes.CDLL(str(artifact))
    self.native = ctypes.CDLL(native.__file__)
    self.gomp_owner, addresses = gomp if gomp is not None else (None, (None,) * 5)
    self.gomp = (ctypes.c_void_p * 5)(*addresses)
    self.invoke = ctypes.cast(self.native.vecops_operator_bridge_invoke_v1, ctypes.c_void_p)
    try:
      self.register = self.library.vecops_torch_bridge_register_v5
      self.unregister = self.library.vecops_torch_bridge_unregister_v5
    except AttributeError as error:
      raise ImportError('VecOps Torch runtime needs to be rebuilt for bridge registration ABI v5') from error
    self.register.argtypes = [ctypes.POINTER(_AdapterRegistration), ctypes.POINTER(ctypes.c_void_p),
                              ctypes.c_char_p, ctypes.c_size_t]
    self.register.restype = ctypes.c_int32
    self.unregister.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint64]
    self.unregister.restype = None
    self.set_observer = self.library.vecops_torch_bridge_set_allocation_observer_v1
    self.set_observer.argtypes = [ctypes.c_void_p]
    self.set_observer.restype = None
    spec = spec_from_file_location("vecops._tensor_metadata_adapter", artifact)
    try:
      bindings = module_from_spec(spec)
      spec.loader.exec_module(bindings)
    except ImportError as error:
      raise ImportError("VecOps Torch runtime needs to be rebuilt for tensor metadata ABI v1") from error
    self.python_bindings = bindings
    self.set_observer(_workspace_observer_pointer())
    self.torch = torch
    self.library_definitions = {}

  def materialize(self, registration, *, publish=True):
    if isinstance(registration.operator, DeferredOperator):
      registration.source = str(registration.operator.source)
    registration.operator = native_operator(registration.operator)
    definition = registration.kernel_def
    parameters = _argument_contract(definition)
    arguments = (_Argument * len(parameters))(
      *(_Argument(int(dtype), flags) for flags, dtype in parameters))
    names = _ordered_values(definition, registration.spec_order)
    values = definition.values
    specs = (_Specialization * len(names))(
      *(_Specialization(name.encode(), 1 if values[name] == native.ConstInt else 2) for name in names))
    schema = _torch_schema(registration.name, definition, spec_order=names)
    descriptor = _AdapterRegistration(
      ctypes.sizeof(_AdapterRegistration), registration.library.encode(), registration.name.encode(),
      schema.encode(), registration.operator._handle, self.invoke, arguments, len(arguments), specs, len(specs),
      _thread_pool_pointer(self.torch), self.gomp,
    )
    pool = ctypes.c_void_p()
    message = ctypes.create_string_buffer(2048)
    qualified = f'{registration.library}::{registration.name}'
    declared = None
    try:
      if qualified not in self.library_definitions:
        declared = self.torch.library.Library(registration.library, 'FRAGMENT')
        declared.define(schema)
        self.torch.library.register_fake(qualified, _fake_kernel(definition, names, self.torch), lib=declared)
      packet = getattr(getattr(self.torch.ops, registration.library), registration.name)
      function = packet.default
      status = self.register(ctypes.byref(descriptor), ctypes.byref(pool), message, len(message))
      if status:
        raise RuntimeError(f'Torch bridge registration failed for {qualified}: '
                           f'{message.value.decode(errors="replace")}')
    except BaseException:
      if declared is not None:
        declared._destroy()
      raise
    if declared is not None:
      self.library_definitions[qualified] = declared
    if publish:
      self.publish(registration, function, pool.value)
    return function, pool.value

  def publish(self, registration, function, pool):
    registration.torch_op[0] = function
    registration.execution_pool = pool
    registration.adapter = self
    registration.materialized = True
    registration.ready[0] = True

  def rollback(self, registration):
    qualified = f'{registration.library}::{registration.name}'
    self.unregister(registration.library.encode(), registration.name.encode(), registration.operator._handle)
    self.library_definitions.pop(qualified)._destroy()


def dynamic_dispatch_ready(schema):
  """Only live DSL kernels with descriptor-based dispatch may bypass plan capture."""
  if not schema.name.startswith('vecops_language::') or schema.returns or not schema.is_mutable:
    return False
  registration = _registrations.get(tuple(schema.name.split('::', 1)))
  return registration is not None and registration.materialized and registration.ready[0]


def _pending_registrations():
  with _registration_lock:
    return tuple(item for item in _registrations.values() if not item.materialized
                 and (not isinstance(item.operator, DeferredOperator) or item.operator._resolved is not None))


def _materialize(registrations, *, build):
  from ._build_session import build_frontier

  global _adapter
  with build_frontier('torch-bridge', validate=False), _materialize_lock:
    pending = tuple(item for item in registrations if not item.materialized)
    if not pending:
      return 0, ()
    compiled = False
    if _adapter is None:
      import torch

      from ._torch_bridge_build import bridge_artifact

      cache_only = native._artifact_read_only() or any(
          item.compiler.cache_mode == native.ArtifactCacheMode.cache_only for item in pending)
      with build_frontier('torch-bridge-artifact', validate=False):
        result = bridge_artifact(torch, build=build and not cache_only)
      if result is None:
        if cache_only:
          raise ImportError('cache-only Torch bridge artifact not found; build it once in read-write mode')
        return 0, pending
      artifact, gomp, compiled = result
      with build_frontier('torch-bridge-load', validate=False):
        _adapter = _Adapter(artifact, gomp, torch)
    with build_frontier('torch-bridge-register', validate=False, registrations=len(pending)):
      staged = []
      try:
        for registration in pending:
          staged.append((registration, *_adapter.materialize(registration, publish=False)))
      except BaseException:
        for registration, _, _ in reversed(staged):
          _adapter.rollback(registration)
        raise
      for registration, function, pool in staged:
        _adapter.publish(registration, function, pool)
    return int(compiled), ()


def compile_pending_torch_bridges() -> int:
  """Register pending operators, building the shared adapter if necessary."""
  return _materialize(_pending_registrations(), build=True)[0]


def _load_pending_torch_bridges():
  """Register pending operators when the adapter is already available."""
  return _materialize(_pending_registrations(), build=False)[1]


def _build_missing_torch_bridges(missing) -> int:
  return _materialize(missing, build=True)[0]


def publish_restored_registrations(staged):
  """Publish a validated source-bridge batch without exposing partial restores."""
  with _registration_lock:
    for key, (previous, _, _) in staged.items():
      if key in _manifest_bindings or _registrations.get(key) is not previous:
        raise RuntimeError(f'Torch bridge changed while restoring {"::".join(key)}')
    for key, (previous, registration, operator) in staged.items():
      if previous is None:
        _registrations[key] = registration
      elif previous.manifest_artifacts and previous.operator is not operator:
        previous.preparation_operator = operator


def bind_manifest_registrations(registrations):
  """Materialize only the verified bridges, using the installed adapter."""
  with _registration_lock:
    for key, registration in registrations.items():
      if key in _manifest_bindings or _registrations.get(key, registration) is not registration:
        raise RuntimeError(f'Torch bridge changed while preparing {"::".join(key)}')
    _manifest_bindings.update(registrations)
  try:
    if _materialize(registrations.values(), build=False)[1]:
      raise ImportError('native manifest requires the installed Torch bridge')
    with _registration_lock:
      _registrations.update(registrations)
  finally:
    with _registration_lock:
      _manifest_bindings.difference_update(registrations)


def use_prepared_source_operators(requests):
  """Retarget a manifest bridge after a later workload prepares source calls."""
  handles = {request.operator._handle for request in requests}
  with _registration_lock:
    for key in _manifest_bindings:
      current = _registrations.get(key)
      if current is not None and current.preparation_operator is not None and current.preparation_operator._handle in handles:
        raise RuntimeError(f'Torch bridge is being bound by a native manifest: {"::".join(key)}')
    for registration in _registrations.values():
      operator = registration.preparation_operator
      if operator is not None and operator._handle in handles:
        registration.operator._set_dispatch_target(native_operator(operator))
        registration.manifest_artifacts = ()
        registration.manifest_contract = None


def _operator_implementation(operator):
  from ._identity import digest
  from ._installed_kernels import installed_declaration

  if installed := installed_declaration(operator):
    return digest(('installed-operator', installed.installation, installed.digest))
  declaration = declaration_for(operator)
  if isinstance(declaration, DeferredOperator):
    from .language._compiler.cache import _compiler_key

    lowering = declaration.lowering
    if lowering.shareable:
      return digest(('dsl-operator', lowering.semantic_key, _compiler_key(declaration.compiler, placement=False)))
  elif declaration is not None:
    return digest(('source-operator', declaration._recipe_id, declaration._source_identity,
                   declaration._build_identity, declaration.compiler.cache_namespace))
  return None


def _make_registration(library, name, operator, kernel_def, compiler, spec_order, source, implementation=None):
  registration = _BridgeRegistration(
      library=library, name=name, operator=operator, kernel_def=kernel_def, compiler=compiler,
      spec_order=tuple(spec_order) if spec_order is not None else None,
      source=source, implementation=implementation or _operator_implementation(operator))
  registration.declaration = declaration_for(operator)
  registration.wrapper = _public_wrapper(
      library, name, kernel_def, operator, compiler, registration,
      registration.ready, registration.torch_op, spec_order=registration.spec_order)
  return registration


def register_torch_operator(
  library: str,
  name: str,
  operator: native.Operator,
  kernel_def: native.KernelDef,
  *,
  compiler: Any,
  spec_order: Sequence[str] | None = None,
  source: str | None = None,
  _implementation: str | None = None,
  _separate_cache_roots: bool = False,
  _staged: dict | None = None,
):
  """Declare one mutable Torch bridge and return its public wrapper.

  Registration is idempotent per ``(library, name)`` in this Python process.
  Pending operators are registered by :func:`compile_pending_torch_bridges`
  or by their first real wrapper invocation.
  """
  _require_identifier(library, "Torch library name")
  _require_identifier(name, "Torch operator name")
  if isinstance(operator, Operator):
    operator = operator.native
  key = (library, name)
  with _registration_lock:
    if _separate_cache_roots and (previous := _registrations.get(key)) is not None:
      root = compiler.cache_dir.resolve()
      if previous.compiler.cache_dir.resolve() != root:
        from ._identity import digest

        # Persist the logical unsuffixed name for the usual single-root job.
        # An expert can also use independent artifact stores in one process.
        name += "_" + digest(("torch-dispatch-owner", str(root)))[:24]
        key = (library, name)
    if key in _manifest_bindings:
      raise RuntimeError(f'Torch bridge is being bound by a native manifest: {library}::{name}')
    previous = _registrations.get(key)
    if _staged is not None and key in _staged:
      previous = _staged[key][1]
    if previous is not None:
      old_schema = _torch_schema(name, previous.kernel_def, spec_order=previous.spec_order)
      new_schema = _torch_schema(name, kernel_def, spec_order=spec_order)
      if old_schema != new_schema or previous.kernel_def.canonical() != kernel_def.canonical():
        raise ValueError(f'Torch bridge schema or access changed for {library}::{name}')
      if previous.operator is not operator:
        implementation = _implementation or _operator_implementation(operator)
        if implementation is None or previous.implementation != implementation:
          raise ValueError(f'Torch bridge implementation changed for {library}::{name}')
      if _staged is not None:
        _staged[key] = (_registrations.get(key), previous, operator)
      elif previous.manifest_artifacts and previous.operator is not operator:
        previous.preparation_operator = operator
      return previous.wrapper
    registration = _make_registration(
        library, name, operator, kernel_def, compiler, spec_order, source, _implementation)
    if _staged is None:
      _registrations[key] = registration
    else:
      _staged[key] = (None, registration, operator)
    return registration.wrapper


__all__ = ["compile_pending_torch_bridges", "register_torch_operator"]
