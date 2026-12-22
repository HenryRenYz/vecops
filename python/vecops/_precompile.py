# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Model-level collection and parallel preparation of lazy JIT artifacts."""

from __future__ import annotations

import contextlib
import sys
from contextvars import ContextVar
import time
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Iterable

from . import _C
from ._dtype import normalize_dtype
from ._operator import DeferredOperator
from ._schema import TensorMeta


@dataclass(frozen=True)
class CompileRequest:
  """One normalized, storage-free request for a native operator artifact."""

  operator: _C.Operator | DeferredOperator
  call: _C.KernelCall
  key: tuple[Any, ...]
  name: str
  source: str | None = None
  phase: str | None = None


@dataclass(frozen=True)
class PrecompileResult:
  """Preparation counts and graphs, including qualified planning-only restore.

  ``graph`` always exposes the complete captured IR; an application discovery
  provider may defer decoding until first access. ``planning_graph`` is a
  separate immutable projection and never substitutes for the full graph.
  Applications may defer decoding that projection too.
  """

  collected: int
  prepared: int
  parallelism: int
  elapsed_seconds: float
  graph: Any | None = None
  planning_graph: Any | None = None
  _graph_loader: Any | None = field(default=None,repr=False,compare=False)
  _planning_graph_loader: Any | None = field(default=None,repr=False,compare=False)
  _artifact_requests: tuple[CompileRequest, ...] = field(default=(), repr=False, compare=False)

  def verify_artifacts(self):
    """Check declared native calls against their runtime provider keys.

    Preparation covers calls observed by the declared workload. A subsequent
    cache-only execution scope also rejects genuinely unseen eager calls.
    """
    if not self._artifact_requests:
      return
    import torch

    missing = _load_cached_requests(self._artifact_requests, int(torch.get_num_threads()))
    if missing:
      from ._operator import declaration_for

      failures = []
      for request in missing:
        geometry = [(signature[1], signature[2], signature[3])
                    for signature in request.key[1] if signature[0] == "tensor"]
        pending = isinstance(request.operator, DeferredOperator) and request.operator._resolved is None
        layer = "generated source" if pending else "native binary"
        declaration = declaration_for(request.operator)
        name = declaration.kernel_def.name if declaration is not None else request.name
        failures.append(f"{request.phase or 'unscoped'} / {name}: {layer}; "
                        f"tensor dtype/shape/strides={geometry}; specializations={request.call.values}")
      raise ImportError("prepared workload artifacts missing before inference:\n" + "\n".join(failures))

  def __getattribute__(self,name):
    value=object.__getattribute__(self,name)
    if value is None and name in ('graph', 'planning_graph'):
      loader_name = f'_{name}_loader'
      loader=object.__getattribute__(self,loader_name)
      if loader is not None:
        value=loader()
        object.__setattr__(self,name,value)
        object.__setattr__(self,loader_name,None)
    return value


class CompileRequestCollector:
  """Deduplicated insertion-ordered collection of artifact requests."""

  def __init__(self) -> None:
    self._requests: dict[tuple[Any, ...], CompileRequest] = {}
    self.discover_graph_artifacts = False
    self.graph_kernels = {}
    self.graph_dependencies = set()
    self.torch_call_observer = None
    self.factory_calls = 0
    self.factory_seconds = 0.0
    self.bindings = None
    self.tensor_descriptors = {}

  @property
  def requests(self) -> tuple[CompileRequest, ...]:
    return tuple(self._requests.values())

  def add(self, request: CompileRequest) -> None:
    self._requests.setdefault(request.key, request)

  def __len__(self) -> int:
    return len(self._requests)


_collector = ContextVar("vecops_compile_requests", default=None)


def current_collector() -> CompileRequestCollector | None:
  return _collector.get()


def is_precompiling() -> bool:
  """Return whether this execution context is tracing compile requests."""
  return current_collector() is not None


def is_discovering_graph_artifacts() -> bool:
  collector = current_collector()
  return collector is not None and collector.discover_graph_artifacts


@contextlib.contextmanager
def collect_compile_requests():
  """Own request collection for a single trace, independently of other threads."""
  if current_collector() is not None:
    raise RuntimeError("vecops compile-request collection is already active")
  collector = CompileRequestCollector()
  token = _collector.set(collector)
  try:
    yield collector
  finally:
    _collector.reset(token)



def _element_strides(argument: Any) -> tuple[int, ...]:
  stride = getattr(argument, "stride", None)
  if callable(stride):
    return tuple(int(value) for value in stride())
  strides = getattr(argument, "strides", None)
  if strides is None:
    shape = tuple(int(value) for value in argument.shape)
    dense = [1] * len(shape)
    for axis in range(len(shape) - 2, -1, -1):
      dense[axis] = dense[axis + 1] * shape[axis + 1]
    return tuple(dense)
  itemsize = getattr(argument, "itemsize", None)
  if itemsize is not None:
    return tuple(int(value) // int(itemsize) for value in strides)
  return tuple(int(value) for value in strides)


def _tensor_request(argument: Any, parameter: _C.TensorDef, descriptors=None):
  if argument is None:
    return None, ("none",)
  if isinstance(argument, TensorMeta):
    shape = argument.shape
    strides = argument.strides
    dtype = normalize_dtype(argument.dtype)
    device_type = argument.device_type
    device_index = argument.device_index
  else:
    if not hasattr(argument, "shape") or not hasattr(argument, "dtype"):
      raise TypeError(
          f"tensor parameter {parameter.name!r} cannot collect metadata from "
          f"{type(argument).__name__}"
      )
    shape = tuple(int(value) for value in argument.shape)
    strides = _element_strides(argument)
    dtype = normalize_dtype(argument.dtype)
    # Generated source kernels currently target the device contract declared
    # by KernelDef. Fake/meta tensors describe storage, not a different target.
    device_type = parameter.device_type
    device_index = 0 if parameter.device_index < 0 else parameter.device_index
  descriptor = (
      "tensor",
      str(dtype),
      tuple(shape),
      tuple(strides),
      str(parameter.access),
      device_type,
      device_index,
  )
  if descriptors is not None and descriptor in descriptors:
    return descriptors[descriptor], descriptor
  metadata = TensorMeta(
      shape,
      dtype=dtype,
      strides=strides,
      access=parameter.access,
      device_type=device_type,
      device_index=device_index,
  )
  native = metadata._native()
  if descriptors is not None:
    descriptors[descriptor] = native
  return native, descriptor


_SIGNED_DTYPES = {_C.DType.int8, _C.DType.int16, _C.DType.int32, _C.DType.int64}
_UNSIGNED_DTYPES = {
    _C.DType.bool_,
    _C.DType.uint8,
    _C.DType.uint16,
    _C.DType.uint32,
    _C.DType.uint64,
}


def _scalar_request(argument: Any, parameter: _C.ValueDef) -> _C.Scalar:
  if isinstance(argument, _C.Scalar):
    return argument
  if parameter.dtype in _SIGNED_DTYPES:
    return _C.Scalar.signed_integer(int(argument), parameter.dtype)
  if parameter.dtype in _UNSIGNED_DTYPES:
    return _C.Scalar.unsigned_integer(int(argument), parameter.dtype)
  return _C.Scalar.floating(float(argument), parameter.dtype)


def maybe_collect_call(
    operator: _C.Operator,
    definition: _C.KernelDef,
    arguments: Iterable[Any],
    specializations: dict[str, Any],
    *,
    name: str | None = None,
    source: str | None = None,
    record_graph: bool = True,
) -> bool:
  """Record one call when collection is active; return whether it was caught."""
  collector = current_collector()
  if collector is None:
    return False

  arguments = list(arguments)
  parameters = tuple(definition.inputs)
  if len(arguments) > len(parameters):
    raise TypeError(
        f"compile collection expected at most {len(parameters)} arguments, got "
        f"{len(arguments)}"
    )
  for parameter in parameters[len(arguments) :]:
    if isinstance(parameter, _C.TensorDef) and parameter.optional:
      arguments.append(None)
    elif isinstance(parameter, _C.ValueDef) and parameter.default is not None:
      arguments.append(parameter.default.value)
    else:
      raise TypeError(f"missing required argument: {parameter.name}")

  native_arguments = []
  signature = []
  for argument, parameter in zip(arguments, parameters):
    if isinstance(parameter, _C.TensorDef):
      native_argument, descriptor = _tensor_request(argument, parameter, collector.tensor_descriptors)
      native_arguments.append(native_argument)
      signature.append(descriptor)
    else:
      native_arguments.append(_scalar_request(argument, parameter))
      # Runtime scalar payloads do not specialize generated artifacts.
      signature.append(("scalar", str(parameter.dtype)))

  values = {}
  value_signature = []
  for symbol, kind in definition.values.items():
    value = specializations.get(symbol)
    if value is None:
      value_signature.append((symbol, "default"))
      continue
    if kind == _C.DTypeValue:
      value = normalize_dtype(value)
    values[symbol] = value
    value_signature.append((symbol, value))

  handle = getattr(operator, "_handle", id(operator))
  request_name = name or getattr(definition, "name", "vecops operator")
  key = (handle, tuple(signature), tuple(value_signature))
  regions = sys.modules.get(f"{__package__}.graph.metadata_regions")
  collector.add(
      CompileRequest(
          operator=operator,
          call=_C.KernelCall(native_arguments, values),
          key=key,
          name=request_name,
          source=source,
          phase=regions.current_phase() if regions is not None else None,
      )
  )
  # Collection short-circuits the generated Torch dispatcher call, so a
  # TorchDispatchMode cannot observe this operator.  Emit the semantic vecops
  # call directly into an active execution-graph capture while retaining the
  # caller-allocated output tensors and their explicit access contracts.
  if not record_graph:
    return True
  from .graph import AccessKind, current_capture

  graph_capture = current_capture()
  if graph_capture is not None:
    tape = getattr(graph_capture, '_torch_replay_tape', None)
    if (getattr(tape, '_region_projection', False)
        and getattr(graph_capture, '_torch_recording_dispatch_depth', 0)):
      # The outer ATen operation is the executable instruction. Its router's
      # internal native request still compiles, but is not a second model op.
      return True
    from .graph.torch import is_tensor, register_tensor

    graph_inputs = []
    graph_outputs = []
    for argument, parameter in zip(arguments, parameters):
      if (
        not isinstance(parameter, _C.TensorDef)
        or argument is None
        or not is_tensor(argument)
      ):
        continue
      try:
        graph_capture.tensor_id(argument)
      except KeyError:
        register_tensor(graph_capture, argument, kind="external", external=True)
      access = {
          _C.TensorAccess.input: AccessKind.read,
          _C.TensorAccess.output: AccessKind.write,
          _C.TensorAccess.inout: AccessKind.read_write,
      }[parameter.access]
      graph_inputs.append((argument, access, parameter.name))
      if access.writes:
        graph_outputs.append(argument)
    graph_capture.record_operator(
      request_name,
      inputs=graph_inputs,
      outputs=graph_outputs,
      attributes={
        "framework": "vecops",
        "specializations": dict(value_signature),
      },
    )
  return True


def _materialize_requests(requests, parallelism, *, cache_only=False):
  from .language._compiler.driver import prepare_lowerings

  missing = set(prepare_lowerings((request.operator for request in requests), parallelism=parallelism,
                                 cache_only=cache_only))
  ready, unlowered = [], []
  for request in requests:
    operator = request.operator
    if operator in missing:
      unlowered.append(request)
    elif isinstance(operator, DeferredOperator):
      ready.append(replace(request, operator=operator.native, source=str(operator.source)))
    else:
      ready.append(request)
  return ready, unlowered


def _independent_native_requests(requests):
  """Find ready native batches that cannot share a build with pending DSL."""
  from ._operator import declaration_for

  def options(declaration):
    return tuple(declaration.compiler._kernel_target_options()[1])

  deferred = {options(request.operator) for request in requests
              if isinstance(request.operator, DeferredOperator) and request.operator._resolved is None}
  if not deferred:
    return (), requests
  independent, pending = [], []
  for request in requests:
    declaration = declaration_for(request.operator)
    if (declaration is not None and not isinstance(request.operator, DeferredOperator)
        and options(declaration) not in deferred):
      independent.append(request)
    else:
      pending.append(request)
  return independent, pending


def _build_native(requests, parallelism, execution_parallelism, frontier="native"):
  from ._build_cost import order_requests
  from ._build_session import build_frontier, current_build_session
  from ._identity import compiler_identity, operator_inputs
  from ._operator import declaration_for

  if not requests:
    return
  session = current_build_session()
  scope = session.publication_scope() if session is not None else contextlib.nullcontext()
  with scope, build_frontier(frontier, validate=False, requests=len(requests), parallelism=parallelism):
    if session is not None:
      # These are existing snapshots. Record their transitive leaves before
      # the first native provider invokes the cohort-wide publication check.
      for operator in {request.operator for request in requests}:
        declaration = declaration_for(operator)
        if declaration is None:
          session.checkpoint()
          continue
        compiler = declaration.compiler
        operator_inputs(compiler, declaration.source, declaration._dependencies, declaration._translation_units)
        compiler_identity(compiler)
        compiler_identity(compiler._configuration_policy())
      session._native_validation_required = True
    _C.prepare_batch([(request.operator, request.call) for request in order_requests(requests)],
                     parallel_jobs=parallelism, execution_parallelism=execution_parallelism)


def compile_batch(
    requests: Iterable[CompileRequest],
    *,
    parallelism: int | None = None,
    execution_parallelism: int | None = None,
) -> PrecompileResult:
  """Prepare requests through shared CMake build graphs."""
  from ._compiler import require_native_build_api

  require_native_build_api()
  unique = {request.key: request for request in requests}
  pending = tuple(unique.values())
  from ._build_session import build_frontier, build_parallelism, current_build_session
  parallelism = build_parallelism(parallelism)
  if isinstance(parallelism, bool) or parallelism < 1:
    raise ValueError("parallelism must be a positive integer")
  if execution_parallelism is None:
    torch = sys.modules.get("torch")
    execution_parallelism = (
        int(torch.get_num_threads())
        if torch is not None
        else 1
    )
  if isinstance(execution_parallelism, bool) or execution_parallelism < 1:
    raise ValueError("execution_parallelism must be a positive integer")
  workers = parallelism if pending else 0
  start = time.perf_counter()
  count = len(pending)
  if pending:
    session = current_build_session()

    def build(requests, frontier):
      _build_native(requests, parallelism, execution_parallelism, frontier)

    try:
      independent, waiting = (_independent_native_requests(pending)
                              if session is not None and session.concurrent else ((), pending))
      if independent:
        from concurrent.futures import ThreadPoolExecutor
        from contextvars import copy_context

        # Even a failed lowering drains the sibling build. Its independently
        # validated artifacts may be reused by the next attempt.
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="vecops-native") as executor:
          future = executor.submit(copy_context().run, build, independent, 'native-independent')
          materialized, _ = _materialize_requests(waiting, parallelism)
          build(materialized, 'native')
          future.result()
      else:
        materialized, _ = _materialize_requests(waiting, parallelism)
        build(materialized, 'native')
    except Exception as error:
      if hasattr(error, "add_note"):
        names = ", ".join(repr(request.name) for request in pending)
        error.add_note(f"while preparing vecops batch containing {names}")
      raise

  return PrecompileResult(
      collected=count,
      prepared=count,
      parallelism=workers,
      elapsed_seconds=time.perf_counter() - start,
  )



def _load_cached_requests(requests, execution_parallelism):
  """Load through the normal providers and return requests needing a build."""
  from ._build_session import build_frontier

  if not requests:
    return ()
  ready, unlowered = _materialize_requests(requests, 1, cache_only=True)
  if not ready:
    return tuple(unlowered)
  with build_frontier('native-cache-lookup', validate=False, requests=len(requests)):
    missing = _C.prepare_batch(
        [(request.operator, request.call) for request in ready],
        execution_parallelism=execution_parallelism, cache_probe=True)
  # Keep logical declaration identities for the exchange after a source hit.
  keys = {ready[index].key for index in missing}
  keys.update(request.key for request in unlowered)
  return tuple(request for request in requests if request.key in keys)


def _prepare_distributed(requests, rank, exchange, parallelism, execution_parallelism):
  """Probe local caches collectively, then coordinate only the misses."""
  from ._build_session import build_frontier, build_parallelism, current_build_session
  from ._prepare_exchange import compiler_grant, exchange_requests, shared_cache_domains
  from ._schema_bridge import _build_missing_torch_bridges, _load_pending_torch_bridges

  parallelism = build_parallelism(parallelism)
  session = current_build_session()
  started = time.perf_counter()

  def run(tasks):
    if session is not None:
      return session.run_tasks(tasks)
    return [function() for _, function in tasks]

  def timed_exchange(phase, status):
    started = time.perf_counter()
    try:
      return exchange(phase, status)
    finally:
      if session is not None:
        session.record_timing(f'preparation-agreement:{phase}', started)

  def agree(phase, error, **counts):
    statuses = timed_exchange(phase, dict(error=None if error is None else str(error), **counts))
    if not isinstance(statuses, (list, tuple)) or not 0 <= rank < len(statuses):
      raise ValueError('invalid preparation exchange rank order')
    check_statuses(statuses, error)
    return statuses

  def check_statuses(statuses, error):
    for peer, status in enumerate(statuses):
      if status['error'] is not None:
        raise RuntimeError(f'distributed preparation failed on rank {peer}: {status["error"]}') from error

  native_misses, bridge_misses = (), ()
  error = None
  try:
    # A DSL cache hit resolves its deferred operator in this process. The
    # bridge can only register it after that lookup has completed.
    native_misses, = run([
        ('native-cache-ready', lambda: _load_cached_requests(requests, execution_parallelism)),
    ])
    bridge_misses, = run([
        ('bridge-cache-ready', _load_pending_torch_bridges),
    ])
  except Exception as caught:
    error = caught
  readiness = agree('compile.cache-readiness', error,
                    native_misses=len(native_misses), bridge_misses=len(bridge_misses))

  selected, owners, parallel_owners = (), (), False
  domains, queue_token, task_queues = {}, None, {}
  build_grant = None
  if any(peer['native_misses'] for peer in readiness):
    if len(readiness) > 1:
      with build_frontier('preparation-cache-visibility', validate=False):
        domains = shared_cache_domains(requests, rank, exchange)
    with build_frontier('preparation-assign-artifacts', validate=False, misses=len(native_misses)):
      build_grant = compiler_grant(session)
      selected, owners, parallel_owners, queue_token, task_queues = exchange_requests(
          native_misses, rank, exchange, execution_parallelism,
          build_grant=build_grant, cache_domains=domains, available=requests)
  if session is not None:
    session.events.append(dict(kind='distributed-prepare', rank=rank, requests=len(requests),
        native_misses=len(native_misses), bridge_misses=len(bridge_misses),
        assigned_requests=len(selected), owners=list(owners), parallel_owners=parallel_owners,
        build_grant=build_grant, shared_cache_roots=len(domains),
        queue_candidates=sum(map(len, task_queues.values()))))

  if owners or any(peer['bridge_misses'] for peer in readiness):
    from ._prepare_queue import PreparationQueue, drain_queues

    queues = []
    def shared_build():
      for root, pending in task_queues.items():
        queues.append(PreparationQueue(root, queue_token, pending))
      lowering_workers = min(parallelism, session.lowering_pool().workers)
      drain_queues(queues, parallelism=parallelism, lowering_workers=lowering_workers,
                   materialize=_materialize_requests,
                   build=lambda ready: _build_native(ready, parallelism, execution_parallelism))
    tasks = []
    if task_queues:
      tasks.append(('native-shared-queue', shared_build))
    if selected:
      tasks.append(('native-build-misses', lambda: compile_batch(selected,
          parallelism=parallelism, execution_parallelism=execution_parallelism)))
    if bridge_misses:
      tasks.append(('bridge-build-misses', lambda: _build_missing_torch_bridges(bridge_misses)))
    error = None
    try:
      run(tasks)
    except BaseException as caught:
      error = caught
    # After the cohort has joined, remove this rank's claims even when a
    # peer reported failure. A failed exchange alone cannot prove peers
    # have stopped using their queue directories.
    statuses = timed_exchange('compile.build', dict(error=None if error is None else repr(error)))
    if not isinstance(statuses, (list, tuple)) or len(statuses) != len(readiness):
      raise ValueError('preparation build did not return the full cohort')
    try:
      check_statuses(statuses, error)
    finally:
      for queue in queues:
        queue.cleanup()

    error = None
    try:
      if _load_cached_requests(native_misses, execution_parallelism):
        raise RuntimeError('coordinated build did not publish every required kernel artifact')
      _build_missing_torch_bridges(_load_pending_torch_bridges())
    except Exception as caught:
      error = caught
    agree('compile.load-artifacts', error)

  return PrecompileResult(len(requests), len(requests), parallelism if requests else 0,
                          time.perf_counter() - started)


def _fake_tree(tree: Any, mode: Any, torch: Any) -> Any:
  from torch._subclasses.fake_tensor import FakeTensor
  from torch.utils._pytree import tree_map

  def convert(value):
    if isinstance(value, FakeTensor):
      return value
    if isinstance(value, torch.Tensor):
      return mode.from_tensor(value)
    return value

  return tree_map(convert, tree)


def precompile(
    model: Any,
    *args: Any,
    use_real_tensors: bool = False,
    parallelism: int | None = None,
    capture_graph: bool = False,
    graph_name: str | None = None,
    _graph_state_owner: Any | None = None,
    _torch_call_observer: Callable | None = None,
    prepare_rank: int | None = None,
    prepare_exchange: Callable[[str, Any], list[Any]] | None = None,
    _discovery_cache: Any | None = None,
    _discovery_scope: Callable | None = None,
    **kwargs: Any,
) -> PrecompileResult:
  """Trace a model's vecops calls, then prepare all unique artifacts in batch.

  By default the trace runs under Torch ``FakeTensorMode``: parameters, inputs,
  and intermediate factory results carry metadata only. Set
  ``use_real_tensors=True`` to run ordinary Torch operations on the supplied
  values while vecops calls still return their caller-allocated, uninitialized
  outputs. Set ``capture_graph=True`` to additionally return a framework-neutral
  operator, storage, alias, loop, and semantic-lifetime trace in ``result.graph``.
  """
  import torch

  if not isinstance(use_real_tensors, bool):
    raise TypeError("use_real_tensors must be bool")

  if not isinstance(capture_graph, bool):
    raise TypeError("capture_graph must be bool")

  if (prepare_rank is None) != (prepare_exchange is None):
    raise ValueError("prepare_rank and prepare_exchange must be supplied together")
  if prepare_rank is not None and prepare_rank < 0:
    raise ValueError("prepare_rank must be nonnegative")

  discovery_started = time.perf_counter()
  graph_capture = None
  captured_graph = None
  if capture_graph:
    from .graph import GraphCapture

    graph_capture = GraphCapture(
      graph_name or getattr(model, "__qualname__", model.__class__.__qualname__),
      attributes={
        "framework": "torch",
        "trace_mode": "real" if use_real_tensors else "fake",
        "torch_version": torch.__version__,
      },
    )

  def run_model(model_args, model_kwargs, *, fake_mode=None):
    if graph_capture is None:
      return model(*model_args, **model_kwargs)
    from .graph.torch import (
      mark_graph_outputs,
      record_torch,
      register_inputs,
      register_module_state,
    )

    with graph_capture:
      state_owner = _graph_state_owner if _graph_state_owner is not None else model
      if hasattr(state_owner, "named_parameters") and hasattr(
        state_owner, "named_buffers"
      ):
        register_module_state(graph_capture, state_owner, fake_mode=fake_mode)
      # ``model_args`` have already been converted by ``_fake_tree`` when a
      # FakeTensorMode is supplied; converting those FakeTensors again is both
      # unnecessary and rejected by some Torch releases.
      register_inputs(graph_capture, (model_args, model_kwargs))
      with record_torch(graph_capture):
        result = model(*model_args, **model_kwargs)
        observer_owner = getattr(_torch_call_observer, '__self__', None)
        finalize = getattr(observer_owner, 'finish_discovery', None)
        if fake_mode is not None and finalize is not None:
          finalize()
      mark_graph_outputs(graph_capture, result)
      return result

  from ._build_session import current_build_session, profile_phase
  session = current_build_session()
  if session is not None:
    session.manifest_implementation = None
  with profile_phase("discovery", "model"), collect_compile_requests() as collector:
    collector.discover_graph_artifacts = not use_real_tensors
    collector.torch_call_observer = _torch_call_observer
    cache_hit = False
    workspace_allocations = None
    if _discovery_cache is not None:
      if prepare_exchange is not None and hasattr(_discovery_cache, 'set_verification_group'):
        _discovery_cache.set_verification_group(prepare_rank, prepare_exchange)
      captured_graph = _discovery_cache.load(collector)
      cache_hit = _discovery_cache.hit
      if prepare_exchange is not None:
        cache_hit = all(prepare_exchange('compile.discovery-hit', cache_hit))
      if not cache_hit:
        _discovery_cache.discard(collector)
        captured_graph = None
      elif hasattr(_discovery_cache, 'accept'):
        error = None
        try:
          _discovery_cache.accept()
        except (ValueError, RuntimeError) as caught:
          error = caught
        if prepare_exchange is not None:
          errors = prepare_exchange('compile.discovery-accept', str(error) if error else None)
          if failure := next((message for message in errors if message is not None), None):
            raise RuntimeError(f'distributed discovery registration failed: {failure}') from error
        elif error is not None:
          raise error
    if not cache_hit:
      with torch.inference_mode():
        # Request collection is a Python-side eager trace. Ignoring nested
        # torch.compile directives also keeps the global collector check out of
        # Dynamo graphs used by ordinary inference.
        with torch.compiler.set_stance("force_eager"):
          if use_real_tensors:
            # Real tensors execute the kernels, so the native workspace
            # allocation observer can run; fake tensors short-circuit the
            # dispatch and would record nothing.
            try:
              from .workspace_observer import drain, tracking
            except ImportError:
              tracking_cm = None
            else:
              tracking_cm = tracking()
            if tracking_cm is not None:
              with tracking_cm:
                run_model(args, kwargs)
                workspace_allocations = drain()
            else:
              run_model(args, kwargs)
              workspace_allocations = None
          else:
            from .graph._metadata import metadata_mode
            def discover():
              mode = metadata_mode()
              with (_discovery_scope() if _discovery_scope is not None else contextlib.nullcontext()), mode:
                fake_args = _fake_tree(args, mode, torch)
                fake_kwargs = _fake_tree(kwargs, mode, torch)
                run_model(fake_args, fake_kwargs, fake_mode=mode)

            observer = getattr(_torch_call_observer, '__self__', None)
            family = getattr(observer, 'family', None)
            # Family eligibility is rank-local (layout, hooks, guards). Vote
            # before any worker takes a path with additional collectives.
            if prepare_exchange is not None and observer is not None and hasattr(observer, 'family'):
              if not all(prepare_exchange('compile.metadata-eligible', family is not None)):
                observer.family = family = None
            if family is None:
              discover()
            else:
              from .graph._metadata_program import discover_cohort

              def reset(invocation):
                nonlocal graph_capture
                observer.reset_observation()
                observer.family = invocation
                graph_capture = GraphCapture(graph_capture.name, attributes=dict(graph_capture.attributes))
                collector._requests.clear()
                collector.graph_kernels.clear()
                collector.graph_dependencies.clear()
                collector.tensor_descriptors.clear()

              report = discover_cohort(family, discover, reset, prepare_exchange)
              if session is not None:
                session.events.append(report)
  if graph_capture is not None and not cache_hit:
    if workspace_allocations:
      graph_capture.attributes["workspace_allocations"] = workspace_allocations
    captured_graph = graph_capture.finish()

  from ._build_session import build_frontier
  from ._schema_bridge import compile_pending_torch_bridges
  if session := current_build_session():
    session.events.append({'kind': 'graph-discovery', 'start_seconds': discovery_started-session._started,
                           'seconds': time.perf_counter()-discovery_started, 'kernels': len(collector.graph_kernels),
                           'requests': len(collector), 'factory_calls': collector.factory_calls,
                           'factory_seconds': collector.factory_seconds,
                           'binding_batches': collector.bindings.restores if collector.bindings else 0,
                           'binding_hits': collector.bindings.hits if collector.bindings else 0,
                           'discovery_cache': None if _discovery_cache is None else _discovery_cache.stats()})

  manifest = getattr(_discovery_cache, 'native_manifest', None) if cache_hit else None
  if manifest is not None:
    from ._schema_bridge import bind_manifest_registrations

    registrations, count = manifest
    error = None
    try:
      with build_frontier('native-manifest-bind', validate=False, requests=count):
        bind_manifest_registrations(registrations)
    except Exception as caught:
      error = caught
    if prepare_exchange is not None:
      for failure in prepare_exchange('compile.bind-manifest', None if error is None else str(error)):
        if failure is not None:
          raise RuntimeError(f'native manifest registration failed: {failure}') from error
    elif error is not None:
      raise error
    if session is not None:
      session.manifest_implementation = _discovery_cache.cache.runtime_installation[2]
    result = PrecompileResult(count, count, 0, time.perf_counter()-discovery_started)
  elif prepare_exchange is not None:
    result = _prepare_distributed(collector.requests, prepare_rank, prepare_exchange,
                                  parallelism, int(torch.get_num_threads()))
  elif session is not None:
    result, _ = session.run_tasks([
        ("native-ready", lambda: compile_batch(collector.requests, parallelism=parallelism)),
        ("bridges-ready", compile_pending_torch_bridges),
    ])
  else:
    result = compile_batch(collector.requests, parallelism=parallelism)
  if manifest is None and prepare_exchange is None:
    compile_pending_torch_bridges()
  if manifest is None:
    from ._schema_bridge import use_prepared_source_operators
    use_prepared_source_operators(collector.requests)
  if _discovery_cache is not None and not cache_hit:
    with build_frontier("discovery-cache-publication", validate=False):
      _discovery_cache.save(collector, captured_graph)
  graph_result=dict(graph=captured_graph,
      planning_graph=getattr(_discovery_cache,'planning_graph',None),
      _graph_loader=getattr(_discovery_cache,'graph_loader',None),
      _planning_graph_loader=getattr(_discovery_cache,'planning_graph_loader',None))
  for kernel in collector.graph_kernels.values():
    kernel._graph_artifact_prepared = True
  return replace(result, _artifact_requests=collector.requests, **graph_result)


__all__ = [
    "CompileRequest",
    "CompileRequestCollector",
    "PrecompileResult",
    "collect_compile_requests",
    "compile_batch",
  "is_precompiling",
  "is_discovering_graph_artifacts",
    "precompile",
]
