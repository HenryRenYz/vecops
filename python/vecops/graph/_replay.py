# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Torch lowering for the single GraphCapture IR and native CPU interpreter.

Only capture/lowering and the submission boundary run Python. The executable
contains dispatcher operators, never a callback to a model or Python kernel.
"""
from __future__ import annotations

import contextlib
import hashlib
import os
import re
import threading
import weakref
from dataclasses import dataclass, replace
from functools import cache
from typing import Any

from ._torch_effects import EFFECTS_VERSION, deterministic_empty_fill, effects
from .ir import AccessKind

_loader_lock = threading.Lock()
_executor_class = None
_executor_namespace = None
_alias_check_marker = object()


def serialize_graph(graph):
  # Graph's textual printer writes an empty assignment for a zero-return op;
  # IRParser expects the same instruction without the empty left-hand side.
  return re.sub(r'^( +) = ', r'\1', str(graph), flags=re.MULTILINE)


def _load_executor():
  global _executor_class, _executor_namespace
  with _loader_lock:
    if _executor_class is not None:
      return _executor_class
    import torch

    library, namespace = _executor_artifact(torch)
    torch.ops.load_library(str(library))
    _executor_class = getattr(getattr(torch.classes, namespace), 'Executor')
    _executor_namespace = namespace
    return _executor_class


@dataclass(frozen=True)
class ExecutorImage:
  """Address-free CPU program shared by concrete and symbolic frontends."""
  ir: str
  axes: tuple = ()
  elides_empty: bool = False

  def bind(self, examples, *, progress=(0, 0, 0, 0), fixed=(), plans=(), handles=()):
    if any(name in self.ir for name in ('prim::PythonOp', 'prim::CallFunction', 'prim::CallMethod')):
      raise ValueError('lowered graph contains an indirect or Python call')
    return _load_executor()(self.ir, examples, *progress, sorted(fixed), self.elides_empty,
                            self.axes, plans, handles)


def _executor_artifact(torch):
  """Locate the shared Torch runtime and its registered executor namespace."""
  from vecops import _C
  from vecops._compiler import require_native_build_api
  from vecops._torch_bridge_build import runtime_artifact

  require_native_build_api()
  if artifact := runtime_artifact(torch, build=not _C._artifact_read_only()):
    return artifact[:2]
  raise ImportError("cache-only execution requires the prepared Torch graph replay executor")


@cache
def _forbidden_replay_dispatch_mask():
  import torch
  mask = 0
  for name in ('PythonDispatcher', 'PreDispatch', 'Functionalize',
               'FuncTorchDynamicLayerFrontMode', 'FuncTorchDynamicLayerBackMode',
               'FuncTorchBatched', 'FuncTorchVmapMode', 'FuncTorchGradWrapper'):
    mask |= torch._C.DispatchKeySet(getattr(torch._C.DispatchKey, name)).raw_repr()
  return mask


def _check_context():
  import torch
  from torch.utils._python_dispatch import _get_current_dispatch_mode
  if _get_current_dispatch_mode() is not None:
    raise RuntimeError('graph replay does not support an active TorchDispatchMode')
  if torch.overrides._get_current_function_mode() is not None:
    raise RuntimeError('graph replay does not support an active TorchFunctionMode')
  if torch.is_autocast_enabled('cpu'):
    raise RuntimeError('graph replay does not support CPU autocast contexts')
  included = torch._C._dispatch_tls_local_include_set().raw_repr()
  if included & _forbidden_replay_dispatch_mask():
    raise RuntimeError('graph replay rejects Python/functional/pre-dispatch transformation contexts')
  if torch.compiler.is_compiling():
    raise RuntimeError('graph replay cannot be captured by torch.compile')


def _check_tensor(value):
  import torch
  if type(value) not in (torch.Tensor, torch.nn.Parameter):
    raise TypeError('graph replay rejects Tensor subclasses, FakeTensors and tensor modes')
  if value.device.type != 'cpu' or value.layout != torch.strided:
    raise ValueError('graph replay supports only dense-strided CPU tensors')
  if value.is_quantized or value.is_nested or value.is_conj() or value.is_neg():
    raise ValueError('graph replay does not support quantized, nested or lazy conjugate/negative tensors')
  if any(name is not None for name in getattr(value, 'names', ())):
    raise ValueError('graph replay does not support named tensors')


@contextlib.contextmanager
def _reject_tensor_data_escapes():
  import torch
  from torch.overrides import TorchFunctionMode
  forbidden = (torch.Tensor.numpy, torch.Tensor.tolist, torch.Tensor.item, torch.Tensor.__array__,
               torch.Tensor.storage, torch.Tensor.untyped_storage, torch.Tensor.data_ptr,
               torch.Tensor._typed_storage, torch._C._is_alias_of)

  class Guard(TorchFunctionMode):
    def __torch_function__(self, function, types, args=(), kwargs=None):
      if function in forbidden:
        raise ValueError('unsupported tensor data escape from the captured program: ' + function.__name__)
      return function(*args, **(kwargs or {}))
  # This private C helper bypasses TorchFunctionMode. Detect this one explicit
  # unsupported storage-identity escape; do not attempt a general Python sandbox.
  import sys
  from vecops import _C
  previous=sys.getprofile()
  alias_probe = torch._C._is_alias_of
  nested_check = (type(previous) is tuple and len(previous) == 2
                  and previous[0] is _alias_check_marker and previous[1] is alias_probe)
  if previous is not None and not nested_check and not callable(previous):
    raise RuntimeError('capture with an active C profiler is unsupported; capture first, then profile replay')
  def profile(frame,event,argument):
    if event=='c_call' and argument is alias_probe:
      raise ValueError('unsupported tensor data escape: storage identity observation')
    if previous is not None:previous(frame,event,argument)
  with Guard():
    if nested_check:
      yield
      return
    if previous is None:
      state = (_alias_check_marker, alias_probe)
      _C._install_graph_alias_check(state)
      # CPython may decline native installation, for example through an audit
      # hook. Use the checked Python entry point if our profile is absent.
      if sys.getprofile() is not state:
        sys.setprofile(profile)
    else:
      # Forward events to the caller's Python profiler.
      sys.setprofile(profile)
    try:
      yield
    finally:
      sys.setprofile(previous)


@dataclass
class _StorageOrigin:
  weak: Any
  begin: int
  end: int


@dataclass(frozen=True, slots=True)
class _Ref:
  id: str

  def __repr__(self):
    # Preserve the recipe fingerprint's spelling without a recursion guard
    # on every reference in a large tape. IDs are plain strings.
    return f'{type(self).__qualname__}(id={self.id!r})'


@dataclass(frozen=True, slots=True)
class _Instruction:
  event_id: str
  function: Any
  arguments: tuple[Any, ...]
  result: Any
  matmul_precision: str


# CPU ATen contractions whose FP32 implementation reads Torch's process policy.
_ATEN_FP32_CONTRACTIONS = frozenset({
    'aten::mm', 'aten::bmm', 'aten::addmm', 'aten::baddbmm', 'aten::addbmm',
    'aten::_addmm_activation', 'aten::matmul', 'aten::linear', 'aten::einsum',
})


@cache
def _forbidden_capture_tags():
  import torch
  return frozenset(getattr(torch.Tag, name) for name in
      ('dynamic_output_shape', 'data_dependent_output', 'inplace_view') if hasattr(torch.Tag, name))


class _Tape:
  def __init__(self, capture, args, kwargs, *, metadata_only=False):
    self.metadata_only = metadata_only
    from torch.utils._pytree import tree_flatten
    self.capture = weakref.proxy(capture)
    self.instructions = []
    self.tensors = {}
    self.produced = set()
    self.produced_storage_origins = {}
    self._origin_sweep_at = 256
    # Historical spans need their own receipt. The live-token table above is
    # pruned/replaced as eager allocations die; its newer entry cannot certify
    # the identity of an older graph storage that reused the same token.
    self.produced_storage_receipts = {}
    self.tensor_spans = {}
    self.input_leaves, self.input_spec = tree_flatten((args, kwargs))
    self._operands = {}
    self.input_refs = self.encode(self.input_leaves)
    self.output_leaves = None
    self.output_spec = None
    self.module_owner = None
    self.native_operators = {}
    self.storage_bindings = {}
    self.cache_trace_values = None

  def reference(self, value, identity, *, produced=False):
    """A metadata capture ID denotes one immutable view, including aliases."""
    from torch._subclasses.fake_tensor import FakeTensor
    if type(value) is not FakeTensor or not getattr(self, 'metadata_only', False):
      return self._bind_operand(value, identity, produced)
    if not produced and (known := self._operands.get(identity)) is not None:
      return known
    ref = self._bind_operand(value, identity, produced)
    self._operands[identity] = ref
    return ref

  def _bind_operand(self, value, identity, produced):
    import torch
    from torch._subclasses.fake_tensor import FakeTensor, is_fake
    fake = type(value) is FakeTensor or (type(value) not in (torch.Tensor, torch.nn.Parameter) and is_fake(value))
    if not (getattr(self, 'metadata_only', False) and fake):
      with torch._C.DisableTorchFunction():
        _check_tensor(value)
    # Keep only byte metadata for produced values, never their Tensor owners.
    # This also records derived aliases after their eager objects have died.
    if fake and getattr(self, 'metadata_only', False):
      # Capture ids distinguish aliases and are never recycled. FakeTensor
      # storage is a synthetic address space, not a real data pointer.
      if identity not in self.tensor_spans:
        with torch._C.DisableTorchFunction():
          metadata = self.capture.tensors[identity].metadata
          start = (value.untyped_storage()._cdata << 64) + metadata.storage_offset * metadata.element_size
          self.tensor_spans[identity] = start, start + _tensor_byte_span(metadata)
    else:
      with torch._C.DisableTorchFunction():
        start = ((value.untyped_storage()._cdata << 64) + value.storage_offset()*value.element_size()
                 if fake else value.data_ptr())
        extent = 0 if not value.numel() else 1 + sum(
            (size - 1) * stride for size, stride in zip(value.shape, value.stride()))
        self.tensor_spans[identity] = (start, start + extent * value.element_size())
    if produced:
      self.produced.add(identity)
      if self.cache_trace_values is not None:
        self.cache_trace_values[identity] = value
    elif identity not in self.produced:
      if identity not in self.tensors:
        # Native source callbacks can record directly from Python, outside
        # TorchDispatchMode's automatic TorchFunction exclusion. This is
        # recorder-owned alias metadata, not an application data escape.
        with torch._C.DisableTorchFunction():
          storage = value.untyped_storage()
          token = storage._cdata
          low = token << 64 if fake else storage.data_ptr()
          high = low + storage.nbytes()
        if fake:
          # Synthetic spans occupy disjoint 64-bit ranges keyed by
          # StorageImpl. Only the same live token can intersect this span.
          origin = self.produced_storage_origins.get(token)
          origins = () if origin is None else ((token, origin),)
        else:
          # Different real StorageImpl objects may overlap the same bytes.
          origins = tuple(self.produced_storage_origins.items())
        for key, origin in origins:
          if origin.weak.expired():
            del self.produced_storage_origins[key]
          elif high > origin.begin and low < origin.end:
            raise ValueError('unrecorded storage alias of a produced tensor; do not disable dispatcher recording')
      # Only inputs and values entering from outside the dispatcher program
      # need a strong storage owner. Produced temporaries follow eager life:
      # GraphCapture's weakrefs/live-storage counters prevent identity reuse.
      self.tensors[identity] = value
    return _Ref(identity)

  def encode(self, value, *, produced=False):
    import torch
    if value is None or type(value) in (int, float, bool, str):
      return value
    if isinstance(value, torch.Tensor):
      return self.reference(value, self.capture.tensor_id(value), produced=produced)
    if isinstance(value, torch.Generator):
      raise ValueError('explicit Generator objects are unsupported; use the default CPU generator')
    if isinstance(value, tuple):
      return tuple(self.encode(x, produced=produced) for x in value)
    if isinstance(value, list):
      return [self.encode(x, produced=produced) for x in value]
    if isinstance(value, dict):
      if not all(isinstance(x, str) for x in value):
        raise TypeError('graph replay dictionary keys must be strings')
      return {k: self.encode(v, produced=produced) for k, v in value.items()}
    if isinstance(
        value, (torch.dtype, torch.device, torch.layout, torch.memory_format)):
      return value
    raise TypeError(f'unsupported graph replay value type {type(value).__name__}')

  @staticmethod
  def validate_operator(function, args, kwargs):
    import torch
    schema = function._schema
    if torch.is_autocast_enabled('cpu'):
      raise ValueError('graph capture does not support CPU autocast contexts')
    static_integer_index = schema.name in {'aten::index', 'aten::_unsafe_index'} and len(args) > 1 and all(
        x is None or isinstance(x, torch.Tensor) and x.dtype in (torch.int32, torch.int64)
        for x in args[1])
    inference_detach = schema.name == 'aten::detach_' and args and not args[0].requires_grad
    tagged = not _forbidden_capture_tags().isdisjoint(function.tags)
    if (tagged and not static_integer_index and not inference_detach) or schema.name in {
        'aten::resize_', 'aten::resize_as_', 'aten::set_', 'aten::record_stream', 'aten::_local_scalar_dense'}:
      raise ValueError(f'unsupported data-dependent, metadata-mutating or asynchronous operator: {schema}')
    # Seeded ATen CPU random ops are intentionally allowed: the native kernel
    # advances the ordinary default Generator. encode rejects explicit ones.

  def record(self, function, args, kwargs, result, event):
    from ._torch_effects import effects
    from .torch import tensor_leaves
    values = effects(function._schema).bind(self.encode(args), self.encode(kwargs), result, self.encode)
    self.emit(function, values, result, event, tensor_leaves(result))

  def emit(self, function, values, result, event, outputs):
    import torch
    schema = function._schema
    precision = ''
    if schema.name in _ATEN_FP32_CONTRACTIONS and isinstance(result, torch.Tensor) and result.dtype == torch.float32:
      precision = torch.get_float32_matmul_precision()
    output = (self.reference(result, event.outputs[0], produced=True)
              if isinstance(result, torch.Tensor) else self.encode(result, produced=True))
    slots = self.capture._effect_slots
    if slots is not None and schema.name.startswith('aten::') and type(output) is _Ref:
      instruction = slots.instruction(event.id, function, values, output, precision)
    else:
      instruction = _Instruction(event.id, function, values, output, precision)
    self.instructions.append(instruction)
    # Weak StorageImpl references distinguish a live hidden alias from allocator
    # address reuse without retaining intermediate Tensor payloads. In particular
    # An explicitly hidden alias can outlive its original Tensor object.
    from torch.multiprocessing.reductions import StorageWeakRef
    for tensor, identity in zip(outputs, event.outputs):
      storage = self.capture.storages[self.capture.tensors[identity].storage_id]
      if storage.allocation_event == event.id:
        physical = tensor.untyped_storage()
        from torch._subclasses.fake_tensor import FakeTensor, is_fake
        begin = physical._cdata << 64 if type(tensor) is FakeTensor or is_fake(tensor) else physical.data_ptr()
        receipt = _StorageOrigin(StorageWeakRef(physical), begin, begin + physical.nbytes())
        self.produced_storage_origins[physical._cdata] = receipt
        self.produced_storage_receipts[storage.id] = receipt
        if len(self.produced_storage_origins) > self._origin_sweep_at:
          # Lookup of fake storage no longer sweeps unrelated tokens. Prune
          # opportunistically, allowing the interval between sweeps to grow
          # with the live set so long captures do not scan it quadratically.
          self.produced_storage_origins = {
              key: origin for key, origin in self.produced_storage_origins.items()
              if not origin.weak.expired()}
          self._origin_sweep_at = max(256, 2 * len(self.produced_storage_origins))



def capture_torch(capture, function, args, kwargs, *, preserve_rng_state):
  """Execute once to record the same IR and an optional executable payload."""
  import torch
  import vecops
  from .._build_session import build_frontier
  from .torch import record_torch, register_inputs, register_module_state, mark_graph_outputs, tensor_leaves
  if (capture.events or capture._finished or capture._active_token is not None
      or getattr(capture, '_torch_replay_failed', False)):
    raise RuntimeError('executable capture requires a fresh inactive GraphCapture')
  _check_context()
  if vecops.is_precompiling():
    raise RuntimeError('executable capture requires actual eager kernels, not precompile collection')
  if not isinstance(preserve_rng_state, bool):
    raise TypeError('preserve_rng_state must be bool')
  # Capture may fork the default RNG and temporarily change Torch's global
  # math policy. Use the same native gate as replay, including direct C++
  # submissions. Metadata-only/precompile GraphCapture never enters this path.
  _load_executor()
  lease = getattr(getattr(torch.classes, _executor_namespace), 'CaptureLease')()
  try:
    with build_frontier('graph-capture', validate=False, name=capture.name), capture:
      register_inputs(capture, (args, kwargs))
      tape = _Tape(capture, args, kwargs)
      owner = function if hasattr(function, 'named_parameters') else getattr(function, '__self__', None)
      if owner is not None and hasattr(owner, 'named_parameters'):
        register_module_state(capture, owner)
        tape.module_owner = owner
      capture._torch_replay_tape = tape
      # A real capture executes once and may mutate inputs/state. By default
      # only the CPU RNG state is restored, including when capture raises.
      rng = torch.random.fork_rng(devices=[], enabled=preserve_rng_state)
      with rng, torch.inference_mode(), record_torch(capture), _reject_tensor_data_escapes():
        result = function(*args, **kwargs)
      from .torch import register_tensor
      for tensor in tensor_leaves(result):
        try:
          capture.tensor_id(tensor)
        except KeyError:
          register_tensor(capture, tensor, kind='external', external=True)
      mark_graph_outputs(capture, result)
      from torch.utils._pytree import tree_flatten
      leaves, tape.output_spec = tree_flatten(result)
      tape.output_leaves = tape.encode(leaves)
      # Freeze each TensorImpl/storage handle, not its contents. In-place
      # updates remain visible, while replacing a parameter's .data
      # cannot redirect this graph to another allocation.
      tape.storage_bindings = {key:tensor.detach() for key,tensor in tape.tensors.items()}
    capture._torch_execution_graph = capture.finish()
    return result
  except BaseException:
    tape = getattr(capture, '_torch_replay_tape', None)
    capture._torch_replay_tape = None
    capture._torch_replay_failed = True
    raise
  finally:
    # Do not rely on traceback/cyclic-GC lifetime to release this global gate.
    lease.release()


def _is_identity_tensor_instruction(instruction):
  return (instruction.function._schema.name in {'aten::to', 'aten::contiguous'}
          and isinstance(instruction.result, _Ref) and bool(instruction.arguments)
          and isinstance(instruction.arguments[0], _Ref)
          and instruction.result.id == instruction.arguments[0].id)


def _qualified(function):
  schema = function._schema
  return schema.name + ('.' + schema.overload_name if schema.overload_name else '')


def _native_owners(functions, explicit):
  """Require actual C++ registration evidence, not just an op namespace."""
  import torch
  from vecops import _schema_bridge
  owners = list(explicit.values())
  registrations = _schema_bridge._registrations
  checked=set()
  for function in dict.fromkeys(functions):
    name = _qualified(function);schema = function._schema
    key=(name,str(schema))
    if key in checked:continue
    checked.add(key)
    table = torch._C._dispatch_dump_table(name)
    cpu = next((line for line in table.splitlines() if line.startswith('CPU:')), '')
    if not cpu or not any(suffix in cpu for suffix in ('.cpp:', '.cc:', '.cxx:')):
      raise ValueError(f'operator has no proven C++ CPU implementation: {name}: {cpu}')
    if schema.name.startswith('aten::'):
      if not any(marker in cpu for marker in ('/aten/', '/ATen/', '\\aten\\', '\\ATen\\')):
        raise ValueError(f'ATen CPU registration is not a packaged native kernel: {name}: {cpu}')
      continue
    key = tuple(schema.name.split('::', 1))
    registration = registrations.get(key)
    if registration is not None and registration.materialized:
      owners.append(registration)
    elif name not in explicit:
      raise ValueError(f'custom operator requires an explicit native registration owner: {name}')
  return owners


def _tensor_byte_span(metadata):
  if 0 in metadata.shape:
    return 0
  return (1 + sum((size - 1) * stride for size, stride in
                  zip(metadata.shape, metadata.strides, strict=True))) * metadata.element_size


def _resolve_action_effects(records, action_ordinals, phases, execution, placement, boxed,
                            *, graph_name=None, instructions=(), cohort_alias_agreement=False):
  """Resolve inter-effect dependencies and requested intra-effect alias receipts."""
  from ..memory._physical import ranges_overlap
  from ._physical import action_range_conflicts, disjoint_strided_runs, range_relation

  def bound_ranges(arguments):
    locations = []
    for index,(ref,flag) in enumerate(arguments):
      if not flag or ref is None:
        continue
      if not isinstance(ref,_Ref) or flag not in (1,2,3):
        raise ValueError('unsupported resident graph action operand effect')
      tensor = execution.tensors[ref.id]
      metadata = tensor.metadata
      span = _tensor_byte_span(metadata)
      if not span:
        continue
      origin = metadata.storage_offset*metadata.element_size
      logical = tensor.storage_id,origin,origin+span
      locations.append((index,logical,placement(ref,span),flag))
    return locations

  ranges, waits, alias_bindings = {}, {}, []
  for ordinal,_,lease,arguments in records:
    locations=bound_ranges(arguments)
    ranges[ordinal] = locations
    waits[ordinal] = set(getattr(lease,'graph_action_after',()))
    bind_aliases = (getattr(lease,'bind_local_graph_action_aliases',None)
                    if cohort_alias_agreement else None)
    if bind_aliases is None:
      bind_aliases = getattr(lease,'bind_graph_action_aliases',None)
    if bind_aliases is not None:
      aliases=[]
      for index,(left,a,x,m) in enumerate(locations):
        for right,b,y,n in locations[index+1:]:
          if not (m|n)&2:
            continue
          relation=range_relation(x,y)
          if relation=='overlap' and disjoint_strided_runs(
              x,execution.tensors[arguments[left][0].id].metadata,
              y,execution.tensors[arguments[right][0].id].metadata):
            relation='disjoint'
          if relation=='unknown' and ranges_overlap((a,),(b,)):
            # A logical overlap proves a hazard, but distinct offsets may
            # still be repeated mappings of the same external backing.
            relation='exact' if a==b else 'overlap'
          aliases.append((left,right,relation))
      alias_bindings.append((bind_aliases,tuple(aliases)))
  boxed_ranges={ordinal:bound_ranges(arguments) for ordinal,arguments in boxed.items()
                if ordinal not in ranges}
  if action_ordinals-ranges.keys():
    raise ValueError('resident action is not an out-style executable effect')

  def overlap_message(submit,await_,effect,locations):
    arguments={ordinal:operands for ordinal,_,_,operands in records}
    access_names=('unused','read','write','read-write')

    def site(ordinal):
      name=_qualified(instructions[ordinal].function) if instructions else 'unrecorded'
      return f'{ordinal}:{name}'

    def operand(ordinal,row):
      index,logical,physical,access=row
      ref=arguments.get(ordinal,boxed.get(ordinal,()))[index][0]
      metadata=execution.tensors[ref.id].metadata
      return (f'ref={ref.id} logical={logical!r} access={access_names[access]} '
              f'shape={metadata.shape!r} strides={metadata.strides!r} physical={physical!r}')

    for incoming in ranges[submit]:
      _,a,x,m=incoming
      for other in locations:
        _,b,y,n=other
        if not (m|n)&2:
          continue
        if ranges_overlap((a,),(b,)):
          reason='logical-overlap'
        elif x is None or y is None:
          reason='unproved-physical-range'
        elif ranges_overlap(x,y):
          reason='physical-overlap'
        else:
          continue
        return (f'resident graph uses a submitted communication range before its await '
                f'(graph={graph_name!r}, submit={site(submit)}, await={site(await_)}, effect={site(effect)}, '
                f'reason={reason}, submitted=[{operand(submit,incoming)}], interfering=[{operand(effect,other)}])')
    raise AssertionError('missing conflicting resident effect range')

  submissions = {token for phase, token in phases.values() if phase == 'await'}
  hazards = action_range_conflicts({**ranges, **boxed_ranges}, action_ordinals | submissions)
  for action in action_ordinals:
    for other in hazards[action] & ranges.keys():
      waits[max(action,other)].add(min(action,other))
  conflicts = []
  for ordinal,(phase,token) in phases.items():
    if phase=='await':
      # The retained ranges may not conflict with work submitted before await.
      intervening = min((site for site in hazards[token] if token < site < ordinal), default=None)
      if intervening is not None and len(conflicts) < 8:
        locations = ranges.get(intervening, boxed_ranges.get(intervening))
        conflicts.append(overlap_message(token,ordinal,intervening,locations))
      waits[ordinal].add(token)
  if conflicts:
    raise ValueError('\n'.join(conflicts))

  for ordinal,predecessors in waits.items():
    if any(dependency not in ranges or dependency>=ordinal for dependency in predecessors):
      raise ValueError('resident graph effect has an unknown or late predecessor')
  return {key:sorted(dependencies) for key,dependencies in waits.items()},alias_bindings


def _fresh_action_storage(tape, execution, bound, rewritten):
  """Identify replay-allocated CPU storages and their proven view descendants."""

  # These view-like operators can allocate or use Tensor data to pick an
  # offset. Do not infer their replay provenance from capture aliases.
  fresh = {}
  for ordinal, instruction in enumerate(tape.instructions):
    if ordinal in rewritten:
      continue
    schema = instruction.function._schema
    output = instruction.result
    contract = effects(schema)
    if contract.factory:
      if not isinstance(output, _Ref) or output.id in bound:
        continue
      tensor = execution.tensors[output.id]
      storage = execution.storages[tensor.storage_id]
      if (tensor.metadata.device == 'cpu' and tensor.metadata.layout == 'torch.strided'
          and storage.allocation_event == instruction.event_id
          and not storage.external and not storage.persistent):
        fresh[output.id] = tensor.storage_id
      continue
    if not contract.view or not instruction.arguments:
      continue
    operand = instruction.arguments[0]
    if not isinstance(operand, _Ref) or operand.id not in fresh:
      continue
    origin = fresh[operand.id]
    outputs = output if isinstance(output, (list, tuple)) else (output,)
    for ref in outputs:
      if (isinstance(ref, _Ref) and ref.id not in bound
          and execution.tensors[ref.id].storage_id == origin):
        fresh[ref.id] = origin
  return fresh


def _boxed_action_accesses(tape, captured, phases, rewrites, aliases, replacements, prepared):
  """Classify payload accesses and bind no-copy views while a token is live."""
  import torch
  reshape_views = {torch.ops.aten.reshape.default:torch.ops.aten.view.default,
                   torch.ops.aten.reshape_as.default:torch.ops.aten.view_as.default}
  contiguous = torch.ops.aten.contiguous.default
  contiguous_format = contiguous._schema.arguments[1].default_value

  @cache
  def producers():
    return {instruction.event_id:ordinal for ordinal,instruction in enumerate(tape.instructions)}

  def no_copy_view(ordinal,instruction):
    if prepared.get(ordinal) is not None or ordinal in rewrites:
      return None
    function=instruction.function
    if function not in reshape_views:
      return None
    source, output = instruction.arguments[0], instruction.result
    if not isinstance(source,_Ref) or not isinstance(output,_Ref) or source.id in replacements:
      return None
    a,b = captured.tensors[source.id],captured.tensors[output.id]
    if a.storage_id!=b.storage_id:
      return None
    definition = producers().get(a.producer_event)
    if (definition is None or definition>=ordinal or definition in rewrites
        or prepared.get(definition) is not None):
      return None
    producer = tape.instructions[definition]
    # A boxed contiguous-format result has a replay-time stride guarantee
    # even though its backing address does not yet exist. A captured alias
    # alone would not prove this for an arbitrary boxed producer.
    if (producer.function is contiguous and producer.result==source
        and producer.arguments[0]!=source and producer.arguments[1]==contiguous_format):
      return reshape_views[function]
    return None

  def refs(argument):
    if isinstance(argument,_Ref):
      yield argument
    elif isinstance(argument,(tuple,list)):
      for item in argument:
        yield from refs(item)
    elif isinstance(argument,dict):
      for item in argument.values():
        yield from refs(item)

  active={ordinal for end,(phase,start) in phases.items() if phase=='await'
          for ordinal in range(start+1,end)}-aliases
  result, views = {}, {}
  accesses = {AccessKind.read: 1, AccessKind.write: 2, AccessKind.read_write: 3}
  for ordinal in sorted(active):
    instruction=tape.instructions[ordinal]
    schema=instruction.function._schema
    if view:=no_copy_view(ordinal,instruction):
      views[ordinal]=view
      continue
    arguments=rewrites.get(ordinal,instruction.arguments)
    result[ordinal]=[(ref,accesses[mode])
                     for item,mode in zip(arguments,effects(schema).arguments)
                     if mode in accesses for ref in refs(item)]
  return result,views


def _action_view_sources(instructions, execution, prepared, rewrites, boxed_views):
  """Trace bounded metadata-only views to their immediate byte origins."""
  tensors = execution.tensors
  result = {}
  for ordinal, instruction in enumerate(instructions):
    function = boxed_views.get(ordinal, instruction.function)
    if (not effects(function._schema).view or ordinal in rewrites
        or prepared.get(ordinal) is not None or not instruction.arguments):
      continue
    source = instruction.arguments[0]
    if not isinstance(source, _Ref):
      continue
    parent = tensors[source.id]
    parent_offset = parent.metadata.storage_offset * parent.metadata.element_size
    parent_span = _tensor_byte_span(parent.metadata)
    outputs = instruction.result
    if not isinstance(outputs, (list, tuple)):
      outputs = (outputs,)
    for output in outputs:
      if not isinstance(output, _Ref) or output.id == source.id:
        continue
      child = tensors[output.id]
      if child.storage_id != parent.storage_id:
        continue
      offset = child.metadata.storage_offset * child.metadata.element_size - parent_offset
      if 0 <= offset and offset + _tensor_byte_span(child.metadata) <= parent_span:
        result[output.id] = source.id, offset
  return result


def _bind_action_effects(records, action_ordinals, phases):
  for ordinal,node,lease,_ in records:
    node.i_('vecops_effect_id',ordinal)
    if ordinal in action_ordinals:
      phase,token = phases.get(ordinal,(getattr(lease,'graph_action_phase','control'),
                                        getattr(lease,'graph_action_token',None)))
      node.s_('vecops_action_name',lease.graph_action_name)
      node.s_('vecops_action_phase',phase)
      if token is not None:
        node.i_('vecops_action_token',token)


def _action_recipe_receipt(records):
  return [[ordinal,[[ref.id if isinstance(ref,_Ref) else None,flag] for ref,flag in arguments]] for ordinal,_,_,arguments in records]


def _validate_action_recipe(packet, prepared, action_ordinals, phases, execution, placement, boxed,
                            *, cohort_alias_agreement=False):
  try:
    receipt=packet['effects']
    records=[(ordinal,None,prepared[ordinal][0],
              [(None if identity is None else _Ref(identity),flag) for identity,flag in arguments])
             for ordinal,arguments in receipt]
    if any(len(arguments)!=len(prepared[ordinal][1])
           or list(flag for _,flag in arguments)!=list(prepared[ordinal][1])
           for ordinal,_,_,arguments in records):
      return None
    waits,aliases=_resolve_action_effects(records,action_ordinals,phases,execution,placement,boxed,
                                        cohort_alias_agreement=cohort_alias_agreement)
    return (waits, aliases) if receipt == _action_recipe_receipt(records) else None
  except (AttributeError,KeyError,TypeError,ValueError):
    return None


def _program_action_spans(prepared,key,start_address,size,canonical_address,descriptor):
  from ._physical import host_action_ranges

  binding=prepared.program.bindings.get(key)
  if prepared.binding is None or binding is None or binding.slot is None or binding.external is not None:
    return None
  offset=start_address-canonical_address
  if offset<0 or offset+size>binding.size_bytes:
    return None
  if memory:=descriptor(prepared).get(binding.slot):
    return host_action_ranges(memory,binding.view_offset_bytes+offset,size)
  return None


def _prepare_action_pairs(tape, execution, preparation=None):
  from vecops import _schema_bridge
  pairs = _schema_bridge._replay_action_pairs
  if not pairs:
    return {}, {}
  pending, prepared, phases = {}, {}, {}
  matched = {}
  selected_tickets = {}
  def describe(ref):
    if not isinstance(ref,_Ref):
      raise ValueError('graph action requires a captured tensor argument')
    return execution.tensors[ref.id].metadata
  for ordinal,instruction in enumerate(tape.instructions):
    registration = pairs.get(instruction.function._schema.name)
    if registration is None:
      continue
    name,awaiting,provider,describe_window,candidate = registration
    if not awaiting:
      if not isinstance(instruction.result,_Ref):
        raise ValueError('graph action submit must publish one Tensor ticket')
      pending[instruction.result.id] = (name,ordinal,instruction.arguments)
      continue
    ticket = instruction.arguments[0]
    if not isinstance(ticket,_Ref) or ticket.id not in pending:
      raise ValueError('graph action await has no submitted capture ticket')
    actual,begin,arguments = pending.pop(ticket.id)
    if name != actual:
      raise ValueError('graph action await and submit belong to different protocols')
    matched[begin] = ordinal, ticket, arguments, instruction.arguments, provider, describe_window, candidate
  if pending:
    raise ValueError('graph action submit has no paired await')
  ordered = sorted(matched.items())
  candidates = {}
  if preparation is not None:
    with preparation.phase('action-candidates'):
      for begin,(ordinal,_ticket,arguments,wait,_provider,describe_window,probe) in ordered:
        if probe is None:
          continue
        options = {'window':tape.instructions[begin+1:ordinal]} if describe_window else {}
        candidate = probe(arguments, wait, describe, **options)
        candidates[begin] = candidate
    cohort = {begin: candidate for begin,candidate in candidates.items() if candidate.group is preparation.group}
    accepted = dict(zip(cohort, preparation.agree_actions(tuple(cohort.values())), strict=True))
  # Collective providers construct leases in launch order even when local awaits
  # appear in a different order.
  for begin,(ordinal,ticket,arguments,wait,provider,describe_window,_probe) in ordered:
    if begin in candidates:
      candidate = candidates[begin]
      pair = candidate.finish(accepted[begin] if begin in accepted else candidate.agree())
    else:
      options = {'window':tape.instructions[begin+1:ordinal]} if describe_window else {}
      pair = provider(arguments,wait,describe,describe_only=True,**options)
    if pair is None:
      continue
    submit,await_ = pair
    for stage in (submit,await_):
      if stage is None or not getattr(stage[0],'graph_action_name',None) or stage[3]:
        raise ValueError('resident action pair requires two named out-style native leases')
    prepared[begin],prepared[ordinal] = submit,await_
    phases[begin] = ('submit',begin)
    phases[ordinal] = ('await',begin)
    selected_tickets[ticket.id] = ordinal
  def check_ticket_uses(item, permitted=None):
    if isinstance(item,_Ref):
      if item.id in selected_tickets and item.id!=permitted:
        raise ValueError('resident publication ticket escaped its paired await')
    elif isinstance(item,(tuple,list)):
      for element in item:
        check_ticket_uses(element)
    elif isinstance(item,dict):
      for element in item.values():
        check_ticket_uses(element)

  if selected_tickets:
    for ordinal,instruction in enumerate(tape.instructions):
      for index,item in enumerate(instruction.arguments):
        permitted = (item.id if index==0 and isinstance(item,_Ref)
                     and selected_tickets.get(item.id)==ordinal else None)
        check_ticket_uses(item,permitted)
    check_ticket_uses(tape.output_leaves)
  return prepared,phases


def _replay_operands(arguments, paths):
  if paths is None:
    return arguments
  operands = []
  for path in paths:
    operand = arguments
    for component in path.split(':'):
      operand = operand[int(component)]
    operands.append(operand)
  return operands


class TorchGraphPlan:
  """Optimized graph policy and metadata-only kernel leases, without addresses.

  Requirements describe this exact rewritten graph. Binding may choose new
  physical placement but cannot rerun donation or change storage identities.
  Framework allocator demands are separate and require an explicit pool budget.
  """
  def __init__(self,capture,execution,pointwise,pointwise_inplace,donations,replacements,
               native_rewrites,prepared_cache,opaque_tensors,tensor_spans,
               static_factories,scratch_ids,pointwise_vector_token,options,
               bound_order,factory_ids,logical_recipe=None,graph_executables=None,preparation=None,
               scan_bodies=(), owners=()):
    self.scan_bodies = tuple(scan_bodies)
    self.native_owners = tuple(owners)
    from vecops.planner.compiler import (_replace_requirement, _restore_graph_requirements,
                                        requirements_from_graph, native_workspace_requirements)
    from vecops import _C, _schema_bridge
    self.capture,self.execution,self.options=capture,execution,dict(options)
    self._compiled=False
    self._communication_finalized=False
    self._communication_capacity_closed=False
    self.shared_sites=()
    self.mixed_producer_candidates=None
    self.mixed_producers=()
    self.shared_measurements={}
    self.shared_rewrites={}
    self._shared_layout_round=None
    self.pointwise,self.pointwise_inplace=dict(pointwise),dict(pointwise_inplace)
    self.donations,self.replacements=dict(donations),dict(replacements)
    self.native_rewrites,self.prepared_cache=dict(native_rewrites),dict(prepared_cache)
    self.opaque_tensors,self.tensor_spans=set(opaque_tensors),dict(tensor_spans)
    self.static_factories,self.scratch_ids=set(static_factories),set(scratch_ids)
    self.bound_order = tuple(bound_order)
    self.factory_ids = frozenset(factory_ids)
    self.pointwise_vector_token=pointwise_vector_token
    tape=capture._torch_replay_tape
    pair_plans,self.graph_action_phases=_prepare_action_pairs(tape,execution,preparation)
    self.prepared_cache.update(pair_plans)
    events={event.id:event.index for event in execution.events}
    self._owned_storages={execution.tensors[x].storage_id for x in scratch_ids}
    all_requirements = None
    cache_storage_facts = logical_recipe is not None and all(
        type(value.metadata.logical_bytes) is int for value in execution.tensors.values())
    if cache_storage_facts:
      # Availability of a logical recipe here means the current tape and
      # native ownership contracts have accepted this donation plan.
      all_requirements = _restore_graph_requirements(execution, logical_recipe.get('storage_facts'),
          owned_outputs=options['borrow_outputs'])
    if all_requirements is None:
      all_requirements = requirements_from_graph(execution, owned_outputs=options['borrow_outputs'])
      if cache_storage_facts:
        logical_recipe['storage_facts'] = [
            [req.id, req.read_bytes, req.write_bytes, req.external_role, req.read_only, req.retained]
            for req in all_requirements]
        capture._logical_recipe_hit = False
    by_id={requirement.id:requirement for requirement in all_requirements}
    self.scan_scratch = {}
    alternates = []
    for scan in scan_bodies:
      cyclic = {execution.tensors[ident].storage_id for ident in scan.final}
      for storage in sorted(cyclic & self._owned_storages):
        req = by_id[storage]
        if req.bytes == 0:
          continue
        alternate = f'scan:{scan.begin[1]}:{storage}'
        self.scan_scratch.setdefault(scan.begin[1], {})[storage] = alternate
        live = (scan.begin[1], scan.end[1] + 1)
        # The previous iteration's result stays live while its successor
        # is being written. Keep both banks distinct from body temporaries.
        by_id[storage] = _replace_requirement(req, lifetimes=(*req.lifetimes, live))
        alternates.append(_replace_requirement(req, id=alternate, lifetimes=(live,),
            boundary='internal', external_role=None, ownership='runtime_owned', retained=False))
    self._tensor_requirements=(tuple(by_id[key] for key in by_id if key in self._owned_storages)
                               + tuple(alternates))
    self._external_requirements=tuple(requirement for requirement in all_requirements
        if execution.storages[requirement.id].external or execution.storages[requirement.id].persistent)
    self.framework_requirements=tuple(requirement for requirement in all_requirements
        if requirement.id not in self._owned_storages
        and not execution.storages[requirement.id].external and not execution.storages[requirement.id].persistent)
    workspace=[]
    self._fixed_workspace={}
    lexical_scopes={event.id:event.scope for event in execution.events}
    communication_sites={}
    from vecops.distributed._shared_lowering import enabled as shared_page_lowering_enabled
    inspect_page_routes=bool(shared_page_lowering_enabled())
    self.shared_page_candidates={}
    for ordinal,original in enumerate(tape.instructions):
      pointwise_node=ordinal in pointwise
      if (not pointwise_node and ordinal in self.prepared_cache
          and self.prepared_cache[ordinal] is None):
        # Donation analysis has already inspected this dispatcher instruction.
        continue
      instruction=replace(original,arguments=native_rewrites[ordinal]) if ordinal in native_rewrites else original
      if pointwise_node:
        compiled,a,b,result,alpha=pointwise[ordinal]
        function,specs=compiled.explicit_torch_binding()
        instruction=replace(instruction,function=function,arguments=(a,b,result,alpha,*specs))
      def metadata(ref):
        if not isinstance(ref,_Ref):
          raise ValueError('native plan requires tensor metadata references')
        result=execution.tensors[ref.id].metadata
        return replace(result,shape=(1,),strides=(1,)) if pointwise_node and not result.shape else result
      if ordinal not in self.prepared_cache or pointwise_node:
        self.prepared_cache[ordinal]=_schema_bridge.prepare_replay_plan(instruction.function,
            instruction.arguments,metadata,describe_only=True,graph_executables=graph_executables)
      prepared=self.prepared_cache[ordinal]
      if prepared is None:
        continue
      lease=prepared[0]
      candidate=lease
      if (inspect_page_routes and ordinal in self.graph_action_phases and
          instruction.function._schema.name=='vecops_comm::wait_publication'):
        # Page routing needs a same-team kernel for its cold compatibility
        # proof. Keep it separate from the default paired replay actions.
        if alternate:=_schema_bridge.prepare_replay_plan(
            instruction.function,instruction.arguments,metadata,describe_only=True):
          candidate=alternate[0]
          self.shared_page_candidates[ordinal]=candidate
      if hasattr(candidate,'set_logical_site'):
        scope=lexical_scopes[instruction.event_id]
        key=candidate.capacity_provider_id,scope
        sequence=communication_sites.get(key,0)
        communication_sites[key]=sequence+1
        candidate.set_logical_site(capture.name,scope,sequence,instruction.function._schema.name)
      fixed_workspace = type(lease) is _C.PreparedKernelLease
      if not fixed_workspace and not hasattr(lease,'buffer_requirements'):
        raise ValueError('prepared native provider lacks an explicit workspace description')
      index=events[instruction.event_id]
      requirements=native_workspace_requirements(lease,prefix=f'kernel:{ordinal}',lifetime=(index,index+1))
      workspace.extend(requirements)
      if fixed_workspace:
        self._fixed_workspace[ordinal]=(lease,requirements)
    self._workspace_requirements=tuple(workspace)
    self.managed_requirements=self._tensor_requirements+self._workspace_requirements
    from vecops.distributed._resident import synchronous_publications
    self.synchronous_publications=synchronous_publications(tape.instructions,self.graph_action_phases)

  def own_cache_factories(self, storages):
    """Give fixed initializer destinations to the linked resource program.

    The caller has proved the cache does not escape the phase. Only static
    factories are transferable: no ATen-owned result, alias of external state,
    donated destination or communication buffer changes hands.
    """
    if not storages or deterministic_empty_fill() or self.scan_bodies:
      return ()
    from vecops.planner.compiler import _replace_requirement
    allowed = set(storages) - self.communication_storages() - self._owned_storages
    by_storage = {self.execution.tensors[x].storage_id: x for x in self.factory_ids
                  if x not in self.replacements and x in self.execution.tensors}
    moved = tuple(_replace_requirement(r, ownership='runtime_owned')
                  for r in self.framework_requirements
                  if r.id in allowed and r.id in by_storage and r.external_role == 'output'
                  and not (r.export_to or r.sharing_contract or r.independent_mapping))
    if not moved:
      return ()
    for req in moved:
      self.static_factories.add(by_storage[req.id])
      self.scratch_ids.add(by_storage[req.id])
      self._owned_storages.add(req.id)
    self.framework_requirements = tuple(r for r in self.framework_requirements
                                        if r.id not in self._owned_storages)
    self._tensor_requirements += moved
    self.managed_requirements = self._tensor_requirements + self._workspace_requirements
    return moved

  def memory_requirements(self,*,allowed_pools=(),consumers=()):
    from vecops.planner.compiler import _replace_requirement
    pools, agents = tuple(allowed_pools), tuple(consumers)
    return tuple(_replace_requirement(requirement,allowed_pools=pools,consumers=agents)
        for requirement in self._external_requirements+self.managed_requirements)

  def communication_providers(self):
    """Return cold transport leases in graph instruction order.

    Their opaque provider identities support model-wide deduplication. Provision
    is collective among each provider's members and requires stopped submissions.
    """
    return tuple(prepared[0] for _ordinal,prepared in sorted(self.prepared_cache.items())
                 if prepared is not None and hasattr(prepared[0],'provision_capacity'))

  def communication_storages(self):
    """Conservative storage closure of data that may outlive a replay call.

    Include both sides of a rewrite and all input/output aliases. Unknown
    transport effects retain the full graph rather than granting reuse.
    """
    from torch.utils._pytree import tree_flatten
    storages = set()
    instructions = self.capture._torch_replay_tape.instructions
    for ordinal, original in enumerate(instructions):
      item = self.prepared_cache.get(ordinal)
      if (ordinal not in self.graph_action_phases
          and not original.function._schema.name.startswith('vecops_comm::')
          and not (item and hasattr(item[0], 'provision_capacity'))):
        continue
      operands = (original.arguments, original.result, self.native_rewrites.get(ordinal))
      for ref in tree_flatten(operands)[0]:
        if not isinstance(ref, _Ref):
          continue
        key = ref.id
        while True:
          if key not in self.execution.tensors:
            return set(self.execution.storages)
          storages.add(self.execution.tensors[key].storage_id)
          if key not in self.replacements:
            break
          key = self.replacements[key].id
    return storages

  def collective_workspace_sites(self):
    """Logical graph sites and their cold transport workspace providers."""
    events = {event.id: event.index for event in self.execution.events}
    instructions = self.capture._torch_replay_tape.instructions
    for ordinal, item in sorted(self.prepared_cache.items()):
      if item is None:
        continue
      provider = getattr(item[0], 'collective_workspace_provider', None)
      if provider is not None:
        end = events[instructions[ordinal].event_id]
        yield ordinal, (end, end+1), provider

  def has_shared_page_site(self, ordinal):
    return any(site.candidate.ordinal == ordinal for site in self.shared_sites)

  def finalize_communication_contract(self):
    """Keep the closed cold routing contract through later metadata/VA binding.

    Call only after model-wide provisioning reports no growth. Compile will not
    reinterpret newly observable external pages or allocate another relay root.
    """
    if self._compiled:
      raise RuntimeError('communication contract must be closed before compilation')
    if not self._communication_capacity_closed:
      raise RuntimeError('communication contract requires a successful no-growth provision')
    self._communication_finalized=True

  def configure_communication_placements(self,prepared,*,memory_call=None,runtime=None,view=None,
                                         working_pools=None):
    """Choose transport routes before admission and return the storage IDs they reference."""
    runtime = getattr(runtime,'native',runtime) if runtime is not None else prepared.runtime
    return self._configure_communication(prepared.program.call_bindings, prepared.describe_planned_placement,
        memory_call, runtime, view or prepared.view, working_pools=working_pools,
        allocation_round=prepared.allocation_round)

  def configure_capacity_alternative(self,call_bindings,describe,*,memory_call,runtime,view,allocation_round,
                                     working_pools=None):
    self._configure_communication(call_bindings, describe, memory_call, runtime, view,
                                  reference=True, working_pools=working_pools, allocation_round=allocation_round)

  def _configure_communication(self,call_bindings,describe,memory_call,runtime,view,*,reference=False,
                               working_pools=None,allocation_round=0):
    if self._compiled:
      raise RuntimeError('communication placement must be finalized before graph compilation')
    self._communication_finalized=False
    self._communication_capacity_closed=False
    if memory_call is not None:
      self._agree_mixed_producers(True)
    bindings = call_bindings[memory_call] if memory_call is not None else {}
    tape=self.capture._torch_replay_tape
    referenced = set()
    shared_ordinals={site.candidate.ordinal for site in self.shared_sites}
    route_batches = {}
    for ordinal,item in sorted(self.prepared_cache.items()):
      if ordinal in shared_ordinals or item is None:
        continue
      planner = getattr(item[0], 'route_planner', None)
      if planner is None and not hasattr(item[0], 'configure_tensor_placements'):
        continue
      lease=item[0];original=tape.instructions[ordinal]
      arguments=self.native_rewrites.get(ordinal,original.arguments)
      endpoints={}
      for path in getattr(lease,'placement_paths',getattr(lease,'argument_paths',())):
        argument=arguments
        for index in path.split(':'):argument=argument[int(index)]
        if isinstance(argument,_Ref):
          identity=argument.id
          while identity in self.replacements:identity=self.replacements[identity].id
          argument=_Ref(identity)
          referenced.add(self.execution.tensors[identity].storage_id)
        if planner is None:
          endpoints[path]=_communication_placement(argument,self.execution,tape,describe,bindings,runtime,view)
      if planner is None:
        lease.configure_tensor_placements(endpoints)
      else:
        route_batches.setdefault(planner, []).append(lease)
    for planner, leases in route_batches.items():
      planner.configure_batch(leases)
    allocation_scope = tuple(view.allocatable_pools)
    if memory_call is not None and not self.shared_rewrites and self._shared_layout_round != allocation_round:
      from vecops.distributed._shared_lowering import enabled
      if enabled() or self.graph_action_phases:
        allowed = set(allocation_scope)
        candidates = allocation_scope if working_pools is None else tuple(
            pool for pool in working_pools if pool in allowed)
        self._select_shared_storage(call_bindings,describe,memory_call,bindings,runtime,view,candidates)
      if not reference or self.shared_rewrites:
        self._shared_layout_round=allocation_round
    return referenced

  def _agree_mixed_producers(self, allow_owned):
    if self.mixed_producer_candidates is not None:
      return
    self.mixed_producer_candidates=()
    if self.graph_action_phases:
      from vecops.distributed._shared_lowering import discover_mixed_producers
      eligible={req.id for req in self._tensor_requirements
                if allow_owned and req.boundary=='internal' and not req.retained}
      self.mixed_producer_candidates=discover_mixed_producers(self,eligible)

  def _select_shared_storage(self, call_bindings, describe, call, bindings, runtime, view, working_pools):
    from collections import Counter
    from vecops.distributed._shared_lowering import enabled, prepare, prepare_mixed_producers
    from vecops.memory import native
    tape=self.capture._torch_replay_tape
    counts=Counter(key for row in call_bindings.values() for key in row.values())
    original={req.id:req for req in self._tensor_requirements}
    eligible={name for name,req in original.items()
              if req.boundary=='internal' and not req.retained and counts[bindings.get(name,name)]==1}
    consumers=tuple(agent.id for agent in view.graph.agents
        if agent.id in view.executable_agents and 'host_load_store' in agent.capabilities)

    def placement(ref):
      identity=ref.id
      while identity in self.replacements:
        identity=self.replacements[identity].id
      try:
        return _communication_placement(_Ref(identity),self.execution,tape,describe,bindings,runtime,view)
      except (RuntimeError,ValueError,KeyError):
        return None

    def workspaces(ordinal,lease):
      result=[]
      for item in lease.buffer_requirements:
        key=f'kernel:{ordinal}/'+item['name']
        try:
          endpoint=describe(bindings.get(key,key))
        except (RuntimeError,ValueError,KeyError):
          return None
        if endpoint is None:
          return None
        result.append([item['name'],[(s.pool,s.size_bytes) for s in endpoint.segments]])
      return result

    if enabled():
      self.shared_sites,self.shared_measurements=prepare(self,placement,workspaces,eligible)
    events={event.id:event.index for event in self.execution.events}
    for site in self.shared_sites:
      ordinal=site.candidate.ordinal
      if ordinal in self.graph_action_phases:
        _, submit=self.graph_action_phases.pop(ordinal)
        self.graph_action_phases.pop(submit)
        self.prepared_cache.pop(ordinal)
        self.prepared_cache.pop(submit)
        self.synchronous_publications[ordinal]=submit
      rows=[original[storage] for storage in site.storages]
      begin=min(a for req in rows for a,_ in req.lifetimes)
      end=max(events[tape.instructions[site.last_reader].event_id]+1,
              *(b for req in rows for _,b in req.lifetimes))
      for storage in site.storages:
        req=original[storage]
        self.shared_rewrites[call,storage]=(replace(req,
            alignment=max(req.alignment,site.page), lifetimes=((begin,end),),
            allowed_pools=(site.pool,), consumers=consumers, independent_mapping=True,
            backing=native.BackingMode.shareable_remappable,
            read_bytes=sum(row.read_bytes for row in rows), write_bytes=sum(row.write_bytes for row in rows))
            if storage==site.owner else None)
    shared={storage for site in self.shared_sites for storage in site.storages}
    self.mixed_producers=prepare_mixed_producers(self,eligible-shared,working_pools)
    for site in self.mixed_producers:
      req=original[site.storage]
      end=max(events[tape.instructions[site.await_].event_id]+1,*(b for _,b in req.lifetimes))
      self.shared_rewrites[call,site.storage]=replace(req,
          alignment=max(req.alignment,site.page),lifetimes=((min(a for a,_ in req.lifetimes),end),),
          allowed_pools=site.pools,consumers=consumers,independent_mapping=True,
          backing=native.BackingMode.shareable_remappable)

  def framework_budget_recipe(self,pool,*,participant):
    """Describe pending capacity only; this does not place framework allocations."""
    from vecops.memory import native as m
    from vecops.planner.compiler import framework_budget_recipe
    return framework_budget_recipe(self.framework_requirements,pool,participant=participant,native_module=m)

  def bind_metadata(self,args,kwargs=None):
    """Bind real external VA views after planning, without numeric execution."""
    from ._metadata import bind_metadata
    bind_metadata(self.capture,args,kwargs)
    return self

  def compile(self,*,memory_program=None,memory_call=None,runtime=None,view=None,_preparation=None):
    if self._compiled:
      raise RuntimeError('a prepared graph plan binds once; prepare a fresh plan for another executable')
    # Metadata binding may rebase external storage. Preserve the optimized
    # internal graph while refreshing only those externally owned facts.
    original=self.capture._torch_execution_graph
    for identity,storage in original.storages.items():
      if (storage.external or storage.persistent) and identity in self.execution.storages:
        self.execution.storages[identity].bytes=storage.bytes
        for tensor_id in storage.tensors:
          if tensor_id in self.execution.tensors:
            self.execution.tensors[tensor_id].metadata=original.tensors[tensor_id].metadata
            if tensor_id in self.capture._torch_replay_tape.tensor_spans:
              self.tensor_spans[tensor_id]=self.capture._torch_replay_tape.tensor_spans[tensor_id]
    return compile_torch(self.capture,memory_program=memory_program,memory_call=memory_call,
        runtime=runtime,view=view,_lowered=self,_preparation=_preparation,**self.options)


def communication_providers(plans, providers=()):
  unique={provider.capacity_provider_id:provider for provider in providers}
  for plan in plans:
    for lease in plan.communication_providers():
      unique.setdefault(lease.capacity_provider_id,lease)
  return tuple(unique.values())


def provision_communication_capacity(plans,*,providers=(),allow_growth=True):
  """Collectively provision each distinct stopped transport provider once.

  Every participant must traverse the same provider order within its groups.
  All providers are visited even when an earlier one grew. The returned bool is
  collective per provider. With growth disabled, true requests a second,
  allocating pass after graph grants are withdrawn. A no-growth pass still
  closes the transport contract. This never allocates graph tensor backing.
  """
  plans=tuple(plans)
  changed=False
  for lease in communication_providers(plans,providers):
    grew=lease.provision_capacity(allow_growth=allow_growth)
    if type(grew) is not bool:
      raise TypeError('communication capacity provider must return bool')
    changed=grew or changed
  if not changed:
    for plan in plans:plan._communication_capacity_closed=True
  return changed


def _preparation_from_owners(native_operators):
  group = getattr(native_operators,'preparation_group',None)
  if group is None:
    return None
  from ._preparation import GraphPreparation
  return GraphPreparation(group,('standalone',))


def prepare_torch(capture,*,_preparation=None,**options):
  if _preparation is None:
    _preparation = _preparation_from_owners(options.get('native_operators'))
  return _lower_torch(capture, _preparation=_preparation, **options)


def compile_torch(capture, *, memory_program=None, runtime=None, view=None, memory_call=None,
                  native_operators=None, borrow_readonly_state=False,
                  native_pointwise=False, borrow_outputs=False, native_donation=False, _lowered=None,
                  _preparation=None):
  """Compile transactionally and release failed-attempt arena ownership.

  Inactive compiler/allocator frame locals are cleared on error, so retaining
  the exception does not retain temporary arenas. Error text and traceback
  file/line structure remain available; caller frames have not yet unwound.
  """
  if _preparation is None:
    _preparation = _preparation_from_owners(native_operators)
  tape = getattr(capture, '_torch_replay_tape', None)
  saved = None if tape is None else (dict(tape.tensors), dict(tape.storage_bindings))
  try:
    with contextlib.ExitStack() as rollback:
      if _lowered is None:
        _lowered = prepare_torch(capture, native_operators=native_operators,
            borrow_readonly_state=borrow_readonly_state, native_pointwise=native_pointwise,
            borrow_outputs=borrow_outputs, native_donation=native_donation, _preparation=_preparation)
      result = _bind_torch(capture, memory_program=memory_program, runtime=runtime,
          view=view, memory_call=memory_call, native_operators=native_operators,
          borrow_readonly_state=borrow_readonly_state, native_pointwise=native_pointwise,
          borrow_outputs=borrow_outputs, native_donation=native_donation, _lowered=_lowered,
          _preparation=_preparation, _rollback=rollback)
      rollback.pop_all()
      return result
  except BaseException as error:
    if saved is not None:
      tape.tensors, tape.storage_bindings = saved
    import traceback
    traceback.clear_frames(error.__traceback__)
    if hasattr(error, 'add_note'):
      error.add_note('Graph compile temporaries released; inactive compiler frame locals cleared, traceback locations preserved.')
    raise


def _tensor_refs(value):
  if isinstance(value, _Ref):
    yield value.id
  elif isinstance(value, (list, tuple)):
    for item in value:
      yield from _tensor_refs(item)
  elif isinstance(value, dict):
    for item in value.values():
      yield from _tensor_refs(item)


def _lower_torch(capture, *, native_operators=None, borrow_readonly_state=False,
                 native_pointwise=False, borrow_outputs=False, native_donation=False,
                 _preparation=None, _executables=None):
  """Validate and lower once, before physical storage is available."""
  from vecops import _C
  refs = _tensor_refs
  from . import _scan_lowering
  from ._preparation import preparation_phase
  with preparation_phase(_preparation, 'logical-leases'):
    tape = getattr(capture, '_torch_replay_tape', None)
    if tape is None or getattr(capture, '_torch_replay_failed', False):
      raise RuntimeError('call GraphCapture.capture_torch successfully before compile_torch')
    _check_context()
    if not isinstance(borrow_readonly_state, bool):
      raise TypeError('borrow_readonly_state must be bool')
    if not isinstance(native_donation, bool):
      raise TypeError('native_donation must be bool')
    if native_donation and not native_pointwise:
      raise ValueError('native_donation requires native_pointwise')
    if not isinstance(native_pointwise, bool):
      raise TypeError('native_pointwise must be bool')
    if not isinstance(borrow_outputs, bool):
      raise TypeError('borrow_outputs must be bool')
    execution = capture._torch_execution_graph
    for loop in execution.loops:
      if loop.attributes.get('adapter') == 'vecops.graph.scan' and not loop.attributes.get('scan_body'):
        raise ValueError(f'{loop.name}: executable scan requires metadata capture of its body')
    scan_bodies = _scan_lowering.regions(execution, tape.instructions)
    functions = dict.fromkeys(instruction.function for instruction in tape.instructions)
    from vecops.distributed._graph_contracts import validate_replay_leases
    if _preparation is not None:
      _preparation.verify_groups(tape)
    validate_replay_leases(capture._torch_execution_graph, tape, functions)
  explicit = dict(native_operators or {})
  explicit.update(tape.native_operators)
  owners = _native_owners(functions, explicit)
  inputs = [(leaf, ref.id) for leaf, ref in zip(tape.input_leaves, tape.input_refs) if isinstance(ref, _Ref)]
  input_ids = [identity for _, identity in inputs]
  execution = capture._torch_execution_graph
  dataflow = None
  if getattr(capture, '_logical_recipe_enabled', False):
    from .template_cache import program_digest
    if not getattr(capture, '_program_digest', None):
      capture._program_digest = program_digest(tape, execution)
    if index := getattr(capture, '_region_index', None):
      policy = (capture._program_digest, native_pointwise, borrow_readonly_state, borrow_outputs, native_donation)
      stage = index.lookup(capture, policy)
      capture._stage_lookup = 'hit' if stage is not None else 'miss'
      if stage is not None:
        capture._stage_hit = True
        capture._pointwise_recipe = stage['pointwise']
        capture._logical_recipe = stage['logical']
        capture._executor_recipe = stage['executor']
      else:
        dataflow = index.dataflow
      del capture._region_index
  prior_logical = (getattr(capture,'_logical_recipe',None)
                   if getattr(capture,'_logical_recipe_enabled',False) else None)
  cached_slots = None
  if isinstance(prior_logical,dict) and prior_logical.get('version') == EFFECTS_VERSION:
    bounds, factories = prior_logical.get('bound'), prior_logical.get('factories')
    if (isinstance(bounds,list) and isinstance(factories,list)
        and all(isinstance(x,str) and x in tape.tensors for x in bounds)
        and len(set(bounds)) == len(bounds) and not set(input_ids).intersection(bounds)
        and all(isinstance(x,str) and x in capture._torch_execution_graph.tensors for x in factories)):
      cached_slots = bounds, set(factories)
  if cached_slots is not None:
    bound_order, factory_ids = cached_slots
  else:
    from ._dataflow import slots
    bound_order, capture._slot_hit = slots(tape, input_ids, scan_bodies, refs, dataflow)
    factory_ids = set()
    for instruction in tape.instructions:
      if (isinstance(instruction.result, _Ref)
          and effects(instruction.function._schema).static_empty(instruction.arguments)
          and (meta := execution.tensors[instruction.result.id].metadata).device == 'cpu'
          and meta.layout == 'torch.strided'):
        factory_ids.add(instruction.result.id)
  bound_ids = set(bound_order)
  for identity in bound_order:
    if identity not in tape.tensors:
      raise KeyError(identity)
  planned = {}
  # Lower statically guarded ATen intermediates into recordable C++ grids.
  # Escaping outputs keep the original functional-allocation contract.
  pointwise_vector_token = None
  pointwise = {}
  pointwise_inplace = {}
  donations = {}
  replacements = {}
  native_rewrites = {}
  prepared_cache = {}
  opaque_tensors = set()
  tensor_spans = tape.tensor_spans
  static_factories = set()
  logical_recipe = None
  graph_executables = _C._GraphExecutables() if _executables is None else _executables
  if not deterministic_empty_fill():
    static_factories = {identity for identity in factory_ids
        if not execution.storages[execution.tensors[identity].storage_id].external
        and not execution.storages[execution.tensors[identity].storage_id].persistent
        and (borrow_outputs or not any(execution.tensors[x].escapes for x in
            execution.storages[execution.tensors[identity].storage_id].tensors))}
  if native_pointwise:
    from vecops._arm_vector_state import get_vector_state
    from vecops.language._compiler.environment import registry_fingerprint
    pointwise_vector_token = get_vector_state().env_token
    from .._thread_pool import requested_workers
    parallelism = requested_workers()
    def metadata(ref):
      return execution.tensors[ref.id].metadata
    from . import _pointwise_recipe
    registry = registry_fingerprint()
    prior_pointwise = getattr(capture, '_pointwise_recipe', None)
    recipe_policy = _pointwise_recipe._policy(parallelism, pointwise_vector_token,
        borrow_outputs, native_donation, registry)
    policy_digest = _pointwise_recipe.policy_digest(recipe_policy)
    from .template_cache import program_digest
    program = getattr(capture, '_program_digest', None) or program_digest(tape, execution)
    recipe_key = _pointwise_recipe.contract(program, recipe_policy)
    restored = _pointwise_recipe.restore(prior_pointwise, recipe_key, len(tape.instructions),
                                         verified_parent=getattr(capture, '_stage_key', None) is not None)
    capture._pointwise_recipe_hit = (restored is not None and prior_pointwise.get('policy') == policy_digest)
    if capture._pointwise_recipe_hit:
      capture._pointwise_restore = 'hit'
    elif not isinstance(prior_pointwise, dict):
      capture._pointwise_restore = 'absent'
    elif prior_pointwise.get('policy') != policy_digest:
      capture._pointwise_restore = 'policy'
    else:
      capture._pointwise_restore = 'contract or native binding'
    discovered = capture.__dict__.pop('_discovered_pointwise', None)
    if restored is not None:
      pointwise,pointwise_inplace=restored
    else:
      from vecops._build_session import current_build_session
      from ._pointwise_plan import select_tape, tape_policy
      if discovered is not None and discovered.matches(current_build_session(), execution,
          tape.instructions, tape_policy(parallelism, pointwise_vector_token, borrow_outputs), registry):
        pointwise,pointwise_inplace = discovered.kernels
      else:
        pointwise,pointwise_inplace = select_tape(tape, execution, parallelism,
                                                pointwise_vector_token, borrow_outputs)
    collector = None
    if pointwise and restored is None:
      import vecops
      from vecops import language as T
      T.compile_pending()
      def tensor_meta(ref):
        m = metadata(ref)
        return vecops.TensorMeta(m.shape or (1,), strides=m.strides or (1,),
                                 dtype=m.dtype.removeprefix('torch.'))
      pending = {id(compiled):compiled for compiled, *_ in pointwise.values()
                 if not getattr(compiled, '_graph_artifact_prepared', False)}
      record_native = getattr(capture, '_persist_pointwise_recipe', False)
      if pending or record_native:
        with vecops.collect_compile_requests() as collector:
          for compiled, a, b, result_ref, alpha in pointwise.values():
            if record_native or id(compiled) in pending:
              compiled(tensor_meta(a), tensor_meta(b), tensor_meta(result_ref), alpha)
        if pending:
          from vecops._operator import Operator
          operators = (compiled.operator for compiled in pending.values())
          handles = {(operator.native if isinstance(operator, Operator) else operator)._handle
                     for operator in operators}
          requests = [request for request in collector.requests if request.operator._handle in handles]
          vecops.compile_batch(requests, execution_parallelism=parallelism)
        for compiled in pending.values():
          compiled._graph_artifact_prepared = True
    if pointwise:
      owners.extend(_native_owners((x[0].explicit_torch_binding()[0] for x in pointwise.values()), {}))
    if restored is None:
      capture._pointwise_recipe = _pointwise_recipe.export(recipe_key, pointwise, pointwise_inplace, collector)
    if not capture._pointwise_recipe_hit:
      capture._pointwise_recipe = dict(capture._pointwise_recipe, policy=policy_digest)
    if native_donation:
      from ._donation import plan_reuse, restore_reuse
      from vecops import _schema_bridge
      native_contracts, native_outputs = {}, {}
      for ordinal, instruction in enumerate(tape.instructions):
        if ordinal in pointwise:
          continue
        prepared = _schema_bridge.prepare_replay_plan(instruction.function, instruction.arguments,
            lambda ref: execution.tensors[ref.id].metadata, describe_only=True,
            graph_executables=graph_executables)
        prepared_cache[ordinal] = prepared
        if prepared is None:
          if not instruction.function._schema.name.startswith('aten::'):
            opaque_tensors.update(refs(instruction.arguments))
            opaque_tensors.update(refs(instruction.result))
          continue
        lease, flags, _, _ = prepared
        # Only SDK source kernels export this contract. Communication/custom
        # providers keep their independent completion and ownership semantics.
        if (not hasattr(lease, 'inplace_contracts') or
            instruction.function._schema.name in _schema_bridge._replay_plan_providers):
          opaque_tensors.update(refs(instruction.arguments))
          opaque_tensors.update(refs(instruction.result))
          continue
        paths = getattr(lease, 'argument_paths', None)
        # Source ABI indices describe call values. Nested/custom paths need a
        # separate ownership proof; never interpret them as schema positions.
        if (len(flags) > len(instruction.arguments)
            or any(isinstance(value, (list, tuple, dict))
                   for value in instruction.arguments[:len(flags)])
            or any(refs(instruction.arguments[len(flags):]))
            or (paths is not None and tuple(paths) != tuple(map(str, range(len(flags)))))):
          opaque_tensors.update(refs(instruction.arguments))
          opaque_tensors.update(refs(instruction.result))
          continue
        contracts = lease.inplace_contracts
        if any(i >= len(flags) or o >= len(flags) or flags[i] != 1 or flags[o] != 2
               for i,o in contracts):
          raise ValueError('invalid native inplace input/output access contract')
        native_contracts[ordinal] = contracts
        native_outputs[ordinal] = [value for value,flag in zip(instruction.arguments,flags)
                                   if flag == 2 and isinstance(value, _Ref)]
      eligible = {ordinal:value for ordinal,value in pointwise.items()
                  if ordinal not in pointwise_inplace
                  and tape.instructions[ordinal].function._schema.name in {
                      'aten::add', 'aten::sub', 'aten::mul', 'aten::div', 'aten::relu', 'aten::neg', 'aten::pow'}}
      protected = set(planned) | set(input_ids) | bound_ids | opaque_tensors
      protected.update(ident for scan in scan_bodies for ident in (*scan.initial, *scan.final))
      restored_reuse = None
      if getattr(capture,'_logical_recipe_enabled',False):
        # The caller binds the packet to the verified capture bytes.
        # Current provider authority and selected operands are still live.
        from ._template import encode
        contract = hashlib.sha256(repr((recipe_key, sorted(protected),
            sorted(static_factories), sorted(native_contracts.items()),
            sorted((i,tuple(ref.id for ref in values)) for i,values in native_outputs.items()),
            sorted((i,encode((a,b,out,alpha))) for i,(_,a,b,out,alpha) in eligible.items()),
            sorted((i,encode(pair)) for i,pair in pointwise_inplace.items()))).encode()).hexdigest()
        prior = prior_logical
        if isinstance(prior,dict) and prior.get('version')==EFFECTS_VERSION and prior.get('contract')==contract:
          try:
            restored_reuse = restore_reuse(prior['donations'], execution, tape.instructions,
                eligible, protected, tensor_spans, native_contracts, static_factories)
            logical_recipe = prior
          except (KeyError,ValueError,TypeError,AttributeError,IndexError):
            pass
        if restored_reuse is None:
          logical_recipe = dict(version=EFFECTS_VERSION,contract=contract,donations=[],
                                bound=list(bound_order),factories=sorted(factory_ids))
        capture._logical_recipe = logical_recipe
        capture._logical_recipe_hit = restored_reuse is not None
      if restored_reuse is None and dataflow is not None:
        from ._dataflow import ownership_key
        flow_key = ownership_key(execution, tape.instructions, eligible, pointwise_inplace,
                                 protected, native_contracts, native_outputs, static_factories, refs)
        decisions = dataflow.load(flow_key)
        if isinstance(decisions, list):
          try:
            restored_reuse = restore_reuse(decisions, execution, tape.instructions, eligible,
                protected, tensor_spans, native_contracts, static_factories)
            logical_recipe['donations'] = decisions
          except (KeyError, ValueError, TypeError, AttributeError, IndexError):
            pass
        capture._ownership_hit = restored_reuse is not None
      if restored_reuse is None:
        restored_reuse = plan_reuse(execution, tape.instructions, eligible, pointwise_inplace,
            protected, tensor_spans, native_contracts, native_outputs, static_factories,
            decisions=None if logical_recipe is None else logical_recipe['donations'])
        if dataflow is not None:
          dataflow.save(flow_key, logical_recipe['donations'])
      execution, donations, replacements, native_rewrites, tensor_spans = restored_reuse
      pointwise.update(eligible)
      pointwise_inplace.update(donations)
      static_factories.difference_update(replacements)
  scratch_ids = static_factories | {ref.id for ordinal,(_,_,_,ref,_) in pointwise.items()
                                    if ordinal not in pointwise_inplace}
  return TorchGraphPlan(capture,execution,pointwise,pointwise_inplace,donations,replacements,
      native_rewrites,prepared_cache,opaque_tensors,tensor_spans,static_factories,scratch_ids,
      pointwise_vector_token,dict(native_operators=native_operators,
        borrow_readonly_state=borrow_readonly_state,native_pointwise=native_pointwise,
        borrow_outputs=borrow_outputs,native_donation=native_donation),bound_order,factory_ids,logical_recipe,
      graph_executables,_preparation,scan_bodies,owners)


def _bind_torch(capture, *, memory_program=None, runtime=None, view=None, memory_call=None,
                        native_operators=None, borrow_readonly_state=False,
                        native_pointwise=False, borrow_outputs=False, native_donation=False,
                        _lowered, _preparation=None, _rollback=None):
  """Relocate validated slots and acquire the resources owned by this binding."""
  import torch
  from . import _scan_lowering
  from ._preparation import preparation_phase
  _check_context()
  tape = capture._torch_replay_tape
  scan_bodies = _lowered.scan_bodies
  owners = list(_lowered.native_owners)
  refs = _tensor_refs
  from ._resources import bind_replay_memory
  runtime, view, memory_program, memory_bindings, owns_memory_program = bind_replay_memory(
      _lowered, _preparation, _rollback, runtime=runtime, view=view,
      memory_program=memory_program, memory_call=memory_call)
  inputs = [(leaf, ref.id) for leaf, ref in zip(tape.input_leaves, tape.input_refs) if isinstance(ref, _Ref)]
  input_ids = [identity for _, identity in inputs]
  bound_order, factory_ids = _lowered.bound_order, _lowered.factory_ids
  bound_ids = set(bound_order)
  _load_executor()
  input_slots, input_positions = [], {}
  bound, examples = [], []

  def record_input(identity, name, tensor):
    input_positions[identity] = len(examples)
    input_slots.append((identity, name))
    examples.append(tensor)

  for leaf, identity in inputs:
    record_input(identity, 'input_' + str(len(examples)), leaf)
  bound_bindings = {identity:tape.storage_bindings[identity] for identity in bound_order}
  for identity in bound_order:
    tensor = bound_bindings[identity]
    record_input(identity, 'bound_' + str(len(bound)), tensor)
    bound.append(tensor)
  shared_aliases, shared_regions = {}, ()
  if _lowered.shared_sites:
    from vecops.distributed._shared_lowering import bind as bind_shared_storage
    shared_aliases, shared_regions = bind_shared_storage(_lowered,memory_program,memory_bindings)
  if _lowered.mixed_producers:
    from vecops.distributed._shared_lowering import bind_mixed_producers
    bind_mixed_producers(_lowered,memory_program,memory_bindings)
  planned = dict(shared_aliases)
  for identity, tensor in sorted(planned.items()):
    record_input(identity, 'planned_' + identity, tensor)
    bound.append(tensor)
  planned_storages = {_lowered.execution.tensors[x].storage_id for x in planned}
  planned_aliases = {identity for identity,tensor in capture._torch_execution_graph.tensors.items()
                     if tensor.storage_id in planned_storages}
  scratch_owner = None
  scratch_required_bytes = 0
  output_owner = None
  retained_output_count = 0
  execution = _lowered.execution
  pointwise, pointwise_inplace = dict(_lowered.pointwise), dict(_lowered.pointwise_inplace)
  donations, replacements = dict(_lowered.donations), dict(_lowered.replacements)
  native_rewrites, prepared_cache = dict(_lowered.native_rewrites), dict(_lowered.prepared_cache)
  opaque_tensors, tensor_spans = set(_lowered.opaque_tensors), dict(_lowered.tensor_spans)
  static_factories, scratch_ids = _lowered.static_factories, _lowered.scratch_ids
  scan_banks = {}
  if scratch_ids:
    from ._replay_scratch import allocate
    retained = {identity for identity in scratch_ids if any(execution.tensors[x].escapes
        for x in execution.storages[execution.tensors[identity].storage_id].tensors)}
    scratch = {}
    transient = scratch_ids - retained - shared_aliases.keys()
    # Retained results coexist with transient work and may feed many later
    # replays. Bind them before reusable temporaries consume common capacity.
    if retained:
      outputs, output_owner, _ = allocate(execution, sorted(retained), runtime=runtime, view=view, program=memory_program, binding_map=memory_bindings, allow_escaping=True)
      owners.append(output_owner)
      scratch.update(outputs)
      retained_output_count = len(retained)
    if transient:
      intermediates, scratch_owner, scratch_required_bytes = allocate(
          execution, sorted(transient), runtime=runtime, view=view, program=memory_program, binding_map=memory_bindings)
      owners.append(scratch_owner)
      scratch.update(intermediates)
    for identity, owned in scratch.items():
      record_input(identity, 'scratch_' + identity, owned)
      bound.append(owned)
    if _lowered.scan_scratch:
      scratch_views = {}
      for identity in scratch:
        storage = execution.tensors[identity].storage_id
        scratch_views.setdefault(storage, []).append(identity)
      for position, storages in _lowered.scan_scratch.items():
        banks = scan_banks.setdefault(position, {})
        for storage, alternate in storages.items():
          names = scratch_views[storage]
          metadata = {ident: execution.tensors[ident].metadata for ident in names}
          origin = min(info.storage_offset * info.element_size for info in metadata.values())
          for ident, info in metadata.items():
            slot = f'{alternate}:{ident}'
            tensor = memory_program.tensor(memory_bindings.get(alternate, alternate),
                info.shape, scratch[ident].dtype, info.strides,
                byte_offset=info.storage_offset * info.element_size - origin)
            input_slots.append((slot, 'scan_scratch_' + str(len(bound))))
            examples.append(tensor)
            bound.append(tensor)
            banks[ident] = slot
    planned.update({identity:scratch[identity] for identity in static_factories if identity in scratch})
    factory_storages = {execution.tensors[x].storage_id for x in static_factories}
    planned_aliases.update(identity for identity,tensor in execution.tensors.items()
                           if tensor.storage_id in factory_storages)
  def donated_identity(identity):
    # A donated target can be a view, whose JIT Value is constructed by the
    # static-view pass or ordinary instruction lowering below. Resolve uses
    # lazily rather than requiring every view to exist before those passes.
    while identity in replacements:
      identity = replacements[identity].id
    return identity
  def value(item, expected=None):
    if isinstance(item, _Ref):
      identity = donated_identity(item.id)
      result = values.get(identity)
      if result is None:
        root, shape, strides, offset, *bitcast_dtype = dynamic_views[identity]
        arguments = [values[root], integer_list(graph, shape), integer_list(graph, strides),
                     graph.insertConstant(offset)]
        if bitcast_dtype:
          arguments.append(graph.insertConstant(getattr(torch, bitcast_dtype[0].removeprefix('torch.'))))
        name = '::static_bitcast' if bitcast_dtype else '::static_view'
        node = graph.create(_executor_namespace + name, arguments, 1)
        graph.appendNode(node)
        result = values[identity] = node.output()
        result.setType(torch._C.TensorType.get())
      return result
    if isinstance(expected, torch._C.TensorType) and type(item) in (int, float, bool):
      # TorchDispatch may present a Python scalar to a Tensor schema argument;
      # reproduce the dispatcher's wrapped-number conversion in native IR.
      scalar = value(item, torch._C.NumberType.get())
      node = graph.create(_executor_namespace + '::wrapped_scalar', [scalar], 1)
      graph.appendNode(node);node.output().setType(torch._C.TensorType.get())
      return node.output()
    if isinstance(item, list):
      element = expected.getElementType() if isinstance(expected, torch._C.ListType) else None
      node = graph.create('prim::ListConstruct', [value(x, element) for x in item], 1)
      if expected is None:
        raise ValueError('a list argument requires an unambiguous schema list type')
      graph.appendNode(node);node.output().setType(expected);return node.output()
    if isinstance(item, tuple):
      node = graph.create('prim::TupleConstruct', [value(x) for x in item], 1)
      graph.appendNode(node);node.output().setType(torch._C.TupleType([v.type()for v in node.inputs()]))
      return node.output()
    if isinstance(item, dict):
      raise ValueError('dispatcher dictionary arguments are not supported')
    if isinstance(item, torch.memory_format):
      item = {torch.contiguous_format:0, torch.preserve_format:1,
              torch.channels_last:2, torch.channels_last_3d:3}[item]
    constant = graph.insertConstant(item)
    if type(item) is bool and isinstance(expected, torch._C.NumberType):
      # Dispatcher Scalar accepts a bool IValue, but TorchScript's schema
      # matcher excludes BoolType from NumberType. Widen only the IR type.
      node = graph.insertNode(graph.create('prim::unchecked_cast', [constant], 1))
      node.output().setType(expected)
      return node.output()
    return constant
  scan_select_ids = {identity for scan in scan_bodies for identity in (*scan.selects, *scan.packed_selects)}
  scan_select_values = {}

  def assign(encoded, result):
    if isinstance(encoded, _Ref):
      values[encoded.id] = result
      if encoded.id in scan_select_ids:
        scan_select_values.setdefault(encoded.id, result)
    elif isinstance(encoded, (tuple, list)):
      kind = 'prim::TupleUnpack' if isinstance(encoded, tuple) else 'prim::ListUnpack'
      node = graph.create(kind, [result], len(encoded));graph.appendNode(node)
      for item, output in zip(encoded, node.outputs()):
        output.setType(torch._C.TensorType.get() if isinstance(item, _Ref) else torch._C.AnyType.get())
        assign(item, output)
  # Static views of already-bound storage do not depend on data computation.
  # Construct immutable bound aliases once; input aliases are constructed once
  # at submission, before all grids, and follow rebound input storage addresses.
  alias_nodes = set()
  view_steps = []
  bound_alias_positions = {}
  dynamic_inputs = set(input_ids)
  anchors = {}
  for identity in input_positions:
    anchors.setdefault(execution.tensors[identity].storage_id, []).append(identity)
  bound_tensors = dict(zip((*input_ids, *bound_order), examples))
  bound_tensors.update(planned)
  # All pointwise inputs already exist here; alias inputs are appended only
  # below. Rebuilding/searching the pybind input list for each output makes
  # preparation quadratic in graph size.
  for ordinal, (_, _, _, ref, _) in pointwise.items():
    if ordinal not in pointwise_inplace:
      bound_tensors[ref.id] = examples[input_positions[ref.id]]
  scan_body_ordinals = {ordinal for scan in scan_bodies for ordinal in range(scan.begin[0], scan.end[0])}
  scan_rebound_storages = {
      execution.tensors[identity].storage_id
      for scan in scan_bodies
      for identity in (*scan.initial, *scan.final, *scan.selects, *scan.packed_selects)
  }
  for ordinal, instruction in enumerate(tape.instructions):
    repeated = ordinal in scan_body_ordinals
    schema = instruction.function._schema
    contract = effects(schema)
    if not (contract.view or contract.may_copy):
      continue
    if isinstance(instruction.result, _Ref):
      outputs = (instruction.result,)
    elif (contract.view and isinstance(instruction.result, (tuple, list))
          and all(isinstance(item, _Ref) for item in instruction.result)):
      outputs = instruction.result
    else:
      continue
    if not repeated and all(ref.id in shared_aliases for ref in outputs):
      alias_nodes.add(ordinal)
      continue
    views = []
    for ref in outputs:
      identity = ref.id
      tensor = execution.tensors[identity]
      # A view of a fixed arena slot can be bound once outside the loop. The
      # recorded row, carry and scratch banks that alternate with the carry
      # still need their actual SSA operands inside the loop.
      if repeated and tensor.storage_id in scan_rebound_storages:
        break
      low, high = tensor_spans[identity]
      candidates = (candidate for candidate in anchors.get(tensor.storage_id, ())
                    if (not repeated or candidate in scratch_ids)
                    and tensor_spans[candidate][0] <= low and high <= tensor_spans[candidate][1])
      root = min(candidates, key=lambda candidate: tensor.metadata.dtype != execution.tensors[candidate].metadata.dtype,
                 default=None)
      if root is None:
        break  # E.g. flatten of a noncontiguous Tensor really allocates.
      meta = tensor.metadata
      # Relocation can compact old arena offsets. Preserve actual relative
      # byte addresses, and validate every result before replacing a list op.
      anchor = execution.tensors[root].metadata
      delta = tensor_spans[identity][0] - tensor_spans[root][0]
      bitcast = meta.dtype != anchor.dtype
      first = anchor.storage_offset * anchor.element_size + delta
      if first % meta.element_size:
        break
      view_spec = ((root, meta.shape, meta.strides, delta, meta.dtype) if bitcast else
                   (root, meta.shape, meta.strides, delta // meta.element_size))
      alias = None
      if root not in dynamic_inputs:
        base = bound_tensors[root]
        first = base.storage_offset() * base.element_size() + delta
        extent = 0 if any(x == 0 for x in meta.shape) else 1 + sum(
            (size - 1) * stride for size, stride in zip(meta.shape, meta.strides))
        if first < 0 or first % meta.element_size or first + extent * meta.element_size > base.untyped_storage().nbytes():
          break
        if bitcast:
          # Retype an empty alias of the backing. Its metadata changes without
          # reading or writing bytes. Checked byte offsets define the result.
          base = base.as_strided((0,), (1,), 0).view(getattr(torch, meta.dtype.removeprefix('torch.')))
        alias = base.as_strided(meta.shape, meta.strides, first // meta.element_size)
      views.append((identity, view_spec, alias))
    if len(views) != len(outputs):
      continue
    for identity, view_spec, alias in views:
      if alias is None:
        view_steps.append((identity, view_spec))
      else:
        view_steps.append((identity, None))
        bound_alias_positions[identity] = len(examples)
        bound.append(alias)
        examples.append(alias)
    alias_nodes.add(ordinal)

  # Binding and recipe validation use the same view definitions. Only emit a
  # dynamic view in IR on first use, even if its range is already certified.
  dynamic_views = {identity:spec for identity,spec in view_steps if spec is not None}

  def integer_list(graph, items):
    if items:
      return graph.insertConstant(list(items))
    # A Python empty list has no element type at the IValue boundary.
    # Fold its type in a separate graph, outside the effectful replay tape.
    literal = torch._C.Graph()
    empty = literal.create('prim::ListConstruct', [], 1)
    empty.output().setType(torch._C.ListType.ofInts())
    literal.appendNode(empty)
    literal.registerOutput(empty.output())
    torch._C._jit_pass_constant_propagation(literal)
    node = graph.createClone(next(literal.nodes()), lambda value: value)
    graph.appendNode(node)
    return node.output()

  def build_graph_inputs():
    graph = torch._C.Graph()
    values = {}
    tensor_type = torch._C.TensorType.get()

    def add_input(identity, name):
      item = graph.addInput(name)
      item.setType(tensor_type)
      values[identity] = item

    for identity, name in input_slots:
      add_input(identity, name)
    for identity, dynamic in view_steps:
      if dynamic is None:
        add_input(identity, 'alias_' + identity)
    return graph, values

  graph = values = None
  from vecops import _C, _schema_bridge
  prepared_nodes = 0
  native_workspace_leases = []
  schema_strings = {}
  static_noops = 0
  at_exchange, after_exchange = {}, {}
  borrowed_shared = set()
  shared_decisions = []
  measurement_begin, measurement_end, shared_measurements = {}, {}, {}
  shared_phase_leases = {}
  if shared_regions:
    graph, values = build_graph_inputs()
    for site,region in shared_regions:
      candidate = site.candidate
      if candidate.operation == 'borrowed_all_gather':
        prepared_cache[candidate.ordinal][0].native.bind_shared_source(region.handle)
        borrowed_shared.add(candidate.ordinal)
      storage = []
      for tensor in (region.producer(),region.consumer()):
        item = graph.addInput('shared_' + str(len(bound)))
        item.setType(torch._C.TensorType.get())
        bound.append(tensor)
        examples.append(tensor)
        storage.append(item)
      at_exchange[candidate.ordinal] = region,storage
      if not site.existing_fence:
        after_exchange[candidate.last] = region,storage
      shared_decisions.append(dict(ordinal=candidate.ordinal,case=site.case,route=site.route,
          bytes=candidate.block_bytes,last_reader=site.last_reader,uses_existing_barrier=site.existing_fence))
  for ordinal,(candidate,case,route,rank,size,last_reader) in _lowered.shared_measurements.items():
    measurement_begin[candidate.first] = ordinal
    measurement_end[last_reader] = ordinal
    shared_measurements[ordinal] = case,route,rank,size

  def emit_exchange(region, storage, phase, precision, logical_site=0):
    nonlocal prepared_nodes
    key = region.handle,phase,logical_site
    if key not in shared_phase_leases:
      from vecops.distributed import load_communication
      actual = [region.producer(),region.consumer()]
      metadata = [torch.empty_strided(t.shape,t.stride(),dtype=t.dtype,device='meta') for t in actual]
      lease = load_communication().resident_exchange(region.handle,phase,0,metadata,logical_site)
      shared_phase_leases[key] = lease
      owners.append(lease)
    lease = shared_phase_leases[key]
    items = graph.create('prim::ListConstruct',storage,1)
    graph.appendNode(items)
    items.output().setType(torch._C.ListType.ofTensors())
    node = graph.create('vecops_comm::exchange',
        [graph.insertConstant(region.handle),graph.insertConstant(phase),
         graph.insertConstant(0),items.output()],0)
    graph.appendNode(node)
    node.s_('vecops_matmul_precision',precision)
    bind_plan(node, len(tape.instructions) + len(plan_slots), lease)
    node.s_('vecops_plan_flags','2,2')
    node.s_('vecops_plan_dtypes','0,0')
    node.s_('vecops_plan_outputs','')
    node.s_('vecops_plan_argument_paths','3:0,3:1')
    prepared_nodes += 1
    return node

  measurement_nodes = []

  def mark_measurement(node, stage, ordinal):
    markers = measurement_begin if stage == 'begin' else measurement_end
    if (site := markers.pop(ordinal, None)) is not None:
      node.i_('vecops_shared_measure_'+stage,site)
      measurement_nodes.append(node)

  recipe = recipe_contract = recipe_handles = None
  recipe_plans, plan_slots = {}, {}
  waits = {}
  def bind_plan(node, site, lease):
    node.i_('vecops_plan_slot', site)
    plan_slots[site] = lease.abi_address

  action_phases = _lowered.graph_action_phases
  action_ordinals = {ordinal for ordinal, prepared in prepared_cache.items()
                     if prepared is not None and getattr(prepared[0],'graph_action_name',None)}
  for scan in scan_bodies:
    start, stop = scan.begin[0], scan.end[0]
    for await_ordinal, (phase, submit) in action_phases.items():
      if phase == 'await' and submit < stop and await_ordinal >= start:
        if not start <= submit <= await_ordinal < stop:
          raise ValueError(f'{scan.name}: resident action lifetime crosses a scan boundary')
    for ordinal in action_ordinals.intersection(range(start, stop)):
      if ordinal not in action_phases:
        raise ValueError(f'{scan.name}: resident action needs a paired in-iteration await')
      dynamic = (*scan.initial, *scan.final, *scan.selects, *scan.packed_selects)
      dynamic_storages = {execution.tensors[ident].storage_id for ident in dynamic}
      instruction = tape.instructions[ordinal]
      lease = prepared_cache[ordinal][0]
      arguments = _replay_operands(instruction.arguments, getattr(lease,'argument_paths',None))
      if any(execution.tensors[identity].storage_id in dynamic_storages for identity in refs(arguments)):
        raise ValueError(f'{scan.name}: resident action operand changes its physical binding across iterations')
  recorded_effects = []
  publication_waits = _lowered.synchronous_publications
  publication_starts = set(publication_waits.values())
  scan_boundaries = {}
  for scan in scan_bodies:
    start_inputs = (*scan.initial, *(ident for column in scan.rows for ident in column))
    begin, start = scan.begin
    end, stop = scan.end
    scan_boundaries.setdefault(begin, []).append((start, start_inputs, ()))
    scan_boundaries.setdefault(end, []).append((stop, scan.final, (*scan.selects, *scan.packed_selects)))
  scan_body_markers = {}

  def mark_scan_boundary(ordinal):
    for position, identities, selects in sorted(scan_boundaries.get(ordinal, ())):
      arguments = [*(value(_Ref(ident)) for ident in identities), *(scan_select_values[ident] for ident in selects)]
      marker = graph.insertNode(graph.create('prim::TupleConstruct', arguments, 1))
      marker.output().setType(torch._C.TupleType([argument.type() for argument in arguments]))
      scan_body_markers[position] = marker

  scan_report = []
  action_placement = None
  action_fixed_inputs = set()
  boxed_action_accesses, boxed_views = (
      _boxed_action_accesses(tape,capture._torch_execution_graph,action_phases,native_rewrites,
                             alias_nodes,replacements,prepared_cache)
      if action_phases else ({},{}))
  if action_ordinals:
    private_storage = getattr(torch.ops,_executor_namespace).private_cpu_storage
    programs = (memory_program,) if memory_program is not None else ()
    programs += tuple(owner.prepared for owner in (scratch_owner,output_owner) if owner is not None)
    programs = tuple({id(prepared):prepared for prepared in programs}.values())
    shared_storages = {execution.tensors[identity].storage_id for identity in shared_aliases}
    row_choices = {select: column for scan in scan_bodies
                   for select, column in zip(scan.selects, scan.rows, strict=True)}
    packed_choices = {instruction.result.id: instruction.arguments[0].id
                      for instruction in tape.instructions
                      if isinstance(instruction.result, _Ref) and instruction.result.id in scan_select_ids
                      and instruction.function._schema.name == 'aten::select'}
    changing_carry = {execution.tensors[identity].storage_id
                      for scan in scan_bodies
                      for initial, final in zip(scan.initial, scan.final, strict=True)
                      if initial != final for identity in (initial, final)}
    view_sources = _action_view_sources(
        tape.instructions, execution, prepared_cache, native_rewrites, boxed_views)
    fresh_storage = _fresh_action_storage(tape, execution,
        input_positions.keys() | bound_alias_positions.keys() | dynamic_views.keys() | replacements.keys(),
        alias_nodes | native_rewrites.keys() | pointwise.keys() |
        {ordinal for ordinal, prepared in prepared_cache.items() if prepared is not None})

    @cache
    def canonical_address(prepared,key):
      return prepared.tensor(key,(1,),torch.uint8).data_ptr()

    from ..memory._physical import describe_bound_slots, describe_host_ranges
    from ._physical import host_action_ranges

    @cache
    def descriptors(prepared):
      try:
        return describe_bound_slots(prepared.runtime, prepared.view, prepared.binding, 'resident-action-alias-proof')
      except (RuntimeError,ValueError):
        return {}

    @cache
    def external_descriptors():
      from vecops import memory
      native = getattr(runtime, 'native', runtime)
      if native is None:
        native = (memory.current_runtime() or memory.default_runtime()).native
      resource_view = view if view is not None else native.view(native.current_scope())
      storages = {value.untyped_storage()._cdata: value.untyped_storage()
                  for value in examples if not private_storage(value)}
      observed = describe_host_ranges(native, resource_view, (
          (storage.data_ptr(), storage.nbytes(), storage) for storage in storages.values()))
      return dict(zip(storages, observed, strict=True))

    @cache
    def proof(identity,span,relative_bytes=0):
      if identity in row_choices or identity in packed_choices:
        # A native effect may read the selected row while an unrelated
        # asynchronous transfer is live. Prove the union of all candidates,
        # including enclosing scan selections, rather than the captured row.
        candidates = row_choices.get(identity)
        if candidates is None:
          bank = packed_choices[identity]
          metadata = execution.tensors[bank].metadata
          span = _tensor_byte_span(metadata)
          relative_bytes = 0
          candidates = (bank,)
        locations, fixed = {}, set()
        for candidate in candidates:
          candidate = donated_identity(candidate)
          if execution.tensors[candidate].storage_id in changing_carry:
            return None, ()
          backing, positions = proof(candidate, span, relative_bytes)
          if backing is None:
            return None, ()
          locations.update(dict.fromkeys(backing))
          fixed.update(positions)
        return tuple(locations), tuple(sorted(fixed))
      position = input_positions.get(identity, bound_alias_positions.get(identity))
      if position is not None:
        example = examples[position]
        address = example.data_ptr() + relative_bytes
      elif identity in dynamic_views:
        root,_,_,offset,*bitcast_dtype = dynamic_views[identity]
        position = input_positions[root]
        example = examples[position]
        view_offset = offset if bitcast_dtype else offset * example.element_size()
        address = example.data_ptr() + view_offset + relative_bytes
      elif identity in view_sources:
        source, offset = view_sources[identity]
        if execution.tensors[source].storage_id in changing_carry:
          return None, ()
        return proof(donated_identity(source), span, offset + relative_bytes)
      else:
        if identity in fresh_storage:
          # This is an allocation made by the executable. The unique storage
          # origin can never coincide with a live bound allocation. Preserve
          # logical byte offsets for multiple views of the same factory.
          meta = execution.tensors[identity].metadata
          begin = meta.storage_offset * meta.element_size + relative_bytes
          return ((('fresh_cpu',fresh_storage[identity]),begin,begin+span),),()
        return None,()
      storage = execution.tensors[identity].storage_id
      if storage in shared_storages:
        # A derived mapping may acquire a backing from another rank during replay.
        return None,()
      if private_storage(example):
        return (('private_cpu',address,address+span),),()
      key = memory_bindings.get(storage,storage)
      for prepared in programs:
        binding = prepared.program.bindings.get(key)
        if binding is None or binding.slot is None or binding.external is not None:
          continue
        certified = _program_action_spans(prepared,key,address,span,
                                          canonical_address(prepared,key),descriptors)
        if certified is not None:
          # Virtual layout alone cannot certify a different StorageImpl for
          # the same invocation slot. The existing guard fast-path compares
          # the binding identity without another page walk.
          return certified,(position,)
      storage=example.untyped_storage()
      if descriptor:=external_descriptors().get(storage._cdata):
        certified=host_action_ranges(descriptor,address-storage.data_ptr(),span)
        if certified is not None:
          return certified,(position,)
      return None,()

    def action_placement(ref,span):
      locations,fixed = proof(donated_identity(ref.id),span)
      action_fixed_inputs.update(fixed)
      return locations

  # The application supplied guarded logical outputs. Shared lowering creates
  # its own physical bindings and effect nodes, so it needs its own recipe.
  recipe_exclusions = (
      ('disabled', not getattr(capture, '_executor_recipe_enabled', False)),
      ('missing-resource-outputs', not hasattr(tape, 'resource_output_prototypes')),
      ('shared-placements', bool(shared_decisions)),
      ('shared-measurements', bool(shared_measurements)),
  )
  recipe_reason = next((reason for reason, excluded in recipe_exclusions if excluded), None)
  if recipe_reason is None:
    from . import _executor_recipe as recipe
    recipe_handles = recipe.collective_operands(
        tape.instructions, action_phases, folded_starts=publication_starts)
    if recipe_handles is None:
      recipe_reason = 'collective-operands'
    else:
      from ._template import encode
      recipe_plans = {ordinal:p for ordinal,p in prepared_cache.items() if p is not None}
      selected = [(ordinal, function._schema.name, encode((a,b,output,alpha,specs)))
                  for ordinal,(compiled,a,b,output,alpha) in pointwise.items()
                  for function,specs in (compiled.explicit_torch_binding(),)]
      # The input slots and prologue views describe the exact JIT prefix.
      # On a hit rebind the real Tensors without constructing that prefix.
      # Include the prologue lowering version in the address-free recipe key.
      from .template_cache import program_digest
      digest = getattr(capture, '_program_digest', None) or program_digest(tape, capture._torch_execution_graph)
      guards = (4, digest, getattr(capture, '_stage_key', None), input_slots, view_steps, sorted(alias_nodes), sorted(planned_aliases),
                sorted((key,value.id) for key,value in replacements.items()),
                sorted((key,encode(value)) for key,value in native_rewrites.items()),
                sorted(selected), sorted((key,encode(value)) for key,value in pointwise_inplace.items()),
                scan_bodies, scan_banks, sorted(action_phases.items()))
      if publication_waits:
        guards += (('synchronous-publications', tuple(sorted(publication_waits.items()))),)
      if boxed_views:
        guards += (sorted((ordinal,_qualified(function)) for ordinal,function in boxed_views.items()),)
      recipe_contract = hashlib.sha256(repr(guards).encode()).hexdigest()
  packet = getattr(capture,'_executor_recipe',None)
  cached_ir = None if recipe_contract is None else recipe.restore(
      packet,recipe_contract,recipe_plans,recipe_handles,len(tape.instructions))
  if cached_ir is None and recipe_reason is None:
    if packet is None:
      recipe_reason = 'missing-packet'
    elif not isinstance(packet, dict) or packet.get('version') != recipe.VERSION:
      recipe_reason = 'packet-format'
    elif packet.get('contract') != recipe_contract:
      recipe_reason = 'contract'
    elif packet.get('plans') != recipe.plan_contract(recipe_plans):
      recipe_reason = 'native-plans'
    else:
      recipe_reason = 'relocation'
  alias_bindings=[]
  if cached_ir is not None and action_ordinals:
    rebound=_validate_action_recipe(packet,recipe_plans,action_ordinals,action_phases,
                                          execution,action_placement,boxed_action_accesses,
                                          cohort_alias_agreement=_preparation is not None)
    if rebound is not None:
      waits, alias_bindings = rebound
    else:
      cached_ir=None
      action_fixed_inputs.clear()
      recipe_reason = 'live-action-effects'
  capture._executor_recipe_hit = cached_ir is not None
  capture._executor_recipe_reason = recipe_reason

  if cached_ir is None:
    if graph is None:
      graph, values = build_graph_inputs()
    for ordinal, instruction in enumerate(tape.instructions):
      mark_scan_boundary(ordinal)
      if ordinal in native_rewrites:
        instruction = replace(instruction, arguments=native_rewrites[ordinal])
      if ordinal in boxed_views:
        instruction = replace(instruction,function=boxed_views[ordinal])
      if ordinal in publication_starts:
        continue
      if ordinal in publication_waits:
        _, out, inp, plan = instruction.arguments
        instruction = replace(instruction,function=torch.ops.vecops_comm.run.default,arguments=(plan,out,inp))
      if ordinal in alias_nodes:
        continue
      if ordinal in at_exchange:
        emit_exchange(*at_exchange[ordinal],1,instruction.matmul_precision)
        if ordinal not in borrowed_shared:
          continue
      # Torch's composite to/contiguous entry can be recorded even when it
      # returned the exact input TensorImpl. Static input metadata guarantees
      # that this remains an identity, so it must not break a resident island.
      if native_pointwise and _is_identity_tensor_instruction(instruction):
        static_noops += 1
        continue
      pointwise_output = None
      if ordinal in pointwise:
        compiled, a, b, pointwise_output, alpha = pointwise[ordinal]
        if ordinal in pointwise_inplace:
          original_result, target = pointwise_inplace[ordinal]
          values[original_result.id] = value(target)
        function, specs = compiled.explicit_torch_binding()
        instruction = _Instruction(instruction.event_id, function,
            (a, b, pointwise_output, alpha, *specs), None, instruction.matmul_precision)
      schema = instruction.function._schema
      if schema.name in {'aten::storage_offset', 'aten::as_strided'} and any(
          x in planned_aliases for x in refs(instruction.arguments)):
        # A relative view inherits the relocated self offset. Permit only a
        # captured byte range already retained by that self: compaction need not
        # retain other rows merely because they shared the original arena owner.
        relative = False
        if (schema.name == 'aten::as_strided' and len(instruction.arguments) == 4
            and instruction.arguments[3] is None
            and isinstance(instruction.arguments[0], _Ref)
            and isinstance(instruction.result, _Ref)):
          source_id = instruction.arguments[0].id
          result_id = instruction.result.id
          source = capture._torch_execution_graph.tensors[source_id]
          output = capture._torch_execution_graph.tensors[result_id]
          low, high = tensor_spans[source_id]
          start, end = tensor_spans[result_id]
          same_storage = source.storage_id == output.storage_id
          same_dtype = source.metadata.dtype == output.metadata.dtype
          # Empty views access no byte; their implicit offset is inherited too.
          empty = any(size == 0 for size in output.metadata.shape)
          relative = same_storage and same_dtype and (
              empty or (start == low and low <= end <= high))
        if not relative:
          raise ValueError('explicit storage-offset operations on planned arena tensors '
                           f'are unsupported (node {ordinal}: {schema})')
      result_ids = list(refs(instruction.result))
      contract = effects(schema)
      if (contract.empty and result_ids
          and all(identity in planned or identity in replacements for identity in result_ids)):
        continue
      if ordinal in action_phases:
        # The capture ticket is validated above. At replay its only use is the
        # action dependency; keeping a Tensor SSA result would split resident scans.
        lease,flags,dtypes,outputs = prepared_cache[ordinal]
        paths = getattr(lease,'argument_paths',None)
        operands = _replay_operands(instruction.arguments,paths)
        if len(operands)!=len(flags) or any(not isinstance(ref,_Ref) for ref in operands):
          raise ValueError('resident publication requires explicit Tensor bindings')
        arguments = [value(ref,torch._C.TensorType.get()) for ref in operands]
        node = graph.create('prim::VecopsAction',arguments,0)
        graph.appendNode(node)
        node.s_('vecops_action_operator',schema.name)
        node.s_('vecops_action_overload',schema.overload_name)
        bind_plan(node, ordinal, lease)
        node.s_('vecops_plan_flags',','.join(map(str,flags)))
        node.s_('vecops_plan_dtypes',','.join(map(str,dtypes)))
        node.s_('vecops_plan_outputs','')
        owners.append(lease)
        if type(lease) is _C.PreparedKernelLease or hasattr(lease,'buffer_requirements'):
          native_workspace_leases.append((ordinal,instruction.event_id,lease))
        recorded_effects.append((ordinal,node,lease,tuple(zip(operands,flags))))
        prepared_nodes+=1
        continue
      arguments = []
      for argument, item in zip(schema.arguments, instruction.arguments):
        expected = argument.type
        if isinstance(expected, torch._C.OptionalType):
          expected = expected.getElementType()
        arguments.append(value(item, expected))
      if recipe_contract is not None and ordinal in recipe_handles:
        position = recipe.COLLECTIVE_PLAN_OPERANDS[schema.name]
        handle = arguments[position]
        if handle.toIValue() != recipe_handles[ordinal] or handle.uses():
          raise ValueError('collective handle must be a private constant operand')
        handle.node().i_('value', 0)
        handle.node().i_('vecops_handle_slot', ordinal)
      node = graph.create(schema.name, arguments, len(schema.returns));graph.appendNode(node)
      node.s_('vecops_matmul_precision', instruction.matmul_precision)
      if contract.factory:
        node.i_('vecops_unplanned_factory', 1)
      mark_measurement(node,'begin',ordinal)
      if ordinal not in after_exchange:
        mark_measurement(node,'end',ordinal)
      for output, ret in zip(node.outputs(), schema.returns):
        output.setType(ret.type)
      # JIT nodes resolve overloads from their exact input types. Fail rather than
      # accept an ambiguous or different schema from the recorded dispatcher op.
      resolved = node.schema()
      expected_schema = schema_strings.get(instruction.function)
      if expected_schema is None:
        expected_schema = schema_strings[instruction.function] = str(schema)
      if resolved != expected_schema:
        raise ValueError(f'cannot bind captured overload exactly: {schema}; resolved {resolved}')
      def describe_tensor(ref):
        if not isinstance(ref, _Ref):
          raise ValueError('recordable source kernel requires an explicit tensor argument')
        m = capture._torch_execution_graph.tensors[ref.id].metadata
        # SDK tensor patterns have positive rank. A captured scalar Tensor is
        # proven to span one element, so its native broadcast operand is a [1]
        # logical view of the same pointer. No runtime reshape/metadata dispatch
        # is necessary: PlanBinding patches data_ptr only after graph guards.
        if pointwise_output is not None and not m.shape:
          return replace(m, shape=(1,), strides=(1,))
        return m
      prepared = (prepared_cache[ordinal] if ordinal in prepared_cache else
                  _schema_bridge.prepare_replay_plan(instruction.function, instruction.arguments, describe_tensor,
                                                    describe_only=True))
      if prepared is not None:
        lease, flags, dtypes, outputs = prepared
        owners.append(lease)
        if type(lease) is _C.PreparedKernelLease or hasattr(lease, 'buffer_requirements'):
          native_workspace_leases.append((ordinal, instruction.event_id, lease))
        bind_plan(node, ordinal, lease)
        # IRParser infers empty-list attributes through node.output(), which is
        # invalid for out-style operators with zero returns. Use explicit strings.
        node.s_('vecops_plan_flags', ','.join(map(str, flags)))
        node.s_('vecops_plan_dtypes', ','.join(map(str, dtypes)))
        node.s_('vecops_plan_outputs', ','.join(map(str, outputs)))
        if (paths := getattr(lease, 'argument_paths', None)) is not None:
          node.s_('vecops_plan_argument_paths', ','.join(paths))
        # A native write bypasses Torch's ADInplaceOrView wrapper. Only a
        # captured mutation can affect an existing PyTorch version counter.
        original = tape.instructions[ordinal]
        if effects(original.function._schema).mutations:
          mutations = contract.mutations
          operands = _replay_operands(instruction.arguments, paths)
          positions = range(len(operands)) if paths is None else (
              int(path.split(':', 1)[0]) for path in paths)
          for_versions = [index for index, (position, operand) in enumerate(zip(positions, operands))
              if position in mutations and any(
                  storage.external or storage.persistent for storage in
                  (execution.storages[execution.tensors[key].storage_id] for key in refs(operand)))]
          if for_versions:
            node.s_('vecops_version_targets', ','.join(map(str, for_versions)))
        if action_ordinals and not outputs and not schema.returns:
          binding_args = _replay_operands(instruction.arguments,paths)
          recorded_effects.append((ordinal,node,lease,tuple(zip(binding_args,flags))))
        prepared_nodes += 1
      if len(schema.returns) == 1:
        assign(instruction.result, node.output())
      elif len(schema.returns) > 1:
        for item, output in zip(instruction.result, node.outputs()):
          assign(item, output)
      if ordinal in after_exchange:
        retire=emit_exchange(*after_exchange[ordinal],2,instruction.matmul_precision)
        mark_measurement(retire,'end',ordinal)
    if (len(measurement_nodes) != 2 * len(shared_measurements) or
        any(not node.hasAttribute('vecops_plan_slot') for node in measurement_nodes)):
      raise ValueError('shared-page calibration requires native begin and end markers for every measured site')
    mark_scan_boundary(len(tape.instructions))
    outputs = [value(x) for x in tape.output_leaves if isinstance(x, _Ref)]
  else:
    ir, static_noops = cached_ir
    scan_report = packet.get('scans',[])
    prepared_nodes = len(recipe_plans)
    for ordinal,(lease,_,_,_) in recipe_plans.items():
      plan_slots[ordinal] = lease.abi_address
      owners.append(lease)
      if type(lease) is _C.PreparedKernelLease or hasattr(lease, 'buffer_requirements'):
        native_workspace_leases.append((ordinal, tape.instructions[ordinal].event_id, lease))
    native_workspace_leases.sort(key=lambda row: row[0])
  # Prepared kernels describe workspace first. Physical roots and addresses are
  # supplied by the same resource compiler used for graph tensor buffers.
  native_program_owner = None
  with preparation_phase(_preparation, 'physical-effects'):
    if _lowered.communication_providers() and not _lowered._communication_finalized:
      raise ValueError('communication requires a finalized resource plan before graph binding')
    if native_workspace_leases:
      from vecops.planner.compiler import (native_workspace_requirements,
                                          activate_native_buffers)
      from vecops import memory
      runtime = runtime or memory.current_runtime() or memory.default_runtime()
      requirements = []
      event_positions = None
      for ordinal, event_id, lease in native_workspace_leases:
        if hasattr(lease, 'suspend_buffers'):
          _rollback.callback(lease.suspend_buffers)
        # Source-kernel leases describe a fixed ABI, while a transport provider
        # can change its description during the placement handshake above.
        fixed = _lowered._fixed_workspace.get(ordinal)
        if fixed is not None and fixed[0] is lease:
          requirements.extend(fixed[1])
        else:
          if event_positions is None:
            event_positions = {event.id:event.index for event in execution.events}
          index = event_positions[event_id]
          requirements.extend(native_workspace_requirements(lease, prefix=f'kernel:{ordinal}', lifetime=(index,index+1)))
      if requirements:
        if memory_program is None:
          raise ValueError('native workspace requires an admitted graph memory program')
        native_program_owner = memory_program
        for ordinal, _event, lease in native_workspace_leases:
          prefix = f'kernel:{ordinal}'
          fixed = _lowered._fixed_workspace.get(ordinal)
          if fixed is not None and fixed[0] is lease:
            bindings = {req.id[len(prefix)+1:]:memory_bindings[req.id]
                        for req in fixed[1] if req.id in memory_bindings}
          else:
            bindings = {item['name']:memory_bindings[f"{prefix}/{item['name']}"]
                        for item in lease.buffer_requirements if f"{prefix}/{item['name']}" in memory_bindings}
          activate_native_buffers(lease, native_program_owner, prefix=prefix, bindings=bindings)
        owners.append(native_program_owner)
      else:
        for _ordinal, _event, lease in native_workspace_leases:
          lease.activate_buffers({}, runtime)
    scan_output_prototypes = None
    if scan_bodies and getattr(tape, 'metadata_only', False):
      from ._metadata import output_prototypes
      prototype_values = values
      if scan_banks and graph is not None:
        graph_inputs = tuple(graph.inputs())
        prototype_values = dict(values)
        for banks in scan_banks.values():
          for original in banks:
            prototype_values[original] = graph_inputs[input_positions[original]]
      scan_output_prototypes = output_prototypes(execution, tape, prototype_values, graph, examples)
    if cached_ir is None:
      action_receipt = None
      if action_ordinals:
        waits,alias_bindings=_resolve_action_effects(recorded_effects,action_ordinals,action_phases,
                                                    execution,action_placement,boxed_action_accesses,
                                                    graph_name=capture.name,instructions=tape.instructions,
                                                    cohort_alias_agreement=_preparation is not None)
        _bind_action_effects(recorded_effects,action_ordinals,action_phases)
        action_receipt=_action_recipe_receipt(recorded_effects)
      node = graph.create('prim::TupleConstruct', outputs, 1);graph.appendNode(node)
      node.output().setType(torch._C.TupleType([x.type() for x in outputs]));graph.registerOutput(node.output())
      graph_inputs = tuple(graph.inputs()) if scan_banks else ()
      for scan in scan_bodies:
        start_marker = scan_body_markers[scan.begin[1]]
        end_marker = scan_body_markers[scan.end[1]]
        scratch = {graph_inputs[input_positions[original]]: values[alternate]
                   for original, alternate in scan_banks.get(scan.begin[1], {}).items()}
        _scan_lowering.emit(graph, start_marker, end_marker, scan, scratch)
        start_marker.destroy()
        end_marker.destroy()
        scan_report.append(dict(name=scan.name, iterations=scan.count))
      torch._C._jit_pass_lint(graph)
      ir = serialize_graph(graph)
      if recipe_contract is not None:
        capture._executor_recipe = recipe.export(ir,recipe_contract,recipe_plans,plan_slots,
            recipe_handles,static_noops,scans=scan_report,
            effects=action_receipt)
        if capture._executor_recipe is None:
          capture._executor_recipe_reason = 'export-rejected'
    from vecops.distributed._progress import replay_owner
    communication_owner = replay_owner()
    progress_hooks = (0, 0, 0, 0)
    if communication_owner is not None:
      owners.append(communication_owner)
      spin = False
      if communication_owner.dedicated:
        from vecops.distributed._graph_contracts import requires_progress_spin
        lowered_graph = graph if cached_ir is None else torch._C.parse_ir(ir)
        spin = requires_progress_spin(lowered_graph, _executor_namespace)
      progress_hooks = communication_owner.replay_hooks(spin)
  with preparation_phase(_preparation, 'executable-binding'):
    failure = None
    for bind_aliases,relations in alias_bindings:
      try:
        bind_aliases(relations)
      except Exception as error:
        if _preparation is None:
          raise
        # Each provider vote drains its own group. Finish later scheduled
        # provider votes before propagating failure across the whole cohort.
        if failure is None:
          failure = error
    if failure is not None:
      raise failure
    plans = [[site, address, *waits.get(site, ())] for site, address in plan_slots.items()]
    handles = [[site, value] for site, value in (recipe_handles or {}).items()] if recipe_contract else []
    image = ExecutorImage(ir, elides_empty=bool(static_factories))
    executor = image.bind(examples, progress=progress_hooks, fixed=action_fixed_inputs, plans=plans, handles=handles)
    result = TorchReplay(executor, tape, bound, owners, ir, execution,
                         len(static_factories), memory_program,
                         sorted({execution.tensors[key].storage_id for key in
                                 factory_ids - static_factories - replacements.keys()}))
    if shared_measurements:
      timing_path = f"{os.environ['VECOPS_SHARED_PAGE_AUDIT']}.samples.{os.getpid()}.jsonl"
      sink = _shared_timing_sink(executor, shared_measurements, timing_path, capture.name)
      result._shared_page_sink = sink
      result._run = _timed_replay(result._run, sink)
      result._run_profiled = _timed_replay(result._run_profiled, sink)
    if getattr(tape, 'metadata_only', False):
      # Describe output storage without submitting the executable. Initializer
      # outputs can then bind a steady graph before any numeric work is done.
      from ._metadata import output_prototypes
      result.metadata_outputs = (scan_output_prototypes if scan_bodies else
                                 output_prototypes(execution, tape, values, graph, examples))
    result._scratch_owner = scratch_owner
    result._retained_output_owner = output_owner
    result._owns_memory_program = owns_memory_program
    result._workspace_leases = tuple(lease for _, _, lease in native_workspace_leases
                                     if hasattr(lease, 'suspend_buffers'))
    result._ownership_proof = native_donation
    result.native_memory_program = native_program_owner
    result.prepared_graph_plan = _lowered
    result.framework_requirements = _lowered.framework_requirements
    if action_ordinals:
      try:
        result.allocator_policy['native_graph_actions'] = executor.native_graph_actions()
        metadata = []
        for ordinal in sorted(action_ordinals):
          lease=prepared_cache[ordinal][0]
          if (edges:=getattr(lease,'graph_action_metadata',None)) is not None:
            metadata.append(dict(ordinal=ordinal,action=lease.graph_action_name,edges=edges))
        if metadata:
          result.allocator_policy['native_action_metadata'] = metadata
      except AttributeError as error:
        raise RuntimeError('installed VecOps replay executor lacks the resident action ABI') from error
    result._protected_storages = {execution.tensors[x].storage_id for x in opaque_tensors}
    result.allocator_policy.update(
        recorded_cpp_plan_nodes=prepared_nodes,
        structured_scans=scan_report,
        shared_page_collectives=shared_decisions,
        native_pointwise_nodes=len(pointwise),
        hoisted_static_views=len(alias_nodes),
        eliminated_static_noops=static_noops,
        native_island_sizes=list(executor.native_island_sizes()),
        resident_island_sizes=[size for size in executor.native_island_sizes() if size >= 2],
        pointwise_scratch_bytes=sum(execution.tensors[ref.id].metadata.logical_bytes
            for ordinal,(_,_,_,ref,_) in pointwise.items() if ordinal not in pointwise_inplace),
        native_pointwise_inplace_nodes=len(pointwise_inplace),
        native_pointwise_donations=len(donations),
        native_kernel_donations=len(native_rewrites),
        static_factory_count=len(static_factories),
        initialized_factory_count=sum(effects(tape.instructions[ordinal].function._schema).factory
                                      for ordinal in pointwise),
        factory_candidates=len(factory_ids),
        framework_storage_count=len(_lowered.framework_requirements),
        static_scratch_arena_bytes=scratch_owner.numel() if scratch_owner is not None else 0,
        static_scratch_required_bytes=scratch_required_bytes,
        linked_memory_program=memory_program is not None,
        buffer_placement={kind:owner.placement_stats() for kind,owner in
            (('transient', scratch_owner), ('retained', output_owner)) if hasattr(owner, 'placement_stats')},
        borrowed_outputs=borrow_outputs,
        retained_output_tensor_count=retained_output_count,
        retained_output_arena_bytes=output_owner.numel() if output_owner is not None else 0,
        immutable_planner_state_borrowing=borrow_readonly_state)
    if static_factories:
      result.allocator_policy['factory_storage'] = (
          'private static scratch and separate borrowed output arena' if borrow_outputs else
          'private static scratch; escaping factories use ATen')
  tape.tensors.update(bound_bindings)
  tape.tensors = {identity:tensor for identity,tensor in tape.tensors.items()
                  if identity in bound_ids or identity in input_ids}
  tape.storage_bindings = {identity:tensor for identity,tensor in tape.storage_bindings.items()
                          if identity in bound_ids or identity in input_ids}
  _lowered._compiled = True
  _lowered.capture = None
  return result


def _communication_placement(ref,execution,tape,describe,bindings,runtime,view):
  """Cold public placement facts for a native collective provider."""
  if not isinstance(ref,_Ref):return None
  from collections import Counter
  from vecops.memory import native as m
  from torch._subclasses.fake_tensor import is_fake
  info=execution.tensors[ref.id];metadata=info.metadata
  if (not isinstance(metadata.element_size,int) or
      not all(isinstance(n,int) for n in (*metadata.shape,*metadata.strides))):return None
  itemsize=metadata.element_size
  logical=metadata.logical_bytes
  span=(0 if 0 in metadata.shape else 1+sum((n-1)*stride for n,stride in zip(metadata.shape,metadata.strides)))*itemsize
  if not span:return {}
  key=bindings.get(info.storage_id,info.storage_id)
  endpoint=describe(key,byte_offset=metadata.storage_offset*itemsize,size_bytes=span) if describe else None
  if endpoint is not None:
    segments=endpoint.segments
  else:
    storage=execution.storages[info.storage_id]
    dynamic={execution.tensors[input.id].storage_id for input in tape.input_refs if isinstance(input,_Ref)}
    if (not (storage.external or storage.persistent) or info.storage_id in dynamic):return None
    tensor=tape.storage_bindings.get(ref.id)
    if tensor is None or is_fake(tensor) or tensor.device.type!='cpu':return None
    address=m.VirtualAddress();address.address_space='host';address.value=tensor.data_ptr()
    external=m.ExternalMemoryView('communication-cost-observation',address,span,tensor,None,False)
    try:observation=runtime.observe_external(view,external)
    except RuntimeError:return None
    if not observation.complete:return None
    segments=observation.observed_placement
  weights=Counter()
  for segment in segments:weights[segment.pool]+=segment.size_bytes
  if sum(weights.values())!=span or (len(weights)>1 and span!=logical):return None
  return dict(weights)


def _shared_timing_sink(executor, measurements, path, graph_name):
  from vecops.distributed.shared_calibration import record_replay

  def drain(completed):
    events = executor.take_shared_page_events()
    if completed:
      record_replay(path, graph_name, measurements, events)
  return drain


def _timed_replay(run_graph, drain):
  def run(*args):
    completed = False
    try:
      outputs = run_graph(*args)
      completed = True
      return outputs
    finally:
      drain(completed)
  return run


class TorchReplay:
  """CPU inference executable compiled by :class:`GraphCapture`.

  Weights/buffers are the Tensor objects observed during capture: changing
  their contents is visible; replacing a module attribute requires recapture.
  Outputs preserve aliases and storage lifetime. Outputs aliased to input/state
  or explicitly reused resource-program slots are borrowed and may change on later
  replay; clone them to retain values. By default functional outputs are
  allocated by ATen. Explicit borrow_outputs also reuses supported outputs.
  Resource-program tensor storages pin their actual physical binding, so
  escaping views remain valid after the executable or program is closed.
  """
  def __init__(self, executor, tape, bound, owners, ir, execution, planned_count, plan, unplanned):
    self._executor = executor
    self._input_spec = tape.input_spec
    self._input_refs = tape.input_refs
    self._tensor_only_inputs = all(isinstance(x, _Ref) for x in self._input_refs)
    self._output_leaves = tape.output_leaves
    self._output_spec = tape.output_spec
    self._tensor_only_outputs = all(isinstance(x, _Ref) for x in tape.output_leaves)
    self._bound = tuple(bound)
    # Cold, non-owning evidence for alias-closure checks when linking outputs
    # into another executable. Distinct StorageImpls may overlap physically.
    import torch
    self._tensor_types = (torch.Tensor, torch.nn.Parameter)
    def span(value):
      if not isinstance(value, torch.Tensor):
        return None
      storage = value.untyped_storage()
      return storage.data_ptr(), storage.nbytes()
    self._input_storage_spans = tuple(map(span, tape.input_leaves))
    self._bound_storage_spans = tuple(map(span, self._bound))
    self._owners = tuple(owners) + (tape.module_owner,)
    self.ir = ir
    self.graph = execution
    self.memory_program = plan
    self.planned_factory_count = planned_count
    self.allocator_policy = {'factory_storage':'private plan arenas' if plan else 'captured/ATen',
                             'functional_aten':'native ATen allocator',
                             'unplanned_storages':unplanned}
    self._lock = threading.Lock()
    self._run = executor.run
    self._run_profiled = executor.run_profiled
    self._shared_page_sink = None

  def close(self):
    """Stop this executable and release bindings owned by a standalone graph."""
    if not self._lock.acquire(blocking=False):
      raise RuntimeError('cannot close a running graph')
    try:
      if self._run is None:
        return
      if self._owns_memory_program:
        for lease in reversed(self._workspace_leases):
          lease.suspend_buffers()
        self.memory_program.close()
      self._run = self._run_profiled = self._executor = None
      self._shared_page_sink = None
      self._bound = self._owners = ()
      self._workspace_leases = ()
    finally:
      self._lock.release()

  def fixed_output_values(self, values):
    """Cold descriptors for fixed, privately owned output storage only."""
    from ._output_transfer import fixed_values
    return fixed_values(self, values)

  def prepare_output_transfer(self, values, consumer, *, input_offset,
                              target_program, target_bindings):
    """Prepare readonly cache copies into explicit resource-program destinations.

    The caller supplies a materialized destination Program and an explicit map
    from cache indices to its buffers, and asserts invocation-scoped immutability
    across other graphs. Consumer writes and unsafe aliases fail. This helper
    performs no automatic promotion; canonical source contents stay unchanged.
    """
    from ._output_transfer import prepare
    return prepare(self, values, consumer, input_offset=input_offset,
                   target_program=target_program,target_bindings=target_bindings)

  def native_graph_actions(self):
    """Return compiled action phase/edge identities and native step/grid counts."""
    if not self._lock.acquire(blocking=False):
      raise RuntimeError('cannot read resident actions during graph replay')
    try:
      if self._executor is None:
        raise RuntimeError('graph replay is closed')
      return self._executor.native_graph_actions()
    finally:
      self._lock.release()

  def native_island_operators(self):
    """Return ordered operator names for each selectable resident profile island."""
    if not self._lock.acquire(blocking=False):
      raise RuntimeError('cannot read resident islands during graph replay')
    try:
      if self._executor is None:
        raise RuntimeError('graph replay is closed')
      return self._executor.native_island_operators()
    finally:
      self._lock.release()

  def _restore_outputs(self, leaves):
    if self._tensor_only_outputs:
      return self._output_spec.unflatten(leaves)
    values = iter(leaves)
    outputs = [next(values) if isinstance(x, _Ref) else x for x in self._output_leaves]
    return self._output_spec.unflatten(outputs)

  def prepare_scan(self, carry, rows, *, dynamic_indices=None, fixed_inputs=(),
                   output=None, output_dtypes=None):
    """Bind a recurrent scan of this graph on the carry and one row per step.

    Positional Tensor leaves enter the replay in carry-then-row order. The
    output pytree must match the carry. An output selector can project Tensor
    leaves into that pytree. Specify dynamic_indices to also bind invariant
    operands in the remaining input positions, in capture order.
    The scan is reusable for new bindings with the same geometry and row count.
    """
    import torch
    from ._scan import ScanRows, scan
    from ._structured_loop import compile_structured_loop
    from torch.utils._pytree import tree_flatten, tree_unflatten

    leaves, carry_spec = tree_flatten(carry)
    if not isinstance(rows, ScanRows) or not rows.rows:
      raise ValueError('replay scan requires at least one explicit row')
    if not self._tensor_only_inputs or not self._tensor_only_outputs:
      raise TypeError('replay scan requires Tensor-only fragment inputs and outputs')
    positions = range(len(self._input_refs))
    dynamic = tuple(positions if dynamic_indices is None else dynamic_indices)
    dynamic_set = set(dynamic)
    fixed = tuple(index for index in positions if index not in dynamic_set)
    fixed_inputs = tuple(fixed_inputs)
    if (len(dynamic_set) != len(dynamic) or not dynamic_set.issubset(positions)
        or len(fixed) != len(fixed_inputs)):
      raise ValueError('replay scan bindings do not match the fragment input positions')

    def selected(result):
      values = self._output_spec.unflatten(result)
      values, spec = tree_flatten(output(values) if output is not None else values)
      if spec != carry_spec:
        raise ValueError('replay scan output does not match the carry pytree')
      return tuple(values)

    casts = ()
    if output_dtypes is not None:
      dtypes = selected([getattr(torch, self.graph.tensors[ref.id].metadata.dtype.removeprefix('torch.'))
                         for ref in self._output_leaves])
      casts = tuple(None if old == new else new
                    for old, new in zip(dtypes, output_dtypes, strict=True))

    def build(builder, table, *inputs):
      initial, constants = inputs[:len(leaves)], inputs[len(leaves):]
      invariants = dict(zip(fixed, constants, strict=True))

      def step(state, row):
        changing = dict(zip(dynamic, (*state, *tree_flatten(row)[0]), strict=True))
        operands = invariants | changing
        result = selected(builder.call(self, *(operands[index] for index in positions)))
        if casts:
          return tuple(value if dtype is None else builder.to_dtype(value, dtype)
                       for value, dtype in zip(result, casts, strict=True))
        return result

      return scan(step, initial, table)

    if not self._lock.acquire(blocking=False):
      raise RuntimeError('graph replay is not reentrant or concurrently callable')
    try:
      if self._run is None:
        raise RuntimeError('graph replay is closed')
      executable = compile_structured_loop(build, inputs=(rows, *leaves, *fixed_inputs))
    finally:
      self._lock.release()

    def run(value, table, *, fixed_inputs=fixed_inputs):
      values, spec = tree_flatten(value)
      if spec != carry_spec:
        raise ValueError('replay scan changed the carry pytree')
      if not self._lock.acquire(blocking=False):
        raise RuntimeError('graph replay is not reentrant or concurrently callable')
      try:
        if self._run is None:
          raise RuntimeError('graph replay is closed')
        return tree_unflatten(executable(table, *values, *fixed_inputs), carry_spec)
      finally:
        self._lock.release()

    return run

  def run_tensors(self, tensors, *, profile_native_island=None):
    """Replay already flattened, all-Tensor inputs in capture leaf order.

    This avoids Python pytree rebuilding and duplicate Tensor metadata queries.
    Exact Python Tensor types are still required; the ordinary native executor
    checks every input/state's metadata, keys, names and aliases before running
    anything. Context/ownership/reentrancy/output contracts match __call__.
    A zero-based resident island index optionally returns (output, timing).
    Its kernel count is allocator_policy['resident_island_sizes'][index].
    Use native_island_operators() to choose an island by its operator names.
    Singleton native plans are excluded from this resident island index.
    Timing rows are (kernel index, operator, lane, start ns on a monotonic
    clock, elapsed ns, team barrier ns, team barrier count). Profiling measures
    existing barriers and adds no new synchronization.
    """
    _check_context()
    if not self._lock.acquire(blocking=False):
      raise RuntimeError('graph replay is not reentrant or concurrently callable')
    try:
      if self._run is None:
        raise RuntimeError('graph replay is closed')
      if not self._tensor_only_inputs:
        raise ValueError('flat Tensor replay requires all captured input leaves to be tensors')
      tensors = tuple(tensors)
      if len(tensors) != len(self._input_refs):
        raise ValueError('graph replay flat input count changed')
      tensor_types = self._tensor_types
      for tensor in tensors:
        if type(tensor) not in tensor_types:
          raise TypeError('graph replay rejects Tensor subclasses, FakeTensors and tensor modes')
      arguments = [*tensors, *self._bound]
      if profile_native_island is None:
        leaves = self._run(arguments)
      else:
        leaves, timing = self._run_profiled(arguments, profile_native_island)
      value = self._restore_outputs(leaves)
      return value if profile_native_island is None else (value, timing)
    finally:
      self._lock.release()

  def __call__(self, *args, **kwargs):
    from torch.utils._pytree import tree_flatten
    _check_context()
    if not self._lock.acquire(blocking=False):
      raise RuntimeError('graph replay is not reentrant or concurrently callable')
    try:
      if self._run is None:
        raise RuntimeError('graph replay is closed')
      leaves, spec = tree_flatten((args, kwargs))
      if spec != self._input_spec:
        raise ValueError('graph replay input container structure changed')
      tensors = []
      for expected, actual in zip(self._input_refs, leaves):
        if isinstance(expected, _Ref):
          _check_tensor(actual);tensors.append(actual)
        elif type(actual) is not type(expected) or actual != expected:
          raise ValueError('graph replay static non-Tensor input changed')
      return self._restore_outputs(self._run(tensors + list(self._bound)))
    finally:
      self._lock.release()


__all__ = ['TorchReplay']
