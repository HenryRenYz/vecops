# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""FakeTensor executable recording and storage-only runtime binding.

Recording never submits a CPU kernel. Binding allocates/views storage, without
running the recorded program; input-dependent values are computed by replay.
Unknown external tensors are rejected rather than filled with invented data.
"""
from contextlib import nullcontext
from weakref import ref
from copy import deepcopy
from dataclasses import replace

import torch
from torch.utils._pytree import tree_flatten, tree_unflatten
from torch._subclasses.fake_tensor import is_fake

from ._replay import _Tape, _Ref


def metadata_mode():
  """Disable CPU fallback and tensor constant folding during shape tracing."""
  from torch._subclasses.fake_tensor import FakeTensorMode, FakeTensorConverter
  from .capture import current_capture
  from .torch import bind_state_proxy, _storage_identity

  class StateConverter(FakeTensorConverter):
    """Observe both explicit conversion and implicit Torch dispatch conversions."""
    def from_real_tensor(self, fake_mode, t, *args, **kwargs):
      proxy = super().from_real_tensor(fake_mode, t, *args, **kwargs)
      if proxy is not t and fake_mode.known_proxy(t) is not proxy:
        fake_mode._state_proxies[id(t)] = ref(t), ref(proxy)
        with torch._C.DisableTorchFunction():
          key = _storage_identity(t)
          if key is not None:
            fake_mode._storage_proxies[key] = ref(t.untyped_storage()), ref(proxy.untyped_storage())
          graph = current_capture()
          if graph is not None and getattr(graph, '_state_mode', None) is fake_mode:
            bind_state_proxy(graph, t, proxy)
      return proxy

  from ._effect_program import VIEWS, geometry

  class MetadataMode(FakeTensorMode):
    def dispatch(self, func, types, args=(), kwargs=None):
      if func in VIEWS and not kwargs:
        result = geometry(func, args, {}, self)
        if result is not None:
          return result
      return super().dispatch(func, types, args, kwargs or {})

    def from_tensor(self, tensor, *args, **kwargs):
      # Re-converting a view already belonging to this mode would allocate a
      # second metadata storage and break input-to-state alias relations.
      if getattr(tensor, 'fake_mode', None) is self and not args and not kwargs:
        return tensor
      return super().from_tensor(tensor, *args, **kwargs)

    def known_proxy(self, tensor):
      entry = self._state_proxies.get(id(tensor))
      return entry[1]() if entry is not None and entry[0]() is tensor else None

    def proxy_storage(self, tensor, key):
      entry = self._storage_proxies.get(key)
      if entry is not None and entry[0]() is tensor.untyped_storage() and (storage := entry[1]()) is not None:
        return storage

    def state_proxy(self, tensor):
      proxy = self.known_proxy(tensor)
      return self.from_tensor(tensor) if proxy is None else proxy

    def may_turn_const(self, tensor):
      return False
  mode = MetadataMode(allow_non_fake_inputs=True, allow_fallback_kernels=False)
  mode.fake_tensor_converter = StateConverter()
  mode._state_proxies = {}
  mode._storage_proxies = {}
  mode._native_functions = {}
  mode._vecops_metadata_no_numeric = True
  return mode


def template_prototype_storage(size):
  """Reserve a CPU storage address for template geometry, without touching pages."""
  if size:
    import mmap
    buffer = mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    storage = torch.frombuffer(buffer, dtype=torch.uint8).untyped_storage()
  else:
    storage = torch.empty(0, dtype=torch.uint8, device='cpu').untyped_storage()
  storage._vecops_template_prototype = True
  return storage


def is_template_prototype(tensor):
  return getattr(tensor.untyped_storage(), '_vecops_template_prototype', False)


def capture_metadata(capture, function, args, kwargs, *, state_owner=None):
  from torch._guards import detect_fake_mode
  from .torch import record_torch, register_inputs, register_module_state, mark_graph_outputs
  from ._replay import _reject_tensor_data_escapes
  mode = detect_fake_mode()
  if mode is None or not getattr(mode, '_vecops_metadata_no_numeric', False):
    raise RuntimeError('metadata capture requires the strict metadata_mode() context')
  if capture.events or capture._finished:
    raise RuntimeError('metadata capture requires a fresh graph')
  owner = function if hasattr(function, 'named_parameters') else getattr(function, '__self__', None)
  owner = getattr(owner, 'owner', owner) if state_owner is None else state_owner
  capture._metadata_sources = {}
  with capture:
    register_inputs(capture, (args, kwargs))
    if owner is not None:
      register_module_state(capture, owner, fake_mode=mode)
    tape = _Tape(capture, args, kwargs, metadata_only=True)
    tape.module_owner = owner
    capture._torch_replay_tape = tape
    with torch.inference_mode(), record_torch(capture), _reject_tensor_data_escapes():
      result = function(*args, **kwargs)
    mark_graph_outputs(capture, result)
    leaves, tape.output_spec = tree_flatten(result)
    tape.output_leaves = tape.encode(leaves)
  capture._torch_execution_graph = capture.finish()
  return result


def _view(storage, tensor, *, offset=None):
  return torch.empty(0, dtype=tensor.dtype, device='cpu').set_(storage,
      tensor.storage_offset() if offset is None else offset, tuple(tensor.shape), tuple(tensor.stride()))


def prototypes(values, shared=None):
  """Allocate uninitialized shape/alias prototypes; never read their contents."""
  shared = {} if shared is None else shared
  def one(value):
    if not isinstance(value, torch.Tensor) or not is_fake(value):
      return value
    storage = value.untyped_storage()
    if storage._cdata not in shared:
      shared[storage._cdata] = torch.empty(storage.nbytes(), dtype=torch.uint8, device='cpu').untyped_storage()
    return _view(shared[storage._cdata], value)
  leaves, spec = tree_flatten(values)
  return tree_unflatten([one(x) for x in leaves], spec)


def bind_metadata(capture, args, kwargs=None):
  """Replace metadata-only external bindings with current real storage."""
  tape = capture._torch_replay_tape
  if not getattr(tape, 'metadata_only', False):
    raise ValueError('not a metadata executable capture')
  kwargs = kwargs or {}
  leaves, spec = tree_flatten((args, kwargs))
  if spec != tape.input_spec:
    raise ValueError('metadata binding pytree changed')
  execution = capture._torch_execution_graph
  bindings = {ref.id:real for ref, real in zip(tape.input_refs, leaves) if isinstance(ref, _Ref)}
  roots = {}
  for identity, fake in tape.tensors.items():
    if identity in bindings:
      real = bindings[identity]
    elif not is_fake(fake):
      real = fake
    else:
      source = capture._metadata_sources.get(fake.untyped_storage()._cdata)
      if source is None:
        # FakeTensor preserves a real constant only for explicit literal
        # construction, not general input-dependent arithmetic.
        source = getattr(fake, 'constant', None)
        if source is None:
          raise ValueError(f'unbound metadata external tensor {identity}: {tuple(fake.shape)}')
      real = _view(source.untyped_storage(), fake)
    if tuple(real.shape) != tuple(fake.shape) or real.dtype != fake.dtype or tuple(real.stride()) != tuple(fake.stride()):
      raise ValueError(f'metadata binding geometry changed: {identity}')
    bindings[identity] = real
    info = execution.tensors[identity]
    old_offset = info.metadata.storage_offset
    storage = real.untyped_storage()
    root = (storage.data_ptr(), real.storage_offset()-old_offset, storage.nbytes())
    previous = roots.setdefault(info.storage_id,root)
    if previous != root:
      raise ValueError('metadata input/state storage alias contract changed')
  for storage_id, (base, delta, capacity) in roots.items():
    storage = execution.storages[storage_id]
    storage.bytes = capacity
    # Only storage groups that acquired real addresses need rebasing.
    for identity in storage.tensors:
      info = execution.tensors[identity]
      if delta:
        info.metadata = replace(info.metadata, storage_offset=info.metadata.storage_offset+delta)
      begin, end = tape.tensor_spans.get(identity, (0, 0))
      start = base+info.metadata.storage_offset*info.metadata.element_size
      tape.tensor_spans[identity] = (start,start+end-begin)
  tape.input_leaves = leaves
  tape.tensors = bindings
  tape.storage_bindings = {key:value.detach() for key,value in bindings.items()}
  if getattr(tape, '_collective_relocations', None):
    from vecops.distributed._template import rebind
    rebind(tape, execution)
  return capture


def output_prototypes(execution, tape, values, graph, examples):
  """Use fixed output slots where lowered; otherwise allocate metadata storage."""
  if hasattr(tape,'resource_output_prototypes'):
    return tape.resource_output_prototypes
  input_positions = {value:i for i,value in enumerate(graph.inputs())}
  roots = {}
  for identity, value in values.items():
    if identity in execution.tensors and value in input_positions:
      real = examples[input_positions[value]]
      info = execution.tensors[identity]
      roots.setdefault(info.storage_id, (real.untyped_storage(), real.storage_offset()-info.metadata.storage_offset))
  result = []
  for ref in tape.output_leaves:
    if not isinstance(ref, _Ref):
      result.append(ref)
      continue
    info = execution.tensors[ref.id]
    m = info.metadata
    if info.storage_id not in roots:
      roots[info.storage_id] = (torch.empty(execution.storages[info.storage_id].bytes,dtype=torch.uint8, device='cpu').untyped_storage(),0)
    storage, delta = roots[info.storage_id]
    result.append(torch.empty(0,dtype=getattr(torch,m.dtype.removeprefix('torch.')), device='cpu').set_(
        storage,m.storage_offset+delta,m.shape,m.strides))
  return tree_unflatten(result,tape.output_spec)

class MetadataRegionProjection:
  """Record a region tape from an existing semantic trace, without rerunning it.

  The parent remains the sole GraphCapture and dispatch recorder. This object
  only adds the executable instruction view of the same events. No parent
  tensor/lifetime records are modified when the regional view is finalized.
  """
  def __init__(self, parent, owner, args, kwargs=None, *, name='metadata-region'):
    from torch._guards import detect_fake_mode
    from ._template import sources
    mode = detect_fake_mode()
    if mode is None or not getattr(mode, '_vecops_metadata_no_numeric', False):
      raise ValueError('region projection requires strict metadata_mode()')
    if getattr(parent, '_torch_replay_tape', None) is not None:
      raise ValueError('region projections cannot overlap')
    self.parent, self.owner, self.name = parent, owner, name
    self.args, self.kwargs = args, kwargs or {}
    self.start = len(parent.events)
    self.available = sources(owner, args)
    self.mode = mode
    self.tape = _Tape(parent, args, self.kwargs, metadata_only=True)
    self.tape.module_owner = owner
    self.tape._region_projection = True
    self._native_functions = mode._native_functions
    self.finished = False
    parent._torch_replay_tape = self.tape

  def record_native(self, registration, arguments):
    """Attach an unmaterialized source call to the event collection just emitted."""
    if getattr(self.parent, '_torch_recording_dispatch_depth', 0):
      return
    from types import SimpleNamespace
    from .. import _schema_bridge
    key = id(registration)
    if key not in self._native_functions:
      signature = _schema_bridge._torch_schema(
          registration.name, registration.kernel_def, spec_order=registration.spec_order)
      schema = torch._C.parse_schema(f'{registration.library}::{signature}')
      self._native_functions[key] = registration, SimpleNamespace(
          _schema=schema, tags=(), _region_unresolved=True)
    _, function = self._native_functions[key]
    schema = function._schema
    event = self.parent.events[-1]
    if event.kind != 'operator' or event.name != schema.name:
      raise ValueError('source observer is not attached to its semantic event')
    self.tape.record(function, tuple(arguments), {}, None, event)

  def record_call(self, invoke, *, cache_invariants=None):
    """Observe one call and optionally extract its invariant cache producers.

    The deferred invariant callback may return None to keep the recording
    intact after observing an effect such as application-owned RNG.
    """
    from ._replay import _reject_tensor_data_escapes
    from ._value_cache import trace_cache_producers
    from .torch import record_torch

    observe = trace_cache_producers(self.parent) if cache_invariants is not None else nullcontext(())
    with record_torch(self.parent):
      try:
        with _reject_tensor_data_escapes(), observe as producers:
          result = invoke()
        if producers and (invariant := cache_invariants()) is not None:
          return result, self.split_cache_producers(result, producers, invariant_inputs=invariant)
        return result, None
      finally:
        self.tape.cache_trace_values = None

  def finish(self, result, *, event_ids=None):
    from .capture import GraphCapture
    from .ir import Event, TensorKind
    if self.finished or self.parent._torch_replay_tape is not self.tape:
      raise ValueError('metadata region projection is not active')
    # Result encoding must happen while parent tensor objects are still live.
    leaves, self.tape.output_spec = tree_flatten(result)
    self.tape.output_leaves = self.tape.encode(leaves)
    del self.parent._torch_replay_tape
    self.finished = True
    instruction_events = {instruction.event_id for instruction in self.tape.instructions}
    region_events = self.parent.events[self.start:]
    if event_ids is not None:
      region_events = [event for event in region_events if event.id in event_ids]
    region_event_ids = {event.id for event in region_events}
    events = [event for event in region_events
              if event.kind != 'operator' or event.id in instruction_events]
    selected = set(self.tape.tensors)
    selected.update(ref.id for ref in self.tape.output_leaves if isinstance(ref, _Ref))
    for event in events:
      if event.kind == 'operator':
        selected.update(use.tensor_id for use in event.uses)
        selected.update(event.outputs)
    pending = list(selected)
    while pending:
      alias = self.parent.tensors[pending.pop()].alias_of
      if alias is not None and alias not in selected:
        selected.add(alias); pending.append(alias)
    # Copy only retained uses and give the detached view a dense timeline.
    # Event and use fields are immutable scalars or tuples of scope names.
    # Attributes can contain nested mutable values, so detach those as well.
    attribute_copies = {}
    events = [
        Event(event.id, index, event.kind, event.name, event.scope,
              [use for use in event.uses if use.tensor_id in selected],
              [key for key in event.outputs if key in selected],
              deepcopy(event.attributes, attribute_copies) if event.attributes else {})
        for index, event in enumerate(events, start=1)
    ]
    event_ids = {event.id for event in events}
    capture = GraphCapture(self.name, attributes=dict(self.parent.attributes))
    capture.events = events
    capture.tensors = {key:replace(self.parent.tensors[key],
        annotations=dict(self.parent.tensors[key].annotations)) for key in self.parent.tensors if key in selected}
    external = set(self.tape.tensors)
    outputs = {ref.id for ref in self.tape.output_leaves if isinstance(ref, _Ref)}
    produced_events={}
    def produced(value,event):
      if isinstance(value,_Ref):produced_events.setdefault(value.id,event)
      elif isinstance(value,(tuple,list)):
        for item in value:produced(item,event)
      elif isinstance(value,dict):
        for item in value.values():produced(item,event)
    for instruction in self.tape.instructions:
      produced(instruction.result,instruction.event_id)
    for key, tensor in capture.tensors.items():
      if tensor.producer_event not in instruction_events and key not in external and key in produced_events:
        tensor.producer_event=produced_events[key]
      if tensor.producer_event not in event_ids:
        tensor.producer_event = None
        if tensor.kind not in (TensorKind.parameter, TensorKind.buffer):
          tensor.kind = TensorKind.input
      # Escapes/retention outside this region are not outputs of this tape.
      tensor.escapes = key in outputs
    storage_ids = dict.fromkeys(t.storage_id for t in capture.tensors.values())
    event_order = {event.id:event.index for event in events}
    for key in storage_ids:
      old = self.parent.storages[key]
      allocated_here = old.allocation_event in region_event_ids
      allocation = old.allocation_event if old.allocation_event in event_ids else None
      if allocated_here and allocation is None:
        # A router can create its output through a Torch factory
        # hidden below the outer dispatcher op. Filtering that factory must
        # not turn a region-owned functional result into external storage.
        producers = {capture.tensors[item].producer_event for item in old.tensors
                     if item in selected and capture.tensors[item].producer_event in event_ids}
        allocation = min(producers,key=event_order.__getitem__) if producers else None
      capture.storages[key] = replace(old,
          tensors=[t for t in old.tensors if t in selected],
          allocation_event=allocation,
          external=old.external or not allocated_here or any(t in external for t in old.tensors),
          annotations=dict(old.annotations))
    capture.loops = [deepcopy(loop)for loop in self.parent.loops
                     if loop.begin_event in event_ids and loop.end_event in event_ids]
    capture.inputs = list(self.tape.tensors)
    capture.outputs = list(dict.fromkeys(ref.id for ref in self.tape.output_leaves if isinstance(ref, _Ref)))
    capture._torch_execution_graph = capture.finish()
    capture._torch_replay_tape = self.tape
    import weakref
    self.tape.capture = weakref.proxy(capture)
    self.tape._region_source_bindings = self._source_bindings()
    self.tape._region_owner = self.owner
    self.capture = capture
    return capture

  def split_cache_producers(self, result, records, *, invariant_inputs):
    """Extract a once-per-invocation producer tape and one shared body tape.

    Hoisting requires invariant input storage, no observable effects, and
    explicit outputs for every tensor that crosses the partition. Return
    None when that proof fails, leaving the original projection active.
    """
    from ._template import TemplateUnsupported
    parent, tape = self.parent, self.tape
    instructions = {item.event_id: item for item in tape.instructions}
    events = {event.id: event for event in parent.events[self.start:]
              if event.id in instructions}
    selected = {event.id for start, stop, _ in records for event in parent.events[start:stop]
                if event.id in events}
    if not selected:
      return None

    def references(value):
      if isinstance(value, _Ref):
        yield value.id
      elif isinstance(value, (tuple, list)):
        for item in value:
          yield from references(item)
      elif isinstance(value, dict):
        for item in value.values():
          yield from references(item)

    def storage(ref):
      return parent.tensors[ref].storage_id

    input_ids = set(references(tape.input_refs))
    invariant = {storage(parent.tensor_id(value)) for value in invariant_inputs}
    invariant_ids = {parent.tensor_id(value) for value in invariant_inputs}
    dynamic = {storage(ref) for ref in input_ids - invariant_ids}
    static = (invariant | {storage(ref) for ref in tape.tensors if ref not in input_ids}) - dynamic
    seeded = getattr(torch.Tag, "nondeterministic_seeded", None)
    dependencies, writes_by_event, last_writer = {}, {}, {}
    outputs_by_event = {
        event_id: set(references(instruction.result))
        for event_id, instruction in instructions.items()
    }
    producers = {ref: event for event, refs in reversed(tuple(outputs_by_event.items()))
                 for ref in refs if ref not in tape.tensors}
    for event_id, event in events.items():
      refs = set(references(instructions[event_id].arguments))
      refs.update(use.tensor_id for use in event.uses)
      dependencies[event_id] = refs, {last_writer[storage(ref)] for ref in refs
                                      if storage(ref) in last_writer}
      written = {storage(use.tensor_id) for use in event.uses if use.access.writes}
      writes_by_event[event_id] = written
      last_writer.update((key, event_id) for key in written)

    incoming = set()
    pending = list(selected)
    while pending:
      event = pending.pop()
      function = instructions[event].function
      if (seeded in getattr(function, "tags", ())
          or function._schema.name.startswith(("vecops_comm::", "_c10d_functional::"))):
        return None
      refs, required = dependencies[event]
      required = set(required)
      for ref in refs:
        key = storage(ref)
        allocation = parent.storages[key].allocation_event
        producer = producers.get(ref)
        if producer in events and events[producer].index < events[event].index:
          required.add(producer)
        if allocation in events:
          if allocation != event:
            required.add(allocation)
        elif key in static:
          incoming.add(key)
        else:
          return None
      for key in writes_by_event[event]:
        if parent.storages[key].allocation_event not in events or parent.storages[key].external:
          return None
      pending.extend(required - selected)
      selected.update(required)

    body = set(events) - selected
    if not body:
      return None
    outputs = dict(tape.cache_trace_values or {})
    for _, _, value in records:
      for leaf in tree_flatten(value)[0]:
        if isinstance(leaf, torch.Tensor):
          outputs[parent.tensor_id(leaf)] = leaf
    region_outputs = {parent.tensor_id(value) for value in tree_flatten(result)[0]
                      if isinstance(value, torch.Tensor)}
    available, body_inputs = set(), set()
    for instruction in tape.instructions:
      if instruction.event_id in body:
        body_inputs.update(set(references(instruction.arguments)) - available)
        available.update(outputs_by_event[instruction.event_id])
    region = parent.events[self.start:]
    positions = {event.id: index for index, event in enumerate(region)}
    row_writes = set()
    for loop in parent.loops:
      if not loop.attributes.get('scan_body') or loop.begin_event not in positions or loop.end_event not in positions:
        continue
      interval = region[positions[loop.begin_event]:positions[loop.end_event]]
      loop_ops = {event.id for event in interval if event.id in instructions}
      if not loop_ops & body:
        continue
      if not loop_ops <= body:
        return None
      body_inputs.update(ref for column in loop.attributes['scan_rows'] for ref in column)
      row_writes.update(storage(use.tensor_id) for event in interval if event.kind == 'loop_write'
                        for use in event.uses)
    body_inputs.update(region_outputs - available)
    crossing = {ref for ref in body_inputs
                if producers.get(ref) in selected or parent.storages[storage(ref)].allocation_event in selected}
    if not crossing or not crossing <= outputs.keys():
      return None
    body_writes = row_writes.union(*(writes_by_event[event] for event in body))
    if body_writes.intersection(incoming | {storage(ref) for ref in crossing}):
      return None

    slots = tuple(outputs[ref] for ref in parent.tensors if ref in crossing)
    args = self.args
    if self.kwargs or len(args) != 2:
      raise ValueError("cache partition expects (Tensor inputs, seed) projection arguments")
    del parent._torch_replay_tape
    try:
      init = self._project_events(selected, args, (None, slots), ":initialize")
      steady = self._project_events(body, (args[0], slots, args[1]), result, ":steady")
    except TemplateUnsupported:
      parent._torch_replay_tape = tape
      return None
    self.finished = True
    return slots, init, steady

  def _project_events(self, event_ids, args, result, suffix):
    from ._template import TemplateUnsupported

    projection = MetadataRegionProjection(self.parent, self.owner, args,
                                          name=self.name + suffix)
    projection.start = self.start
    old, new = self.tape, projection.tape
    relocations = getattr(old, '_collective_relocations', {})
    new._collective_relocations = {}
    for ordinal, item in enumerate(old.instructions):
      if item.event_id not in event_ids:
        continue
      # A deferred collective has no live handle yet. Its logical recipe
      # must follow the instruction to its index in this partition.
      if (recipe := relocations.get(str(ordinal))) is not None:
        new._collective_relocations[str(len(new.instructions))] = recipe
      new.instructions.append(item)
    involved = {use.tensor_id for event in self.parent.events[self.start:] if event.id in event_ids
                for use in event.uses}
    involved.update(ref for event in self.parent.events[self.start:] if event.id in event_ids
                    for ref in event.outputs)
    involved.update(self.parent.tensor_id(value) for value in tree_flatten(result)[0]
                    if isinstance(value, torch.Tensor))
    # A cache producer outside a scan can be extracted without losing the
    # boundaries of the replay body. Restore those markers only when this
    # partition owns the entire recorded loop and its carry references.
    loops = [loop for loop in self.parent.loops if loop.attributes.get('scan_body')]
    if loops:
      events = self.parent.events[self.start:]
      positions = {event.id: index for index, event in enumerate(events)}
      instructions = {item.event_id for item in old.instructions}
      markers = set()
      for loop in loops:
        if loop.begin_event not in positions or loop.end_event not in positions:
          continue
        begin, end = positions[loop.begin_event], positions[loop.end_event]
        operations = {event.id for event in events[begin:end] if event.id in instructions}
        if not operations & event_ids:
          continue
        carry = {ref for sample in loop.samples for ref in (*sample.input_tensors, *sample.output_tensors)}
        if not operations <= event_ids:
          projection.abort()
          raise TemplateUnsupported('cache partition splits a structured scan body')
        involved.update(carry)
        involved.update(ref for column in loop.attributes['scan_rows'] for ref in column)
        markers.update(event.id for event in events[begin:end] if event.kind == 'loop_write')
        markers.update((loop.begin_event, loop.end_event))
        for sample in loop.samples:
          markers.update((sample.begin_event, sample.end_event))
      event_ids = event_ids | markers
    new.tensor_spans.update((ref, span) for ref, span in old.tensor_spans.items() if ref in involved)
    new.tensors.update((ref, tensor) for ref, tensor in old.tensors.items() if ref in involved)
    new.produced.update(old.produced.intersection(involved) - new.tensors.keys())
    new.produced_storage_receipts.update(old.produced_storage_receipts)
    new.native_operators.update(old.native_operators)
    try:
      return projection.finish(result, event_ids=event_ids)
    except BaseException:
      projection.abort()
      raise

  def _source_bindings(self):
    """Resolve entering state to logical owner paths before arena relocation."""
    from ._template import TemplateUnsupported
    inputs = {ref.id for ref in self.tape.input_refs if isinstance(ref, _Ref)}
    result = {}
    symbols = []
    for key, value in self.available.items():
      proxy = self.mode.known_proxy(value)
      symbols.append((key, value, value if proxy is None else proxy))
    by_object = {id(value): row for row in symbols for value in row[1:]}
    by_storage = None
    def storage_key(value):
      return is_fake(value), value.untyped_storage()._cdata, value.dtype

    def span(tensor):
      begin=tensor.storage_offset()
      length=0 if not tensor.numel() else 1+sum((n-1)*stride for n,stride in zip(tensor.shape,tensor.stride()))
      return begin,begin+length
    for identity, tensor in self.tape.tensors.items():
      if identity in inputs:
        continue
      match=by_object.get(id(tensor))
      if match is None:
        low,high=span(tensor)
        if by_storage is None:
          by_storage = {}
          for row in symbols:
            for value in row[1:]:
              by_storage.setdefault(storage_key(value), []).append((row, value))
        for row, value in by_storage.get(storage_key(tensor), ()):
          start, end = span(value)
          if start <= low and high <= end:
            match = row
            break
      if match is None:
        raise TemplateUnsupported(f'regional state has no symbolic binding: {identity}')
      name,source,fake=match
      candidate=fake if is_fake(tensor) else source
      delta=tensor.storage_offset()-candidate.storage_offset()
      result[identity]=(name,tuple(source.shape),tuple(source.stride()),source.dtype,
                        source.device,delta,tuple(tensor.shape),tuple(tensor.stride()))
    return result

  def abort(self):
    if getattr(self.parent, '_torch_replay_tape', None) is self.tape:
      del self.parent._torch_replay_tape
    self.finished = True


def bind_projected_sources(capture, args=()):
  """Rebind an in-memory discovery tape after parameter arena relocation."""
  from ._template import sources
  tape = capture._torch_replay_tape
  bindings = getattr(tape, '_region_source_bindings', None)
  if bindings is None:
    return
  available = sources(tape._region_owner, args)
  for identity, (name, shape, strides, dtype, device, delta, view_shape, view_strides) in bindings.items():
    source = available[name]
    if (tuple(source.shape),tuple(source.stride()),source.dtype,source.device) != (shape,strides,dtype,device):
      raise ValueError('discovered region state geometry changed before binding')
    tape.tensors[identity] = torch.as_strided(source, view_shape, view_strides,
                                            source.storage_offset()+delta)
  resolve_projected_functions(capture)


def resolve_projected_functions(capture):
  tape=capture._torch_replay_tape
  for index, instruction in enumerate(tape.instructions):
    function = instruction.function
    if getattr(function, '_region_unresolved', False):
      schema = function._schema
      namespace, name = schema.name.split('::', 1)
      actual = getattr(getattr(getattr(torch.ops, namespace), name), schema.overload_name or 'default')
      if str(actual._schema) != str(schema):
        raise ValueError('source operator schema changed during discovery')
      tape.instructions[index] = replace(instruction, function=actual)
