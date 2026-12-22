# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Instantiate the semantic effects of a qualified FakeTensor recording."""

from dataclasses import replace
from os.path import commonprefix

import torch
from torch._guards import detect_fake_mode
from torch._subclasses.fake_tensor import is_fake
from torch.multiprocessing.reductions import StorageWeakRef
from torch.utils._python_dispatch import _disable_current_modes
from torch.utils._pytree import tree_flatten, tree_unflatten

from ._replay import _Ref, _StorageOrigin
from ._torch_effects import effects
from .ir import Event, TensorKind, TensorUse
from .torch import _storage_identity


_VERSIONED_EVENTS = {'operator', 'loop_write'}


class MetadataRepeatUnsupported(ValueError):
  """The current invocation cannot use the recorded storage and effect contract."""


class MetadataInvocation:
  """A metadata-only region specialization, instantiated without tensor operators.

  The caller certifies the same operation and control-flow contract. This class
  checks boundary geometry and aliases, then relocates the original accesses,
  lifetimes, and nested loop samples into the active semantic graph. Only returned
  values and external views needed by a replay tape get FakeTensor objects.
  """

  def __init__(self, events, tensors, storages, loops, outputs, output_spec, *,
               external, instructions=(), spans=None, scope=None, entering_aliases=(),
               collective_relocations=()):
    self.events = tuple(events)
    self.tensors = tensors
    self.storages = storages
    self.loops = tuple(loops)
    self.outputs, self.output_spec = outputs, output_spec
    self.external = external
    self.entering_aliases = frozenset(entering_aliases)
    self.instructions = tuple(instructions)
    self.collective_relocations = tuple(collective_relocations)
    self.spans = spans or {}
    self.scope = scope if scope is not None else commonprefix([e.scope for e in self.events])
    self.versions = {}
    for event in self.events:
      if event.kind not in _VERSIONED_EVENTS:
        continue
      for use in event.uses:
        storage = tensors[use.tensor_id].storage_id
        self.versions.setdefault(storage, use.version_before)

  @classmethod
  def from_projection(cls, capture):
    tape = capture._torch_replay_tape
    graph = capture._torch_execution_graph
    invocation = cls(graph.events, graph.tensors, graph.storages, graph.loops,
                     tape.output_leaves, tape.output_spec, external=tape.tensors)
    invocation.input_refs, invocation.input_spec = tape.input_refs, tape.input_spec
    invocation.original_inputs = tape.input_leaves
    return invocation

  @classmethod
  def from_interval(cls, parent, event_start, instruction_start, loop_start, scope, result):
    """Snapshot a closed layer interval of an active projected recording."""
    tape = parent._torch_replay_tape
    events = tuple(parent.events[event_start:])
    instructions = tuple(tape.instructions[instruction_start:])
    loops = tuple(parent.loops[loop_start:])
    if not events or not instructions or any(loop.end_event is None for loop in loops):
      raise MetadataRepeatUnsupported('metadata layer has no complete recording')
    leaves, spec = tree_flatten(result)
    output_ids = [parent._object_entry(value) for value in leaves]
    if None in output_ids:
      raise MetadataRepeatUnsupported('metadata layer requires Tensor output leaves')
    outputs = [_Ref(key) for key in output_ids]
    selected = {key for event in events for key in event.outputs}
    selected.update(use.tensor_id for event in events for use in event.uses)
    selected.update(ref.id for ref in outputs)
    selected.update(ref.id for instruction in instructions
                    for ref in tree_flatten((instruction.arguments, instruction.result))[0]
                    if isinstance(ref, _Ref))
    selected.update(key for loop in loops for sample in loop.samples
                    for key in (*sample.input_tensors, *sample.output_tensors))
    operands = selected.copy()
    pending = list(selected)
    while pending:
      base = parent.tensors[pending.pop()].alias_of
      if base is not None and base not in selected:
        selected.add(base)
        pending.append(base)
    # Preserve deterministic order without scanning the already observed model.
    tensors = {key: parent.tensors[key] for key in sorted(selected, key=lambda key: int(key[1:]))}
    storages = {t.storage_id: parent.storages[t.storage_id] for t in tensors.values()}
    event_ids = {event.id for event in events}
    entering = {key for key, tensor in tensors.items() if tensor.producer_event not in event_ids}
    if any(tensor.escapes or key in parent._cache_lifetime_ends
           for key, tensor in tensors.items() if key not in entering):
      raise MetadataRepeatUnsupported('metadata layer retains Python-owned state')
    # Alias closure also includes historical views that no event or instruction
    # consumes. Their descriptors can be rehomed through an entering operand's
    # storage even when the original Tensor objects have expired.
    entering_aliases = entering - operands
    entering &= operands
    external = {key: tape.tensors[key] for key in entering if key in tape.tensors}
    external.update((ref.id, value) for ref, value in zip(outputs, leaves, strict=True)
                    if ref.id in entering and ref.id not in external)
    missing = entering - external.keys()
    if missing:
      for identity, (reference, key) in parent._objects.items():
        if key not in missing:
          continue
        value = reference() if reference is not None else parent._strong_objects[identity]
        if value is not None:
          external[key] = value
          missing.remove(key)
          if not missing:
            break
    entering_storages = {tensors[key].storage_id for key in external}
    if missing or any(storage.allocation_event not in event_ids and identity not in entering_storages
                      for identity, storage in storages.items()):
      raise MetadataRepeatUnsupported('metadata layer has unbound entering state')
    spans = {key: tape.tensor_spans[key] for key in selected if key in tape.tensor_spans}
    relocations = getattr(tape, '_collective_relocations', {})
    collective_relocations = [(offset, recipe) for offset in range(len(instructions))
                              if (recipe := relocations.get(str(instruction_start + offset))) is not None]
    return cls(events, tensors, storages, loops, outputs, spec, external=external,
               instructions=instructions, spans=spans, scope=scope, entering_aliases=entering_aliases,
               collective_relocations=collective_relocations)

  def projected_arguments(self, args):
    leaves, spec = tree_flatten((args, {}))
    if spec != self.input_spec:
      raise MetadataRepeatUnsupported('metadata invocation input pytree changed')
    bindings = {}
    for original, ref, value in zip(self.original_inputs, self.input_refs, leaves, strict=True):
      if isinstance(ref, _Ref):
        if ref.id in bindings and bindings[ref.id] is not value:
          raise MetadataRepeatUnsupported('metadata invocation repeated input changed')
        bindings[ref.id] = value
      elif type(value) is not type(original) or value != original:
        raise MetadataRepeatUnsupported('metadata invocation static input changed')
    return bindings

  def _relocate_state_views(self, shifts):
    shifted_storages = {key for key, shift in shifts.items() if shift}
    if not shifted_storages:
      return {}
    if any(use.access.writes and self.tensors[use.tensor_id].storage_id in shifted_storages
           for event in self.events if event.kind in _VERSIONED_EVENTS for use in event.uses):
      raise MetadataRepeatUnsupported('metadata invocation writes relocated layer state')
    producers = {instruction.event_id: instruction.function._schema
                 for instruction in self.instructions}
    relocated = {}
    for identity, tensor in self.tensors.items():
      if (tensor.storage_id not in shifted_storages or identity in self.external
          or identity in self.entering_aliases):
        continue
      schema = producers.get(tensor.producer_event)
      if schema is None or not effects(schema).relocatable:
        raise MetadataRepeatUnsupported('metadata invocation has a non-relative layer state view')
      metadata = tensor.metadata
      shift = shifts[tensor.storage_id]
      if (metadata.layout != 'torch.strided' or type(metadata.element_size) is not int
          or metadata.element_size <= 0 or shift % metadata.element_size
          or type(metadata.storage_offset) is not int
          or any(type(x) is not int or x < 0 for x in (*metadata.shape, *metadata.strides))):
        raise MetadataRepeatUnsupported('metadata invocation layer state geometry cannot be relocated')
      offset = metadata.storage_offset + shift // metadata.element_size
      extent = 0 if 0 in metadata.shape else 1 + sum(
          (size - 1) * stride for size, stride in zip(metadata.shape, metadata.strides, strict=True))
      if offset < 0 or (offset + extent) * metadata.element_size > self.storages[tensor.storage_id].bytes:
        raise MetadataRepeatUnsupported('metadata invocation layer state view exceeds its storage')
      relocated[identity] = replace(metadata, storage_offset=offset)
    return relocated

  def instantiate(self, parent, bindings, *, instruction_scalar=None, relocatable_state=(),
                  relocatable_inputs=()):
    """Rebind a recording and append its events. Rejection leaves the graph intact."""
    mode = detect_fake_mode()
    if mode is None or not getattr(mode, '_vecops_metadata_no_numeric', False):
      raise MetadataRepeatUnsupported('metadata invocation requires strict FakeTensorMode')
    tape = getattr(parent, '_torch_replay_tape', None)
    if bool(tape is not None) != bool(self.instructions):
      raise MetadataRepeatUnsupported('metadata invocation replay context changed')

    tensor_ids, storage_ids, roots, values, shifts = {}, {}, {}, {}, {}
    inverse, distinct_tensors = {}, set()
    output_storage_ids = {
        self.tensors[ref.id].storage_id for ref in self.outputs if isinstance(ref, _Ref)
    }
    with _disable_current_modes(), mode, torch._C.DisableTorchFunction():
      for identity, original in self.external.items():
        value = bindings.get(identity, original)
        target_id = parent._object_entry(value)
        source = self.tensors[identity]
        if target_id is None or target_id in distinct_tensors:
          raise MetadataRepeatUnsupported('metadata invocation tensor geometry changed')
        target = parent.tensors[target_id]
        expected, actual = source.metadata, target.metadata
        shift = 0
        if actual != expected:
          # Scan rows may be views of a larger input tensor. The relocated
          # interval below checks that any shifted storage is only read.
          permitted = identity in relocatable_inputs or (
              identity in relocatable_state and source.read_only and target.read_only)
          if (not permitted
              or type(expected.storage_offset) is not int or type(actual.storage_offset) is not int
              or type(expected.element_size) is not int or expected.element_size <= 0
              or replace(actual, storage_offset=expected.storage_offset) != expected):
            raise MetadataRepeatUnsupported('metadata invocation tensor geometry changed')
          shift = (actual.storage_offset - expected.storage_offset) * expected.element_size
        distinct_tensors.add(target_id)
        source_storage = source.storage_id
        target_storage = target.storage_id
        if (self.storages[source_storage].bytes != parent.storages[target_storage].bytes
            or storage_ids.setdefault(source_storage, target_storage) != target_storage
            or inverse.setdefault(target_storage, source_storage) != source_storage
            or shifts.setdefault(source_storage, shift) != shift):
          raise MetadataRepeatUnsupported('metadata invocation storage alias contract changed')
        if source_storage in output_storage_ids and source_storage not in roots:
          fake = value if is_fake(value) else mode.state_proxy(value)
          roots[source_storage] = fake.untyped_storage()
        tensor_ids[identity], values[identity] = target_id, value

      for key, storage in self.storages.items():
        if key not in storage_ids and (storage.external or storage.allocation_event is None):
          raise MetadataRepeatUnsupported('metadata invocation external storage has no binding')

      relocated = self._relocate_state_views(shifts)
      for ref in self.outputs:
        if isinstance(ref, _Ref) and ref.id not in values:
          info = self.tensors[ref.id]
          if (info.metadata.layout != 'torch.strided'
              or type(self.storages[info.storage_id].bytes) is not int):
            raise MetadataRepeatUnsupported('metadata invocation output has unresolved storage geometry')

      def tensor_value(identity):
        if identity not in values:
          info = self.tensors[identity]
          key = info.storage_id
          metadata = relocated.get(identity, info.metadata)
          if key not in roots:
            roots[key] = torch.empty(self.storages[key].bytes, dtype=torch.uint8,
                                     device=metadata.device).untyped_storage()
          dtype = getattr(torch, metadata.dtype.removeprefix('torch.'))
          values[identity] = torch.empty(0, dtype=dtype, device=metadata.device).set_(
              roots[key], metadata.storage_offset, metadata.shape, metadata.strides)
        return values[identity]

      output_values = [tensor_value(ref.id) if isinstance(ref, _Ref) else ref for ref in self.outputs]

    new_storages, new_tensors = {}, {}
    for key, storage in self.storages.items():
      if key in storage_ids:
        continue
      target = f's{parent._storage_counter + len(new_storages) + 1}'
      storage_ids[key] = target
      new_storages[target] = storage
    for key, tensor in self.tensors.items():
      if key in tensor_ids:
        continue
      target = f't{parent._tensor_counter + len(new_tensors) + 1}'
      tensor_ids[key] = target
      new_tensors[target] = tensor

    event_index = parent._event_counter
    event_ids = {event.id: f'e{event_index + i}' for i, event in enumerate(self.events, 1)}
    loop_ids = {loop.id: f'l{parent._loop_counter + i}' for i, loop in enumerate(self.loops, 1)}
    if any(('loop_id' in event.attributes and event.attributes['loop_id'] not in loop_ids)
           or ('enter_event' in event.attributes and event.attributes['enter_event'] not in event_ids)
           for event in self.events):
      raise MetadataRepeatUnsupported('metadata invocation has an open control-flow boundary')
    external_versions = parent._storage_versions
    offsets = {key: external_versions.get(target, 0) - self.versions.get(key, 0)
               for key, target in storage_ids.items()}
    versions = {}
    events = []
    parent_scope = parent.scope
    scope_depth = len(self.scope)
    for offset, event in enumerate(self.events, 1):
      if event.kind in _VERSIONED_EVENTS:
        uses = []
        for use in event.uses:
          key = self.tensors[use.tensor_id].storage_id
          before = use.version_before + offsets[key]
          after = use.version_after + offsets[key]
          versions[storage_ids[key]] = after
          uses.append(TensorUse(tensor_ids[use.tensor_id], use.access, use.argument, before, after))
      else:
        uses = [TensorUse(tensor_ids[use.tensor_id], use.access, use.argument,
                          use.version_before, use.version_after) for use in event.uses]
      attributes = dict(event.attributes)
      if 'loop_id' in attributes:
        attributes['loop_id'] = loop_ids[attributes['loop_id']]
      if 'enter_event' in attributes:
        attributes['enter_event'] = event_ids[attributes['enter_event']]
      events.append(Event(event_ids[event.id], event_index + offset, event.kind, event.name,
                          (*parent_scope, *event.scope[scope_depth:]), uses,
                          [tensor_ids[key] for key in event.outputs], attributes))
    def loop_attributes(loop):
      if not loop.attributes.get('scan_body'):
        return loop.attributes
      return {**loop.attributes,
              'scan_selects': [tensor_ids[key] for key in loop.attributes.get('scan_selects', ())],
              'scan_packed_selects': [tensor_ids[key] for key in loop.attributes.get('scan_packed_selects', ())],
              'scan_rows': [[tensor_ids[key] for key in column] for column in loop.attributes['scan_rows']]}

    loops = [
        replace(loop, id=loop_ids[loop.id], begin_event=event_ids[loop.begin_event],
                end_event=event_ids[loop.end_event],
                scope=(*parent_scope, *loop.scope[scope_depth:]),
                attributes=loop_attributes(loop),
                samples=[replace(sample, begin_event=event_ids[sample.begin_event],
                                 end_event=event_ids[sample.end_event],
                                 input_tensors=[tensor_ids[key] for key in sample.input_tensors],
                                 output_tensors=[tensor_ids[key] for key in sample.output_tensors])
                         for sample in loop.samples])
        for loop in self.loops
    ]

    if tape is not None:
      def remap(value):
        if isinstance(value, _Ref):
          return _Ref(tensor_ids[value.id])
        if isinstance(value, tuple):
          return tuple(map(remap, value))
        if isinstance(value, list):
          return list(map(remap, value))
        if isinstance(value, dict):
          return {key: remap(item) for key, item in value.items()}
        return value

      instructions = []
      for instruction in self.instructions:
        arguments = instruction.arguments
        if instruction_scalar is not None:
          arguments = instruction_scalar(instruction, arguments)
        instructions.append(replace(instruction, event_id=event_ids[instruction.event_id],
                                    arguments=remap(arguments), result=remap(instruction.result)))

    for target, storage in new_storages.items():
      parent.storages[target] = replace(storage, id=target, tensors=[],
          annotations=dict(storage.annotations), allocation_event=event_ids[storage.allocation_event])
      parent._storage_live_objects[target] = 0
      parent._storage_versions[target] = 0
    for target, tensor in new_tensors.items():
      storage = parent.storages[storage_ids[tensor.storage_id]]
      history = tensor.id in self.entering_aliases
      kind = TensorKind.temporary if history or tensor.kind == TensorKind.output else tensor.kind
      # Anchor metadata-only predecessors at the actual storage allocation.
      # A producer-less row would incorrectly extend a temporary to graph start.
      producer = storage.allocation_event if history else event_ids.get(tensor.producer_event)
      parent.tensors[target] = replace(tensor, id=target, kind=kind, escapes=False,
          annotations=dict(tensor.annotations),
          storage_id=storage.id, persistent=tensor.persistent and not history,
          producer_event=producer, metadata=relocated.get(tensor.id, tensor.metadata),
          alias_of=tensor_ids.get(tensor.alias_of))
      storage.tensors.append(target)
    parent._storage_versions.update(versions)
    parent._tensor_counter += len(new_tensors)
    parent._storage_counter += len(new_storages)
    parent._event_counter += len(events)
    parent._loop_counter += len(loops)
    parent.events.extend(events)
    parent.loops.extend(loops)
    for identity, value in values.items():
      target_id = tensor_ids[identity]
      if target_id in new_tensors:
        parent._remember_object(value, target_id)
        with torch._C.DisableTorchFunction():
          parent._storage_keys[_storage_identity(value)] = parent.tensors[target_id].storage_id
    if tape is not None:
      if self.collective_relocations:
        start = len(tape.instructions)
        relocations = getattr(tape, '_collective_relocations', None)
        if relocations is None:
          relocations = tape._collective_relocations = {}
        # A repeated symbolic consumer still needs its own local binding.
        relocations.update((str(start + offset), recipe) for offset, recipe in self.collective_relocations)
      tape.instructions.extend(instructions)
      # Only new entering state needs encoding for later state relocation.
      anchors = {}
      for identity in self.external:
        target = tensor_ids[identity]
        if target not in tape.tensors and target not in tape.produced:
          tape.encode(values[identity])
        if target in tape.tensor_spans:
          metadata = parent.tensors[target].metadata
          anchors[self.tensors[identity].storage_id] = (
              tape.tensor_spans[target][0] - metadata.storage_offset * metadata.element_size)
      for key, root in roots.items():
        if storage_ids[key] in new_storages:
          begin = root._cdata << 64
          receipt = _StorageOrigin(StorageWeakRef(root), begin, begin + root.nbytes())
          tape.produced_storage_origins[root._cdata] = receipt
          tape.produced_storage_receipts[storage_ids[key]] = receipt
          anchors[key] = begin
      for target, tensor in new_tensors.items():
        tape.produced.add(target)
        metadata = parent.tensors[target].metadata
        synthetic = -int(storage_ids[tensor.storage_id][1:]) << 64
        start = anchors.get(tensor.storage_id, synthetic) + metadata.storage_offset * metadata.element_size
        span = self.spans.get(tensor.id, (0, 0))
        tape.tensor_spans[target] = start, start + span[1] - span[0]
    return tree_unflatten(output_values, self.output_spec)
