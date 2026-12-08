# SPDX-FileCopyrightText: 2026 HenryRenYz and af3-torchneo contributors
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""Reuse one FakeTensor layer recording across explicitly equivalent rows."""

from dataclasses import dataclass

import torch
from torch._guards import detect_fake_mode
from torch._subclasses.fake_tensor import is_fake
from torch.utils._pytree import tree_flatten, tree_leaves


@dataclass
class _RecordedLayer:
  invocation: object
  boundary: tuple
  seed_start: int
  seed_count: int
  seed_events: frozenset


class LayerMetadataRecorder:
  def __init__(self, regions, parent, contract):
    self.regions = regions
    self.parent = parent
    self.contract = contract
    self.records = {}

  @classmethod
  def current(cls, contract):
    if contract is None:
      return None
    from vecops.graph import current_capture
    from .metadata_regions import current_regions
    from .prepared import current_session
    regions, parent = current_regions() or current_session(), current_capture()
    tape = getattr(parent, '_torch_replay_tape', None)
    if (regions is None or regions.recording_seed is None or tape is None
        or not tape.metadata_only or tape.cache_trace_values is not None):
      return None
    return cls(regions, parent, contract)

  def run(self, block, module, index, carry, row):
    from vecops.graph._metadata_repeat import MetadataInvocation, MetadataRepeatUnsupported
    from vecops.graph._replay import _Ref
    from vecops.graph.torch import register_tensor
    from .state_contract import UnsupportedState

    parent = self.parent
    tape = parent._torch_replay_tape
    carried = tree_leaves(carry)
    inputs = tree_leaves(row)
    moving = carried + inputs
    if any(not isinstance(value, torch.Tensor) for value in moving):
      return block()
    try:
      with torch._C.DisableTorchFunction():
        key, state = self.contract(module, index)
        geometry = tuple((tuple(value.shape), tuple(value.stride()), value.dtype,
                          value.device, value.storage_offset() if i < len(carried) else None,
                          value.untyped_storage().nbytes()) for i, value in enumerate(moving))
      leaves, spec = tree_flatten((carry, row, state))
      if any(not isinstance(value, torch.Tensor) for value in leaves):
        return block()
      key = key, spec, geometry
    except UnsupportedState:
      return block()
    mode = detect_fake_mode()
    with torch._C.DisableTorchFunction():
      leaves = [value if is_fake(value) else mode.from_tensor(value) for value in leaves]
    seed_start = self.regions.recording_seed_count
    if key in self.records:
      saved = self.records[key]
      if saved is None:
        return block()
      replacements = {}
      for source, value in zip(saved.boundary, leaves, strict=True):
        if source not in saved.invocation.external:
          continue
        if source in replacements and replacements[source] is not value:
          return block()
        if parent._object_entry(value) is None:
          register_tensor(parent, value, external=True)
        replacements[source] = value

      delta = seed_start - saved.seed_start
      def relocate_seed(instruction, arguments):
        if instruction.event_id in saved.seed_events:
          return (arguments[0], arguments[1] + delta, *arguments[2:])
        return arguments

      try:
        carry_ids = set(saved.boundary[:len(carried)])
        row_ids = set(saved.boundary[len(carried):len(moving)]) - carry_ids
        state = set(saved.boundary[len(moving):]) - carry_ids - row_ids
        result = saved.invocation.instantiate(
            parent, replacements, instruction_scalar=relocate_seed, relocatable_state=state,
            relocatable_inputs=row_ids)
      except MetadataRepeatUnsupported:
        return block()
      self.regions.recording_seed_count += saved.seed_count
      return result

    event_start, instruction_start, loop_start = len(parent.events), len(tape.instructions), len(parent.loops)
    scope = parent.scope
    result = block()
    self.records[key] = None
    seed_count = self.regions.recording_seed_count - seed_start
    seed_id = parent._object_entry(self.regions.recording_seed)
    seed_events = {}
    if seed_id is not None and seed_count:
      ref = _Ref(seed_id)
      for instruction in tape.instructions[instruction_start:]:
        args = instruction.arguments
        if ref not in tree_flatten(args)[0]:
          continue
        if (instruction.function._schema.name != 'aten::add' or len(args) < 2
            or args[0] != ref or type(args[1]) is not int):
          return result
        seed_events[instruction.event_id] = args[1]
    if sorted(seed_events.values()) != list(range(seed_start, seed_start + seed_count)):
      return result
    try:
      invocation = MetadataInvocation.from_interval(
          parent, event_start, instruction_start, loop_start, scope, result)
    except MetadataRepeatUnsupported:
      return result
    boundary = tuple(parent._object_entry(value) for value in leaves)
    self.records[key] = _RecordedLayer(invocation, boundary, seed_start, seed_count, frozenset(seed_events))
    return result
