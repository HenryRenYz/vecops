# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Check graph effects for native transfers with opaque completion tickets."""
from collections import defaultdict
from functools import partial


def tensor_byte_span(execution, tensor_id):
  """Return the storage ID and conservative half-open byte envelope of a view."""
  tensor = execution.tensors[tensor_id]
  meta = tensor.metadata
  begin = meta.storage_offset * meta.element_size
  extent = 0 if not meta.logical_bytes else (
      1 + sum((size-1)*stride for size, stride in zip(meta.shape, meta.strides))) * meta.element_size
  return tensor.storage_id, begin, begin + extent


def validate_tensor_transfers(execution, phases, views, boundary):
  def storage(ref):
    return execution.tensors[ref.id].storage_id

  span = partial(tensor_byte_span, execution)
  tickets = {}
  ticket_storages = set()
  for (launch, waiting, match_binding), op in phases.values():
    if waiting:
      continue
    ticket = op.result
    ticket_storage = storage(ticket)
    if ticket_storage in ticket_storages:
      raise ValueError('asynchronous transfer tickets must have distinct storage')
    ticket_storages.add(ticket_storage)
    outputs, inputs = (tuple(ref.id for ref in tensors) for tensors in op.arguments[:2])
    binding = op.arguments[2:] if match_binding else ()
    tickets[ticket.id] = launch, outputs, inputs, binding
  if any(hasattr(ref, 'id') and storage(ref) in ticket_storages for ref in boundary):
    raise ValueError('asynchronous transfer tickets cannot cross the graph boundary')

  active = {}
  by_storage = defaultdict(list)

  def check_access(tensor_id, writes):
    owner = execution.tensors[tensor_id].storage_id
    if owner in ticket_storages:
      raise ValueError('asynchronous transfer tickets can only be used by their wait operation')
    pending = by_storage.get(owner)
    if not pending:
      return
    _, begin, end = span(tensor_id)
    if begin == end:
      return
    for _, output, low, high in pending:
      if begin < high and low < end and (output or writes):
        raise ValueError('asynchronous transfer payload accessed before wait')

  for event in execution.events:
    if event.id not in phases:
      if event.attributes.get('metadata_query'):
        continue
      if event.id in views and event.outputs and not any(use.access.writes for use in event.uses):
        operands = {execution.tensors[use.tensor_id].storage_id for use in event.uses}
        if all(execution.tensors[output].storage_id in operands for output in event.outputs):
          continue
      for use in event.uses:
        if use.access.value not in {'alias', 'allocate'}:
          check_access(use.tensor_id, use.access.writes)
      continue
    (launch, waiting, match_binding), op = phases[event.id]
    if waiting:
      ticket, out, inp, *binding = op.arguments
      bound = (launch, tuple(ref.id for ref in out), tuple(ref.id for ref in inp),
               tuple(binding) if match_binding else ())
      if ticket.id not in active or tickets[ticket.id] != bound:
        raise ValueError('asynchronous transfer wait must match its launch and payload views')
      for owner in active.pop(ticket.id):
        pending = [entry for entry in by_storage[owner] if entry[0] != ticket.id]
        if pending:
          by_storage[owner] = pending
        else:
          del by_storage[owner]
      continue
    ticket = op.result.id
    _, outputs, inputs, _ = tickets[ticket]
    regions = [(tensor, writes) for writes, tensors in ((True, outputs), (False, inputs))
               for tensor in tensors]
    for tensor, writes in regions:
      check_access(tensor, writes)
    owners = set()
    for tensor, writes in regions:
      owner, begin, end = span(tensor)
      if begin != end:
        by_storage[owner].append((ticket, writes, begin, end))
        owners.add(owner)
    active[ticket] = owners
  if active:
    raise ValueError('asynchronous transfer must be waited before graph exit')
