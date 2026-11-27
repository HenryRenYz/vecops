# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Record launch, receive readiness and retirement for a registered MPI slot."""
from dataclasses import dataclass


def validate_mpi_leases(execution, phases, outputs):
  """Qualify access to registered send and receive ranges across graph events."""
  def span(tensor_id):
    tensor = execution.tensors[tensor_id]
    m = tensor.metadata
    start = m.storage_offset*m.element_size
    extent = 0 if not m.logical_bytes else (1+sum(
        (size-1)*stride for size,stride in zip(m.shape,m.strides)))*m.element_size
    return tensor.storage_id, start, start+extent

  def intersects(a, b):
    return a[0] == b[0] and a[1] < b[2] and b[1] < a[2]

  plans, by_storage = {}, {}
  for _phase, args in phases.values():
    slot, source, output, geometry, _timeout = args
    ranges = tuple(span(ref.id) for ref in (slot,source,output))
    key = ranges[0]
    storage, base, end = key
    geometry = tuple(geometry)
    expected = (ranges[1][1]-base,ranges[1][2]-ranges[1][1],
                ranges[2][1]-base,ranges[2][2]-ranges[2][1])
    if (any(r[0] != storage for r in ranges) or not execution.storages[storage].external
        or geometry != expected or end > min(r[1] for r in ranges[1:])
        or intersects(ranges[1],ranges[2])):
      raise ValueError('MPI replay phases require the registered external slot and payload ranges')
    if key in plans:
      if plans[key] != ranges:
        raise ValueError('MPI replay slot changed its payload ranges')
      continue
    entries = by_storage.setdefault(storage, [])
    if any(intersects(r, old) for r in ranges for _,_,old in entries):
      raise ValueError('different MPI replay slots cannot share payload or control ranges')
    plans[key] = ranges
    entries.extend((key,index,region) for index,region in enumerate(ranges))

  for ref in outputs:
    if hasattr(ref, 'id') and (storage := execution.tensors[ref.id].storage_id) in by_storage:
      if any(intersects(span(ref.id), region) for _,_,region in by_storage[storage]):
        raise ValueError('MPI replay graph outputs cannot alias a registered slot; copy before retirement')

  state = dict.fromkeys(plans, 0)
  for event in execution.events:
    if event.id in phases:
      phase,args = phases[event.id]
      key = span(args[0].id)
      if state[key] != phase:
        raise ValueError('MPI replay requires start, ready and retire in order')
      state[key] = (phase+1)%3
      continue
    for use in event.uses:
      if use.access.value in {'alias','allocate'}:
        continue
      storage = execution.tensors[use.tensor_id].storage_id
      for key,index,region in by_storage.get(storage,()):
        if not intersects(span(use.tensor_id),region):
          continue
        if index == 0 or (index == 1 and state[key] and use.access.writes):
          raise ValueError('MPI replay cannot overwrite control or an in-flight send buffer')
        if index == 2 and (state[key] != 2 or use.access.writes):
          raise ValueError('MPI replay receive buffers are read-only between ready and retire')
  if any(state.values()):
    raise ValueError('MPI replay must retire its slots before graph exit')


@dataclass(frozen=True)
class MpiReplay:
  """One externally prepared shared region, with byte offsets relative to its slot.

  The caller supplies tensor views over the same local mapping that the MPI
  agent registered. Run start after writing the input, ready before reading
  the output, and retire after the last read and before reusing the slot.
  Copy any escaping output before retiring. On failure the caller retains the
  mapping until the owning transport has drained or aborted the request.
  """
  geometry: tuple[int, int, int, int]
  timeout_ms: int

  def native_operators(self):
    from ._build import load
    owner = load()
    return {f'vecops_comm::mpi_{name}': owner for name in ('start', 'ready', 'retire')}

  def start(self, slot, source, output):
    import torch
    torch.ops.vecops_comm.mpi_start.default(slot, source, output, self.geometry, self.timeout_ms)

  def ready(self, slot, source, output):
    import torch
    torch.ops.vecops_comm.mpi_ready.default(slot, source, output, self.geometry, self.timeout_ms)

  def retire(self, slot, source, output):
    import torch
    torch.ops.vecops_comm.mpi_retire.default(slot, source, output, self.geometry, self.timeout_ms)
