# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Byte-range relations from cold, backend-certified physical descriptions."""


def describe_host_ranges(runtime, view, ranges):
  """Describe external ranges together while their Python owners are pinned."""
  from vecops.memory import native
  entries = []
  for address, size, owner in ranges:
    pointer = native.VirtualAddress()
    pointer.address_space, pointer.value = 'host', address
    entries.append(native.ExternalMemoryView('host-range', pointer, size, owner, read_only=True))
  if not entries:
    return ()
  try:
    return runtime.describe_external_batch(view, entries)
  except (RuntimeError, ValueError):
    return (None,) * len(entries)


def describe_bound_slots(runtime, view, binding, invocation):
  """Resolve slot receipts for exactly the live owner's binding generation."""
  from vecops.memory import native

  from vecops.planner._residency import ScratchBinding
  if isinstance(binding, ScratchBinding):
    return {k:v for part in binding.parts
            for k,v in describe_bound_slots(runtime, view, part, invocation).items()}
  generation = binding.generation
  stamp = native.InvocationStamp()
  stamp.id, stamp.binding_generation = invocation, generation
  context = native.InvocationContext()
  context.stamp = stamp
  environment = runtime.resolve_operands(view, binding, context)
  observed = environment.invocation
  if observed is None or observed.id != invocation or observed.binding_generation != generation:
    raise ValueError('stale physical binding receipt')
  slots = {item.symbol: item for item in environment.memories if item.kind == native.MemoryRefKind.slot}
  if any(item.generation != generation for item in slots.values()):
    raise ValueError('stale physical slot receipt')
  return slots


def physical_ranges(descriptor, offset, size, *, required_access=None):
  """Clip complete physical spans to a byte range in descriptor order."""
  stop=offset+size
  cursor=offset
  result=[]
  for span in descriptor.spans:
    begin=max(offset,span.offset_bytes)
    end=min(stop,span.offset_bytes+span.size_bytes)
    if begin>=end:
      continue
    if begin!=cursor or not span.physical_identity:
      raise ValueError('requires complete physical independence receipts')
    if required_access is not None and required_access not in span.access:
      from vecops.memory import native

      if required_access == native.AccessMode.write:
        raise ValueError('destination requires a writable physical binding')
      raise ValueError('source requires a readable physical binding')
    physical=span.physical_offset_bytes+begin-span.offset_bytes
    result.append((span.physical_identity,physical,physical+end-begin))
    cursor=end
  if cursor!=stop:
    raise ValueError('requires complete physical independence receipts')
  return tuple(result)


def ranges_overlap(left,right):
  return any(a==b and low<end and begin<high
             for a,low,high in left for b,begin,end in right)


def copy_range_conflict(reads, writes):
  """Check a copy batch before execution, including repeated destination spans."""
  from itertools import chain

  intervals = sorted(chain(((identity, low, high, False) for identity, low, high in reads),
                           ((identity, low, high, True) for identity, low, high in writes)))
  backing = None
  read_end = write_end = 0
  for identity, low, high, writable in intervals:
    if identity != backing:
      backing = identity
      read_end = write_end = 0
    if writable:
      if low < write_end:
        return 'targets'
      if low < read_end:
        return 'source'
      write_end = high
    else:
      if low < write_end:
        return 'source'
      read_end = max(read_end, high)
  return None
