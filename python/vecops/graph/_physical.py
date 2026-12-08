# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Byte-range relations from cold, backend-certified physical descriptions."""


from ..memory._physical import physical_ranges as _physical_ranges, ranges_overlap as _ranges_overlap


def range_relation(left,right):
  if left is None or right is None:
    return 'unknown'
  if left==right:
    return 'exact'
  return 'overlap' if _ranges_overlap(left,right) else 'disjoint'


def action_range_conflicts(effects, actions):
  """Find conflicting ordinals touching an action using logical and backing ranges.

  An unknown backing conflicts with every other operand if either can write.
  Known ranges use half-open intervals. Read/read pairs are never dependencies.
  """
  from collections import defaultdict
  from heapq import heappop, heappush

  logical, physical = defaultdict(list), defaultdict(list)
  writers, unknown_read, unknown_write, occupied = set(), set(), set(), set()
  neighbors = {ordinal: set() for ordinal in actions}

  def connect(a, b):
    if a == b:
      return
    if a in neighbors:
      neighbors[a].add(b)
    if b in neighbors:
      neighbors[b].add(a)

  for ordinal, operands in effects.items():
    for _, (storage, begin, end), backing, access in operands:
      write = bool(access & 2)
      occupied.add(ordinal)
      if write:
        writers.add(ordinal)
      logical[storage].append((begin, end, ordinal, write))
      if backing is None:
        (unknown_write if write else unknown_read).add(ordinal)
      else:
        for identity, low, high in backing:
          physical[identity].append((low, high, ordinal, write))

  for family in (logical, physical):
    for intervals in family.values():
      if len(intervals) < 2 or not any(ordinal in actions for _, _, ordinal, _ in intervals):
        continue
      active = {(action, write): set() for action in (False, True) for write in (False, True)}
      endings = []
      for slot, (begin, end, ordinal, write) in enumerate(sorted(intervals)):
        while endings and endings[0][0] <= begin:
          _, group, other = heappop(endings)
          active[group].remove(other)
        action = ordinal in actions
        for (other_action, other_write), entries in active.items():
          if (action or other_action) and (write or other_write):
            for other, _ in entries:
              connect(ordinal, other)
        group = action, write
        entry = ordinal, slot
        active[group].add(entry)
        heappush(endings, (end, group, entry))

  for ordinal in unknown_write:
    for other in (occupied if ordinal in actions else occupied & actions):
      connect(ordinal, other)
  for ordinal in unknown_read - unknown_write:
    for other in (writers if ordinal in actions else writers & actions):
      connect(ordinal, other)
  return neighbors


def disjoint_strided_runs(left, left_metadata, right, right_metadata):
  """Prove separated periodic payload envelopes in the same physical backing.

  Inner axes may contain padding. An outer axis whose stride is a multiple of
  a period retains the inner envelope's position modulo that period.
  """
  from math import gcd

  if not left or not right or len(left) != 1 or len(right) != 1 or left[0][0] != right[0][0]:
    return False

  def periodic_envelopes(metadata, length):
    width = metadata.element_size
    steps = sorted((stride * width, extent) for stride, extent in
                   zip(metadata.strides, metadata.shape, strict=True) if extent > 1)
    if width <= 0 or any(extent <= 0 for extent in metadata.shape) or (steps and steps[0][0] < 0):
      return ()
    periods = [0] * (len(steps) + 1)
    for index in range(len(steps) - 1, -1, -1):
      periods[index] = gcd(steps[index][0], periods[index + 1])
    candidates = []
    for period, (step, extent) in zip(periods[:-1], steps, strict=True):
      if width <= period:
        candidates.append((period, width))
      width += (extent - 1) * step
    return candidates if length == width else ()

  _, left_begin, left_end = left[0]
  _, right_begin, right_end = right[0]
  a = periodic_envelopes(left_metadata, left_end - left_begin)
  b = periodic_envelopes(right_metadata, right_end - right_begin)
  for a_period, a_width in a:
    for b_period, b_width in b:
      period = gcd(a_period, b_period)
      offset = (right_begin - left_begin) % period
      if a_width <= offset and b_width <= period - offset:
        return True
  return False


def host_action_ranges(descriptor,offset,size):
  """Use the same process-private identity as the default CPU allocator."""
  try:
    ranges=_physical_ranges(descriptor,offset,size)
  except ValueError:
    return None
  result=[]
  for identity,begin,end in ranges:
    if identity.startswith('linux-private:'):
      identity='private_cpu'
    if result and result[-1][0]==identity and result[-1][2]==begin:
      result[-1]=(identity,result[-1][1],end)
    else:
      result.append((identity,begin,end))
  return tuple(result)
