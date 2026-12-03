# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Byte-range relations from cold, backend-certified physical descriptions."""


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
      raise ValueError('destination requires a writable physical binding')
    physical=span.physical_offset_bytes+begin-span.offset_bytes
    result.append((span.physical_identity,physical,physical+end-begin))
    cursor=end
  if cursor!=stop:
    raise ValueError('requires complete physical independence receipts')
  return tuple(result)


def ranges_overlap(left,right):
  return any(a==b and low<end and begin<high
             for a,low,high in left for b,begin,end in right)


def range_relation(left,right):
  if left is None or right is None:
    return 'unknown'
  if left==right:
    return 'exact'
  return 'overlap' if ranges_overlap(left,right) else 'disjoint'


def host_action_ranges(descriptor,offset,size):
  """Use the same process-private identity as the default CPU allocator."""
  try:
    ranges=physical_ranges(descriptor,offset,size)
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
