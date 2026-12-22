# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Advisory, per-solve supply of immediately available anonymous huge pages."""

from collections import Counter, defaultdict
import os
from pathlib import Path


def _orders(rows, base, large):
  """Only the Normal zone. Exclude DMA reserves and smaller, fragmented orders."""
  if large <= base or base <= 0 or large % base or large & (large - 1) or base & (base - 1):
    return {}
  order = (large // base).bit_length() - 1
  supply = Counter()
  for line in rows:
    fields = line.split()
    if fields[:1] != ['Node'] or fields[2:4] != ['zone', 'Normal']:
      continue
    node = int(fields[1].rstrip(','))
    counts = list(map(int, fields[4:]))
    if node < 0 or not counts or min(counts) < 0:
      raise ValueError('invalid free block counts')
    if len(counts) > order:
      supply[str(node)] += sum(n * (base << i) for i, n in enumerate(counts) if i >= order)
  return dict(supply)


def _sample():
  root = Path('/sys/kernel/mm/transparent_hugepage')
  if '[never]' in (root / 'enabled').read_text():
    return {}
  return _orders(Path('/proc/buddyinfo').read_text().splitlines(), os.sysconf('SC_PAGE_SIZE'),
                 int((root / 'hpage_pmd_size').read_text()))


def preferences(queries, view, groups):
  """Prefer ready extents only among comparable pools already in this grant.

  A node with multiple accounting domains cannot assign its free blocks to
  any one of them. Avoid such hints, including pools outside the active view.
  """
  if len(groups) < 2 or not hasattr(queries, 'describe_bindings'):
    return {}
  bindings = {d.object: d.labels for d in queries.describe_bindings() if d.backend == 'linux_numa'}
  nodes = Counter(b.get('os_numa') for b in bindings.values())
  owners = Counter(p.capacity_group for p in view.graph.pools)
  peers = defaultdict(list)
  for pool, group in groups.items():
    b = bindings.get(pool, {})
    node = b.get('os_numa')
    if (not node or nodes[node] != 1 or owners[group] != 1 or b.get('ordinary_allocation') != 'true'
        or not b.get('memory_type') or not b.get('socket') or pool in view.borrow_pools):
      continue
    peers[b['socket'], b['memory_type'], view.allocation_tiers.get(pool, 0)].append((node, pool))
  if not any(len(pools) > 1 for pools in peers.values()):
    return {}
  try:
    supply = _sample()
  except (OSError, ValueError, OverflowError):
    return {}
  limits = {}
  for pools in peers.values():
    known = [(supply[n], pool) for n, pool in pools if n in supply]
    if len(known) < 2:
      continue
    best = max(x for x, _ in known)
    # Preserve the best pool as a fallback even if its supply is also small.
    for amount, pool in known:
      if amount < best:
        limits[pool] = amount
  return limits


def respect_affinity(supply, requirements, budgets):
  """Do not displace a preferred working set solely to obtain large pages.

  Allow ordinary pages for explicitly preferred destinations. Sum unique
  logical allocations conservatively: overestimation can only remove the
  optional page hint. It never raises a pool, group or shared ledger limit.
  """
  preferred = Counter()
  if supply:
    for item in requirements:
      if (item.allocated and item.preferred_pools and not item.export_to
          and item.sharing_contract is None and item.placement is None):
        pool = item.preferred_pools[0]
        if pool in supply and (not item.allowed_pools or pool in item.allowed_pools):
          preferred[pool] += item.bytes
  return {pool: limit for pool, pages in supply.items()
          if (limit := max(pages, preferred[pool])) < budgets[pool]}
