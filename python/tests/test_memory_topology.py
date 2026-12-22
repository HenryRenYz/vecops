# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
from vecops.memory.topology import canonical_topology


def members(locations, *, group_ids=None):
  if group_ids is None:
    group_ids = list(range(len(locations)))
  return [
      {'host': host, 'topology': dict(
          location=[socket, die, numa], threads=36, cpus=36,
          pools=[dict(location=[socket, die, numa], kind='DDR', borrow=False,
                      tier=0, granularity=4096, capacity_group=group_ids[rank])])}
      for rank, (host, socket, die, numa) in enumerate(locations)]


def test_canonical_topology_preserves_rank_partitions_not_os_ids():
  first = [(0, 0, 0, i) for i in range(4)]
  second = [(1, 5, 7, i) for i in range(10, 14)]
  assert canonical_topology(members(first)) == canonical_topology(members(second))
  pairs = [(0, 0, i // 2, i) for i in range(4)]
  interleaved = [pairs[i] for i in (0, 2, 1, 3)]
  assert canonical_topology(members(first)) != canonical_topology(members(pairs))
  assert canonical_topology(members(pairs)) != canonical_topology(members(interleaved))
  # All three two-rank relations have distinct canonical forms.
  assert len({canonical_topology(members(pair)) for pair in (
      first[:2], [(0, 0, 0, 0), (0, 0, 1, 4)], [(0, 0, 0, 0), (0, 1, 2, 8)])}) == 3


def test_canonical_topology_preserves_memory_grants_and_shared_groups():
  placement = [(0, 0, 0, 0), (0, 0, 0, 1)]
  regular = canonical_topology(members(placement))
  assert canonical_topology(members(placement, group_ids=['a', 'b'])) == regular
  assert canonical_topology(members(placement, group_ids=['a', 'a'])) != regular
  borrowed = members(placement)
  borrowed[0]['topology']['pools'][0]['borrow'] = True
  assert canonical_topology(borrowed) != regular
  borrowed[0]['topology']['pools'][0]['location'] = [4, 7, 22]
  assert canonical_topology(borrowed) is None


def test_subgroup_pool_owners_are_anchored_by_parent_ranks():
  def subgroup(host, socket, die, first_numa):
    locations = [(host, socket, die, first_numa + i) for i in range(4)]
    world = members(locations)
    world[0]['topology']['pools'].append(world[2]['topology']['pools'][0])
    anchors = [(rank['host'], rank['topology']['location']) for rank in world]
    assert canonical_topology(world[:2]) is None
    return canonical_topology(world[:2], anchors=anchors)

  assert subgroup('host0', 0, 0, 0) == subgroup('host1', 1, 3, 12)
