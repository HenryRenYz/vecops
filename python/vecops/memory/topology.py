# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Canonical rank-relative topology for relocatable graph recipes."""
from __future__ import annotations

import json

from ._resource import Runtime


def rank_topology(runtime, threads, *, worker_cpus=None, communication_cpu=None):
  """Describe a certified single-NUMA Linux team and its allocation scope.

  The physical labels in this intermediate record are local to one host.
  Only the canonical form is suitable for persistent lookup. Incomplete or
  ambiguous scopes have no portable form.
  """
  if not isinstance(runtime, Runtime):
    return None
  view = runtime.view()
  bindings = {binding.object: binding for binding in runtime.describe_bindings()}
  cpus = {binding.labels['os_numa']: binding.labels for binding in bindings.values()
          if binding.backend == 'linux_cpu'}
  agents = [agent for agent in view.graph.agents if 'host_load_store' in agent.capabilities]
  if len(agents) != 1 or not view.allocation_tiers:
    return None

  def location(labels):
    return [labels['topology_package'], labels['topology_die'], labels['os_numa']]

  pools = []
  locations = set()
  try:
    agent, = agents
    labels = bindings[agent.id].labels
    grant = set(_expand_cpu_list(labels['allowed_cpus']))
    home = set(_expand_cpu_list(labels['cpus']))
    workers = set(worker_cpus) if worker_cpus is not None else grant
    if not workers or not workers <= grant:
      return None
    if communication_cpu is not None and communication_cpu >= 0 and communication_cpu not in home:
      return None
    for pool in view.graph.pools:
      if pool.id not in view.allocatable_pools:
        continue
      descriptor = bindings[pool.id]
      if descriptor.backend != 'linux_numa':
        return None
      owner = location(cpus[descriptor.labels['cpu_home_numa']])
      medium = descriptor.labels['memory_type']
      identity = (*owner, medium)
      if identity in locations:
        return None
      locations.add(identity)
      pools.append(dict(location=owner, kind=medium, capacity_group=pool.capacity_group,
                        address_space=pool.address_space, granularity=pool.granularity_bytes,
                        pages=sorted(pool.page_sizes_bytes), tier=view.allocation_tiers[pool.id],
                        ordinary=descriptor.labels['ordinary_allocation'] == 'true',
                        preferred=pool.id == view.allocatable_pools[0],
                        borrow=pool.id in view.borrow_pools))
    return dict(location=location(labels), pools=pools, threads=threads,
                cpus=len(workers), dedicated_progress=(communication_cpu is not None
                    and communication_cpu >= 0 and communication_cpu not in workers),
                capabilities=sorted(agent.capabilities), configuration=dict(runtime._configuration))
  except KeyError:
    return None


def _expand_cpu_list(value):
  for span in filter(None, value.split(',')):
    first, _, last = span.partition('-')
    yield from range(int(first), int(last or first) + 1)


def canonical_topology(members, *, anchors=()):
  """Encode a job scope by rank order and resource relations, without OS IDs."""
  if not members or any(member.get('topology') is None for member in members):
    return None
  hosts, sockets, dies, nodes, capacity = {}, {}, {}, {}, {}

  def ordinal(mapping, key):
    return mapping.setdefault(key, len(mapping))

  def location(host, labels):
    socket, die, numa = labels
    return (ordinal(hosts, host), ordinal(sockets, (host, socket)),
            ordinal(dies, (host, socket, die)), ordinal(nodes, (host, socket, die, numa)))

  # A subgroup can allocate in its parent job's region. Anchor these pool
  # owners to the same parent rank order used for the default group.
  for host, labels in anchors:
    location(host, labels)
  canonical_ranks = [location(row['host'], row['topology']['location']) for row in members]
  ranks = []
  for row, rank in zip(members, canonical_ranks, strict=True):
    host, scope = row['host'], row['topology']
    pools = []
    for pool in scope['pools']:
      # A home or borrowed pool without a corresponding participant may
      # contain unanchored symmetries. Keep that scope on its exact contract.
      if (host, *pool['location']) not in nodes:
        return None
      pools.append((location(host, pool['location']), pool))
    pools.sort(key=lambda entry: (entry[0], entry[1]['kind']))
    normalized = [
        {**pool, 'location': owner,
         'capacity_group': ordinal(capacity, (host, pool['capacity_group']))}
        for owner, pool in pools]
    ranks.append({**scope, 'location': rank, 'pools': normalized})
  return json.dumps(['rank-topology-v1', ranks], sort_keys=True, separators=(',', ':'), allow_nan=False)
