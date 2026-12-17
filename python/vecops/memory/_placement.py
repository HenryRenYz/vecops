# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Shared placement requests and candidate ordering for host memory."""
from dataclasses import dataclass
import re


def _pool_names(pools):
  values = (pools,) if isinstance(pools, str) else tuple(pools)
  if not values or any(not isinstance(pool, str) or not pool for pool in values):
    raise ValueError('placement requires nonempty pool names')
  if len(set(values)) != len(values):
    raise ValueError('duplicate placement pool')
  return values


@dataclass(frozen=True)
class PlacementHint:
  """Allowed pools and ordered soft preferences for a storage request.

  Names can be expanded pool IDs or hardware pool keys. Locality is relative
  to the executable host agents. A hard constraint never spills outside the
  selected pools. An empty preference leaves ordering to the consumer cost.
  """
  required: tuple[str, ...] = ()
  preferred: tuple[str, ...] = ()
  locality: str | None = None

  def __post_init__(self):
    for field in ('required', 'preferred'):
      value = getattr(self, field)
      object.__setattr__(self, field, _pool_names(value) if value else ())
    if self.locality not in (None, 'local', 'die'):
      raise ValueError('placement locality must be local or die')

  def record(self):
    return self.required, self.preferred, self.locality


def prefer(pools, *, locality=None):
  return PlacementHint(preferred=_pool_names(pools), locality=locality)


def require(pools, *, locality=None):
  return PlacementHint(required=_pool_names(pools), locality=locality)


def placement_key(unknown, cost, order, *, preference=0, remote=False):
  return preference, unknown, cost, remote, order


def _expand(names, all_pools, agents, locality, *, soft=False):
  selected = []
  for name in names:
    if name in all_pools and locality is None:
      matches = (name,)
    else:
      # IDs expanded by the hardware template use e.g. die[0]/cpu[1]/hbm[0].
      matches = tuple(pool for pool in all_pools if pool == name or
          re.sub(r'\[\d+\]$', '', pool.rsplit('/', 1)[-1]) == name)
      if not matches:
        if soft:
          continue
        raise ValueError(f'placement pool {name!r} has no matching hardware instance')
      if locality == 'local':
        matches = tuple(pool for pool in matches if any(pool.rpartition('/')[0] == agent for agent in agents))
      elif locality == 'die':
        dies = tuple(match[0] for agent in agents if (match := re.match(r'.*/die\[\d+\](?=/|$)', agent)))
        matches = tuple(pool for pool in matches if any(pool.startswith(die + '/') for die in dies))
    if not matches and not soft:
      raise ValueError(f'placement pool {name!r} has no matching hardware instance at the requested locality')
    selected.extend(matches)
  return tuple(dict.fromkeys(selected))


def select_pools(grant, records=(), *, all_pools=(), agents=()):
  """Intersect hard constraints, keeping soft preference separate from eligibility."""
  allowed = tuple(grant)
  all_pools = tuple(all_pools) or allowed
  preferences = []
  for record in records:
    hint = PlacementHint(*record)
    if hint.required:
      required = _expand(hint.required, all_pools, agents, hint.locality)
      allowed = tuple(pool for pool in allowed if pool in required)
      if not allowed:
        raise ValueError('required placement is outside the allocation grant or conflicts with another hint')
    if hint.preferred:
      preferences.extend(_expand(hint.preferred, all_pools, agents, hint.locality, soft=True))
  return allowed, tuple(pool for pool in dict.fromkeys(preferences) if pool in allowed)


def runtime_pools(runtime, hint=None, *, grant=None, view=None):
  if hint is not None and not isinstance(hint, PlacementHint):
    raise TypeError('placement must be a PlacementHint')
  view = runtime.view() if view is None else view
  granted = frozenset(view.allocatable_pools)
  candidates = tuple(pool.id for pool in view.graph.pools if pool.id in granted)
  if grant is not None:
    candidates = tuple(grant)
    if any(pool not in granted for pool in candidates):
      raise ValueError('candidate pool is outside the allocation grant')
  return select_pools(candidates,
      () if hint is None else (hint.record(),), all_pools=(p.id for p in view.graph.pools),
      agents=view.executable_agents)


def single_pool_candidates(runtime, hint=None, *, mode=None, grant=None, bytes=0):
  """Cost-ranked host pools with the requested backing capabilities."""
  from ._resource import native, value
  view = runtime.view()
  allowed, preferred = runtime_pools(runtime, hint, grant=grant, view=view)
  preferences = {pool: i for i, pool in enumerate(preferred)}
  agents = tuple(agent.id for agent in view.graph.agents
      if agent.id in view.executable_agents and 'host_load_store' in agent.capabilities)
  if not agents:
    raise ValueError('host placement requires an executable host_load_store agent')
  bindings = runtime.native.describe_bindings()
  cpu_nodes = {row.labels.get('os_numa') for row in bindings if row.backend == 'linux_cpu' and row.object in agents}
  pool_nodes = {row.object: row.labels.get('os_numa') for row in bindings if row.backend == 'linux_numa'}
  pools = {pool.id: pool for pool in view.graph.pools}
  context = value('CostContext', view_epoch=view.epoch, execution_slots=view.execution_slots,
                  active=[], include_preparation=False)
  choices = []
  for order, name in enumerate(allowed):
    capability = (runtime.native.mapping_capabilities(view, [name]) if mode is None
                  else runtime.native.mapping_capabilities(view, [name], mode))
    if mode == native.BackingMode.shareable_remappable and not (
        capability.shareable and capability.remappable and capability.partial_backing_map):
      continue
    page = capability.page_bytes
    if not page or pools[name].address_space != 'host':
      continue
    amount = min(bytes, 1 << 20) if bytes else page
    probe = max(page, amount)
    plan = value('PlacementPlan', address_space='host', stripe_bytes=page, weights={name: 1})
    access = (native.AccessMode.read, native.AccessMode.write)
    resolved = runtime.native.resolve_placement(view, plan, probe,
        native.BackingMode.private_memory if mode is None else mode, access)
    endpoint = value('TransferEndpoint', address_space=resolved.address_space, segments=resolved.segments)
    unknown, cost = False, 0.0
    for agent in agents:
      for direction in access:
        try:
          estimate = runtime.native.costs.estimate_access(view, value('AccessQuery', agent=agent,
            memory=endpoint, access=direction, payload_bytes=amount), context)
        except RuntimeError:
          unknown = True
        else:
          unknown |= bool(estimate.missing_facts or estimate.quality == native.CostQuality.incomplete)
          cost += estimate.total_us
    key = placement_key(unknown, cost, order, preference=preferences.get(name, len(preferences)),
                        remote=pool_nodes.get(name) not in cpu_nodes)
    choices.append(((view.allocation_tiers.get(name, 0), *key), name, page, resolved.address_space))
  return tuple((name, page, space) for _, name, page, space in sorted(choices))
