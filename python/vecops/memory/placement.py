# SPDX-FileCopyrightText: 2026 HenryRenYz and af3-torchneo contributors
# SPDX-License-Identifier: MIT
"""Allocation domains and working pools derived from runtime grants."""
from __future__ import annotations

import math
import os
import threading
import weakref
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache

_capacity_lock = threading.RLock()
_working_pools = weakref.WeakKeyDictionary()
_framework_budget = ContextVar('vecops_framework_budget_policy', default=None)


class NoWorkingPoolError(ValueError):
  """The public execution grant has no eligible default working pool."""


@lru_cache(maxsize=1)
def _linux_policy_api():
  import ctypes
  import ctypes.util
  library = ctypes.util.find_library('numa')
  if library is None:
    raise OSError('libnuma is unavailable for framework allocation policy')
  numa = ctypes.CDLL(library, use_errno=True)
  numa.numa_num_possible_nodes.restype = ctypes.c_int
  count = numa.numa_num_possible_nodes()
  if not 0 < count <= 1 << 20:
    raise ValueError('invalid Linux possible-node count')
  bits = ctypes.sizeof(ctypes.c_ulong) * 8
  mask_type = ctypes.c_ulong * ((count + bits - 1) // bits)
  get = numa.get_mempolicy
  get.argtypes = (ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_ulong),
                 ctypes.c_ulong, ctypes.c_void_p, ctypes.c_ulong)
  get.restype = ctypes.c_int
  return get, count, bits, mask_type


def _linux_allocation_policy():
  """Read the calling thread's policy and cpuset mask without changing either.

  Linux task policies are inherited by subsequently created allocator threads.
  This adapter is used by the CLI after its launch policy has been applied.
  """
  import ctypes
  get, count, bits, mask_type = _linux_policy_api()
  def query(flags):
    mode, mask = ctypes.c_int(), mask_type()
    if get(ctypes.byref(mode), mask, len(mask) * bits + 1, None, flags):
      error = ctypes.get_errno()
      raise OSError(error, os.strerror(error))
    nodes = tuple(i for i in range(count) if mask[i // bits] & (1 << (i % bits)))
    return mode.value, nodes
  mode, nodes = query(0)
  _unused, allowed = query(1 << 2)  # MPOL_F_MEMS_ALLOWED, not the policy mask.
  return mode, nodes, allowed


def _linux_framework_pools(runtime, preferred_pool, signature):
  """Resolve Linux policy to opaque pool IDs; capacity admission stays generic."""
  mode, nodes, allowed = signature
  mode &= 0x1fff  # Strip MPOL_F_{NUMA_BALANCING,STATIC_NODES,RELATIVE_NODES}.
  if mode == 2:  # MPOL_BIND is the mode that restricts the allocation set.
    eligible = set(nodes).intersection(allowed)
  elif mode in (0, 1, 3, 4, 5, 6):
    # DEFAULT, PREFERRED, INTERLEAVE, LOCAL, PREFERRED_MANY and
    # WEIGHTED_INTERLEAVE may follow fallback zonelists within the cpuset.
    eligible = set(allowed)
  else:
    raise ValueError('unsupported Linux framework allocation policy')
  view = runtime.view()
  granted = set(view.allocatable_pools) - set(view.borrow_pools)
  pools = {pool.id: pool for pool in view.graph.pools}
  preferred = pools[preferred_pool]
  matches = {}
  for binding in runtime.describe_bindings():
    if (binding.backend != 'linux_numa' or binding.object not in granted
        or binding.labels.get('ordinary_allocation') == 'false'):
      continue
    text = binding.labels.get('os_numa')
    if text is None or not text.isdecimal() or int(text) not in eligible:
      continue
    if pools[binding.object].address_space == preferred.address_space:
      matches.setdefault(int(text), set()).add(binding.object)
  if any(len(values) != 1 for values in matches.values()):
    raise ValueError('ambiguous Linux framework pools; specify a framework pool explicitly')
  members = {pool for values in matches.values() for pool in values}
  if preferred_pool not in members:
    raise ValueError('preferred framework pool is outside the current Linux allocation policy')
  return (preferred_pool, *(pool for pool in view.allocatable_pools
                           if pool != preferred_pool and pool in members))


@dataclass(frozen=True)
class _FrameworkBudgetPolicy:
  runtime: object
  preferred: str
  pools: tuple[str, ...]
  linux_policy: tuple | None = None
  automatic: bool = False


def framework_preferred_pool():
  """Return the preferred pool declared by the active worker."""
  policy = _framework_budget.get()
  return None if policy is None else policy.preferred


@contextmanager
def framework_budget_scope(runtime, preferred_pool, *, automatic=False):
  """Bind pending-budget eligibility to the CLI's actual allocator policy.

  An explicit framework pool remains a single-pool budget declaration.
  Automatic Linux discovery includes the actual permitted fallback set. The
  reservation is capacity only; it does not prescribe malloc's page placement.
  A managed allocator applies explicit backing placement within its Runtime
  grant and accounts for those allocations in its own arena.
  Missing Linux policy support retains the conservative preferred-pool budget.
  """
  pools, signature = (preferred_pool,), None
  if preferred_pool not in runtime.view().allocatable_pools:
    raise ValueError('preferred framework pool is outside the allocation grant')
  if automatic:
    try:
      signature = _linux_allocation_policy()
    except (OSError, AttributeError):
      pass
    else:
      pools = _linux_framework_pools(runtime, preferred_pool, signature)
  policy = _FrameworkBudgetPolicy(getattr(runtime, 'native', runtime), preferred_pool,
                                 tuple(pools), signature, automatic)
  token = _framework_budget.set(policy)
  try:
    yield policy
  finally:
    _framework_budget.reset(token)


def framework_budget_pools(runtime, preferred_pool):
  """Return the current immutable allocation-domain budget contract."""
  policy = _framework_budget.get()
  if policy is None:
    return (preferred_pool,) if preferred_pool is not None else ()
  if policy.runtime is not getattr(runtime, 'native', runtime) or policy.preferred != preferred_pool:
    raise ValueError('framework budget policy belongs to another runtime or preferred pool')
  if policy.linux_policy is not None and _linux_allocation_policy() != policy.linux_policy:
    raise RuntimeError('Linux allocation policy changed; prepare the graph again')
  return policy.pools


def _managed_framework_pools(runtime, preferred_pool):
  """Return the grant for the allocator that explicitly places new backing."""
  ordinary = framework_budget_pools(runtime, preferred_pool)
  policy = _framework_budget.get()
  if policy is not None and policy.automatic:
    return default_working_pools(runtime)
  return ordinary


def _grant_key(view):
  return (tuple(sorted(view.executable_agents)), tuple(sorted(view.allocatable_pools)),
          tuple(sorted(view.accessible_pools)), tuple(sorted(view.execution_slots.items())),
          tuple(sorted(view.allocation_tiers.items())), tuple(view.borrow_pools))


def default_working_pools(runtime, view=None, *, include_domain_fallback=True, requested=()):
  """Return authorized pools whose best modeled host access is local to this grant.

  A full physical *query* view is used only for cost comparison; it grants no
  allocation. Complete read + write costs are queried through ``runtime.costs``
  to preserve calibration. Ties remain eligible, as do pools for which any
  physical host agent has an unknown or incomparable cost. An explicit
  ordered request overrides this default.
  Explicit allocation domains add authorized fallback members in one pass from
  the initial eligible set; overlapping domains do not expand transitively.
  Decisions are cached per runtime and public grant, independently of free bytes.
  """
  from vecops.memory import native as m
  view = runtime.view() if view is None else view
  if requested:
    if any(pool not in view.allocatable_pools for pool in requested):
      raise ValueError('requested working pool is outside the allocation grant')
    return tuple(requested)
  if view.allocation_tiers and view.allocatable_pools:
    # The launch scope already resolved locality, explicit memory targets and
    # borrowing. Reapplying unscoped CPU proximity would discard a remote home.
    ordered = tuple(view.allocatable_pools)
    if include_domain_fallback:
      return ordered
    tier = view.allocation_tiers.get(ordered[0], 0)
    return tuple(pool for pool in ordered
                 if view.allocation_tiers.get(pool, 0) == tier and pool not in view.borrow_pools)
  key = _grant_key(view)
  with _capacity_lock:
    decisions = _working_pools.setdefault(runtime, {})
    if key not in decisions:
      graph = runtime.physical_graph
      agents = [agent.id for agent in graph.agents if 'host_load_store' in agent.capabilities]
      local = set(agents).intersection(view.executable_agents)
      allowed = tuple(view.allocatable_pools)
      if not local or not agents:
        decisions[key] = (allowed, allowed)
      else:
        # This offline projection is not passed to any allocation/runtime
        # permission API. Do not invent executor widths for remote agents.
        scope = m.Scope()
        scope.executable_agents = agents
        model = m.ResourceModel(graph)
        context = m.CostContext()
        context.view_epoch, context.include_preparation = view.epoch, False
        pools = {pool.id: pool for pool in graph.pools}
        keep = []
        costs = runtime.costs
        for pool_id in allowed:
          # Retain every physical host agent, but only this pool's services.
          # Unrelated transfer routes need not be copied for each access query.
          scope.accessible_pools = [pool_id]
          query_view = model.view(scope, view.epoch)
          pool = pools[pool_id]
          payload = min(1 << 20, pool.capacity_bytes) if pool.capacity_bytes is not None else 1 << 20
          scores = {}
          qualities = set()
          if payload > 0 and pool.address_space:
            segment = m.PlacedSegment()
            segment.offset_bytes, segment.size_bytes, segment.pool = 0, payload, pool_id
            endpoint = m.TransferEndpoint()
            endpoint.address_space, endpoint.segments = pool.address_space, [segment]
            for agent in agents:
              score, quality = 0.0, []
              for access in (m.AccessMode.read, m.AccessMode.write):
                query = m.AccessQuery()
                query.agent, query.memory, query.access = agent, endpoint, access
                query.payload_bytes = payload
                try:
                  estimate = costs.estimate_access(query_view, query, context)
                except RuntimeError:
                  break
                if (estimate.quality == m.CostQuality.incomplete or estimate.missing_facts
                    or not math.isfinite(estimate.total_us) or estimate.total_us <= 0):
                  break
                score += estimate.total_us
                quality.append(estimate.quality)
              else:
                scores[agent] = score
                qualities.add(tuple(quality))
          if len(scores) != len(agents) or len(qualities) != 1:
            keep.append(pool_id)
          else:
            best = min(scores.values())
            if any(math.isclose(scores[agent], best, rel_tol=1e-9, abs_tol=0.0) for agent in local):
              keep.append(pool_id)
        local_pools = tuple(keep)
        fallback = set(local_pools)
        for preferred in local_pools:
          pool = runtime.configured_pool(preferred) if runtime.policy_configured else None
          if pool is not None:
            fallback.update(pool.allocation_pools(preferred_pool=preferred))
          else:
            for domain in graph.domains:
              if preferred in domain.members:
                fallback.update(domain.members)
        candidates = tuple(pool_id for pool_id in allowed if pool_id in fallback)
        if allowed and not candidates:
          raise NoWorkingPoolError('no default working pool is nearest to this execution grant')
        decisions[key] = (local_pools, candidates)
    local_pools, candidates = decisions[key]
    return candidates if include_domain_fallback else local_pools


def framework_pool_for_linux_node(runtime, os_node):
  """Resolve launch-time Linux placement to an opaque pool identity.

  Only this backend adapter reads OS labels. Graph compilation and runtime
  policy consume the returned pool ID without interpreting its spelling.
  """
  if os_node is None:
    return None
  granted = set(runtime.view().allocatable_pools)
  matches = {descriptor.object for descriptor in runtime.describe_bindings()
             if descriptor.backend == 'linux_numa' and descriptor.object in granted
             and descriptor.labels.get('ordinary_allocation') != 'false'
             and descriptor.labels.get('os_numa') == str(os_node)}
  if len(matches) > 1:
    raise ValueError('multiple logical pools bind this OS node; specify a framework pool explicitly')
  return next(iter(matches), None)
