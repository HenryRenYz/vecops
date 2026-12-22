# SPDX-FileCopyrightText: 2026 HenryRenYz and af3-torchneo contributors
# SPDX-License-Identifier: MIT
"""Read-only model state replicas owned by an ordinary resource memory program."""
from __future__ import annotations

import math
import weakref
from collections import Counter
from functools import lru_cache
import torch

from ._resident_state import ResidentStateFacts


_READONLY_NATIVE_BUFFERS = weakref.WeakKeyDictionary()


def declare_readonly_native_buffer(module, name):
  """Promise that this installed inference buffer is immutable until replaced.

  Only the exact currently registered Tensor is covered, not a future buffer
  with the same name. Weak references neither pin its storage nor affect module
  serialization. Callers must finish packing before declaring the buffer and
  must not mutate it while a prepared graph/state replica can consume it.
  """
  value = module._buffers[name]
  if not isinstance(value, torch.Tensor):
    raise TypeError('readonly native buffer must be a registered Tensor')
  _READONLY_NATIVE_BUFFERS.setdefault(module, {})[name] = weakref.ref(value)


def _readonly_native_buffer_names(module):
  names = set()
  for prefix, child in module.named_modules(remove_duplicate=False):
    for name, reference in _READONLY_NATIVE_BUFFERS.get(child, {}).items():
      if reference() is not None and reference() is child._buffers.get(name):
        names.add(f'{prefix}.{name}' if prefix else name)
  return names


def _overlapping_storages(storages):
  """Keep roots fixed when a distinct StorageImpl overlaps their physical bytes."""
  ranges = []
  for identity, storage in storages.items():
    start, size = storage.data_ptr(), storage.nbytes()
    if start and size:
      ranges.append((start, start + size, identity))
  pinned, component, end = set(), [], 0
  for start, finish, identity in sorted(ranges):
    if start >= end:
      if len(component) > 1:
        pinned.update(component)
      component = []
    component.append(identity)
    end = max(end, finish)
  if len(component) > 1:
    pinned.update(component)
  return pinned


def _replica_prefix_limit(candidates, snapshot, pools, native):
  """Bound fixed-pool retained replicas by their unrounded byte demand."""
  pool_limits = {row.pool: row.allocatable_bytes for row in snapshot.pools}
  groups = {row.capacity_group: (native.budget_available(row), row.idle_available_bytes)
            for row in snapshot.groups}
  constraints = [(tuple(row.capacity_groups), row.remaining_bytes) for row in snapshot.constraints]
  pool_bytes, group_bytes = Counter(), Counter()
  for index, (_, requirement, _) in enumerate(candidates):
    pool = next(iter(requirement.placement.weights))
    group = pools[pool].capacity_group
    if pool not in pool_limits or group not in groups:
      return len(candidates)  # Let the planner handle inconsistent budget facts.
    pool_bytes[pool] += requirement.bytes
    group_bytes[group] += requirement.bytes
    if pool_bytes[pool] > pool_limits[pool] or group_bytes[group] > groups[group][0]:
      return index
    if any(sum(max(0, group_bytes[g] - groups[g][1]) for g in members if g in group_bytes)
           > remaining for members, remaining in constraints):
      return index
  return len(candidates)


class ResidentState:
  """Redirect registered, read-only storage and restore it after graph teardown.

  Storage aliases use one backing and retain their original byte offsets. An
  explicitly identified source pool and complete access costs are required for
  automatic redirection; unchanged external state needs no managed allocation.
  Redirection preserves each Tensor's inference flag: ``.data`` retains its
  existing version counter, so its replacement must use the matching keyset.
  Native buffers need an explicit installation-time immutable declaration or
  a captured readonly contract. An undeclared registered buffer alias prevents
  relocation of the entire storage, including aliases absent from the capture.
  Unknown published placements stay shared. A separate admission pass can
  price published sources from their observed spans after graph admission.
  Readonly replicas use compact packing with the placement logical page size;
  the graph scratch soft alignment preference does not apply to model state.
  """
  def __init__(self, prepared=None, originals=(), *, copied_bytes=0, placements=()):
    self.prepared, self.originals = prepared, list(originals)
    self.copied_bytes = copied_bytes
    self.placements = tuple(placements)
    self.closed = False
    self._parked = None

  @classmethod
  def prepare(cls, module, graph, runtime, *, source_pool, allowed_pools=(),
              shared_storages=(), pinned_storages=(), borrowed_tensors=(), published_sources=None,
              target_policy="auto"):
    from vecops.memory import native as m
    from vecops.planner import BufferRequirement, GraphMemoryCompiler
    if target_policy not in {'auto', 'local', 'alternate'}:
      raise ValueError(f'unknown published weight target policy: {target_policy}')
    view = runtime.view()
    pools = {pool.id: pool for pool in view.graph.pools}
    accessible = frozenset(view.accessible_pools)
    allocatable = tuple(view.allocatable_pools)
    agents = frozenset(view.executable_agents)
    if source_pool not in accessible:
      raise ValueError('state source pool is outside the process access grant')
    allowed = tuple(allowed_pools) or allocatable
    if any(pool not in allocatable for pool in allowed):
      raise ValueError('state target pool is outside the process allocation grant')
    consumers = tuple(agent.id for agent in view.graph.agents
                      if agent.id in agents and 'host_load_store' in agent.capabilities)
    if not consumers:
      return cls()
    context = m.CostContext()
    context.view_epoch, context.execution_slots = view.epoch, view.execution_slots
    context.include_preparation = False
    costs = runtime.costs
    access_estimates = {}

    def access_cost(spans, size, access):
      # Cost queries describe a fixed resource view. An unavailable route is
      # also reusable for the same spans, payload and access mode in this call.
      key = spans, size, access
      if key in access_estimates:
        return access_estimates[key]
      # Submit one endpoint so stripes on the same physical DDR service
      # share its bandwidth cap. The runtime also applies per-path limits.
      segments = []
      offset = 0
      for pool, length in spans:
        segment = m.PlacedSegment()
        segment.pool, segment.offset_bytes, segment.size_bytes = pool, offset, length
        segments.append(segment)
        offset += length
      endpoint = m.TransferEndpoint()
      endpoint.address_space, endpoint.segments = pools[spans[0][0]].address_space, segments
      total = 0.0
      for agent in consumers:
        query = m.AccessQuery()
        query.agent, query.memory, query.access, query.payload_bytes = agent, endpoint, access, size
        try:
          estimate = costs.estimate_access(view, query, context)
        except RuntimeError:
          total = None
          break
        if estimate.quality == m.CostQuality.incomplete or estimate.missing_facts:
          total = None
          break
        total += estimate.total_us
      access_estimates[key] = total
      return total

    buffers = dict(module.named_buffers(remove_duplicate=False))
    named = {**dict(module.named_parameters(remove_duplicate=False)), **buffers}
    declared = _readonly_native_buffer_names(module)
    facts = graph if isinstance(graph, ResidentStateFacts) else ResidentStateFacts.from_graph(graph)
    readonly_buffers = declared | facts.readonly_buffers
    aliases, storages = {}, {}
    for name, tensor in named.items():
      if tensor.device.type == 'cpu' and tensor.layout == torch.strided:
        storage = tensor.untyped_storage()
        aliases.setdefault(storage._cdata, []).append((name, tensor))
        storages[storage._cdata] = storage
    pinned = set(shared_storages).union(pinned_storages)
    for tensor in borrowed_tensors:
      if tensor.device.type == 'cpu' and tensor.layout == torch.strided:
        storage = tensor.untyped_storage()
        storages[storage._cdata] = storage
    pinned.update(_overlapping_storages(storages))
    source_domain = {member for domain in view.graph.domains if source_pool in domain.members
                     for member in domain.members}
    source_space = pools[source_pool].address_space
    # The permitted targets and their order depend on the resource view,
    # while the scores still depend on each storage's live cost evidence.
    targets = tuple(pool for pool in allowed if (
        (published_sources is not None or pool != source_pool)
        and (published_sources is None or pool == source_pool or pool not in source_domain)
        and (target_policy != 'local' or pool == source_pool)
        and (target_policy != 'alternate' or (pool != source_pool and pool not in source_domain))
        and pools[pool].address_space == source_space))
    duplicate_source = targets.count(source_pool) > 1
    read, write = m.AccessMode.read, m.AccessMode.write

    def choice(storage, actual, pool, density):
      placement = m.PlacementPlan()
      placement.address_space, placement.stripe_bytes = source_space, pools[pool].granularity_bytes
      placement.weights = {pool: 1}
      requirement = BufferRequirement('state/' + storage.id, storage.size,
          placement=placement, consumers=consumers, read_bytes=storage.reads,
          boundary='external', external_role='state', ownership='borrowed',
          may_redirect=True, read_only=True, retained=True)
      return density, requirement, actual

    @lru_cache(maxsize=4096)
    def rank_targets(spans, size, reads):
      # Repeated layers can have the same placement decision. The view,
      # consumer grants and permitted target order are fixed for this call.
      source_read = access_cost(spans, size, read)
      if source_read is None:
        return None, 0.0, None
      best_pool, best_density, local_density = None, 0.0, None
      for pool in targets:
        target = ((pool, size),)
        target_read = access_cost(target, size, read)
        if target_read is None:
          continue
        target_write = access_cost(target, size, write)
        if target_write is None:
          continue
        benefit = (source_read - target_read) * (reads / size) - source_read - target_write
        if benefit > 0:
          density = benefit / size
          if best_pool is None or density > best_density:
            best_pool, best_density = pool, density
          if pool == source_pool:
            local_density = density
      return best_pool, best_density, local_density

    candidates = []
    local_options = {}
    provenance = {}
    for storage in facts.storages:
      if not storage.required_declarations <= declared:
        continue
      actual = list({id(named[name]): named[name] for name in storage.names if name in named}.values())
      if not actual:
        continue
      identity = actual[0].untyped_storage()._cdata
      if published_sources is not None and identity not in published_sources:
        continue
      if (any(tensor.device.type != 'cpu' or tensor.layout != torch.strided for tensor in actual)
          or any(tensor.untyped_storage().nbytes() != storage.size for tensor in actual)
          or len({tensor.untyped_storage()._cdata for tensor in actual}) != 1):
        raise ValueError('registered state storage/alias geometry changed since capture')
      if identity in pinned:
        continue
      registered_aliases = aliases[identity]
      if any(name in buffers and name not in readonly_buffers for name, _ in registered_aliases):
        continue
      actual = list({id(tensor): tensor for _, tensor in registered_aliases}.values())
      reads = storage.reads
      if not reads:
        continue
      if published_sources is None:
        spans = ((source_pool, storage.size),)
      else:
        spans, readers = published_sources[identity]
        if not readers:
          continue
        spans = tuple((pool, length) for pool, length in spans)
        if sum(length for _, length in spans) != storage.size:
          continue
      # Aggregate actual payload bytes per pool; padding and neighboring weights
      # in the publication slab do not belong to this storage.
      sizes = {}
      for pool, length in spans:
        sizes[pool] = sizes.get(pool, 0) + length
      if any(pool not in accessible or pools[pool].address_space != source_space
             for pool in sizes):
        continue
      best_pool, best_density, local_density = rank_targets(spans, storage.size, reads)
      if best_pool is not None:
        best = choice(storage, actual, best_pool, best_density)
        candidates.append(best)
        if published_sources is not None:
          if local_density is not None:
            # The fallback is the last source entry when a caller repeats
            # that pool. Keep its independent retry against the live budget.
            local_options[best[1].id] = (
                best if best_pool == source_pool and not duplicate_source
                else choice(storage, actual, source_pool, local_density))
          provenance[best[1].id] = dict(names=list(storage.names), source_bytes=sizes, readers=readers)
    candidates.sort(key=lambda item: (-item[0], item[1].id))
    deferred = []
    def defer(removed):
      local = local_options.get(removed[1].id)
      if local is not None and local is not removed:
        deferred.append(local)

    while candidates:
      snapshot = runtime.snapshot(view)
      # These allocations are all retained and have a single explicit pool.
      # An over-budget prefix and every longer prefix are impossible even
      # before padding. Keep the exact placement/estimate check for survivors.
      limit = _replica_prefix_limit(candidates, snapshot, pools, m)
      while len(candidates) > limit:
        defer(candidates.pop())
      if not candidates:
        break
      try:
        program = GraphMemoryCompiler(runtime, view, snapshot, native_module=m).compile(
            [item[1] for item in candidates])
        break
      except MemoryError:
        defer(candidates.pop())
    for alternate in sorted(deferred, key=lambda item: (-item[0], item[1].id)):
      try:
        program = GraphMemoryCompiler(runtime, view, runtime.snapshot(view), native_module=m).compile(
            [item[1] for item in (*candidates, alternate)])
      except MemoryError:
        continue
      candidates.append(alternate)
    if not candidates:
      return cls()
    prepared = program.prepare(runtime, view)
    originals = []
    try:
      prepared.materialize(external={requirement.id: actual[0] for _, requirement, actual in candidates})
      with torch.no_grad():
        for _, requirement, actual in candidates:
          for tensor in actual:
            original_inference = torch.is_inference(tensor)
            destination = prepared.tensor(requirement.id, tuple(tensor.shape), tensor.dtype,
                tuple(tensor.stride()), byte_offset=tensor.storage_offset() * tensor.element_size())
            if torch.is_inference(destination) != original_inference:
              # Prepared storage can have a canonical Tensor created in another
              # mode. A Tensor view inherits its keyset even inside inference
              # mode; a fresh storage alias gets the requested keyset instead.
              # Preserve the same StorageImpl and its physical binding owner.
              with torch.inference_mode(original_inference):
                destination = torch.empty(0, dtype=destination.dtype, device='cpu').set_(
                    destination.untyped_storage(), destination.storage_offset(),
                    tuple(destination.shape), tuple(destination.stride()))
            originals.append((tensor, tensor.data))
            tensor.data = destination
      placements = [dict(**provenance[req.id], requirement=req.id, pool=next(iter(req.placement.weights)),
                         bytes=req.bytes, read_bytes=req.read_bytes, estimated_net_us=density*req.bytes)
                    for density, req, _ in candidates if req.id in provenance]
      return cls(prepared, originals, copied_bytes=sum(item[1].bytes for item in candidates),
                 placements=placements)
    except BaseException:
      for tensor, original in reversed(originals):
        tensor.data = original
      prepared.close()
      raise

  def storage_relocations(self):
    """Return original storage identities and current owners before graph binding."""
    return {old.untyped_storage()._cdata: tensor.untyped_storage()
            for tensor, old in self.originals}

  def park(self, *, reclaim=True):
    """Restore checkpoint owners before another session observes the model."""
    if self.closed or self._parked is not None:
      raise RuntimeError('resident state is not active')
    self._parked = [tensor.data for tensor, _ in self.originals]
    with torch.no_grad():
      for tensor, original in reversed(self.originals):
        tensor.data = original

    if reclaim:
      self.reclaim()

  def reclaim(self):
    if self.closed or self._parked is None:
      raise RuntimeError('only parked replicas can be reclaimed')
    if self.prepared is not None and self.prepared.binding is not None:
      self.prepared._park_replica()
      return True
    return False

  def reserve(self):
    if self.closed or self._parked is None:
      raise RuntimeError('resident state is not parked')
    if self.prepared is not None and self.prepared.binding is None:
      self.prepared.admit()

  def resume(self):
    if self.closed or self._parked is None:
      raise RuntimeError('resident state is not parked')
    if self.prepared is not None and self.prepared.binding is None:
      self.prepared.materialize(external=self.prepared.external)
    with torch.no_grad():
      for (tensor, _), replica in zip(self.originals, self._parked, strict=True):
        tensor.data = replica
    self._parked = None

  def close(self):
    if self.closed:
      return
    if self._parked is None:
      with torch.no_grad():
        for tensor, original in reversed(self.originals):
          tensor.data = original
    self._parked = None
    self.originals.clear()
    if self.prepared is not None:
      self.prepared.close()
      self.prepared = None
    self.closed = True
