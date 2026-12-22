# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Ownership and generation changes for stopped synchronous programs."""


from collections import Counter


def working_set(program, requirements=None):
    """Physical demand by pool, or a growth forecast for an incoming shape.

    Preserve the placement of surviving single-pool slabs as a hint. Growth
    can extend an existing view past its slab or raise the simultaneous live
    payload even if every individual view would fit. Never sum disjoint
    lifetimes. A forecast can retire dormant grants but cannot authorize one.
    """
    recipe = program.memory
    demand = Counter()
    for root in recipe.backings:
        demand[root.pool] += root.bytes
    if requirements is None:
        return demand

    from .framework_budget import _peak
    from ._incremental import _private
    slabs = {}
    for slot in recipe.addresses.slots:
        segments = slot.placement.segments
        if len(segments) == 1:
            slabs[slot.id] = (segments[0].pool, slot.size_bytes, [])
    old = {r.id: r for r in program.requirements}
    changed = set()
    new = {}
    for req in requirements:
        if not _private(req):
            continue
        prior = program.bindings.get(req.id)
        if prior is None or prior.slot not in slabs:
            # A genuinely new member has no stable slab. Only predict a pool
            # when it is forced. Unknown placements stay with the live solver.
            if prior is None and len(req.allowed_pools) == 1:
                new.setdefault(req.allowed_pools[0], []).append(req)
            continue
        pool, _, rows = slabs[prior.slot]
        if req.allowed_pools and pool not in req.allowed_pools:
            if len(req.allowed_pools) == 1:
                new.setdefault(req.allowed_pools[0], []).append(req)
            continue
        rows.append((req, prior))
        before = old[req.id]
        if (req.bytes != before.bytes or req.lifetimes != before.lifetimes or
                req.alignment != before.alignment or req.allowed_pools != before.allowed_pools):
            changed.add(prior.slot)

    # Removal alone cannot increase a peak. Never sort intervals for an
    # unchanged slab. Endpoints are half-open, including adjacent reuses.
    def peak(rows):
        return _peak((r.bytes, begin, end) for r in rows for begin, end in r.lifetimes)

    grew = False
    for slot in changed:
        pool, reserved, rows = slabs[slot]
        extent = max(((b.view_offset_bytes + r.alignment - 1) // r.alignment)
                     * r.alignment + r.bytes for r, b in rows)
        extra = max(extent, peak(r for r, _ in rows)) - reserved
        if extra > 0:
            demand[pool] += extra
            grew = True
    for pool, added in new.items():
        # New rows may fit in holes or disjoint windows of existing slabs.
        # Charge only the live lower bound in excess of existing demand.
        existing = (r for p, _, rows in slabs.values() if p == pool for r, _ in rows)
        live = peak((*existing, *added))
        if live > demand[pool]:
            demand[pool] = live
            grew = True
    return demand if grew else None


def _spare_pools(budget, by_pool, available):
    """Apply the same physical charges as the solver, including idle credit."""
    demand = Counter()
    for row in budget.pools:
        demand[row.capacity_group] += by_pool.get(row.pool, 0)
    fresh = {item.capacity_group: max(0, demand[item.capacity_group] - item.idle_available_bytes)
             for item in budget.groups}
    short = {item.capacity_group for item in budget.groups
             if available(item) < demand[item.capacity_group]}
    for cut in budget.constraints:
        if sum(fresh.get(group, 0) for group in cut.capacity_groups) > cut.remaining_bytes:
            short.update(cut.capacity_groups)
    return {row.pool for row in budget.pools if row.capacity_group not in short
            and row.allocatable_bytes >= by_pool.get(row.pool, 0)}


def materialize(runtime, view, recipe, addresses, lease, *, resume=False):
    """Measure first touch separately from remapping an acquired root set."""
    from time import perf_counter_ns
    from .._build_session import current_build_session

    started = perf_counter_ns()
    backing = runtime.acquire_backing(view, recipe, lease)
    acquired = perf_counter_ns()
    binding = runtime.bind(view, recipe, addresses, backing)
    mapped = perf_counter_ns()
    if session := current_build_session():
        session.events.append(dict(kind='physical-binding', resume=resume,
            acquire_ns=acquired-started, map_ns=mapped-acquired,
            roots=[(b.id, b.pool, b.bytes, b.mode.name) for b in recipe.backings]))
    return backing, binding


def _private(recipe, native):
    return all(b.mode == native.BackingMode.private_movable and not b.export_to
               and b.owner == recipe.participant for b in recipe.backings)


def partition(recipe, native):
    """Separate independent movable roots. Keep the transport closure together."""
    if recipe.sharing_contracts or recipe.layout_id:
        return ()
    movable = {b.id for b in recipe.backings if b.mode == native.BackingMode.private_movable
               and not b.export_to and b.owner == recipe.participant}
    if not movable:
        return ()
    roots = {}
    for row in recipe.mappings:
        roots.setdefault(row.region, set()).add(row.backing)
    for ids in roots.values():
        if len(ids) > 1:
            movable.difference_update(ids)
    isolated = {region: next(iter(ids)) for region, ids in roots.items()
                if len(ids) == 1 and ids <= movable}
    if not isolated:
        return ()
    parts = []
    unique = dict.fromkeys(isolated.values())
    for key in (*unique, None):
        backings = [b for b in recipe.backings
                    if (b.id if b.id in unique else None) == key]
        if not backings:
            continue
        layout = native.AddressLayout()
        layout.regions = [r for r in recipe.addresses.regions if isolated.get(r.id) == key]
        layout.slots = [s for s in recipe.addresses.slots if isolated.get(s.region) == key]
        part = native.MemoryRecipe()
        part.participant = recipe.participant
        part.layout_generation = recipe.layout_generation
        part.addresses, part.backings = layout, backings
        part.mappings = [r for r in recipe.mappings if isolated.get(r.region) == key]
        parts.append(part)
    return tuple(parts)


class AddressSpace:
    def __init__(self, runtime, view, recipes, native):
        self.private = tuple(i for i, r in enumerate(recipes) if _private(r, native))
        self.parts = tuple(runtime.prepare_addresses(view, r.addresses, i in self.private)
                           for i, r in enumerate(recipes))
        self._slots = {s.id: a for r, a in zip(recipes, self.parts) for s in r.addresses.slots}

    def slot_buffer(self, name):
        return self._slots[name].slot_buffer(name)

    def slot(self, name):
        return self._slots[name].slot(name)


def _alternatives(owner, recipe, deficit):
    """Project a physical refusal onto a single independently mapped slab."""
    from .compiler import GraphMemoryCompiler, _align
    slots = recipe.addresses.slots
    if len(slots) != 1 or len(recipe.backings) != 1 or len(recipe.mappings) != 1:
        return
    slot, = slots
    root, = recipe.backings
    if (slot.size_bytes != root.bytes or slot.offset_bytes or slot.sharing_contract
            or len(slot.placement.segments) != 1):
        return
    snapshot = owner.runtime.snapshot(owner.view, list(owner.caches))
    native = owner.program._native
    compiler = GraphMemoryCompiler(owner.runtime, owner.view, snapshot, native_module=native)
    group = compiler.pools[root.pool].capacity_group
    if deficit and group != deficit[0]:
        return
    available = min(compiler._budget_pools[root.pool], compiler._budget_groups[group][0])
    for groups, remaining in compiler._budget_constraints:
        if group in groups:
            available = min(remaining, available)
    missing = max(root.bytes - available, deficit[1] if deficit else 0)
    extent = _align(missing, root.page_bytes)
    if not 0 < extent <= root.bytes:
        return
    allowed = set(compiler.pool_order)
    traffic = []
    consumers = set()
    for req in owner.program.requirements:
        binding = owner.program.bindings[req.id]
        if binding.slot != slot.id:
            continue
        if (req.placement is not None or req.sharing_contract is not None or req.export_to
                or req.independent_mapping or req.may_redirect):
            return
        if req.allowed_pools:
            allowed.intersection_update(req.allowed_pools)
        consumers.update(req.consumers)
        traffic.append((binding.view_offset_bytes, req.bytes, req.read_bytes + req.write_bytes))
    if not traffic:
        return
    from .compiler import BufferRequirement
    page = root.page_bytes
    demand = BufferRequirement(slot.id, page, consumers=tuple(sorted(consumers)),
                               read_bytes=page, write_bytes=page, backing=root.mode)
    tiers = owner.view.allocation_tiers
    candidates = []
    for index, pool in enumerate(compiler.pool_order):
        item = compiler.pools[pool]
        if (pool not in allowed or item.capacity_group == group or item.address_space != slot.placement.address_space
                or compiler._budget_pools[pool] < page):
            continue
        caps = compiler._mapping_capabilities((pool,), root.mode)
        if not (caps.stable_address_rebind and caps.reserve_without_backing and caps.remappable):
            continue
        plan = compiler._single_pool_plan(pool)
        if plan.stripe_bytes != root.page_bytes:
            continue
        try:
            target = compiler._placement(plan, page, root.mode)
            score = compiler._score(demand, target)
        except ValueError:
            continue
        candidates.append((tiers.get(pool, 0), score, index, pool))
    # Spend each group's credit and every intersecting cut only once, even
    # when several logical pools reside on the same physical resource.
    ordered = [pool for _, _, _, pool in sorted(candidates)]
    cuts = compiler._budget_constraints
    for first in range(len(ordered)):
        remaining = extent
        room = {g: credit for g, (credit, _) in compiler._budget_groups.items()}
        slack = [limit - (root.bytes - extent if group in groups else 0) for groups, limit in cuts]
        destinations = []
        for pool in ordered[first:]:
            key = compiler.pools[pool].capacity_group
            active = [i for i, (groups, _) in enumerate(cuts) if key in groups]
            size = min(remaining, compiler._budget_pools[pool], room[key], *(slack[i] for i in active))
            size -= size % page
            if size <= 0:
                continue
            destinations.append(compiler._placement(compiler._single_pool_plan(pool), size, root.mode))
            room[key] -= size
            for i in active:
                slack[i] -= size
            remaining -= size
            if not remaining:
                yield native.relocate_scratch(recipe, slot.id, destinations, extent, traffic)
                break


class ScratchRefusal(RuntimeError):
    """All independent failed grants from one stopped reservation pass."""
    def __init__(self, failures):
        super().__init__(failures[0][2])
        self.groups = tuple(dict.fromkeys(gap[0] for _, gap, _ in failures if gap))
        self.unknown = any(gap is None for _, gap, _ in failures)


class ScratchBinding:
    """The addresses outlive individual physical generations and grants."""

    def __init__(self, runtime, view, recipes, addresses, leases):
        self.runtime, self.view = runtime, view
        self.recipes, self.addresses = list(recipes), addresses
        self.parts = [None] * len(recipes)
        self._backings = [None] * len(recipes)
        self._index = {b.id: i for i, r in enumerate(recipes) for b in r.backings}
        self.pending = {}
        self._resuming = False
        self.reused_bytes = self.relocated_bytes = 0
        try:
            for i, lease in enumerate(leases):
                self.bind(i, recipes[i], lease)
        except BaseException:
            self.close()
            raise

    def bind(self, index, recipe, lease):
        backing, self.parts[index] = materialize(self.runtime, self.view, recipe,
            self.addresses.parts[index], lease, resume=self._resuming)
        self._backings[index] = backing
        self.recipes[index] = recipe

    def owned_backing(self, name):
        index = self._index[name]
        if index in self.addresses.private:
            raise ValueError('private scratch cannot be exported')
        return self._backings[index].owned_backing(name)

    def release(self, index):
        binding = self.parts[index]
        if binding is not None:
            self.runtime.unbind(binding, self.runtime.quiesce(binding, []))
            self.parts[index] = self._backings[index] = None

    def park(self, owner, selective, incoming, group=None):
        """Keep spare independent mappings only with room for a second working set."""
        keep = set()
        if group is not None:
            # The failed grant identified a physical capacity group. A split
            # mapping is one binding and must be released as a whole.
            keep = {p.id for p in self.view.graph.pools if p.capacity_group != group}
        elif selective:
            budget = self.runtime.snapshot(self.view, list(owner.caches))
            demand = working_set(owner.program) if incoming is None else incoming
            keep = _spare_pools(budget, demand, owner.program._native.budget_available)
        released = False
        for i in self.addresses.private:
            if self.parts[i] is not None and any(b.pool not in keep for b in self.recipes[i].backings):
                self.release(i)
                released = True
        return released

    def reserve(self, owner, *, repair=False):
        from .compiler import admission_failure, reservation_shortfall, reserve_recipe_latest

        def grant(recipe):
            return reserve_recipe_latest(self.runtime, self.view, recipe, owner.caches)

        # Hold exact grants first. An alternate must see their real charges.
        failed = []
        for i in self.addresses.private:
            if self.parts[i] is not None or i in self.pending:
                continue
            recipe = owner._parts[i]
            try:
                self.pending[i] = recipe, grant(recipe)
            except RuntimeError as error:
                gap = reservation_shortfall(error)
                if not admission_failure(error):
                    raise
                failed.append((i, gap, str(error)))
        if failed and not repair:
            raise ScratchRefusal(failed)
        for i, gap, message in failed:
            for proposal in _alternatives(owner, owner._parts[i], gap):
                try:
                    self.pending[i] = proposal, grant(proposal)
                    break
                except RuntimeError as error:
                    if not admission_failure(error):
                        raise
            else:
                raise RuntimeError(message)

    def resume(self, owner):
        self._resuming = True
        self.reused_bytes = sum(b.bytes for i in self.addresses.private
                                if self.parts[i] is not None for b in self.recipes[i].backings)
        self.relocated_bytes = 0
        for i in tuple(self.pending):
            recipe, lease = self.pending.pop(i)
            self.bind(i, recipe, lease)
            if recipe is not owner._parts[i]:
                pool = owner._parts[i].backings[0].pool
                self.relocated_bytes += sum(b.bytes for b in recipe.backings if b.pool != pool)
            for slot in recipe.addresses.slots:
                owner._placements[slot.id] = slot.placement

        from .._build_session import current_build_session
        if session := current_build_session():
            session.events.append(dict(kind='scratch-resume', reused_bytes=self.reused_bytes,
                                       relocated_bytes=self.relocated_bytes,
                                       private_bytes=sum(b.bytes for i in self.addresses.private
                                                         for b in self.recipes[i].backings)))

    def close(self):
        self.pending.clear()
        for i in reversed(range(len(self.parts))):
            self.release(i)
