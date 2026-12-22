# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Local packing repair. Only compiler-owned, private ranges are transferable."""


def _private(req):
    return (req.allocated and req.boundary == 'internal' and not req.retained and
            not req.export_to and req.placement is None and not req.may_redirect and
            req.sharing_contract is None and req.shared_stripe_bytes is None)


def _neighborhood(engine, frozen, conflicts, *, capacity):
    """Expand from live conflicts to the capacity cuts that couple slabs."""
    if not capacity:
        for (key, _), blocked in conflicts.items():
            if key not in frozen:
                continue
            windows = {req.lifetimes for req in blocked}
            for req in frozen[key]['entries']:
                if any(engine._same_live_window(req.lifetimes, w) for w in windows):
                    yield req.id
        return
    pools = {pool for _, denied in conflicts for pool in denied}
    groups = {engine._pool_groups[p] for p in pools if p in engine._pool_groups}
    while True:
        before = len(groups)
        for cut, _ in engine._budget_constraints:
            if groups.intersection(cut):
                groups.update(cut)
        if len(groups) == before:
            break
    for slab in frozen.values():
        if any(engine._pool_groups[segment.pool] in groups for segment in slab['placement'].segments):
            yield from (req.id for req in slab['entries'])


def _solve(engine, frozen, choices, allocated, requirements, sharing, prefer_page_alignment):
    from .compiler import _PlanningCapacityError
    pinned = {row[0].id: row for row in choices}
    conflicts = {}
    # Expanding an infeasible packing and optimizing a feasible packing
    # have different stopping conditions. Only the first needs the complete
    # constraint closure. A preference spill is a feasible placement.
    for expansion in (None, False, True):
        if expansion is not None:
            victims = set(_neighborhood(engine, frozen, conflicts, capacity=expansion))
            if not victims:
                continue
            if len(victims) == len(pinned):
                return None
            engine.query_counts['released_ranges'] += len(victims)
            for identity in victims:
                del pinned[identity]
            for key, slab in tuple(frozen.items()):
                if not any(req.id in victims for req in slab['entries']):
                    continue
                kept = engine._copy_slab(slab, victims)
                if kept['placed']:
                    frozen[key] = kept
                else:
                    del frozen[key]
        pending = [r for r in allocated if r.id not in pinned]
        engine.query_counts['repair_rounds'] += 1
        conflicts = {}
        try:
            packed, updated, _ = engine._pack(
                pending, slabs=frozen, borrowed_keys=set(frozen), conflicts=conflicts,
                prefer_page_alignment=prefer_page_alignment)
            complete = [*pinned.values(), *updated]
            return engine._build_program(requirements, packed, complete, sharing), pinned
        except _PlanningCapacityError:
            if not conflicts:
                return None
    return None


class PriorityRepair:
    """Reuse private placements at their turn in the current cost order.

    An old range is not a reservation. Replay its preferred pool only when
    it still wins the live ranking in the cheapest allowed tier. The caller
    checks its canonical gap, charge, sharing and any later local exchanges.
    A failed first choice resumes *the same* candidate iterator.
    """
    def __init__(self, engine, previous, allocated):
        self.old = {r.id: r for r in previous.requirements if _private(r)}
        self.hints = {r.id: previous.bindings[r.id] for r in allocated
                      if r.id in self.old and _private(r) and r.id in previous.bindings}
        self.replayed = {}
        tiers = getattr(engine.view, 'allocation_tiers', {})
        self.first_tier = min((tiers.get(p, 0) for p in engine.pool_order), default=0)

    def preferred(self, engine, req, first):
        hint = self.hints.get(req.id)
        if hint is None:
            return False
        plan, resolved, unknown, backing = first
        if (unknown or backing != engine.native.BackingMode.private_movable
                or resolved.key != hint.placement_key):
            return False
        if id(plan) not in engine._single_pool_patterns:
            return False
        tier = getattr(engine.view, 'allocation_tiers', {}).get(resolved.segments[0].pool, 0)
        if tier != self.first_tier or (engine._packing_tier_limit is not None
                                       and tier > engine._packing_tier_limit):
            return False
        self.replayed[req.id] = hint
        return True

    def finish(self, counts, result, allocated):
        kept = {k for k, old in self.replayed.items()
                if result.bindings[k].placement_key == old.placement_key and
                result.bindings[k].view_offset_bytes == old.view_offset_bytes}
        counts['preserved_ranges'] = len(kept)
        counts['deferred_ranges'] = len(self.replayed) - len(kept)
        counts['repacked_ranges'] = len(allocated) - len(kept)
        counts['updated_in_place'] = sum(r != self.old[r.id] for r in allocated if r.id in kept)
        counts['reused_bindings'] = sum(result.bindings[k] is self.replayed[k] for k in kept)
        return result


def repair(engine, previous, requirements, allocated, sharing, *, prefer_page_alignment):
    """Revalidate ranges at their previous offsets, then solve the complement.

    A previous binding is a hint, never authority. Test even unchanged ranges
    against the live interval tree. Changed requests use ordinary first-fit,
    including holes created by vanished roots. If the frozen boundary causes
    a capacity failure, unlock its live neighbors, then the affected
    capacity groups. Only then drop the remaining hints.
    """
    from .compiler import _PlanningCapacityError
    if (previous.resource_signature != engine._resource_signature()
            or previous._native is not engine.native or engine.shared_read_cost is not None):
        return None
    old = {r.id: r for r in previous.requirements if _private(r)}
    slabs, choices, changed = {}, [], []
    demands = engine._demands(slabs)

    def keep(req):
        binding = previous.bindings.get(req.id)
        if binding is None:
            return False
        offset = binding.view_offset_bytes
        if type(offset) is not int or not 0 <= offset < (1 << 64) - req.bytes:
            return False
        candidate = next(iter(engine._packing_candidates(req, demands, slabs.values())), None)
        if candidate is None:
            return False
        plan, resolved, unknown, backing = candidate
        if (unknown or backing != engine.native.BackingMode.private_movable
                or resolved.key != binding.placement_key):
            return False
        slab, key = engine._append(slabs, req, plan, resolved, unknown, backing,
                                  prefer_page_alignment=prefer_page_alignment, start_at=offset)
        if (slab['_pending'][1] != offset
                or not engine._accept_slab(demands, slabs.get(key), slab, bool(choices))):
            return False
        engine._commit(slab)
        slabs[key] = slab
        choices.append((req, plan, resolved, unknown))
        return True

    try:
        # Reuse surviving addresses first. Re-evaluate geometry, lifetime,
        # alignment and placement even when a changed value fits in place.
        for req in allocated:
            if old.get(req.id) != req or not keep(req):
                changed.append(req)
        for req in changed:
            prior = old.get(req.id)
            if prior is not None and prior != req and _private(req):
                keep(req)
        if not choices:
            return None
        solution = _solve(engine, slabs, choices, allocated, requirements, sharing,
                          prefer_page_alignment)
        if solution is None:
            return None
        result, pinned = solution
    except _PlanningCapacityError:
        return None
    engine.query_counts['updated_in_place'] = sum(old[k] != row[0] for k, row in pinned.items())
    engine.query_counts['preserved_ranges'] = len(pinned)
    engine.query_counts['repacked_ranges'] = len(allocated) - len(pinned)
    return result
