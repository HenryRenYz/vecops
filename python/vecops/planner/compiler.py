# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Resource-graph memory compilation with integer offsets and deferred backing.

Graph policy lives here; topology, placement patterns, mapping validation and
costs come exclusively from the public C++ memory model. Tensor temporaries and
kernel workspaces use the same BufferRequirement. No hardware hierarchy or
fixed number of memory tiers is part of this compiler.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import contextmanager
from bisect import bisect_left
from copy import copy
from dataclasses import dataclass, field, fields, replace
from hashlib import sha256
import heapq
import importlib
import itertools
import json
import math
from operator import attrgetter
import re
from types import MappingProxyType
import threading
import time
from typing import Any, Mapping, Sequence

from ._layout_trial import CohortLayouts, LayoutTrial
from vecops.memory._placement import placement_key, select_pools


class _ColdPhysicalHeadroom:
    """Primitive, prepare-local observations; no native snapshot/error ownership.

    New typed loss requires the complete, same-epoch accounting fingerprint.
    Proved margins survive unrelated changes, but not changed accounting in
    their pool/overlapping-constraint component. Incomplete components also
    depend on epoch. Reserve proofs retain their stricter complete accounting.
    """
    def __init__(self):
        self.accounting = None
        self.losses = {}
        self._components = {}
        self.empty_reserve_samples = ()

    @staticmethod
    def fingerprint(snapshot):
        # Physical samples/pool allocatable values are deliberately not part of
        # this identity: their oscillation is the specific retry observation.
        groups={g.capacity_group:g for g in snapshot.groups}
        return (snapshot.epoch,
            tuple(sorted((g.capacity_group,g.hard_limit_bytes,g.committed_bytes,
                g.live_bytes,g.idle_available_bytes,g.idle_reserved_bytes,
                g.retired_bytes,g.unbacked_reserved_bytes,g.largest_cached_block_bytes,
                g.shared_remaining_bytes) for g in snapshot.groups)),
            tuple(sorted((p.pool,p.capacity_group,p.largest_cached_block_bytes,
                tuple(p.shared_constraints),
                ('group_physical_bound',) if p.allocatable_bytes ==
                    groups[p.capacity_group].idle_available_bytes +
                    _ColdPhysicalHeadroom.fresh(groups[p.capacity_group])
                else ('independent_pool_bound',p.allocatable_bytes))
                for p in snapshot.pools)),
            tuple(sorted((c.id,tuple(c.capacity_groups),c.remaining_bytes)
                for c in snapshot.constraints)))

    @staticmethod
    def fresh(group):
        # system_available_bytes is already net of pending. Pending appears
        # only in the independent hard-limit test, not another physical debit.
        hard=max(0,group.hard_limit_bytes-group.committed_bytes-group.unbacked_reserved_bytes)
        if group.shared_remaining_bytes is not None:
            hard=min(hard,group.shared_remaining_bytes)
        return min(hard,group.system_available_bytes)

    @staticmethod
    def untruncated(snapshot, identity):
        groups={g.capacity_group:g for g in snapshot.groups}
        pools=[p for p in snapshot.pools if p.capacity_group==identity]
        if identity not in groups or not pools:
            return False
        group=groups[identity]
        available=group.idle_available_bytes+_ColdPhysicalHeadroom.fresh(group)
        return all(p.allocatable_bytes==available for p in pools)

    @staticmethod
    def _component_keys(signature):
        """Primitive dependency closures; unknown members keep epoch protection."""
        epoch,groups,pools,constraints=signature
        group_rows={row[0]:row for row in groups}
        constraint_rows={row[0]:row for row in constraints}
        links={name:set() for name in group_rows}
        missing_constraints={}
        for _identity,members,_remaining in constraints:
            for name in members:
                links.setdefault(name,set()).update(members)
        for _pool,group,_cached,identities,_bound in pools:
            for identity in identities:
                if identity not in constraint_rows:
                    missing_constraints.setdefault(group,set()).add(identity)
                    continue
                members=constraint_rows[identity][1]
                for name in (group,)+members:
                    links.setdefault(name,set()).update((group,)+members)
        result={}
        for name in group_rows:
            if name in result:
                continue
            members,pending=set(),[name]
            while pending:
                member=pending.pop()
                if member not in members:
                    members.add(member)
                    pending.extend(links[member]-members)
            selected_pools=tuple(row for row in pools if row[1] in members)
            referenced={identity for row in selected_pools for identity in row[3]}
            selected_constraints=tuple(row for row in constraints
                if row[0] in referenced or members.intersection(row[1]))
            absent_groups=tuple(sorted(members-group_rows.keys()))
            absent_constraints=tuple(sorted({identity for member in members
                for identity in missing_constraints.get(member,())}))
            key=(tuple(group_rows[g] for g in sorted(members) if g in group_rows),
                 selected_pools,selected_constraints,absent_groups,absent_constraints,
                 epoch if absent_groups or absent_constraints else None)
            result.update((g,key) for g in members if g in group_rows)
        return result

    def _sync(self, snapshot, signature=None):
        signature=self.fingerprint(snapshot) if signature is None else signature
        components=self._component_keys(signature)
        for identity in tuple(self.losses):
            if identity not in components or self._components.get(identity)!=components[identity]:
                del self.losses[identity]
        self._components=components
        # Keep the full fingerprint for reserve proof/diagnostic compatibility;
        # only retention of an already proved loss uses a narrower component.
        self.accounting=signature

    def observe(self, shortfalls, planned, current):
        old,new=self.fingerprint(planned),self.fingerprint(current)
        self._sync(current,new)
        # Endpoint equality within a component cannot rule out peer-grant ABA.
        # Learning a new loss therefore still requires the full original key.
        if old != new:
            return False
        previous=dict(self.losses)
        groups={g.capacity_group:g for g in planned.groups}
        physical_rejection=False
        for item in shortfalls:
            if (type(item)is not tuple or len(item)!=4
                    or item[0]!='capacity_group' or type(item[1])is not str
                    or any(type(n)is not int or not 0<=n<1<<64 for n in item[2:])):
                continue
            _,identity,requested,available=item
            if identity not in groups or not available < requested:
                continue
            if not self.untruncated(planned,identity) or not self.untruncated(current,identity):
                continue
            # Excludes cache-shape rejection at unchanged fresh allowance and
            # every pool/constraint-only failure. Never infer a reserve error.
            if available >= self.fresh(groups[identity]):
                continue
            physical_rejection=True
            loss=self.fresh(groups[identity])-available
            self.losses[identity]=max(self.losses.get(identity,0),loss)
        if physical_rejection:
            # One slow compile can observe physical loss in several groups even
            # when only its currently fullest group produced a typed shortfall.
            # Same accounting excludes peer pending; only unconstrained physical
            # allowances qualify, and idle bytes never enter the learned loss.
            current_groups={g.capacity_group:g for g in current.groups}
            for identity,group in groups.items():
                if not self.untruncated(planned,identity) or not self.untruncated(current,identity):
                    continue
                loss=self.fresh(group)-self.fresh(current_groups[identity])
                if loss>0:
                    self.losses[identity]=max(self.losses.get(identity,0),loss)
        return self.losses != previous

    def observe_reserve(self, error, planned, current):
        """Learn only a known rejected reserve with restored complete accounting.

        Reserve validates the last snapshot before taking its local grant, and
        the shared physical-free rejection occurs before a shared grant exists.
        Local-grant rollback may advance epoch while restoring every balance.
        No unrelated changed quota, cache, peer balance or constraint is waived.
        """
        fingerprint, identity, requested, available, allowances = error.evidence
        before, after = self.fingerprint(planned), self.fingerprint(current)
        self._sync(current,after)
        if (before[1:] != fingerprint[1:] or fingerprint[1:] != after[1:]
                or not before[0] <= fingerprint[0] < after[0]):
            return False
        fresh = {name: (count, untruncated) for name,count,untruncated in allowances}
        if identity not in fresh:
            return False
        _, untruncated = fresh[identity]
        planned_groups = {g.capacity_group:g for g in planned.groups}
        count = self.fresh(planned_groups[identity])
        if (not untruncated or not self.untruncated(planned, identity)
                or not self.untruncated(current, identity)
                or not 0 < requested <= count or not available < requested):
            return False
        previous = dict(self.losses)
        # The strict three-snapshot proof above is unchanged. Synchronization
        # preserves only unrelated, previously proved component margins.
        self.losses[identity] = max(self.losses.get(identity, 0), count-available)
        return self.losses != previous

    def avoid_empty_reserve_sample(self, error, current):
        # Native reserve can see an empty bank in between two equal planning
        # samples. The exact recipe has already used any matching cache
        # credits. Try other banks for this preparation; the native runtime
        # still validates the replacement recipe.
        _fingerprint, identity, _requested, available, _allowances = error.evidence
        if available or identity in self.empty_reserve_samples:
            return False
        if not any(group.capacity_group == identity for group in current.groups):
            return False
        self.empty_reserve_samples += (identity,)
        return True

    def apply(self, snapshot, groups):
        self.unadjusted_groups=dict(groups)
        self.adjusted_groups_id=id(groups)
        self._sync(snapshot)
        for identity,loss in self.losses.items():
            if identity in groups:
                total,idle=groups[identity]
                groups[identity]=(idle+max(0,total-idle-loss),idle)
        for identity in self.empty_reserve_samples:
            if identity in groups:
                groups[identity] = 0, 0


class _PlanningCapacityError(MemoryError):
    """A known placement/estimate capacity rejection, before backing acquisition.

    Shortfalls retain only scalar limits, never native owners or traceback frames.
    """
    def __init__(self, message, *, shortfalls=()):
        super().__init__(message)
        self.shortfalls = tuple(shortfalls)


class _PlacementExhausted(_PlanningCapacityError):
    """The packing order exhausted a buffer's candidate pools."""

    def __init__(self, requirement, *, pool_headroom=()):
        message = f'no feasible placement for {requirement.id} in the planning budget'
        if pool_headroom:
            message += (f': {requirement.bytes} bytes, backing={requirement.backing}; '
                        f'candidate_headroom_bytes: {", ".join(pool_headroom)}')
        super().__init__(message)
        self.requirement = requirement




def _physical_free_receipt(message):
    """Extract the capacity observed by a rejected native reservation."""
    match = re.fullmatch(
        r'shared_capacity\.physical_free: physical free sample minus pending reservations is exhausted: '
        r'group=(.+), requested_bytes=([0-9]+), sampled_free_bytes=([0-9]+), pending_bytes=([0-9]+)',
        message, re.DOTALL)
    if match is None:
        return None
    try:
        requested, sample, pending = (int(value) for value in match.groups()[1:])
    except ValueError:
        return None
    available = max(0, sample - pending)
    if not 0 <= available < requested < 1 << 64 or sample >= 1 << 64 or pending >= 1 << 64:
        return None
    return match[1], requested, available


def _physical_free_rejection(message):
    return _physical_free_receipt(message) is not None


def reservation_shortfall(error):
    """Return a point-in-time group deficit, never permission to allocate."""
    receipt = _physical_free_receipt(str(error))
    if receipt is not None:
        group, requested, available = receipt
        return group, requested - available


class _ReservePhysicalCapacityError(RuntimeError):
    """An unaccepted native reserve rejection with primitive last-snapshot evidence."""
    def __init__(self, message, evidence):
        super().__init__(message)
        self.evidence = evidence


def _reserve_physical_evidence(message, snapshot):
    receipt = _physical_free_receipt(message)
    if receipt is None:
        return None
    identity, requested, available = receipt
    try:
        fingerprint = _ColdPhysicalHeadroom.fingerprint(snapshot)
        allowances = tuple((g.capacity_group, _ColdPhysicalHeadroom.fresh(g),
            _ColdPhysicalHeadroom.untruncated(snapshot, g.capacity_group)) for g in snapshot.groups)
    except (AttributeError, TypeError, ValueError, OverflowError):
        return None  # Unsupported provider shape: preserve its original error.
    return fingerprint, identity, requested, available, allowances


_ADMISSION_ERRORS = frozenset({
    'capacity_exhausted: pool capacity exhausted',
    'capacity_exhausted: hard capacity limit exceeded',
    'capacity_exhausted: physical free capacity exceeded',
    'capacity_exhausted: shared domain capacity limit exceeded',
    'shared_capacity.exhausted: shared group hard capacity exhausted',
    'shared_capacity.exhausted: overlapping shared capacity constraint exhausted',
    'shared_capacity.physical_free: physical free sample minus pending reservations is exhausted',
})


def admission_failure(error):
    return isinstance(error,_PlanningCapacityError) or (
        isinstance(error,RuntimeError) and (str(error) in _ADMISSION_ERRORS
            or _physical_free_rejection(str(error))))


def reserve_recipe_latest(runtime, view, recipe, caches=(), *, planning_snapshot=None):
    """Admit a fixed placement against live capacity in one transaction.

    A compiler that already planned from a snapshot can attach primitive
    evidence to a rejected physical group. Admission never takes a second
    inventory solely to generate diagnostics.
    """
    try:
        return runtime.reserve(view, recipe, None, list(caches))
    except RuntimeError as error:
        if planning_snapshot is None:
            raise
        message = str(error)
        evidence = _reserve_physical_evidence(message, planning_snapshot)
        if evidence is None:
            raise
    raise _ReservePhysicalCapacityError(message, evidence)


def allocation_pool_scopes(view, pool_order):
    """Cumulative allocation domains, preserving the order inside each tier."""
    tiers = getattr(view, 'allocation_tiers', {})
    pool_order = sorted(pool_order, key=lambda pool: tiers.get(pool, 0))
    levels = sorted({tiers.get(pool, 0) for pool in pool_order})
    return tuple(tuple(pool for pool in pool_order if tiers.get(pool, 0) <= level)
                 for level in levels)


def reserve_budget_latest(runtime, view, byte_count, pool_order, *, native_module=None, attempts=3, arena=None):
    """Reserve pending framework capacity across an explicit ordered pool domain.

    A supplied arena can hold reusable backing in the lease. Include that
    backing explicitly, before fresh demand, so admission cannot reuse it
    twice or trim it during a vote. No new pages or addresses are mapped.
    Native arena admission places and commits fresh demand in one shared
    transaction. The attempt limit applies only to the non-arena path below.

    Without an arena each fresh snapshot is packed greedily in caller order, charging whole pool pages, shared groups only once, and every
    overlapping constraint. Cached managed pages are never malloc headroom.
    If ordered packing fails, try pools with fewer overlapping constraints first.
    The snapshot selects the candidate pools. Admission checks that complete
    recipe against live capacity, without requiring unrelated reservations to
    leave the planning snapshot unchanged.
    Only known, unaccepted stale/capacity rejections permit a bounded fresh try.
    If the live physical sample rejects an exact reservation, cap the rejected
    bank in the next packing even if its next snapshot is optimistic again.
    Permission, validation and uncertain-commit failures propagate unchanged.
    Return the owning lease and the exact (possibly page-rounded) recipe.
    """
    _integer(byte_count, 'byte_count')
    if type(attempts) is not int or not 1 <= attempts <= 3:
        raise ValueError('attempts must be in [1,3]')
    if isinstance(pool_order, (str, bytes)):
        raise ValueError('pool_order must contain explicit pool IDs')
    pool_order = tuple(pool_order)
    if (not pool_order or any(not isinstance(p, str) or not p for p in pool_order)
            or len(set(pool_order)) != len(pool_order)):
        raise ValueError('pool_order must contain distinct nonempty pool IDs')
    pools = {pool.id: pool for pool in view.graph.pools}
    for name in pool_order:
        if name not in pools or name not in view.allocatable_pools:
            raise ValueError('budget pool is outside the allocatable resource view: ' + name)
        _integer(pools[name].capacity_bytes, 'pool capacity')
    if arena is not None:
        return runtime.reserve_arena_budget(view, arena, byte_count, pool_order)
    participant = runtime.participant
    if not isinstance(participant, str) or not participant:
        raise ValueError('runtime participant must be a nonempty identity')
    m = native_module or importlib.import_module('vecops.memory').native
    rejected = {
        'invalid_argument: stale budget snapshot',
        'shared_capacity.stale: stale shared capacity snapshot',
        'capacity_exhausted: pool capacity exhausted',
        'capacity_exhausted: hard capacity limit exceeded',
        'capacity_exhausted: physical free capacity exceeded',
        'capacity_exhausted: physical free sample exhausted',
        'capacity_exhausted: shared domain capacity limit exceeded',
        'shared_capacity.exhausted: shared group hard capacity exhausted',
        'shared_capacity.exhausted: overlapping shared capacity constraint exhausted',
        'shared_capacity.physical_free: physical free sample minus pending reservations is exhausted',
    }
    physical_ceiling = {}
    selected_groups = {pools[name].capacity_group for name in pool_order}
    adjustments_left = len(selected_groups) if attempts > 1 else 0
    attempt = 1
    while True:
        snapshot = runtime.snapshot(view, [])
        groups = {group.capacity_group: group for group in snapshot.groups}
        available = {pool.pool: pool for pool in snapshot.pools}
        constraints, membership = {}, defaultdict(list)
        for cut in snapshot.constraints:
            if not cut.id or cut.id in constraints or not cut.capacity_groups or len(set(cut.capacity_groups)) != len(cut.capacity_groups):
                raise ValueError('invalid budget constraint inventory')
            constraints[cut.id] = _integer(cut.remaining_bytes, 'constraint remaining')
            for group in cut.capacity_groups:
                membership[group].append(cut.id)


        def pack(ordered):
            limits = dict(constraints)
            remaining, group_free, backings, charged = byte_count, {}, [], 0

            def request(name, count, quantum):
                nonlocal charged, remaining
                charged = _integer(charged + count, 'rounded budget charge')
                backings.append(_object(m, 'BackingRequest', id='pending-budget:' + str(len(backings)),
                    owner=participant, pool=name, bytes=count, page_bytes=quantum,
                    mode=m.BackingMode.private_memory,
                    export_to=[]))
                remaining = max(0, remaining - count)

            for name in ordered:
                pool = pools[name]
                if pool.capacity_group not in groups or name not in available:
                    raise ValueError('budget snapshot omits a selected pool/group')
                budget, allowance = groups[pool.capacity_group], available[name]
                if (allowance.capacity_group != pool.capacity_group
                        or set(allowance.shared_constraints) != set(membership[pool.capacity_group])):
                    raise ValueError('budget snapshot pool/constraint identity mismatch')
                if not pool.page_sizes_bytes:
                    raise ValueError('budget pool has no concrete page quantum')
                quanta = [pool.granularity_bytes or 1, *pool.page_sizes_bytes]
                if any(_integer(q, 'page quantum', positive=True) & (q - 1) for q in quanta):
                    raise ValueError('budget page quantum must be a power of two')
                quantum = max(quanta)
                if pool.capacity_group not in group_free:
                    # system_available already deducts outstanding pending grants.
                    # Unlike budget_available(), never add managed idle backing.
                    hard = _integer(budget.hard_limit_bytes, 'group hard limit')
                    used = _integer(_integer(budget.committed_bytes, 'group committed')
                        + _integer(budget.unbacked_reserved_bytes, 'group pending'), 'group accepted charge')
                    cap = min(max(0, hard - used), _integer(budget.system_available_bytes, 'group physical free'),
                              physical_ceiling.get(pool.capacity_group, hard))
                    if budget.shared_remaining_bytes is not None:
                        cap = min(cap, _integer(budget.shared_remaining_bytes, 'shared remaining'))
                    group_free[pool.capacity_group] = cap
                cap = min(group_free[pool.capacity_group], pool.capacity_bytes,
                          _integer(allowance.allocatable_bytes, 'pool allocatable'),
                          *(limits[key] for key in membership[pool.capacity_group]))
                count = min(cap // quantum * quantum, _align(remaining, quantum))
                if not count:
                    continue
                request(name, count, quantum)
                group_free[pool.capacity_group] -= count
                for key in membership[pool.capacity_group]:
                    limits[key] -= count
                if not remaining:
                    break
            return remaining, backings

        remaining, backings = pack(pool_order)
        if remaining:
            tiers = getattr(view, 'allocation_tiers', {})
            alternative = tuple(sorted(pool_order,
                key=lambda name: (tiers.get(name, 0), len(membership[pools[name].capacity_group]))))
            if alternative != pool_order:
                remaining, backings = pack(alternative)
        if remaining:
            physical = {name: groups[pools[name].capacity_group].system_available_bytes
                        for name in pool_order}
            raise MemoryError('ordered pending budget does not fit selected pools/constraints: '
                              f'requested={byte_count}, unplaced={remaining}, '
                              f'physical_capacity_bytes={physical}')
        recipe = _object(m, 'MemoryRecipe', participant=participant, layout_generation=1,
            backings=backings, addresses=_object(m, 'AddressLayout', regions=[], slots=[]), mappings=[])
        try:
            return runtime.reserve(view, recipe, None, []), recipe
        except RuntimeError as error:
            message = str(error)
            receipt = _physical_free_receipt(message)
            if receipt is not None:
                identity, requested, available = receipt
                if (adjustments_left and identity in selected_groups
                        and available < physical_ceiling.get(identity, requested)):
                    # Keep the conservative cap for this request only. The
                    # next reserve still checks the whole recipe against live capacity.
                    physical_ceiling[identity] = available
                    adjustments_left -= 1
                    continue
            stale = message in ('invalid_argument: stale budget snapshot',
                                'shared_capacity.stale: stale shared capacity snapshot')
            capacity_rejection = receipt is not None or (message in rejected and not stale)
            if not capacity_rejection and not stale:
                raise
            if attempt == attempts:
                if capacity_rejection:
                    raise MemoryError(message) from error
                raise
            attempt += 1
            time.sleep(min(attempt, 8) * 0.0001)


def _object(module, name, **fields):
    result = getattr(module, name)()
    for key, value in fields.items():
        setattr(result, key, value)
    return result


def _align(value: int, quantum: int) -> int:
    return (value + quantum - 1) // quantum * quantum


def _integer(value, name, *, positive=False):
    if ((type(value) is not int and (isinstance(value, bool) or not isinstance(value, int)))
            or value < (1 if positive else 0) or value >= 1 << 64):
        raise ValueError(f"{name} must be an exact {'positive ' if positive else ''}uint64 integer")
    return value


def _placement_subrange(native, placement, extent, view_offset, byte_offset, size_bytes):
    _integer(byte_offset, 'placement subrange offset')
    size_bytes = extent - byte_offset if size_bytes is None else size_bytes
    _integer(size_bytes, 'placement subrange size', positive=True)
    if byte_offset + size_bytes > extent:
        raise ValueError('placement subrange exceeds its logical buffer')
    low = view_offset + byte_offset
    high = low + size_bytes
    segments = []
    for segment in placement.segments:
        a = max(low, segment.offset_bytes)
        b = min(high, segment.offset_bytes + segment.size_bytes)
        if a < b:
            segments.append(_object(native, 'PlacedSegment', offset_bytes=a-low, size_bytes=b-a, pool=segment.pool))
    return _object(native, 'TransferEndpoint', address_space=placement.address_space, segments=segments)


def _overlap(left, right):
    return any(a < d and c < b for a, b in left for c, d in right)


def _normal_lifetimes(lifetimes):
    """Union adjacent/overlapping intervals without changing their live set."""
    if type(lifetimes) is tuple and len(lifetimes) == 1 and type(lifetimes[0]) is tuple:
        return lifetimes
    result = []
    for begin, end in sorted(lifetimes):
        if result and begin <= result[-1][1]:
            result[-1] = (result[-1][0], max(end, result[-1][1]))
        else:
            result.append((begin, end))
    return tuple(result)


def _plain_enum(value):
    return getattr(value, 'value', value)


def _sharing_identity(contract):
    return None if contract is None else (contract.id, tuple(contract.participants),
        tuple(contract.producers), tuple(contract.consumers), contract.protocol)


class _LifetimeIndex:
    """Treap of live intervals; query work follows overlaps, not graph length."""
    __slots__=('begin','end','offset','high','order','priority','maximum','highest','left','right')
    _orders=itertools.count(1)

    def __init__(self,begin,end,offset,size):
        self.begin,self.end,self.offset,self.high=begin,end,offset,offset+size
        self.order=next(self._orders)
        # Deterministic mixed priorities avoid an ordered-event linked list.
        mixed=(self.order+0x9e3779b97f4a7c15)&((1<<64)-1)
        mixed=((mixed^(mixed>>30))*0xbf58476d1ce4e5b9)&((1<<64)-1)
        mixed=((mixed^(mixed>>27))*0x94d049bb133111eb)&((1<<64)-1)
        self.priority=mixed^(mixed>>31)
        self.maximum=end;self.highest=self.high;self.left=self.right=None

    def update(self):
        self.maximum=max(self.end,self.left.maximum if self.left else 0,
                         self.right.maximum if self.right else 0)
        self.highest=max(self.high,self.left.highest if self.left else 0,
                         self.right.highest if self.right else 0)
        return self

    @staticmethod
    def insert(root,node):
        if root is None:return node
        if (node.begin,node.order)<(root.begin,root.order):
            root.left=_LifetimeIndex.insert(root.left,node)
            if root.left.priority<root.priority:
                child=root.left;root.left=child.right;child.right=root.update();root=child
        else:
            root.right=_LifetimeIndex.insert(root.right,node)
            if root.right.priority<root.priority:
                child=root.right;root.right=child.left;child.left=root.update();root=child
        return root.update()

    @staticmethod
    def overlaps(root,begin,end,floor,result):
        if root is None or root.maximum<=begin or root.highest<=floor:return
        _LifetimeIndex.overlaps(root.left,begin,end,floor,result)
        if root.begin<end:
            if root.end>begin and root.high>floor:result.add((root.offset,root.high))
            _LifetimeIndex.overlaps(root.right,begin,end,floor,result)

    @staticmethod
    def _join(left, right):
        if left is None:
            return right
        if right is None:
            return left
        if left.priority < right.priority:
            left.right = _LifetimeIndex._join(left.right, right)
            return left.update()
        right.left = _LifetimeIndex._join(left, right.left)
        return right.update()

    @staticmethod
    def copy_excluding(root, excluded):
        """Copy the treap once, deleting ranges only from the detached copy."""
        if root is None:
            return None
        left = _LifetimeIndex.copy_excluding(root.left, excluded)
        right = _LifetimeIndex.copy_excluding(root.right, excluded)
        if (root.begin, root.end, root.offset, root.high) in excluded:
            return _LifetimeIndex._join(left, right)
        node = _LifetimeIndex.__new__(_LifetimeIndex)
        node.begin, node.end, node.offset, node.high = root.begin, root.end, root.offset, root.high
        node.order, node.priority = root.order, root.priority
        node.left, node.right = left, right
        return node.update()


class _RangeUnion:
    """Disjoint VA ranges; retained lifetimes need one spatial union, not N visits."""
    def __init__(self):
        self.ranges=[]

    def add(self, low, high):
        left=bisect_left(self.ranges,(low,))
        if left and self.ranges[left-1][1]>=low:
            left-=1
        right=left
        while right<len(self.ranges) and self.ranges[right][0]<=high:
            low=min(low,self.ranges[right][0])
            high=max(high,self.ranges[right][1])
            right+=1
        self.ranges[left:right]=[(low,high)]


def _first_fit(ranges, offset, size, alignment):
    offset = _align(offset, alignment)
    for low, high in ranges:
        if offset + size <= low:
            break
        if high > offset:
            offset = _align(high, alignment)
    return offset


@dataclass(frozen=True)
class BufferRequirement:
    """One storage identity, including every aliased tensor or workspace view.

    Lifetimes are half-open. External borrowed buffers have no allocated slot.
    Runtime-owned outputs and explicitly redirected state do have slots; their
    lifetime must include all consumers beyond the producing subgraph.
    independent_mapping/exported ranges receive exclusive page envelopes.
    """
    id: str
    bytes: int
    alignment: int = 64  # minimum absolute buffer-address alignment, not just an offset
    lifetimes: tuple[tuple[int, int], ...] = ((0, 1),)
    allowed_pools: tuple[str, ...] = ()
    consumers: tuple[str, ...] = ()
    read_bytes: int = 0
    write_bytes: int = 0
    placement: Any = None  # native PlacementPlan; optional exact user policy
    boundary: str = "internal"
    external_role: str | None = None  # input/output/state
    ownership: str = "runtime_owned"
    may_redirect: bool = False
    read_only: bool = False
    independent_mapping: bool = False
    sharing_contract: Any = None  # native SharingContract
    export_to: tuple[str, ...] = ()
    backing: Any = None  # native BackingMode; None selects a supported local mode
    retained: bool = False  # provider state survives calls until program destruction
    traffic_assumed: bool = False  # one-pass payload fallback, never a hardware measurement
    shared_stripe_bytes: int | None = None  # minimum stripe for automatic shared placement
    placement_hints: tuple = ()  # logical storage annotations, before normalization
    preferred_pools: tuple[str, ...] = ()

    @property
    def allocated(self):
        return self.boundary == 'internal' or self.ownership == 'runtime_owned' or self.may_redirect

    def validate(self):
        if not isinstance(self.id, str) or not self.id:
            raise ValueError("buffer identity cannot be empty")
        if not isinstance(self.retained, bool) or not isinstance(self.traffic_assumed,bool):
            raise ValueError('retained and traffic_assumed must be boolean')
        _integer(self.bytes, 'buffer bytes', positive=True)
        _integer(self.alignment, 'buffer alignment', positive=True)
        if self.alignment & (self.alignment - 1):
            raise ValueError('buffer alignment must be a power of two')
        if self.boundary not in {'internal', 'external'}:
            raise ValueError('buffer boundary must be internal or external')
        if self.ownership not in {'runtime_owned', 'borrowed'}:
            raise ValueError('unknown buffer ownership')
        if self.boundary == 'external' and self.external_role not in {'input', 'output', 'state'}:
            raise ValueError('external buffer requires input/output/state role')
        if self.boundary == 'internal' and self.external_role is not None:
            raise ValueError('internal buffer cannot have an external role')
        if self.may_redirect and (self.boundary != 'external' or self.external_role != 'state'):
            raise ValueError('only explicit state buffers may be redirected')
        if self.may_redirect and not self.read_only:
            raise ValueError('mutable state redirection needs a commit contract, which was not provided')
        if self.may_redirect and self.placement is None:
            raise ValueError('state redirection requires an explicit placement until its migration is costed')
        if not self.lifetimes:
            raise ValueError('buffer needs at least one lifetime')
        for begin, end in self.lifetimes:
            _integer(begin, 'lifetime begin')
            _integer(end, 'lifetime end', positive=True)
            if begin >= end:
                raise ValueError('lifetimes must be nonempty half-open intervals')
        for field_name in ('allowed_pools', 'preferred_pools', 'consumers', 'export_to'):
            values = getattr(self, field_name)
            if len(set(values)) != len(values):
                raise ValueError(f'duplicate {field_name}')
        _integer(self.read_bytes, 'read traffic')
        _integer(self.write_bytes, 'write traffic')
        if self.read_only and self.write_bytes:
            raise ValueError('read-only buffer has write accesses')
        if self.shared_stripe_bytes is not None:
            _integer(self.shared_stripe_bytes, 'shared stripe bytes', positive=True)
            if (not self.allocated or not self.read_only or not self.allowed_pools
                    or self.sharing_contract is None or not self.export_to or self.placement is not None):
                raise ValueError('automatic shared striping requires owned read-only storage, explicit pools and exports')
            if self.read_bytes < self.bytes:
                raise ValueError('automatic shared striping requires full-buffer read traffic')


@dataclass(frozen=True)
class BufferBinding:
    buffer: str
    slot: str | None
    external: str | None
    view_offset_bytes: int
    size_bytes: int
    alignment: int
    independent_mapping: bool
    placement_key: str | None


def _replace_requirement(requirement, /, **changes):
    # Requirements are copied in large batches during linking and lowering.
    # The ordinary constructor can reuse the complete dataclass field dict.
    if type(requirement) is BufferRequirement:
        try:
            return BufferRequirement(**(vars(requirement) | changes))
        except TypeError:
            pass  # Additional instance attributes are outside the constructor.
    return replace(requirement, **changes)


_layout_names = tuple(item.name for item in fields(BufferRequirement))
_layout_fields = attrgetter(*_layout_names)
_backing_index = _layout_names.index('backing')


def _packing_priority(request, *, time_weighted):
    """Rank normalized live ranges. Placement authority stays in _packing_candidates."""
    independent = request.independent_mapping and not request.retained
    traffic = request.read_bytes + request.write_bytes
    order = (request.boundary != 'external', not independent, -traffic, -request.bytes, request.id)
    if not time_weighted:
        return order
    # A long-lived allocation can exclude many disjoint uses from a fast
    # tier. Price its footprint over the union of live intervals, not over
    # the gap between first and last use. The clock is the linked program's
    # event order, independent of wall time and platform page size.
    duration = sum(end - begin for begin, end in request.lifetimes)
    density = traffic / (request.bytes * duration)
    return not independent, not request.preferred_pools, -density, *order


def _layout_requirement_row(req):
    row = _layout_fields(req)
    if req.backing is None:
        return row
    return (*row[:_backing_index], req.backing.name, *row[_backing_index + 1:])


def _check_backings(recipe, requirements, bindings):
    """Check every segment touched by an explicit request, including striped slots."""
    from bisect import bisect_right
    from collections import defaultdict

    slots = {slot.id: slot for slot in recipe.addresses.slots}
    modes = {root.id: root.mode for root in recipe.backings}
    segments = defaultdict(list)
    for mapping in recipe.mappings:
        start = mapping.virtual_offset_bytes
        segments[mapping.region].append((start, start + mapping.size_bytes, modes[mapping.backing]))
    for spans in segments.values():
        spans.sort(key=lambda span: span[0])
    for req in requirements:
        binding = bindings[req.id]
        slot = slots[binding.slot]
        start = slot.offset_bytes + binding.view_offset_bytes
        end = start + req.bytes
        spans = segments[slot.region]
        index = bisect_right(spans, start, key=lambda span: span[0]) - 1
        while start < end:
            if index < 0 or index >= len(spans):
                return False
            low, high, mode = spans[index]
            if not low <= start < high or mode != req.backing:
                return False
            start = high
            index += 1
    return True
_layout_binding_row = attrgetter('buffer', 'slot', 'view_offset_bytes')
_LAYOUT_JSON_SCALARS = frozenset({str, int, bool, float, type(None)})


def _immutable_layout_rows(rows):
    """Only plain, immutable JSON values qualify for retry-local reuse."""
    shared = set()

    def immutable(sequence):
        for value in sequence:
            kind = type(value)
            if kind in _LAYOUT_JSON_SCALARS:
                continue
            if kind is not tuple:
                return False
            identity = id(value)
            if identity not in shared:
                if not immutable(value):
                    return False
                shared.add(identity)
        return True

    return all(immutable(row) for row in rows)


def _layout_json(value):
    return json.dumps(value, separators=(',', ':'), allow_nan=False).encode()


@dataclass(frozen=True)
class InitializationCopy:
    external: str
    buffer: str
    bytes: int


@dataclass(frozen=True)
class ProgramCall:
    id: str
    program: str
    bindings: Mapping[str, str] = field(default_factory=dict)
    repeat_count: int = 1


def call_time_domains(programs, calls, *, serialized):
    """Return the compiler's offset-only time domains for explicit call order.

    Sequential identical-binding repetitions occupy one liveness domain, with
    external/carry ranges conservatively live throughout that domain. Without
    an ordering contract every call occupies the same conservative domain.
    Frontends may use these domains to describe explicitly activated native
    leases; the compiler does not infer when a lease initializes or stops.
    """
    if type(serialized) is not bool:
        raise ValueError('serialized must be an explicit boolean execution contract')
    if len({call.id for call in calls}) != len(calls):
        raise ValueError('model call identities must be unique')
    result={}
    cursor=0
    for call in calls:
        _integer(call.repeat_count,'repeat count',positive=True)
        if call.repeat_count>10000:
            raise ValueError('expand repeated model calls within the explicit planning work budget')
        duration=max((end for requirement in programs[call.program]
                      for _begin,end in requirement.lifetimes),default=1)
        _integer(duration,'call time domain',positive=True)
        end=cursor+duration if serialized else 1
        _integer(end,'model time domain',positive=True)
        result[call.id]=(cursor,end)
        if serialized:
            cursor=end
    return MappingProxyType(result)


@dataclass(frozen=True)
class CompiledMemoryProgram:
    """Immutable compiler product; memory returns a fresh native recipe copy."""
    _memory_toml: str
    bindings: Mapping[str, BufferBinding]
    requirements: tuple[BufferRequirement, ...]
    initializations: tuple[InitializationCopy, ...]
    peak_bytes_by_capacity_group: Mapping[str, int]
    resource_signature: str
    budget_epoch: int
    used_conservative_fallback: bool
    _native: Any = field(repr=False, compare=False)
    call_bindings: Mapping[str, Mapping[str, str]] = field(default_factory=dict)
    call_sequence: tuple[str, ...] = ()

    @property
    def memory(self):
        return self._native.recipe_from_toml(self._memory_toml)

    def dumps(self):
        return self._memory_toml

    def prepare(self, runtime, view, *, caches=(), reclaim_scratch=False):
        return PreparedProgram(self, getattr(runtime, 'native', runtime), view, tuple(caches), reclaim_scratch)


class _LayoutBudgetTrace:
    """Bounds that preserve the accepted and rejected paths through packing."""

    def __init__(self):
        self.minimum = {}
        self.rejected = {}
        self.estimates = {}
        self.stable_estimates = True

    def estimate(self, recipe, feasible):
        if self.estimates.setdefault(recipe, feasible) != feasible:
            self.stable_estimates = False

    def accept(self, kind, values):
        for key, size in values:
            index = kind, key
            if size > self.minimum.get(index, 0):
                self.minimum[index] = size

    def reject(self, kind, key, size):
        index = kind, key
        earlier = self.rejected.get(index)
        if earlier is None or size < earlier:
            self.rejected[index] = size

    def bounds(self):
        return [[kind, key, self.minimum.get((kind, key), 0), self.rejected.get((kind, key))]
                for kind, key in self.minimum.keys() | self.rejected.keys()]


class _ModelCapacityRejected(Exception):
    pass


class GraphMemoryCompiler:
    """Greedy placement with bounded repacking and exact capacity checks.

    Unknown hardware costs remain unknown. If no measured candidate exists,
    explicit pool order supplies a deterministic conservative placement.
    Capacities are checked by unique capacity group and all shared constraints.
    """
    _MAX_COST_REPACK_BUFFERS = 64
    _MAX_LOCAL_REPACK_TRIALS = 4
    _LAYOUT_CACHE_VERSION = 7
    _LAYOUT_CACHE_VARIANTS = 3
    _LOCAL_REPACK_PER_SLAB = 8
    _MAX_CACHED_CANDIDATE_RANKINGS = 4096
    _MAX_SLAB_GAP_FRONTIERS = 256

    @staticmethod
    def model_layout_cache(templates):
        """Derive the address-free layout store from a validated template store."""
        if templates is None or templates.identity is None:
            return None
        cache = copy(templates)
        cache.root = cache.root / 'memory-layouts'
        if hasattr(templates, 'layout_contract'):
            cache.identity = sha256(json.dumps(
                [templates.identity, templates.layout_contract],
                sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
        # Variants tolerate small changes in the search history. Native
        # estimation and admission still use exact current physical limits.
        cache.headroom_slack_bytes = 1 << 20
        cache.budget_quantum_bytes = 4 << 20
        return cache

    def __init__(self, queries, view, budgets, *, native_module=None, participant=None, caches=(),
                 preferred_alignment_bytes=None, shared_read_cost=None, release_idle=None, previous=None):
        if preferred_alignment_bytes is not None:
            _integer(preferred_alignment_bytes, 'preferred alignment', positive=True)
            if preferred_alignment_bytes & (preferred_alignment_bytes - 1):
                raise ValueError('preferred alignment must be a power of two')
        self.preferred_alignment_bytes = preferred_alignment_bytes
        if shared_read_cost is not None and not callable(shared_read_cost):
            raise TypeError('shared_read_cost must be callable')
        self.shared_read_cost = shared_read_cost
        self.release_idle = release_idle
        self._previous = previous
        self.queries = getattr(queries, 'native', queries)
        self.view, self.budgets = view, budgets
        self._packing_tier_limit = None
        self._model_scope_active = False
        self._page_preferences = {}
        self.layout_events = []
        self.native = native_module or importlib.import_module('vecops.memory').native
        self._native_intervals = getattr(self.native, '_PackingIntervals', None)
        self._native_ranges = (getattr(self.native, '_PackingRanges', None)
                               if self._native_intervals is not None else None)
        self._range_union = self._native_ranges or _RangeUnion
        self._native_queries = type(self.queries) is getattr(self.native, 'MemoryRuntime', None)
        self._reuse_query_facts = False
        self._layout_budget_trace = None
        self.participant = participant or getattr(self.queries, 'participant', None)
        if not self.participant:
            raise ValueError('a recipe participant must be explicit')
        self.caches = tuple(caches)
        self.costs = getattr(self.queries, 'costs', self.queries)
        self.pools = {pool.id: pool for pool in view.graph.pools}
        self.pool_order = tuple(pool.id for pool in view.graph.pools if pool.id in view.allocatable_pools)
        self._authorized_pools = frozenset(self.pool_order)
        self._reset_queries()

    def _reset_queries(self):
        # Only exact queries on the same resource view are reused within a
        # preparation. Fresh admission capacity is always read from the ledger.
        pool_members = frozenset(self.pool_order)
        context_key=(self.view.epoch,tuple(sorted(self.view.execution_slots.items())),False)
        if (not self._reuse_query_facts or context_key != self._score_context_key
                or pool_members != self._pool_members):
            self._placement_cache={}
            self._contiguous = {}
            self._capability_cache={}
            self._access_cache={}
            self._score_cache={}
            self._candidate_rankings={}
            self._single_pool_plans={}
            self._single_pool_patterns={}
            self._resolved_keys={}
            self._resolved_charges={}
            self._pool_groups={pool_id:pool.capacity_group for pool_id,pool in self.pools.items()}
            self._endpoint_keys={}
            self._endpoints={}
            self._score_context=None
        self._executable_agents=frozenset(self.view.executable_agents)
        self._pool_members=pool_members
        self._score_context_key=context_key
        # Snapshot properties cross the binding boundary. Freeze their scalar
        # values once per compile attempt; prepare_model refreshes self.budgets
        # before recompiling after a rejected/stale admission.
        groups={item.capacity_group:item for item in self.budgets.groups}
        self._budget_groups={key:(self.native.budget_available(item),item.idle_available_bytes)
                             for key,item in groups.items()}
        self._budget_pools={item.pool:item.allocatable_bytes for item in self.budgets.pools}
        self._budget_constraints=tuple((tuple(item.capacity_groups),item.remaining_bytes)
                                       for item in self.budgets.constraints)
        policy=getattr(self,'_cold_physical_headroom',None)
        if policy is not None:
            policy.apply(self.budgets,self._budget_groups)
        # Credit from evictable arena blocks is not evidence of contiguous
        # physical pages. Keep the actual ledger/constraint balances separate.
        for pool, supply in self._page_preferences.items():
            self._budget_pools[pool] = min(self._budget_pools[pool], supply)
        self._round_layout_budget(self._budget_groups, getattr(self, '_layout_budget_quantum', 0))
        self.query_counts=Counter()

    def _round_layout_budget(self, groups, quantum):
        if not quantum:
            return
        for budget in self.budgets.groups:
            key = budget.capacity_group
            available, idle = groups[key]
            hard = max(0, budget.hard_limit_bytes - budget.committed_bytes - budget.unbacked_reserved_bytes)
            if budget.shared_remaining_bytes is not None:
                hard = min(hard, budget.shared_remaining_bytes)
            if budget.system_available_bytes < hard:
                # Round only fresh physical headroom. Cache credits, independent
                # pool limits and shared constraints keep their exact meaning.
                groups[key] = (idle + (available - idle) // quantum * quantum, idle)

    def _placement(self, plan, size, mode=None):
        mode = mode or self.native.BackingMode.shareable_remappable
        pattern = self._single_pool_patterns.get(id(plan))
        if pattern is None:
            pattern = (plan.address_space, plan.stripe_bytes, tuple(sorted(plan.weights.items())),
                       tuple(plan.cycle), plan.phase)
        key = (*pattern, size, mode)
        if key in self._placement_cache:
            self.query_counts['placement_hits']+=1
            return self._placement_cache[key]
        if hasattr(self.queries, 'mapping_capabilities'):
            pools = tuple(dict.fromkeys(plan.cycle or plan.weights))
            capability = self._mapping_capabilities(pools, mode)
            if not capability.reserve_without_backing:
                raise ValueError('backend cannot prepare this placement without physical backing')
            if mode == self.native.BackingMode.shareable_remappable and not (capability.shareable and capability.remappable):
                raise ValueError('backend cannot provide shareable/remappable backing for this placement')
            access = [self.native.AccessMode.read, self.native.AccessMode.write]
            if self._native_queries and id(plan) in self._single_pool_patterns:
                geometry_key = pattern, mode
                geometry = self._contiguous.get(geometry_key)
                if geometry is None:
                    self.query_counts['placement_queries'] += 1
                    geometry = self.queries.prepare_contiguous(self.view, plan, mode, access)
                    self._contiguous[geometry_key] = geometry
                self.query_counts['placement_expansions'] += 1
                resolved = geometry.resolve(size)
            else:
                self.query_counts['placement_queries'] += 1
                resolved = self.queries.resolve_placement(self.view, plan, size, mode, access)
        else:
            # Fully offline ResourceModel has the smaller pure-model contract.
            self.query_counts['placement_queries']+=1
            resolved=self.queries.resolve_placement(self.view,plan,size)
        self._placement_cache[key]=resolved
        return resolved

    def _mapping_capabilities(self, pools, mode):
        key = tuple(pools), mode
        if key not in self._capability_cache:
            self.query_counts['capability_queries'] += 1
            self._capability_cache[key] = self.queries.mapping_capabilities(self.view, list(pools), mode)
        return self._capability_cache[key]

    def _backing_mode(self, requirement, plan):
        """Choose storage through public capabilities, before resolving placement.

        A movable root has one active VA mapping. Ordinary tensor views within
        that mapping remain valid; exported, striped or independently remapped
        ranges instead need the FD-style mapping contract. Explicit modes are
        authoritative, including an explicit shareable request with no exports.
        """
        modes = self.native.BackingMode
        if requirement.backing is not None:
            mode = requirement.backing
        else:
            mode = modes.shareable_remappable
            pools = tuple(dict.fromkeys(plan.cycle or plan.weights))
            if (len(pools) == 1 and not requirement.export_to
                    and requirement.sharing_contract is None and not requirement.independent_mapping
                    and hasattr(self.queries, 'mapping_capabilities')):
                capability = self._mapping_capabilities(pools, modes.private_movable)
                if (capability.reserve_without_backing and capability.remappable
                        and capability.stable_address_rebind):
                    mode = modes.private_movable
        if mode == modes.private_movable and (
                requirement.export_to or requirement.sharing_contract is not None
                or requirement.independent_mapping
                or len(set(plan.cycle or plan.weights)) != 1):
            raise ValueError('private_movable requires one pool and no shared or independently mapped range')
        return mode

    def _score(self, requirement, resolved):
        if requirement.shared_stripe_bytes is not None and self.shared_read_cost is not None:
            unknown, cost = self.shared_read_cost(requirement, resolved)
            if type(unknown) is not bool or not math.isfinite(cost) or cost < 0:
                raise ValueError('invalid shared read estimate')
            return unknown, cost
        m = self.native
        agents = requirement.consumers
        if not agents or not (requirement.read_bytes or requirement.write_bytes):
            return True, 0.0
        unknown, total = False, 0.0
        # Retain the resolved owner alongside its key, so id reuse cannot join
        # different endpoints. Endpoint/AccessQuery objects are needed only on
        # an exact access-cache miss, not for each cache hit.
        entry=self._endpoint_keys.get(id(resolved))
        if entry is None:
            endpoint_key=(resolved.address_space,tuple((s.offset_bytes,s.size_bytes,s.pool)
                                                       for s in resolved.segments))
            self._endpoint_keys[id(resolved)]=(resolved,endpoint_key)
        else:
            endpoint_key=entry[1]
        context_key=self._score_context_key
        score_key=(endpoint_key,tuple(agents),requirement.bytes,
                   requirement.read_bytes,requirement.write_bytes,context_key)
        cached=self._score_cache.get(score_key)
        if cached is not None:
            # Every access of a previously successful score is an exact hit.
            self.query_counts['access_hits']+=len(agents)*(bool(requirement.read_bytes)
                                                         +bool(requirement.write_bytes))
            return cached
        for agent in agents:
            if agent not in self._executable_agents:
                raise ValueError(f'buffer consumer is not executable: {agent}')
            for mode, amount in ((m.AccessMode.read, requirement.read_bytes),
                                 (m.AccessMode.write, requirement.write_bytes)):
                if not amount:
                    continue
                payload = min(amount, requirement.bytes)
                key=(agent,str(mode),payload,endpoint_key,context_key)
                if key not in self._access_cache:
                    endpoint=self._endpoints.get(endpoint_key)
                    if endpoint is None:
                        endpoint=_object(m,'TransferEndpoint',address_space=resolved.address_space,
                                         segments=resolved.segments)
                        self._endpoints[endpoint_key]=endpoint
                    if self._score_context is None:
                        self._score_context=_object(m,'CostContext',view_epoch=context_key[0],active=[],
                            execution_slots=dict(context_key[1]),include_preparation=context_key[2])
                    context=self._score_context
                    query=_object(m,'AccessQuery',agent=agent,memory=endpoint,access=mode,
                                  payload_bytes=payload)
                    self.query_counts['access_queries']+=1
                    try:
                        estimate=self.costs.estimate_access(self.view,query,context)
                    except RuntimeError as error:
                        # Keep text, never a traceback that retains compiler roots.
                        self._access_cache[key]=(False,str(error),0.0)
                    else:
                        # Binding properties may copy vectors. Freeze one exact
                        # query's value, not the native estimate owner, on miss.
                        cost_unknown=bool(estimate.quality == m.CostQuality.incomplete
                                          or estimate.missing_facts)
                        self._access_cache[key]=(True,cost_unknown,estimate.total_us)
                else:
                    self.query_counts['access_hits']+=1
                ok,cost_unknown,cost_us=self._access_cache[key]
                if not ok:
                    raise ValueError(f'no usable access cost for {agent}: {cost_unknown}')
                unknown = unknown or cost_unknown
                total += cost_us * (amount / payload)
        result=unknown,total
        self._score_cache[score_key]=result
        return result

    def _shared_stripe_plans(self, requirement, singles, demand):
        """Try even and available-capacity-weighted layouts inside each address space."""
        m = self.native
        mode = m.BackingMode.shareable_remappable
        by_space = defaultdict(dict)
        for _, plan, _, _ in singles:
            pool = next(iter(plan.weights))
            group = self.pools[pool].capacity_group
            # Alternate names for a physical bank do not add bandwidth/capacity.
            by_space[plan.address_space].setdefault(group, pool)
        pool_demand, group_demand = demand
        for space, pools in by_space.items():
            if len(pools) < 2:
                continue
            ordered = tuple(pools.values())
            quantum = max(max([self.pools[pool].granularity_bytes or 1,
                               *self.pools[pool].page_sizes_bytes]) for pool in ordered)
            if hasattr(self.queries, 'mapping_capabilities'):
                caps = self._mapping_capabilities(ordered, mode)
                if not (caps.reserve_without_backing and caps.shareable and caps.remappable):
                    continue
                quantum = max(quantum, caps.page_bytes)
            total = _align(requirement.bytes, quantum)
            # Bound both full-layout scoring and the number of mapping entries.
            minimum = max(requirement.shared_stripe_bytes, quantum, (total + 4095) // 4096)
            stripe = 1 << (minimum - 1).bit_length()
            if total <= stripe:
                continue
            tiers = self.view.allocation_tiers
            by_tier = defaultdict(list)
            for pool in ordered:
                by_tier[tiers.get(pool, 0)].append(pool)
            levels = tuple(by_tier[key] for key in sorted(by_tier))
            mixed = len(levels) > 1
            if not mixed:
                yield _object(m, 'PlacementPlan', address_space=space, stripe_bytes=stripe,
                              weights=dict.fromkeys(ordered, 1), cycle=list(ordered), phase=0)

            # Striping reuses the same physical/group limits as slab packing.
            # Charge an overlapping constraint only for bytes beyond group idle.
            free = {p: min(self._budget_pools[p] - pool_demand[p],
                           self._budget_groups[g][0] - group_demand[g]) for g, p in pools.items()}
            cuts = [remaining - sum(max(0, group_demand[g] - self._budget_groups[g][1])
                                    for g in groups if g in self._budget_groups)
                    for groups, remaining in self._budget_constraints]
            membership = {g: tuple(i for i, (members, _) in enumerate(self._budget_constraints)
                                   if g in members) for g in pools}
            idle = {g: max(0, self._budget_groups[g][1] - group_demand[g]) for g in pools}
            cycle, cursors = [], [0] * len(levels)
            for offset in range(0, total, stripe):
                amount = min(stripe, total - offset)
                found = False
                for level, candidates in enumerate(levels):
                    for _ in candidates:
                        pool = candidates[cursors[level]]
                        cursors[level] = (cursors[level] + 1) % len(candidates)
                        group = self.pools[pool].capacity_group
                        fresh = max(0, amount - idle[group])
                        if free[pool] < amount or any(cuts[i] < fresh for i in membership[group]):
                            continue
                        cycle.append(pool)
                        free[pool] -= amount
                        idle[group] = max(0, idle[group] - amount)
                        for i in membership[group]:
                            cuts[i] -= fresh
                        found = True
                        break
                    if found:
                        break
                if not found:
                    break
            counts = Counter(cycle)
            if len(cycle) == (total + stripe - 1) // stripe and len(counts) > 1:
                if mixed or any(pool != ordered[i % len(ordered)] for i, pool in enumerate(cycle)):
                    yield _object(m, 'PlacementPlan', address_space=space, stripe_bytes=stripe,
                                  weights=dict(counts), cycle=cycle, phase=0)

    def _candidates(self, requirement, demands):
        allowed = requirement.allowed_pools or self.pool_order
        if self._pool_members != self._authorized_pools:
            mandated = requirement.placement.weights if requirement.placement is not None else ()
            if any(pool not in self._authorized_pools for pool in itertools.chain(allowed, mandated)):
                raise ValueError(f'placement contains an unavailable pool for {requirement.id}')
            if any(pool not in self._pool_members for pool in mandated):
                return ()
            allowed = tuple(pool for pool in allowed if pool in self._pool_members)
        if requirement.placement is None and requirement.shared_stripe_bytes is None:
            # Order, extent and traffic are exact inputs to scoring. Sharing
            # and export affect mode selection only by their presence here.
            key = (tuple(allowed), requirement.preferred_pools, requirement.bytes, tuple(requirement.consumers),
                   requirement.read_bytes, requirement.write_bytes, requirement.backing,
                   bool(requirement.export_to), requirement.sharing_contract is not None,
                   bool(requirement.independent_mapping))
            cached = self._candidate_rankings.get(key)
            if cached is not None:
                self.query_counts['candidate_ranking_hits'] += 1
                return cached
            ranked = self._rank_candidates(requirement, allowed, demands)
            if len(self._candidate_rankings) < self._MAX_CACHED_CANDIDATE_RANKINGS:
                self._candidate_rankings[key] = ranked
            return ranked
        # Exact user plans can be mutable. Automatic striping can depend on
        # remaining capacity and a caller-supplied cost function.
        return self._rank_candidates(requirement, allowed, demands)

    def _packing_candidates(self, requirement, demands, slabs=(), repair=None):
        singles = self._candidates(requirement, demands)
        # A verified winning single-pool hint needs no tier buckets,
        # stripe inventory, or secondary plans unless actually refused.
        replayed = None
        if repair is not None and singles and repair.preferred(self, requirement, singles[0]):
            replayed = singles[0]
            yield replayed
        tiers = getattr(self.view, 'allocation_tiers', {})
        by_tier = defaultdict(list)
        for candidate in singles:
            by_tier[max((tiers.get(segment.pool, 0) for segment in candidate[1].segments),
                        default=0)].append(candidate)
        can_split = (requirement.allocated and (requirement.bytes >= (1 << 30)
                     or (requirement.independent_mapping and requirement.bytes >= (1 << 20)))
                     and requirement.placement is None
                     and requirement.backing in (None, self.native.BackingMode.shareable_remappable)
                     and requirement.sharing_contract is None and requirement.shared_stripe_bytes is None
                     and not requirement.export_to)
        admitted = defaultdict(list)
        if can_split:
            allowed = {segment.pool for _, resolved, _, _ in singles for segment in resolved.segments}
            mode = self.native.BackingMode.shareable_remappable
            for slab in slabs:
                plan = slab['plan']
                if (slab['backing'] != mode or slab['contract'] is not None or slab['export_to']
                        or len(plan.weights) < 2 or not allowed.issuperset(plan.weights)):
                    continue
                tier = max(tiers.get(pool, 0) for pool in plan.weights)
                admitted[tier].append(plan)
            preferred = 1 << ((requirement.bytes // 8).bit_length() - 1)
            if requirement.bytes >= 1 << 30:
                stripe, compact = min(1 << 30, max(128 << 20, preferred)), 16 << 20
            else:
                stripe, compact = min(16 << 20, preferred), 64 << 10
            geometries = (replace(requirement, shared_stripe_bytes=stripe),
                          replace(requirement, shared_stripe_bytes=compact))
        eligible = []
        seen = set()
        for tier, candidates in sorted(by_tier.items()):
            if self._packing_tier_limit is not None and tier > self._packing_tier_limit:
                break
            if replayed is not None and candidates[0] is replayed:
                yield from itertools.islice(candidates, 1, None)
            else:
                yield from candidates
            if not can_split:
                continue
            eligible.extend(candidates)
            singles_by_pool = {next(iter(plan.weights)): (None, plan, resolved, backing)
                               for plan, resolved, _, backing in eligible if len(plan.weights) == 1}
            subsets = dict.fromkeys(
                tuple(pool for pool in singles_by_pool if pool in domain.members)
                for domain in self.view.graph.domains)
            subsets[tuple(singles_by_pool)] = None
            generated = (plan for pools in subsets if len(pools) > 1 for geometry in geometries
                         for plan in self._shared_stripe_plans(
                             geometry, [singles_by_pool[pool] for pool in pools], demands))
            for plan in itertools.chain(admitted[tier], generated):
                if max(tiers.get(pool, 0) for pool in plan.weights) != tier:
                    continue
                resolved = self._placement(plan, requirement.bytes, mode)
                if resolved.key in seen or len({segment.pool for segment in resolved.segments}) < 2:
                    continue
                seen.add(resolved.key)
                unknown, _ = self._score(requirement, resolved)
                yield plan, resolved, unknown, mode

    def _single_pool_plan(self, pool_id):
        plan = self._single_pool_plans.get(pool_id)
        if plan is None:
            pool = self.pools[pool_id]
            quantum = max([pool.granularity_bytes or 1, *pool.page_sizes_bytes])
            plan = _object(self.native, 'PlacementPlan', address_space=pool.address_space,
                           stripe_bytes=quantum, weights={pool_id: 1}, cycle=[], phase=0)
            self._single_pool_plans[pool_id] = plan
            self._single_pool_patterns[id(plan)] = (plan.address_space, quantum, ((pool_id, 1),), (), 0)
        return plan

    def _rank_candidates(self, requirement, allowed, demands):
        m = self.native
        if any(pool not in self._pool_members for pool in allowed):
            raise ValueError(f'placement contains an unavailable pool for {requirement.id}')
        if requirement.placement is not None:
            mode = self._backing_mode(requirement, requirement.placement)
            resolved = self._placement(requirement.placement, requirement.bytes, mode)
            if any(segment.pool not in allowed for segment in resolved.segments):
                raise ValueError('explicit placement violates allowed pools')
            return ((requirement.placement, resolved, self._score(requirement, resolved)[0], mode),)
        if requirement.shared_stripe_bytes is not None:
            if not requirement.consumers and self.shared_read_cost is None:
                raise ValueError('automatic shared striping requires consumer access costs')
            contract = requirement.sharing_contract
            exports = set(requirement.export_to)
            if (self.participant not in contract.producers or self.participant in exports
                    or not exports <= set(contract.consumers)):
                raise ValueError('automatic shared striping requires producer ownership and consumer export rights')
            if requirement.backing not in (None, m.BackingMode.shareable_remappable):
                raise ValueError('automatic shared striping requires shareable remappable backing')
        candidates = []
        preferences = {pool: index for index, pool in enumerate(requirement.preferred_pools)}
        for order, pool_id in enumerate(allowed):
            plan = self._single_pool_plan(pool_id)
            mode = self._backing_mode(requirement, plan)
            resolved = self._placement(plan, requirement.bytes, mode)
            try:
                unknown, cost = self._score(requirement, resolved)
            except ValueError:
                if requirement.shared_stripe_bytes is not None and self.shared_read_cost is not None:
                    raise
                continue
            preference = preferences.get(pool_id, len(preferences))
            candidates.append((placement_key(unknown, cost, order, preference=preference), plan, resolved, mode))
        if requirement.shared_stripe_bytes is not None:
            singles = sorted(candidates, key=lambda item: item[0])
            for order, plan in enumerate(self._shared_stripe_plans(requirement, singles, demands), len(allowed)):
                mode = self._backing_mode(requirement, plan)
                resolved = self._placement(plan, requirement.bytes, mode)
                if len({segment.pool for segment in resolved.segments}) < 2:
                    continue
                try:
                    unknown, cost = self._score(requirement, resolved)
                except ValueError:
                    if self.shared_read_cost is not None:
                        raise
                    continue
                preference = min(preferences.get(segment.pool, len(preferences)) for segment in resolved.segments)
                candidates.append((placement_key(unknown, cost, order, preference=preference), plan, resolved, mode))
        candidates.sort(key=lambda candidate: candidate[0])
        return tuple((plan, resolved, unknown, mode)
                     for (_, unknown, _, _, _), plan, resolved, mode in candidates)

    def _key(self, requirement, resolved, backing):
        contract = requirement.sharing_contract.id if requirement.sharing_contract is not None else None
        entry = self._resolved_keys.get(id(resolved)) if self.shared_read_cost is None else None
        if entry is None:
            fields = resolved.key, resolved.address_space, resolved.page_bytes
            if self.shared_read_cost is None:
                self._resolved_keys[id(resolved)] = resolved, fields
        else:
            fields = entry[1]
        return (*fields, contract, backing,
                tuple(sorted(requirement.export_to)) if requirement.export_to else (),
                requirement.independent_mapping and requirement.retained)

    def _append(self,slabs,requirement,plan,resolved,unknown,backing,*,prefer_page_alignment=False,
                start_at=None):
        """Trial immutable packing; optional page alignment never changes minima."""
        key=self._key(requirement,resolved,backing)
        previous=slabs.get(key)
        slab=(dict(previous) if previous is not None else
              dict(plan=plan,resolved=resolved,entries=[],placed=[],bytes=0,
                   permanent=self._range_union(),spatial=self._range_union(),
                   backing=backing,
                   export_to=tuple(sorted(requirement.export_to)),contract=requirement.sharing_contract,
                   unknown=unknown,lifetime_index=None,live_bounds=None,gap_frontiers={}))
        q=key[2]
        alignment=max(requirement.alignment,q if requirement.independent_mapping or requirement.export_to else 1)
        preferred=max(q,self.preferred_alignment_bytes or q)
        page_preference=(prefer_page_alignment and requirement.allocated
                         and requirement.bytes>=1<<20 and alignment<preferred)
        if page_preference:
            alignment=max(alignment,preferred)
        single_pool = id(plan) in self._single_pool_patterns
        if not single_pool:
            cycle, weights = plan.cycle, plan.weights
            if len(cycle)>1 or len(weights)>1 or len({segment.pool for segment in resolved.segments})!=1:
                period=plan.stripe_bytes*(len(cycle) if cycle else sum(weights.values()))
                alignment=math.lcm(alignment,period)
        reserved=_align(requirement.bytes,q) if requirement.independent_mapping or requirement.export_to else requirement.bytes
        offset = 0
        if requirement.retained:
            ranges = slab['spatial']
        else:
            # For a fixed first-fit query the result can move only forward
            # while ranges are added. A detached/repacked slab starts afresh.
            frontiers = slab['gap_frontiers']
            frontier_key = (requirement.lifetimes, alignment, reserved)
            offset = frontiers.get(frontier_key, 0) if start_at is None else _align(start_at, alignment)
            live_bounds = slab['live_bounds']
            if live_bounds is None:
                ranges = slab['permanent']
            elif any(begin < live_bounds[1] and end > live_bounds[0]
                     for begin, end in requirement.lifetimes):
                # This query intersects every transient interval. The
                # existing spatial union already contains all conflicts.
                ranges = slab['spatial']
            elif self._native_intervals is not None:
                index = slab['lifetime_index']
                permanent = slab['permanent']
                first_fit = index.first_fit_ranges if self._native_ranges is not None else index.first_fit
                offset = first_fit(requirement.lifetimes,
                    permanent if self._native_ranges is not None else permanent.ranges,
                    offset, min(reserved, (1 << 64) - 1),
                    alignment if alignment < 1 << 64 else 0)
                ranges = None
            else:
                occupied = {pair for pair in slab['permanent'].ranges if pair[1] > offset}
                for begin,end in requirement.lifetimes:
                    _LifetimeIndex.overlaps(slab['lifetime_index'],begin,end,offset,occupied)
                offset = _first_fit(sorted(occupied), offset, reserved, alignment)
                ranges = None
        # A retained buffer conflicts with every earlier VA range. Other
        # buffers conflict with the retained union plus overlapping transients.
        # Pool/cost ordering is unchanged: retention never gets priority over
        # a higher-traffic transient competing for the same scarce memory.
        if ranges is not None:
            if self._native_ranges is None:
                offset = _first_fit(ranges.ranges, offset, reserved, alignment)
            else:
                offset = ranges.first_fit(offset, min(reserved, (1 << 64) - 1),
                    alignment if alignment < 1 << 64 else 0)
        if offset is None:
            offset = 1 << 64
        if page_preference and _align(offset+reserved,q)>=1<<64:
            raise _PlanningCapacityError('page-aligned slab exceeds the uint64 address extent')
        _integer(offset+reserved,'slab extent',positive=True)
        if start_at is None and not requirement.retained and offset and self._MAX_SLAB_GAP_FRONTIERS:
            if frontier_key not in frontiers and len(frontiers) == self._MAX_SLAB_GAP_FRONTIERS:
                del frontiers[next(iter(frontiers))]
            frontiers[frontier_key] = offset
        extent=max(slab['bytes'],_align(offset+reserved,q))
        if single_pool and previous is not None and previous['plan'] is plan and extent == slab['bytes']:
            # The compiler owns this single-pool plan and the copied slab
            # already has the exact placement for its unchanged extent.
            self.query_counts['placement_hits'] += 1
        else:
            slab['bytes']=extent
            slab['placement']=self._placement(plan,extent,slab['backing'])
        slab['_pending']=requirement,offset,reserved
        return slab,key

    def _commit(self, slab):
        requirement,offset,reserved=slab.pop('_pending')
        self._add_packed_range(slab, requirement, offset, reserved)

    def _add_packed_range(self, slab, requirement, offset, reserved):
        if requirement.independent_mapping and not requirement.retained:
            slab['transient_shared_range'] = True
        slab['entries'].append(requirement)
        slab['placed'].append((requirement,offset,reserved))
        slab['spatial'].add(offset,offset+reserved)
        if requirement.retained:
            slab['permanent'].add(offset,offset+reserved)
        else:
            self._extend_live_bounds(slab, requirement.lifetimes)
            if self._native_intervals is not None:
                if slab['lifetime_index'] is None:
                    slab['lifetime_index'] = self._native_intervals()
                slab['lifetime_index'].add(requirement.lifetimes, offset, offset+reserved)
            else:
                for begin,end in requirement.lifetimes:
                    slab['lifetime_index']=_LifetimeIndex.insert(slab['lifetime_index'],
                        _LifetimeIndex(begin,end,offset,reserved))

    @staticmethod
    def _extend_live_bounds(slab, lifetimes):
        latest_begin, earliest_end = lifetimes[-1][0], lifetimes[0][1]
        previous = slab['live_bounds']
        if previous is not None:
            latest_begin = max(latest_begin, previous[0])
            earliest_end = min(earliest_end, previous[1])
        slab['live_bounds'] = latest_begin, earliest_end

    def _demands(self, slabs):
        demands = Counter(), Counter()
        for slab in slabs.values():
            self._charge_slab(demands, slab, 1)
        return demands

    def _charge_slab(self, demands, slab, sign):
        if slab is None:
            return
        placement = slab['placement']
        entry = self._resolved_charges.get(id(placement)) if self.shared_read_cost is None else None
        if entry is None:
            charges = tuple((segment.pool, self._pool_groups[segment.pool], segment.size_bytes)
                            for segment in placement.segments)
            if self.shared_read_cost is None:
                self._resolved_charges[id(placement)] = placement, charges
        else:
            charges = entry[1]
        by_pool, by_group = demands
        for pool, group, size in charges:
            amount = sign * size
            by_pool[pool] += amount
            by_group[group] += amount
            if not by_pool[pool]:
                del by_pool[pool]
            if not by_group[group]:
                del by_group[group]

    def _fits(self, demands):
        by_pool, by_group = demands
        groups,pools=self._budget_groups,self._budget_pools
        trace = self._layout_budget_trace
        for group, count in by_group.items():
            if group not in groups or count > groups[group][0]:
                if trace is not None:
                    trace.reject('group', group, count)
                return False
        for pool, count in by_pool.items():
            if pool not in pools or count > pools[pool]:
                if trace is not None:
                    trace.reject('pool', pool, count)
                return False
        constraint_charges = [] if trace is not None else None
        for index,(members,remaining) in enumerate(self._budget_constraints):
            fresh = sum(max(0, by_group[group] - groups[group][1])
                        for group in members if group in by_group)
            if fresh > remaining:
                if trace is not None:
                    trace.reject('constraint', index, fresh)
                return False
            if constraint_charges is not None:
                constraint_charges.append((index, fresh))
        if trace is not None:
            trace.accept('group', by_group.items())
            trace.accept('pool', by_pool.items())
            trace.accept('constraint', constraint_charges)
        return True

    def _accept_slab(self, demands, previous, candidate, current_fits):
        """Update accepted charges by replacing exactly one slab."""
        if previous is not None and previous['placement'] is candidate['placement']:
            # Successful acceptance already recorded these exact charges in
            # the budget trace. Within this pack the budget cannot change.
            return current_fits or self._fits(demands)
        self._charge_slab(demands, previous, -1)
        self._charge_slab(demands, candidate, 1)
        if self._fits(demands):
            return True
        self._charge_slab(demands, candidate, -1)
        self._charge_slab(demands, previous, 1)
        return False

    def compile(self, requirements: Sequence[BufferRequirement]):
        """Exhaust local packing choices before extending the allocation tier."""
        requirements = tuple(requirements)
        tiers = sorted({self.view.allocation_tiers.get(pool, 0) for pool in self.pool_order}
                       if hasattr(self.view, 'allocation_tiers') else ())
        if self._model_scope_active or len(tiers) <= 1:
            return self._compile_with_alignment(requirements)
        try:
            for tier in tiers:
                self._packing_tier_limit = tier
                try:
                    return self._compile_with_alignment(requirements)
                except _PlanningCapacityError:
                    if tier == tiers[-1]:
                        raise
        finally:
            self._packing_tier_limit = None

    def _compile_with_alignment(self, requirements):
        """Prefer page starts for large buffers, with bounded compact fallback.

        Alignment remains a minimum, not an exact offset/placement guarantee.
        Retry the complete cold layout only for a planning capacity rejection;
        provider, permission and validation failures propagate unchanged.
        """
        try:
            return self._compile_placement(requirements,prefer_page_alignment=True)
        except _PlanningCapacityError:
            if not any(r.allocated and r.bytes>=1<<20 for r in requirements):
                raise  # No eligible preference could have changed this layout.
            previous_counts=self.query_counts.copy()
        # Leave the handler before compiling again: the preferred traceback
        # otherwise retains its full failed layout during compact preparation.
        # Native placement and cost queries use the same immutable view. Only
        # the packing alignment changes; budget and final admission still run.
        reuse_query_facts = self._reuse_query_facts
        self._reuse_query_facts = self._native_queries and self.shared_read_cost is None
        try:
            return self._compile_placement(requirements,prefer_page_alignment=False)
        finally:
            self._reuse_query_facts = reuse_query_facts
            self.query_counts.update(previous_counts)
            self.query_counts['packing_retries']+=1

    def _pack(self, allocated, *, prefer_page_alignment, slabs=None,
              borrowed_keys=None, spill_candidates=None, conflicts=None, repair=None):
        choices = []
        slabs = {} if slabs is None else dict(slabs)
        demands = self._demands(slabs)
        current_fits = False
        spilled = False
        transient_shared = False
        for requirement in allocated:
            candidates = self._packing_candidates(requirement, demands, slabs.values(), repair)
            for index, (plan, resolved, unknown, backing) in enumerate(candidates):
                if index == 0 and spill_candidates is not None:
                    preferred = (resolved, unknown, backing)
                candidate,key = self._append(slabs,requirement,plan,resolved,unknown,backing,
                                             prefer_page_alignment=prefer_page_alignment)
                if (transient_shared and not requirement.retained and requirement.boundary == 'internal'
                        and requirement.backing is None and backing == self.native.BackingMode.private_movable
                        and requirement.sharing_contract is None and not requirement.export_to):
                    mode = self.native.BackingMode.shareable_remappable
                    shared = self._placement(plan, requirement.bytes, mode)
                    shared_key = self._key(requirement, shared, mode)
                    existing = slabs.get(shared_key)
                    if existing is not None and existing.get('transient_shared_range'):
                        alternative, _ = self._append(slabs, requirement, plan, shared, unknown, mode,
                            prefer_page_alignment=prefer_page_alignment)
                        if alternative['bytes'] == existing['bytes']:
                            candidate, key, resolved, backing = alternative, shared_key, shared, mode
                fits=self._accept_slab(demands, slabs.get(key), candidate, current_fits)
                if not fits and prefer_page_alignment and requirement.bytes>=1<<20:
                    # Keep this cost-ordered placement before trying another pool.
                    candidate,key=self._append(slabs,requirement,plan,resolved,unknown,backing)
                    fits=self._accept_slab(demands, slabs.get(key), candidate, current_fits)
                if not fits and conflicts is not None:
                    pools = frozenset(s.pool for s in candidate['placement'].segments)
                    conflicts.setdefault((key, pools), []).append(requirement)
                if fits:
                    current_fits = True
                    if borrowed_keys is not None and key in borrowed_keys:
                        # _append shares mutable indexes until commit. A local
                        # trial may write into a slab outside its neighborhood.
                        candidate = self._copy_slab(candidate)
                        borrowed_keys.remove(key)
                    self._commit(candidate)
                    slabs[key]=candidate
                    transient_shared |= candidate.get('transient_shared_range', False)
                    choices.append((requirement,plan,resolved,unknown))
                    spilled |= index > 0 and not unknown
                    if index and spill_candidates is not None and self._can_move(requirement, unknown):
                        self._remember_spill(spill_candidates, requirement, preferred, resolved, key)
                    break
            else:
                pool_demand, group_demand = demands
                allowed = requirement.allowed_pools or self.pool_order
                candidates_left = []
                for pool in allowed:
                    if pool not in self._budget_pools:
                        continue
                    group = self._pool_groups[pool]
                    group_limit = self._budget_groups.get(group, (0, 0))[0]
                    available = min(self._budget_pools[pool] - pool_demand[pool],
                                    group_limit - group_demand[group])
                    candidates_left.append(f'{pool}={max(0, available)}')
                raise _PlacementExhausted(requirement, pool_headroom=candidates_left)
        return slabs, choices, spilled

    def _fixed_placement(self, request):
        return request.placement is not None or len(request.allowed_pools or self.pool_order) == 1

    def _can_move(self, request, unknown):
        # All other bindings keep both their pools and offsets during a trial.
        return (not unknown and not self._fixed_placement(request)
                and request.boundary == 'internal' and not request.retained
                and request.sharing_contract is None and not request.independent_mapping
                and not request.export_to and request.shared_stripe_bytes is None)

    def _remember_spill(self, candidates, request, preferred, actual, source):
        resolved, unknown, backing = preferred
        if unknown:
            return
        saving = self._score(request, actual)[1] - self._score(request, resolved)[1]
        if saving <= 0:
            return
        target = self._key(request, resolved, backing)
        candidates.append((saving, request, source, target))
        candidates.sort(key=lambda spill: (-spill[0], spill[1].id))
        del candidates[self._MAX_LOCAL_REPACK_TRIALS:]

    def _copy_slab(self, slab, excluded=()):
        copy = dict(slab, entries=[], placed=[], permanent=self._range_union(),
                    spatial=self._range_union(), live_bounds=None, gap_frontiers={})
        removed_intervals = set()
        end = 0
        for request, offset, reserved in slab['placed']:
            if request.id in excluded:
                if not request.retained:
                    removed_intervals.update((begin, finish, offset, offset + reserved)
                                             for begin, finish in request.lifetimes)
                continue
            high = offset + reserved
            copy['entries'].append(request)
            copy['placed'].append((request, offset, reserved))
            copy['spatial'].add(offset, high)
            if request.retained:
                copy['permanent'].add(offset, high)
            else:
                self._extend_live_bounds(copy, request.lifetimes)
            end = max(end, high)
        index = slab['lifetime_index']
        if self._native_intervals is not None:
            copy['lifetime_index'] = None if index is None else index.copy_excluding(list(removed_intervals))
        else:
            copy['lifetime_index'] = _LifetimeIndex.copy_excluding(index, removed_intervals)
        if excluded:
            copy['bytes'] = _align(end, slab['placement'].page_bytes)
            if end:
                copy['placement'] = self._placement(slab['plan'], copy['bytes'], slab['backing'])
        return copy

    @staticmethod
    def _same_live_window(left, right):
        i = j = 0
        while i < len(left) and j < len(right):
            if left[i][0] < right[j][1] and right[j][0] < left[i][1]:
                return True
            if left[i][1] <= right[j][0]:
                i += 1
            else:
                j += 1
        return False

    def _repack_spills(self, requirements, slabs, choices, sharing, spills, *, prefer_page_alignment):
        by_id = {choice[0].id: choice for choice in choices}
        tried = set()
        for _saving, seed, source, target in spills:
            move = [seed]
            for key, direction in ((target, 1), (source, -1)):
                candidates = (
                    request for request in slabs.get(key, {}).get('entries', ())
                    if request.id != seed.id and self._can_move(request, by_id[request.id][3])
                    and self._same_live_window(seed.lifetimes, request.lifetimes))
                # Free cheap blockers in the preferred slab and promote hot
                # neighbors from the fallback slab along with the seed.
                move.extend(heapq.nsmallest(
                    self._LOCAL_REPACK_PER_SLAB, candidates,
                    key=lambda r: (direction * (r.read_bytes + r.write_bytes) / r.bytes, r.id)))
            if len(move) == 1:
                continue
            moved = frozenset(r.id for r in move)
            if moved in tried:
                continue
            tried.add(moved)
            trial = dict(slabs)
            for key in {source, target}.intersection(slabs):
                kept = self._copy_slab(slabs[key], moved)
                if kept['placed']:
                    trial[key] = kept
                else:
                    del trial[key]
            order = sorted(move, key=lambda r: (-self._placement_savings_per_byte(r), r.id))
            self.query_counts['local_repack_attempts'] += 1
            try:
                packed, alternative, _spilled = self._pack(
                    order, prefer_page_alignment=prefer_page_alignment, slabs=trial,
                    borrowed_keys=set(trial).difference((source, target)))
                if not self._estimated_improvement((by_id[r.id] for r in move), alternative):
                    continue
                all_choices = [choice for choice in choices if choice[0].id not in moved]
                result = self._build_program(requirements, packed, all_choices + alternative, sharing)
            except _PlanningCapacityError:
                continue
            self.query_counts['local_repacks_selected'] += 1
            return result
        return None

    def _placement_savings_per_byte(self, request):
        first_two = tuple(itertools.islice(self._candidates(request, (Counter(), Counter())), 2))
        if len(first_two) < 2 or first_two[1][2]:
            return 0.0
        best, fallback = (self._score(request, resolved)[1]
                          for _plan, resolved, _unknown, _backing in first_two)
        return (fallback - best) / request.bytes

    def _estimated_improvement(self, baseline, alternative):
        previous = {request.id: (resolved, unknown) for request, _plan, resolved, unknown in baseline}
        differences = []
        for request, _plan, resolved, unknown in alternative:
            old, old_unknown = previous[request.id]
            if old.key == resolved.key:
                continue
            if old_unknown or unknown:
                return False
            differences.append(self._score(request, old)[1] - self._score(request, resolved)[1])
        improvement = math.fsum(differences)
        return improvement > 0 and not math.isclose(
            improvement, 0.0, abs_tol=math.fsum(map(abs, differences)) * 1e-12)

    def _normalize_requirements(self, requirements):
        if len({r.id for r in requirements}) != len(requirements):
            raise ValueError('buffer identities must be unique')
        sharing = {}
        for requirement in requirements:
            requirement.validate()
            if not self._executable_agents.issuperset(requirement.consumers):
                raise ValueError('buffer consumer is outside the executable resource view')
            contract = requirement.sharing_contract
            if contract is not None:
                identity = _sharing_identity(contract)
                if contract.id in sharing and sharing[contract.id] != identity:
                    raise ValueError('conflicting sharing contract identity')
                sharing[contract.id] = identity
        finish = max((end for requirement in requirements for _begin,end in requirement.lifetimes), default=1)
        normalized = []
        for requirement in requirements:
            lifetimes = ((0, finish),) if requirement.retained else _normal_lifetimes(requirement.lifetimes)
            if requirement.placement_hints:
                if not requirement.allocated:
                    raise ValueError('placement hint cannot move borrowed storage')
                allowed, preferred = select_pools(requirement.allowed_pools or self.pool_order,
                    requirement.placement_hints, all_pools=self.pools,
                    agents=requirement.consumers or self._executable_agents)
                requirement = _replace_requirement(requirement, allowed_pools=allowed,
                    preferred_pools=preferred)
            normalized.append(requirement if lifetimes == requirement.lifetimes else
                              _replace_requirement(requirement, lifetimes=lifetimes))
        return tuple(normalized), sharing

    def _compile_placement(self,requirements,*,prefer_page_alignment):
        self._reset_queries()
        requirements, sharing = self._normalize_requirements(requirements)
        allocated = [r for r in requirements if r.allocated]
        large_graph = len(allocated) > self._MAX_COST_REPACK_BUFFERS
        tiered = large_graph and len(self.pool_order) > 1
        allocated.sort(key=lambda r: _packing_priority(r, time_weighted=tiered))
        ordered = None
        if self._previous is not None and prefer_page_alignment:
            from ._incremental import repair, PriorityRepair
            if tiered:
                prior = self._previous
                if (prior._native is self.native and self.shared_read_cost is None
                        and prior.resource_signature == self._resource_signature()):
                    ordered = PriorityRepair(self, prior, allocated)
            else:
                repaired = repair(self, self._previous, requirements, allocated, sharing,
                                  prefer_page_alignment=prefer_page_alignment)
                if repaired is not None:
                    return repaired
                self.query_counts['expanded_repairs'] += 1
        spills = [] if tiered and self._MAX_LOCAL_REPACK_TRIALS else None
        constraint_width = lambda request: (0 if request.placement is not None
            else len(request.allowed_pools or self.pool_order))
        promoted = []
        for attempt in range(5):
            try:
                if ordered is not None:
                    ordered.replayed.clear()
                    self.query_counts['repair_rounds'] += 1
                slabs, choices, spilled = self._pack(
                    allocated, prefer_page_alignment=prefer_page_alignment, spill_candidates=spills,
                    repair=ordered)
                break
            except _PlacementExhausted as failure:
                if attempt == 4 or all(self._fixed_placement(request) for request in allocated):
                    raise
                # First respect every restricted set, not only singletons. If
                # sets of equal width compete, try the missed request first in
                # its width class before declaring the bounded search exhausted.
                if attempt:
                    promoted.append(failure.requirement.id)
                priorities = {identity: i for i, identity in enumerate(reversed(promoted))}
                order = sorted(allocated, key=lambda request:
                    (constraint_width(request), priorities.get(request.id, len(priorities))))
                if all(a is b for a, b in zip(allocated, order)):
                    if attempt or allocated[0] is failure.requirement:
                        raise
                    missed = failure.requirement.id
                    promoted.append(missed)
                    order = sorted(allocated, key=lambda request:
                        (constraint_width(request), request.id != missed))
                    if all(a is b for a, b in zip(allocated, order)):
                        raise
                allocated = order
            self.query_counts['restricted_repack_attempts'] += 1
            if spills is not None:
                spills.clear()
        if large_graph:
            result = None
            if spills:
                result = self._repack_spills(requirements, slabs, choices, sharing, spills,
                                             prefer_page_alignment=prefer_page_alignment)
            if result is None:
                result = self._build_program(requirements, slabs, choices, sharing)
            return ordered.finish(self.query_counts, result, allocated) if ordered is not None else result
        program = self._build_program(requirements, slabs, choices, sharing)
        if not spilled or any(r.shared_stripe_bytes is not None for r in allocated):
            return program
        # Compare one bounded alternative. Unknown placements stay put and
        # every capacity and mapping check applies to both complete plans.
        cost_order = sorted(allocated, key=lambda r: (not self._fixed_placement(r),
                                                       -self._placement_savings_per_byte(r)))
        if all(a is b for a, b in zip(allocated, cost_order)):
            return program
        self.query_counts['cost_repack_attempts'] += 1
        try:
            slabs, alternative, _spilled = self._pack(cost_order, prefer_page_alignment=prefer_page_alignment)
            if self._estimated_improvement(choices, alternative):
                result = self._build_program(requirements, slabs, alternative, sharing)
                self.query_counts['cost_repacks_selected'] += 1
                return result
        except _PlanningCapacityError:
            pass
        return program

    def _build_program(self, requirements, slabs, choices, sharing):
        m = self.native
        regions, slots, mappings, backings = [], [], [], []
        contracts = {}
        bindings = {}
        initializations = []
        # Separate modes/export rights are distinct roots, even in the same pool.
        roots, root_offsets = {}, Counter()
        prior = self._previous.bindings if self._previous is not None else {}
        for index, slab in enumerate(slabs.values()):
            slot_id = f'slab-{index}'
            resolved = slab['placement']
            base_alignment=max(resolved.page_bytes,
                *(requirement.alignment for requirement in slab['entries']))
            if (self.preferred_alignment_bytes is not None
                    and any(requirement.allocated and requirement.bytes>=1<<20
                            for requirement in slab['entries'])):
                # VA alignment is independent of compact offset fallback and
                # does not round up the slab's physical backing demand.
                base_alignment=max(base_alignment,self.preferred_alignment_bytes)
            regions.append(_object(m, 'VirtualRegion', id=slot_id, address_space=resolved.address_space,
                                   bytes=slab['bytes'], page_bytes=resolved.page_bytes,
                                   base_alignment_bytes=base_alignment))
            contract = slab['contract']
            if contract is not None:
                value = (tuple(contract.participants), tuple(contract.producers), tuple(contract.consumers), contract.protocol)
                if contract.id in contracts and contracts[contract.id][0] != value:
                    raise ValueError('conflicting sharing contract identity')
                contracts[contract.id] = value, contract
            slots.append(_object(m, 'AddressSlot', id=slot_id, region=slot_id, offset_bytes=0,
                                 size_bytes=slab['bytes'], placement=resolved,
                                 sharing_contract=None if contract is None else contract.id))
            capability = (self._mapping_capabilities(
                tuple(dict.fromkeys(segment.pool for segment in resolved.segments)), slab['backing'])
                if hasattr(self.queries, 'mapping_capabilities') else None)
            for segment_index, segment in enumerate(resolved.segments):
                key = segment.pool, str(slab['backing']), slab['export_to'], resolved.page_bytes
                if slab.get('transient_shared_range') or (capability is not None and (
                        not capability.partial_backing_map or not capability.multiple_mappings)):
                    # An imported graph slab must be independently releasable
                    # from model-retained collective publication backing.
                    key += (index, segment_index)
                if key not in roots:
                    root_id = f'root-{len(roots)}'
                    roots[key] = _object(m, 'BackingRequest', id=root_id, owner=self.participant, pool=segment.pool,
                                         bytes=0, page_bytes=resolved.page_bytes, mode=slab['backing'],
                                         export_to=list(slab['export_to']))
                backing = roots[key]
                offset = root_offsets[key]
                mappings.append(_object(m, 'PageMapping', region=slot_id, virtual_offset_bytes=segment.offset_bytes,
                                        backing=backing.id, backing_offset_bytes=offset,
                                        size_bytes=segment.size_bytes,
                                        access=[m.AccessMode.read, m.AccessMode.write]))
                root_offsets[key] += segment.size_bytes
                backing.bytes = root_offsets[key]
            for requirement, offset, _reserved in slab['placed']:
                # Only immutable, address-free rows are shareable. The new
                # placement and the ledger have already established the slot.
                row = prior.get(requirement.id)
                if not (type(row) is BufferBinding and row.buffer == requirement.id
                        and row.slot == slot_id and row.external is None
                        and type(row.view_offset_bytes) is int and row.view_offset_bytes == offset
                        and type(row.size_bytes) is int and row.size_bytes == requirement.bytes
                        and type(row.alignment) is int and row.alignment == requirement.alignment
                        and row.independent_mapping is requirement.independent_mapping
                        and row.placement_key == resolved.key):
                    row = BufferBinding(requirement.id, slot_id, None, offset, requirement.bytes,
                                        requirement.alignment, requirement.independent_mapping, resolved.key)
                bindings[requirement.id] = row
                if requirement.may_redirect:
                    initializations.append(InitializationCopy(requirement.id, requirement.id, requirement.bytes))
        for requirement in requirements:
            if not requirement.allocated:
                bindings[requirement.id] = BufferBinding(requirement.id, None, requirement.id, 0,
                    requirement.bytes, requirement.alignment, requirement.independent_mapping, None)
        recipe = _object(m, 'MemoryRecipe', participant=self.participant, layout_generation=1,
                         sharing_contracts=[value[1] for value in contracts.values()],
                         addresses=_object(m, 'AddressLayout', regions=regions, slots=slots),
                         backings=list(roots.values()), mappings=mappings)
        # Native estimation validates the recipe under the admission lock.
        # Preserve separate validation for third-party query adapters.
        if not self._native_queries:
            self.queries.validate_recipe(self.view, recipe)
        if hasattr(self.queries, 'snapshot'):
            estimate = self.queries.estimate(self.view, recipe, list(self.caches))
            if not estimate.feasible:
                if self._layout_budget_trace is not None:
                    self._layout_budget_trace.estimate(m.recipe_to_toml(recipe), False)
                details = ', '.join(f'{group}: new={count/(1<<30):.6f} GiB'
                    for group,count in sorted(estimate.new_backing_bytes_by_capacity_group.items()))
                shortfalls = tuple((getattr(item.kind, 'name', str(item.kind).rsplit('.', 1)[-1]),
                    item.id, item.requested_bytes, item.available_bytes)
                    for item in getattr(estimate, 'shortfalls', ()))
                limits = '; '.join(f'{kind} {identity}: requested={requested/(1<<30):.6f} GiB, '
                    f'available={available/(1<<30):.6f} GiB'
                    for kind,identity,requested,available in shortfalls)
                raise _PlanningCapacityError('runtime rejected the final physical backing estimate'
                    + (f' ({details})' if details else '') + (f'; limits: {limits}' if limits else ''),
                    shortfalls=shortfalls)
        by_pool, by_group = self._demands(slabs)
        recipe_text = m.recipe_to_toml(recipe)
        if self._layout_budget_trace is not None:
            self._layout_budget_trace.estimate(recipe_text, True)
        return CompiledMemoryProgram(recipe_text, MappingProxyType(bindings), requirements,
            tuple(initializations), MappingProxyType(dict(by_group)), self._resource_signature(), self.budgets.epoch,
            any(choice[3] for choice in choices), m)

    def _resource_signature(self):
        return sha256(json.dumps({
            'pools': [(p.id, p.capacity_group, p.capacity_bytes, p.address_space, p.granularity_bytes,
                       p.page_sizes_bytes) for p in self.view.graph.pools],
            'agents': list(self.view.executable_agents), 'allocatable': list(self.view.allocatable_pools),
            'allocation_tiers': dict(getattr(self.view, 'allocation_tiers', {})),
            'borrow_pools': sorted(getattr(self.view, 'borrow_pools', ())),
            'slots': self.view.execution_slots,
        }, sort_keys=True).encode()).hexdigest()

    def _constraint_layout_key(self):
        # A constraint's fresh charge depends on exactly these group
        # memberships and idle credits. Its limit has its own trace bounds.
        return [[list(members), [self._budget_groups.get(group, (0, 0))[1] for group in members]]
                for members, _ in self._budget_constraints]

    def _layout_budget_matches(self, payload, headroom_slack_bytes, *, groups=None):
        if payload['constraints'] != self._constraint_layout_key():
            return False
        groups = self._budget_groups if groups is None else groups
        for kind, key, minimum, rejected in payload['bounds']:
            if kind == 'group':
                available = groups.get(key, (0, 0))[0]
            elif kind == 'pool':
                available = self._budget_pools.get(key, 0)
            elif kind == 'constraint' and type(key) is int and 0 <= key < len(self._budget_constraints):
                available = self._budget_constraints[key][1]
            else:
                return False
            slack = headroom_slack_bytes if kind in ('group', 'pool') else 0
            if available < minimum:
                return False
            if rejected is not None and available >= rejected + slack:
                pressure = payload.get('pressure', {})
                if not isinstance(pressure, dict):
                    return False
                high = pressure.get(key) if kind == 'group' else None
                if type(high) is not int or high < 0 or available > high + slack:
                    return False
        return True

    def _restore_layout(self, payload, requirements, *, request_encoding=None):
        parsed = request_encoding.setdefault('parsed_recipes', {}) if request_encoding is not None else {}

        def parse(document):
            if document not in parsed:
                parsed[document] = self.native.recipe_from_toml(document)
            return parsed[document]

        document = payload['recipe']
        recipe = parse(document)
        if not self._native_queries:
            self.queries.validate_recipe(self.view, recipe)
        if not self.queries.estimate(self.view, recipe, list(self.caches)).feasible:
            return None
        for other, feasible in payload['estimates']:
            candidate = parse(other)
            if self.queries.estimate(self.view, candidate, list(self.caches)).feasible != feasible:
                return None
        memo = request_encoding.get('normalized') if request_encoding is not None else None
        if (memo is not None and memo[0] is requirements
                and memo[1] == self._executable_agents):
            normalized = memo[2]
        else:
            normalized, _ = self._normalize_requirements(requirements)
            if request_encoding is not None:
                request_encoding['normalized'] = requirements, self._executable_agents, normalized
        bindings = None
        proof = None
        version = payload.get('binding_rows_version')
        if type(version) is not int or version != 2:
            return None
        if request_encoding is not None:
            # Versions and row contents are part of the proof. A different
            # budget variant can retain the recipe and change its bindings.
            proof = (document, version, _layout_json(payload['bindings']))
            saved = request_encoding.get('checked_bindings')
            if saved is not None and saved[0] is normalized and saved[1] == proof:
                bindings = saved[2]
        if bindings is None:
            bindings = self._checked_layout_bindings(payload['bindings'], normalized, recipe)
            if bindings is None:
                return None
            if request_encoding is not None:
                request_encoding['checked_bindings'] = normalized, proof, bindings
        peak = Counter()
        for backing in recipe.backings:
            peak[self._pool_groups[backing.pool]] += backing.bytes
        return CompiledMemoryProgram(document, bindings, normalized, (),
            MappingProxyType(dict(peak)), self._resource_signature(), self.budgets.epoch,
            payload['fallback'], self.native)

    @staticmethod
    def _checked_layout_bindings(rows, normalized, recipe):
        slots = {slot.id: (slot.size_bytes, slot.placement.key) for slot in recipe.addresses.slots}
        pending = {req.id: req for req in normalized}
        bindings = {}
        for row in rows:
            if not isinstance(row, (list, tuple)) or len(row) != 3:
                return None
            identity, slot, offset = row
            req = pending.pop(identity)
            allocated = req.allocated
            # The key attests the requirements. Derive these fields from the
            # current checked inputs instead of storing them in the cache.
            bind = BufferBinding(identity, slot, None if allocated else identity, offset,
                req.bytes, req.alignment, req.independent_mapping, slots[slot][1] if allocated else None)
            if type(bind.view_offset_bytes) is not int:
                return None
            if allocated:
                size, placement_key = slots[bind.slot]
                if (bind.external is not None or bind.view_offset_bytes < 0
                        or bind.view_offset_bytes % req.alignment
                        or bind.view_offset_bytes + req.bytes > size
                        or bind.placement_key != placement_key):
                    return None
            elif bind.slot is not None or bind.external != req.id or bind.view_offset_bytes:
                return None
            bindings[req.id] = bind
        if pending:
            return None
        explicit = [req for req in normalized if req.allocated and req.backing is not None]
        if explicit and not _check_backings(recipe, explicit, bindings):
            return None
        return MappingProxyType(bindings)

    def _layout_bypass(self, requirements, cache):
        if cache is None or not cache.identity:
            return dict(reason='no_identity' if cache is None else 'disabled')
        if not self._native_queries or type(self) is not GraphMemoryCompiler or self.shared_read_cost is not None:
            return dict(reason='custom_policy')
        for req in requirements:
            if type(req) is not BufferRequirement:
                return dict(reason='custom_requirement')
            if req.backing is not None and type(req.backing) is not self.native.BackingMode:
                return dict(reason='backing', requirement=req.id)
            for name in ('placement', 'sharing_contract', 'shared_stripe_bytes'):
                if getattr(req, name) is not None:
                    return dict(reason=name, requirement=req.id)
            if req.export_to or req.may_redirect:
                return dict(reason='export_to' if req.export_to else 'may_redirect', requirement=req.id)
        return None

    def _compile_with_layout_cache(self, requirements, trial, stage, *, request_encoding=None):
        # Unlike per-solve query counters this history survives capacity retries.
        event = dict(stage=stage, outcome='bypass')
        self.layout_events.append(event)
        trial.begin(event)
        cache = trial.store
        bypass = self._layout_bypass(requirements, cache)
        if bypass:
            event.update(bypass)
            return self.compile(requirements)
        quantum = getattr(cache, 'budget_quantum_bytes', 0)
        _integer(quantum, 'cached layout budget quantum')
        identity = (self._LAYOUT_CACHE_VERSION, cache.identity, self.participant,
                    self.preferred_alignment_bytes, self._resource_signature())
        try:
            receipt = request_encoding.get('requirements') if request_encoding is not None else None
            if receipt is not None and receipt[0] is requirements:
                encoded = receipt[1]
            else:
                rows = [_layout_requirement_row(req) for req in requirements]
                encoded = _layout_json(rows)
                if request_encoding is not None and _immutable_layout_rows(rows):
                    request_encoding['requirements'] = requirements, encoded
            # Only the storage-independent request vector can be reused. The
            # stage, resource view and all budget/admission checks stay live.
            digest = sha256(_layout_json(identity)[:-1])
            digest.update(b',')
            digest.update(encoded)
            digest.update(b',' + _layout_json(quantum) + b']' if quantum else b']')
            key = digest.hexdigest()
            event.update(key=key, requests=sha256(encoded).hexdigest(),
                         resources=sha256(_layout_json(identity[-1])).hexdigest(),
                         contract=sha256(_layout_json(identity[1])).hexdigest())
        except (TypeError, ValueError):
            event['reason'] = 'encoding'
            return self.compile(requirements)
        # The same immutable call vector may hit both planning stages. Its
        # validated lifetimes and consumers do not depend on budget changes.
        # Keep live recipe validation and native estimates for each variant.
        if (request_encoding is not None
                and request_encoding.get('requirements', (None,))[0] is not requirements):
            request_encoding = None
        payload = cache.load(key)
        variants = []
        if isinstance(payload, dict):
            entries = payload.get('variants')
            if isinstance(entries, list):
                variants = [item for item in entries[:self._LAYOUT_CACHE_VARIANTS]
                            if isinstance(item, dict) and isinstance(item.get('recipe'), str)
                            and (key, item['recipe']) not in trial.rejected]
        event.update(outcome='miss', reason='budget' if variants else
                     ('rejected' if trial.rejected else 'absent'), variants=len(variants))
        if variants:
            self._reset_queries()
        slack = getattr(cache, 'headroom_slack_bytes', 0)
        _integer(slack, 'cached layout headroom slack')
        rounded = self._budget_groups.copy()
        self._round_layout_budget(rounded, quantum)
        nearby = []
        for entry in variants:
            try:
                entry_quantum = entry.get('budget_quantum_bytes', 0)
                if entry_quantum and entry_quantum != quantum:
                    continue
                groups = rounded if entry_quantum else self._budget_groups
                if self._layout_budget_matches(entry, 0, groups=groups):
                    event['reason'] = 'validation'
                    program = self._restore_layout(entry, requirements, request_encoding=request_encoding)
                    if program is not None:
                        trial.selected = key, entry['recipe']
                        event.update(outcome='hit', reason='exact')
                        self.query_counts['layout_cache_hits'] += 1
                        return program
                elif slack and self._layout_budget_matches(entry, slack, groups=groups):
                    nearby.append(entry)
            except (ValueError, TypeError, KeyError, RuntimeError, OverflowError):
                continue
        # Try all exact variants first. Extra headroom can make a previously
        # rejected placement preferable, so reuse within this band is opt-in.
        for entry in nearby:
            try:
                program = self._restore_layout(entry, requirements, request_encoding=request_encoding)
            except (ValueError, TypeError, KeyError, RuntimeError, OverflowError):
                continue
            if program is not None:
                self.query_counts['layout_cache_hits'] += 1
                trial.selected = key, entry['recipe']
                event.update(outcome='hit', reason='headroom')
                self.query_counts['layout_cache_headroom_hits'] += 1
                return program
        trace = _LayoutBudgetTrace()
        self._layout_budget_trace = trace
        try:
            self._layout_budget_quantum = quantum
            try:
                program = self.compile(requirements)
            except _PlanningCapacityError:
                if not quantum:
                    raise
                # The reserve is a cache policy. A tight fit can still plan
                # against the exact live budget and produce an exact variant.
                quantum = self._layout_budget_quantum = 0
                trace = self._layout_budget_trace = _LayoutBudgetTrace()
                program = self.compile(requirements)
        finally:
            self._layout_budget_quantum = 0
            self._layout_budget_trace = None
        self.query_counts['layout_cache_misses'] += 1
        if trace.stable_estimates:
            entry = dict(recipe=program.dumps(), bounds=trace.bounds(),
                budget_quantum_bytes=quantum,
                constraints=self._constraint_layout_key(), fallback=program.used_conservative_fallback,
                estimates=[[recipe, feasible] for recipe, feasible in trace.estimates.items()
                           if recipe != program.dumps()],
                binding_rows_version=2,
                bindings=[_layout_binding_row(binding) for binding in program.bindings.values()])
            # Keep compatible variants for fluctuating capacity, with a
            # bounded restore and storage cost. The newest one is tried first.
            policy = getattr(self, '_cold_physical_headroom', None)
            if policy is not None:
                # Preserve only the range of a physical rejection. The exception
                # applies to preference (upper) bounds, never to required bytes,
                # pool quotas, current estimates, or actual reservations.
                entry['pressure'] = {name: policy.unadjusted_groups[name][0]
                                     for name in set(policy.empty_reserve_samples) | policy.losses.keys()
                                     if name in policy.unadjusted_groups}
            trial.stage(key, entry, variants, self._LAYOUT_CACHE_VARIANTS)
        return program

    def compile_model(self, programs: Mapping[str, Sequence[BufferRequirement]], calls: Sequence[ProgramCall],
                      *, serialized: bool, scoped_requirements: Sequence[BufferRequirement] = (),
                      resource_rewrites=None):
        """Link explicit call bindings before packing, including retained outputs.

        Serialized is an execution contract, not a guess from list order. A
        repeated serialized call has identical bindings and no interleaved call;
        its strictly internal lifetimes can be folded onto one iteration.
        External ranges cover that entire iteration, including the backedge:
        tail-written outputs cannot alias temporaries before next iteration's
        first read. Provider-retained buffers still cover the whole Program.
        Internal means no accesses escape the call; loop-carried state must be
        external or retained. Changing bindings require explicit calls.
        scoped_requirements have explicit model-global time offsets. A frontend
        may use them only with a real activation/stop contract; local native
        retention alone does not prove that two prepared states may alias.
        """
        if not self._model_scope_active:
            self.layout_events.clear()
        linked = self._link_model(programs, calls, serialized=serialized,
                                  scoped_requirements=scoped_requirements, resource_rewrites=resource_rewrites)
        requirements, bindings, sequence = linked
        return replace(self.compile(requirements), call_bindings=bindings, call_sequence=sequence)

    @staticmethod
    def _link_model(programs, calls, *, serialized, scoped_requirements=(), resource_rewrites=None):
        """Resolve model storage identities and lifetimes before reading placement budgets."""
        domains=call_time_domains(programs,calls,serialized=serialized)
        rewrites = dict(resource_rewrites or {})
        combined={requirement.id:requirement for requirement in scoped_requirements}
        if len(combined)!=len(scoped_requirements):
            raise ValueError('scoped buffer identities must be unique')
        scoped_ids=set(combined)
        call_bindings={}
        unbound = object()
        for call in calls:
            local = tuple(programs[call.program])
            names = {requirement.id for requirement in local}
            if len(names) != len(local):
                raise ValueError('program contains duplicate local buffer identities')
            if not set(call.bindings) <= names:
                raise ValueError('call binding names an unknown local buffer')
            cursor,end=domains[call.id]
            duration=end-cursor
            call_bindings[call.id] = {}
            for requirement in local:
                identity = call.bindings.get(requirement.id, unbound)
                if identity is unbound:
                    identity = f'{call.id}/{requirement.id}'
                if identity in scoped_ids:
                    raise ValueError('scoped buffer collides with a call binding')
                call_bindings[call.id][requirement.id] = identity
                key = (call.id, requirement.id)
                if key in rewrites:
                    requirement = rewrites.pop(key)
                    if requirement is None:
                        continue  # The local identity is an imported alias with no local backing.
                    if requirement.id != key[1]:
                        raise ValueError('resource rewrite changes its local buffer identity')
                if serialized:
                    local_live = (((0,duration),) if call.repeat_count > 1 and requirement.boundary == 'external'
                                  else requirement.lifetimes)
                    if type(local_live) is tuple and len(local_live) == 1:
                        begin,end = local_live[0]
                        lifetimes = ((cursor + begin,cursor + end),)
                    else:
                        lifetimes = tuple((cursor + begin,cursor + end) for begin,end in local_live)
                else:
                    # With no inter-call ordering contract, even different
                    # local phases may execute concurrently in different calls.
                    lifetimes = ((0,1),)
                item = _replace_requirement(requirement, id=identity, lifetimes=lifetimes,
                    read_bytes=requirement.read_bytes*call.repeat_count,
                    write_bytes=requirement.write_bytes*call.repeat_count)
                if identity not in combined:
                    combined[identity] = item
                    continue
                old = combined[identity]
                if old.bytes != item.bytes:
                    raise ValueError('linked storage capacity differs between calls')
                # One local output becomes another call's borrowed input. Keep
                # storage alive across the gap, not just at producer/consumer uses.
                owning = old if old.allocated else item
                if old.allocated and item.allocated and old.boundary == item.boundary == 'internal':
                    raise ValueError('two independent internal buffers cannot silently become one model storage')
                begin = min(a for a, _ in old.lifetimes + item.lifetimes)
                end = max(b for _, b in old.lifetimes + item.lifetimes)
                allowed = (tuple(pool for pool in old.allowed_pools if pool in item.allowed_pools)
                           if old.allowed_pools and item.allowed_pools else old.allowed_pools or item.allowed_pools)
                if old.allowed_pools and item.allowed_pools and not allowed:
                    raise ValueError('linked storage has incompatible pool constraints')
                def pattern(plan):
                    return None if plan is None else (plan.address_space, plan.stripe_bytes,
                        tuple(sorted(plan.weights.items())), tuple(plan.cycle), plan.phase)
                if old.placement is not None and item.placement is not None and pattern(old.placement) != pattern(item.placement):
                    raise ValueError('linked storage has incompatible placement patterns')
                if old.sharing_contract is not None and item.sharing_contract is not None and \
                        _sharing_identity(old.sharing_contract) != _sharing_identity(item.sharing_contract):
                    raise ValueError('linked storage has incompatible sharing contracts')
                if old.backing is not None and item.backing is not None and old.backing != item.backing:
                    raise ValueError('linked storage has incompatible backing modes')
                stripe = old.shared_stripe_bytes or item.shared_stripe_bytes
                if stripe is not None and (not (old.read_only and item.read_only)
                        or any(size not in (None, stripe) for size in
                               (old.shared_stripe_bytes, item.shared_stripe_bytes))):
                    raise ValueError('linked storage has incompatible shared striping contracts')
                combined[identity] = _replace_requirement(owning, lifetimes=((begin, end),),
                    alignment=max(old.alignment, item.alignment), retained=old.retained or item.retained,
                    traffic_assumed=old.traffic_assumed or item.traffic_assumed,
                    allowed_pools=allowed, placement=old.placement or item.placement,
                    placement_hints=tuple(dict.fromkeys(old.placement_hints + item.placement_hints)),
                    preferred_pools=tuple(dict.fromkeys(old.preferred_pools + item.preferred_pools)),
                    sharing_contract=old.sharing_contract or item.sharing_contract,
                    shared_stripe_bytes=stripe,
                    independent_mapping=old.independent_mapping or item.independent_mapping,
                    export_to=tuple(dict.fromkeys(old.export_to + item.export_to)),
                    backing=old.backing if old.backing is not None else item.backing,
                    consumers=tuple(dict.fromkeys(old.consumers + item.consumers)),
                    read_bytes=old.read_bytes + item.read_bytes, write_bytes=old.write_bytes + item.write_bytes)
        if rewrites:
            raise ValueError('resource rewrite names an unknown call buffer')
        bindings = MappingProxyType({key: MappingProxyType(value) for key, value in call_bindings.items()})
        return tuple(combined.values()), bindings, tuple(call.id for call in calls)

    def _compile_linked_model(self, linked, layout_cache, stage, *, request_encoding=None):
        requirements, bindings, sequence = linked
        def propose():
            return self._compile_with_layout_cache(requirements, layout_cache, stage,
                                                   request_encoding=request_encoding)

        def solve():
            # Never buy page size by widening the resource scope or retiring a
            # live program. Retry with the complete grant before doing either.
            from vecops.memory._page_supply import preferences, respect_affinity
            if (not self._native_queries or not any(
                    r.allocated and r.bytes >= 1 << 20 and r.boundary == 'internal'
                    and not r.export_to and not r.independent_mapping
                    and r.backing in (None, self.native.BackingMode.private_movable)
                    for r in requirements)):
                return propose()
            limits = preferences(self.queries, self.view, {p: self._pool_groups[p] for p in self.pool_order})
            limits = respect_affinity(limits, requirements, self._budget_pools)
            if not limits:
                return propose()
            self._page_preferences = limits
            saved = self._budget_pools
            try:
                self._budget_pools = saved | limits
                plan = propose()
                self.layout_events[-1]['page_preferences'] = limits
                return plan
            except _PlanningCapacityError:
                self.layout_events[-1]['page_preference_fallback'] = True
            finally:
                self._page_preferences = {}
                self._budget_pools = saved
            return propose()

        release = self.release_idle
        if release is None:
            program = solve()
        else:
            from ._residency import working_set
            # A feasible spill can hide the very pressure caused by a parked
            # grant. Forecast it before choosing a tier, then recheck the
            # actual proposal, including new roots and multi-pool layouts.
            retired = False
            if self._previous is not None and self._previous.resource_signature == self._resource_signature():
                forecast = working_set(self._previous, requirements)
                if forecast and release(forecast):
                    retired = True
                    self.budgets = self.queries.snapshot(self.view, list(self.caches))
                    self._reset_queries()
            try:
                program = solve()
            except (MemoryError, RuntimeError) as error:
                if not (isinstance(error, MemoryError) or admission_failure(error)):
                    raise
                if not release(None):
                    raise
                program = None
            if retired and self.layout_events:
                self.layout_events[-1]['retired_before_solve'] = True
            if program is None or release(working_set(program)):
                if self.layout_events:
                    self.layout_events[-1]['replan'] = 'release-idle'
                self.budgets = self.queries.snapshot(self.view, list(self.caches))
                self._reset_queries()
                program = solve()
                self.query_counts['idle_replans'] += 1
        return replace(program, call_bindings=bindings, call_sequence=sequence)

    def _placement_reference(self, linked):
        requirements, bindings, _ = linked
        by_buffer = {req.id: req for req in requirements if req.allocated}
        candidates = {}

        def describe(buffer, *, byte_offset=0, size_bytes=None):
            requirement = by_buffer.get(buffer)
            if requirement is None:
                return None
            if buffer not in candidates:
                candidate = next(self._packing_candidates(requirement, self._demands({})), None)
                candidates[buffer] = None if candidate is None else candidate[1]
            placement = candidates[buffer]
            if placement is None:
                return None
            return _placement_subrange(self.native, placement, requirement.bytes, 0, byte_offset, size_bytes)

        return bindings, describe


    def prepare_model(self, programs, calls, *, serialized, preparation_consensus=None,
                      capacity_failure=None, layout_cache=None, **options):
        """Finish model preparation in the narrowest jointly feasible scope.

        Once all participants have exhausted their scopes, `capacity_failure`
        may coordinate the error. It receives the local rejection or None
        when only a peer rejected, and may return an exception to report.
        """
        if capacity_failure is not None and not callable(capacity_failure):
            raise TypeError('capacity_failure must be callable')
        view, budget, pool_order = self.view, self.budgets, self.pool_order
        scopes = allocation_pool_scopes(view, pool_order) or (pool_order,)
        programs = {name: tuple(requirements) for name, requirements in programs.items()}
        calls = tuple(calls)
        scope_index = 0
        self.layout_events.clear()
        self._model_scope_active = True
        try:
            while True:
                pools = scopes[min(scope_index, len(scopes) - 1)]
                if pools != self.pool_order:
                    self.view = (view if pools == pool_order else _object(self.native, 'ResourceView',
                        graph=view.graph, epoch=view.epoch, executable_agents=view.executable_agents,
                        accessible_pools=view.accessible_pools, execution_slots=view.execution_slots,
                        allocatable_pools=list(pools),
                        borrow_pools=[p for p in view.borrow_pools if p in pools],
                        allocation_tiers={p: t for p, t in view.allocation_tiers.items() if p in pools}))
                    self.pool_order = pools
                    self.budgets = self.queries.snapshot(self.view, list(self.caches))
                    self._reset_queries()
                try:
                    return self._prepare_model_in_scope(programs, calls, serialized=serialized,
                        preparation_consensus=preparation_consensus, layout_cache=layout_cache,
                        allocation_round=scope_index, **options)
                except _ModelCapacityRejected as error:
                    exhausted = scope_index + 1 >= len(scopes)
                    if (exhausted if preparation_consensus is None else preparation_consensus(exhausted)):
                        local_error = error.__cause__
                        if capacity_failure is not None:
                            coordinated = capacity_failure(local_error)
                            if coordinated is not None:
                                raise coordinated from local_error
                        if local_error is not None:
                            raise local_error from None
                        raise MemoryError('peer model capacity admission failed') from None
                    scope_index += 1
        finally:
            self._model_scope_active = False
            if self.view is not view:
                self.view, self.budgets, self.pool_order = view, budget, pool_order
                self._reset_queries()

    def _propose_linked(self, linked, previous, trial, attempt, encoding):
        """Retain offsets after resource growth only with a fresh native estimate."""
        if (previous is not None and previous.resource_signature == self._resource_signature()
                and self.queries.estimate(self.view, previous.memory, list(self.caches)).feasible):
            self.layout_events.append(dict(stage=attempt, outcome='hit', reason='growth'))
            trial.event = self.layout_events[-1]
            self.query_counts = Counter(layout_growth_reuses=1)
            return replace(previous, budget_epoch=self.budgets.epoch), True
        return self._compile_linked_model(linked, trial, attempt, request_encoding=encoding), False

    def _prepare_model_in_scope(self, programs, calls, *, serialized, admission_attempts=16,
                      configure_resources=None, probe_resources=None,
                      finalize_resources=None, resource_requirements=None, resource_rewrites=None,
                      configure_capacity_alternative=None,
                      preparation_consensus=None, layout_cache=None, allocation_round=0, **options):
        """Close cold resource capacity, then admit an offset-only model plan.

        ``finalize_resources(prepared)`` inspects proposed placements and may
        provision external resources; True requests a fresh budget and replan.
        Distributed callers supply ``preparation_consensus(local_ok)``: a cold
        all-participant AND with stopped submissions. Planning, resource changes
        and admission outcomes then take the same retry branch on every rank.
        Accepted grants stay held while unsuccessful peers replan against the
        remaining budget. Optional local `configure_resources(prepared)` runs
        before collective resource callbacks. A `probe_resources(prepared)`
        may close a no-growth resource contract, but must never allocate
        backing. When it reports growth on any participant, withdraw grants
        at a barrier before `finalize_resources` provisions the new backing.
        A finalizer without a probe is treated as potentially allocating.
        Growth invalidates all admissions. An unchanged linked model may keep
        its offsets if the native estimate accepts them under the new budget.
        Failure closes local proposals and grants. No graph backing is acquired.

        Program requirements and call bindings describe one input model for the
        entire preparation. Resource callbacks can change placement budgets;
        storage identities and lifetimes are linked once for those retries.
        A resource_requirements callback describes model-scoped buffers before
        the first proposal and again after placement-aware route selection.
        A changed set invalidates the proposal before admission or acquisition.
        The optional resource_rewrites callback replaces local requirements
        by (call, buffer), or drops the backing requirement of an imported alias.
        It preserves the logical binding and the original execution clock.
        On a capacity rejection before admission, configure_capacity_alternative
        can select rewrites using linked bindings and uncommitted placement
        candidates. A candidate describes one buffer's eligible geometry.
        It carries no promise of aggregate capacity or physical residency.

        An optional layout_cache has load(key), save(key, payload), and an
        identity attesting the model and immutable runtime cost contract.
        Only a materialized program publishes its accepted proposal.
        Cached offsets normally require the observed packing decisions to
        still hold. A cache can opt into an extra `headroom_slack_bytes` band
        above a group or pool rejection bound. Exact variants take priority.
        It can also set `budget_quantum_bytes` to round down volatile fresh
        physical headroom when generating and qualifying a layout variant.
        Current native estimates, collective growth and reservation run for
        all restored proposals as for newly packed ones.

        A typed fresh-capacity rejection may leave observed physical sampling
        headroom on a later attempt of this call. Learning requires identical
        accounting/epoch and untruncated pool allowances; idle cache remains
        reusable. A known unaccepted reserve can rebase a rollback epoch only
        when compile, last-reserve and current nonphysical accounting agree.
        The private guard never changes native admission limits and is
        discarded when its related pool/constraint component changes or this
        call exits. Unrelated accounting changes retain proved margins; new
        typed learning still requires the full same-epoch fingerprint. Compiler
        instances retain their existing non-reentrant preparation contract.
        """
        if type(admission_attempts) is not int or not 1 <= admission_attempts <= 64:
            raise ValueError('admission_attempts must be in [1,64]')
        for name,callback in (('configure_resources',configure_resources),
                              ('probe_resources',probe_resources),('finalize_resources',finalize_resources),
                              ('resource_requirements',resource_requirements),
                              ('resource_rewrites',resource_rewrites),
                              ('configure_capacity_alternative',configure_capacity_alternative),
                              ('preparation_consensus',preparation_consensus)):
            if callback is not None and not callable(callback):
                raise TypeError(name+' must be callable')
        if probe_resources is not None and finalize_resources is None:
            raise ValueError('a resource probe requires a growth finalizer')
        if configure_capacity_alternative is not None and resource_rewrites is None:
            raise ValueError('a capacity alternative requires a resource rewrite callback')
        def agree(local):
            result=local if preparation_consensus is None else preparation_consensus(local)
            if type(result) is not bool or (result and not local):
                raise ValueError('preparation_consensus must return an all-participant bool AND')
            return result
        programs = {name: tuple(requirements) for name, requirements in programs.items()}
        calls = tuple(calls)
        options = dict(options)
        scoped = tuple(options.get('scoped_requirements', ()))
        options['scoped_requirements'] = scoped
        resources = ()
        resources_initialized = resource_requirements is None
        rewrites = {}
        retryable = admission_failure
        def available(snapshot):
            return (tuple(sorted((pool.pool, pool.allocatable_bytes) for pool in snapshot.pools)),
                    tuple(sorted((constraint.id, constraint.remaining_bytes) for constraint in snapshot.constraints)))
        _no_policy=object()
        _previous_policy=getattr(self,'_cold_physical_headroom',_no_policy)
        _cold_policy=_ColdPhysicalHeadroom()
        self._cold_physical_headroom=_cold_policy
        prepared=None
        held=False
        restored=False
        linked_model = None
        growth_candidate = None
        trial = LayoutTrial(layout_cache)
        request_encoding = {} if layout_cache is not None else None
        reuse_query_facts = self._reuse_query_facts
        self._reuse_query_facts = False
        can_reuse_queries = (type(self) is GraphMemoryCompiler and self._native_queries
                             and self.shared_read_cost is None)
        alternative_pending = configure_capacity_alternative is not None
        partial_retry = False

        def propose(attempt):
            nonlocal linked_model, growth_candidate, resources, resources_initialized, restored, rewrites
            restored = False
            started = time.thread_time_ns()
            prior = len(self.layout_events)
            metrics = self.native.preparation_metrics_ns if self._native_queries else None
            counters = metrics() if metrics else {}
            try:
                if linked_model is None and resource_rewrites is not None:
                    rewrites = dict(resource_rewrites())
                    options['resource_rewrites'] = rewrites
                if not resources_initialized:
                    resources = tuple(resource_requirements())
                    options['scoped_requirements'] = scoped + resources
                    resources_initialized = True
                if type(self) is GraphMemoryCompiler:
                    if linked_model is None:
                        linked_model = self._link_model(programs, calls, serialized=serialized, **options)
                    previous, growth_candidate = growth_candidate, None
                    program, restored = self._propose_linked(
                        linked_model, previous, trial, attempt, request_encoding)
                else:
                    program = self.compile_model(programs, calls, serialized=serialized, **options)
                restored = restored or (layout_cache is not None and bool(self.query_counts['layout_cache_hits']))
                options_prepare = dict(caches=self.caches)
                if getattr(self, 'reclaim_scratch', False):
                    options_prepare['reclaim_scratch'] = True
                proposed = program.prepare(self.queries, self.view, **options_prepare)
                proposed.allocation_round = allocation_round
                return proposed, None
            except Exception as failure:
                return None, failure
            finally:
                if len(self.layout_events) > prior:
                    if metrics:
                        self.layout_events[-1]['planning_native_ns'] = {
                            name: value - counters[name] for name, value in metrics().items()}
                    for key in ('preserved_ranges', 'updated_in_place', 'repacked_ranges', 'expanded_repairs',
                                'repair_rounds', 'released_ranges', 'deferred_ranges', 'reused_bindings'):
                        if count := self.query_counts.get(key):
                            self.layout_events[-1][key] = count
                    self.layout_events[-1].update(participant=self.participant, allocation_round=allocation_round,
                        planning_cpu_ns=time.thread_time_ns() - started, retry=bool(attempt))
                self._reuse_query_facts = can_reuse_queries

        try:
            for attempt in range(admission_attempts):
                planned_budget=available(self.budgets)
                error=None
                if prepared is None:
                    prepared, error = propose(attempt)
                ready = agree(error is None)
                if not ready and alternative_pending and agree(not held and (error is None or retryable(error))):
                    alternative_pending = False
                    try:
                        if linked_model is None:
                            linked_model = self._link_model(programs, calls, serialized=serialized, **options)
                        reference = (self._placement_reference(linked_model) if prepared is None else
                                     (prepared.program.call_bindings, prepared.describe_planned_placement))
                    except Exception as failure:
                        alternative_error = failure
                    else:
                        alternative_error = None
                    if not agree(alternative_error is None):
                        raise alternative_error or RuntimeError('peer capacity alternative description failed')
                    try:
                        configure_capacity_alternative(self.view, allocation_round, *reference)
                        transformed = dict(resource_rewrites())
                    except Exception as failure:
                        alternative_error = failure
                    if not agree(alternative_error is None):
                        raise alternative_error or RuntimeError('peer capacity alternative configuration failed')
                    if not agree(transformed == rewrites):
                        rewrites = transformed
                        options['resource_rewrites'] = rewrites
                        resources_initialized = resource_requirements is None
                        if prepared is not None:
                            prepared.close()
                        linked_model = None
                        if request_encoding is not None:
                            request_encoding.clear()
                        prepared, error = propose(attempt)
                        ready = agree(error is None)
                if ready:
                    changed=False
                    if configure_resources is not None:
                        try:
                            configure_resources(prepared)
                        except Exception as failure:
                            error=failure
                        if not agree(error is None):
                            raise error if error is not None else RuntimeError('peer cold resource configuration failed')
                    if resource_requirements is not None or resource_rewrites is not None:
                        stable = False
                        try:
                            requested = tuple(resource_requirements()) if resource_requirements is not None else ()
                            transformed = dict(resource_rewrites()) if resource_rewrites is not None else {}
                            stable = requested == resources and transformed == rewrites
                        except Exception as failure:
                            error = failure
                        if not agree(stable):
                            if not agree(error is None):
                                raise error if error is not None else RuntimeError('peer workspace description failed')
                            resources = requested
                            rewrites = transformed
                            alternative_pending = False
                            options['scoped_requirements'] = scoped + resources
                            if resource_rewrites is not None:
                                options['resource_rewrites'] = rewrites
                            prepared.close()
                            prepared = None
                            held = False
                            linked_model = None
                            if request_encoding is not None:
                                request_encoding.clear()
                            agree(True)
                            self.budgets = self.queries.snapshot(self.view,list(self.caches))
                            if attempt+1 == admission_attempts:
                                raise RuntimeError('communication workspace requirements did not stabilize')
                            continue
                    needs_growth=finalize_resources is not None
                    if probe_resources is not None:
                        try:
                            needs_growth=probe_resources(prepared)
                            if type(needs_growth) is not bool:
                                raise TypeError('probe_resources must return bool')
                        except Exception as failure:
                            error=failure
                        if not agree(error is None):
                            raise error if error is not None else RuntimeError('peer cold resource probe failed')
                        needs_growth=not agree(not needs_growth)
                    if needs_growth:
                        # Keep successful grants while peers replan. Once every
                        # proposal is ready, withdraw those grants and synchronize
                        # before a collective finalizer can provision its roots.
                        # The offset plans survive; no rank compiles in this gap.
                        prepared._withdraw_admission()
                        held=False
                        agree(True)
                        try:
                            changed=finalize_resources(prepared)
                            if type(changed) is not bool:
                                raise TypeError('finalize_resources must return bool')
                        except Exception as failure:
                            error=failure
                        try:
                            finalized = agree(error is None)
                        except Exception as consensus_error:
                            # A provider may abort its communicator on failure.
                            # Keep the original mapping/capacity failure visible.
                            if error is not None:
                                raise error from consensus_error
                            raise
                        if not finalized:
                            raise error if error is not None else RuntimeError('peer cold resource finalization failed')
                        changed=not agree(not changed)
                        # A positive probe required synchronized withdrawal.
                        # Even if the provider no longer needs backing, the
                        # proposals' admission budgets must be refreshed.
                        changed=changed or probe_resources is not None
                    if changed:
                        # Keep only the offset plan while capacity changes. The
                        # next attempt still configures resources and admits a
                        # new proposal. Rewrites above always relink and pack.
                        if linked_model is not None and self._native_queries:
                            growth_candidate = prepared.program
                        prepared.close();prepared=None
                        if attempt+1==admission_attempts:
                            raise RuntimeError('external resource capacity did not stabilize before admission')
                        self.budgets=self.queries.snapshot(self.view,list(self.caches))
                        continue
                    if not held:
                        try:
                            counters = self.native.preparation_metrics_ns() if self._native_queries else {}
                            start = time.perf_counter_ns()
                            prepared.admit(planning_snapshot=self.budgets)
                            held=True
                        except Exception as failure:
                            error=failure
                        finally:
                            if trial.event is not None:
                                trial.event['reserve_ns'] = time.perf_counter_ns() - start
                                if counters:
                                    trial.event['reserve_native_ns'] = {name: value - counters[name]
                                        for name, value in self.native.preparation_metrics_ns().items()}
                    if agree(error is None):
                        prepared._layout_publication = trial.accept()
                        return prepared
                trial.reject(error)
                if isinstance(error, _ReservePhysicalCapacityError) and trial.event is not None:
                    _, group, requested, effective_free, _ = error.evidence
                    trial.event.update(group=group, requested_bytes=requested, available_bytes=effective_free)
                # Accepted grants remain visible to unsuccessful peers. Releasing
                # every winner here would let all ranks choose the same scarce
                # pool again even when a jointly feasible spill placement exists.
                if prepared is not None and not held:
                    prepared.close();prepared=None
                if not agree(error is None or retryable(error)):
                    raise error if error is not None else RuntimeError('peer model preparation failed')
                rejected_candidate = not agree(not (restored and error is not None))
                rejected_candidate |= partial_retry
                if rejected_candidate:
                    # Retain only a proved independent grant, for one round.
                    # Every rank participates even if it owns no allocations.
                    keep = separate = False
                    if not attempt and isinstance(layout_cache, CohortLayouts):
                        coupled = bool(layout_cache.transport or resources or rewrites or self.view.borrow_pools)
                        separate = bool(held and coupled and prepared._parts and prepared.addresses.private
                                        and not self.view.borrow_pools)
                        keep = layout_cache.independent_grant(self, error is not None,
                            coupled=coupled, separate=separate)
                        if keep and separate:
                            # Withhold every transport root. The next round
                            # reruns the protocol and fills only missing grants.
                            retained = prepared._retain_private_grants()
                            if trial.event is not None:
                                trial.event['private_grant_bytes'] = retained
                    partial_retry = not agree(not (keep and held))
                    if prepared is not None and not keep:
                        if held and trial.event is not None:
                            trial.event['withdrawn_bytes'] = sum(prepared.program.peak_bytes_by_capacity_group.values())
                        prepared.close()
                        prepared = None
                    held = held and keep
                    if held and trial.event is not None:
                        trial.event['retained_grant'] = True
                    if held and separate:
                        held = False  # partial reservation, not ready for materialization
                    # The affected component withdraws before taking a new snapshot.
                    growth_candidate = None
                    agree(True)
                current=self.queries.snapshot(self.view,list(self.caches))
                headroom_changed=False
                if isinstance(error,_PlanningCapacityError):
                    headroom_changed=self._cold_physical_headroom.observe(error.shortfalls,self.budgets,current)
                elif isinstance(error,_ReservePhysicalCapacityError):
                    headroom_changed=self._cold_physical_headroom.observe_reserve(error,self.budgets,current)
                    if self._cold_physical_headroom.avoid_empty_reserve_sample(error, current):
                        headroom_changed = True
                changed=not agree(available(current)==planned_budget and not headroom_changed
                                  and not rejected_candidate)
                if not changed or attempt+1==admission_attempts:
                    raise _ModelCapacityRejected() from error
                self.budgets=current
        except BaseException:
            if prepared is not None:
                prepared.close()
            raise
        finally:
            self._reuse_query_facts = reuse_query_facts
            if id(getattr(self,'_budget_groups',None)) == getattr(_cold_policy,'adjusted_groups_id',None):
                self._budget_groups=_cold_policy.unadjusted_groups
            if _previous_policy is _no_policy:
                del self._cold_physical_headroom
            else:
                self._cold_physical_headroom=_previous_policy


class _BindingPin:
    __slots__ = ('binding', 'addresses', '__weakref__')

    def __init__(self, binding, addresses=None):
        self.binding = binding
        self.addresses = addresses


class PreparedProgram:
    """Address-only preparation followed by an explicit backing transaction.

    Tensor views can be built before materialization but cannot be read/written
    until materialize succeeds. A tensor Storage pins its VA owner and actual
    physical binding, so escaped aliases do not depend on this Python owner.
    """
    _invocations = itertools.count(1)

    def __init__(self, program, runtime, view, caches=(), reclaim_scratch=False):
        self.allocation_round = 0
        self.program, self.runtime, self.view, self.caches = program, runtime, view, caches
        self.recipe = program.memory
        self._placements={slot.id:slot.placement for slot in self.recipe.addresses.slots}
        from ._residency import AddressSpace, partition
        self._parts = (partition(self.recipe, program._native)
                       if reclaim_scratch and not program.initializations else ())
        self.addresses = (AddressSpace(runtime, view, self._parts, program._native) if self._parts else
                          runtime.prepare_addresses(view, self.recipe.addresses))
        self.backings = self.binding = None
        self._lease = None
        self._layout_publication = None
        self.external = {}
        self._lock = threading.RLock()
        import weakref
        self._views = {}
        self._slot_views = {}
        self._pins = weakref.WeakSet()
        self._derived_bindings=[]
        self._closed = False

    @contextmanager
    def defer_layout_publication(self):
        """Extend the materialization transaction through external bindings."""
        publication, self._layout_publication = self._layout_publication, None
        yield
        if publication is not None and self.binding is not None:
            publication.publish()

    def _withdraw_admission(self):
        """Cancel only a pending grant while retaining the offset plan and VA.

        Used at the compiler's stopped, all-proposal finalization barrier.
        Materialized/externally bound programs must never enter this phase.
        """
        with self._lock:
            if self._closed or self.binding is not None or self.backings is not None:
                raise RuntimeError('only an unmaterialized prepared program can withdraw admission')
            self._lease=None

    def _retain_private_grants(self):
        """Drop coupled credits before retry. No pages have been mapped."""
        with self._lock:
            if (self._closed or self.binding is not None or self._lease is None
                    or not self._parts or not self.addresses.private):
                raise RuntimeError('no separable pending grant')
            self._lease = tuple(lease if i in self.addresses.private else None
                                for i, lease in enumerate(self._lease))
            return sum(b.bytes for i in self.addresses.private for b in self._parts[i].backings)

    def admit(self, *, planning_snapshot=None):
        """Hold pending physical capacity without allocating or mapping pages."""
        with self._lock:
            if self._closed:
                raise RuntimeError('prepared program is closed')
            if self.binding is not None:
                raise RuntimeError('prepared program is already materialized')

            def reserve(recipe):
                return reserve_recipe_latest(self.runtime, self.view, recipe, self.caches,
                                             planning_snapshot=planning_snapshot)

            if self._parts:
                grants = self._lease or (None,) * len(self._parts)
                if any(g is None for g in grants):
                    self._lease = tuple(reserve(r) if g is None else g
                                        for r, g in zip(self._parts, grants, strict=True))
            elif self._lease is None:
                self._lease = reserve(self.recipe)
        return self

    def _park_replica(self):
        """A stopped read-only copy is reconstructible from its checkpoint."""
        with self._lock:
            if self._parts or not self.program.initializations or self._derived_bindings:
                raise RuntimeError('expected a private initialization-only program')
            self.runtime.unbind(self.binding, self.runtime.quiesce(self.binding, []))
            self.backings = self.binding = None
            for pin in self._pins:
                pin.binding = None

    def _park_scratch(self, *, selective=False, incoming=None, group=None):
        with self._lock:
            return bool(self._parts) and self.binding.park(self, selective, incoming, group)

    def _reserve_scratch(self, *, repair=False):
        with self._lock:
            if self._parts:
                self.binding.reserve(self, repair=repair)

    def bound_capacity(self):
        """Upper estimate of backing bytes released by closing a stopped program.

        Count roots once, independent of how many slots map them. Exported
        roots may stay pinned by peers. Only a subsequent grant proves fit.
        """
        with self._lock:
            if self.binding is None:
                return {}
            groups = {pool.id: pool.capacity_group for pool in self.view.graph.pools}
            parts = zip(self.binding.recipes, self.binding.parts, strict=True) if self._parts else (
                (self.recipe, self.binding),)
            amounts = {}
            for recipe, binding in parts:
                if binding is not None:
                    for root in recipe.backings:
                        group = groups[root.pool]
                        amounts[group] = amounts.get(group, 0) + root.bytes
            return amounts

    def _resume_scratch(self):
        with self._lock:
            if self._parts:
                self._reserve_scratch()
                self.binding.resume(self)

    def _initialize_copies(self):
        """Validate the materialized copy batch before launching any byte grid."""
        import torch

        from vecops._byte_transfer import prepare_byte_rows
        from vecops.memory._physical import (
            copy_range_conflict, describe_bound_slots, describe_host_ranges, physical_ranges,
        )

        copies = self.program.initializations
        slots = describe_bound_slots(self.runtime, self.view, self.binding,
                                     f'initialize-{next(self._invocations)}')
        reads, writes, sources = [], [], []
        access = self.program._native.AccessMode
        for copy in copies:
            source = self.external[copy.external]
            if not isinstance(source, torch.Tensor) or source.device.type != 'cpu' or source.layout != torch.strided:
                raise TypeError('state initialization requires an owning strided CPU Tensor')
            storage = source.untyped_storage()
            if not 0 < copy.bytes <= storage.nbytes():
                raise ValueError('state initialization exceeds its source storage')
            sources.append((storage.data_ptr(), copy.bytes, storage))
            target = self.program.bindings[copy.buffer]
            if target.slot not in slots or target.external is not None or copy.bytes > target.size_bytes:
                raise ValueError('state initialization requires an owned destination range')
            writes.extend(physical_ranges(slots[target.slot], target.view_offset_bytes, copy.bytes,
                                         required_access=access.write))

        descriptors = describe_host_ranges(self.runtime, self.view, sources)
        for copy, descriptor in zip(copies, descriptors, strict=True):
            if descriptor is None:
                raise ValueError(f'state initialization source {copy.external!r} lacks a complete host mapping')
            reads.extend(physical_ranges(descriptor, 0, copy.bytes, required_access=access.read))
        conflict = copy_range_conflict(reads, writes)
        if conflict == 'targets':
            raise ValueError('state initialization destinations physically overlap')
        if conflict == 'source':
            raise ValueError('state initialization source and destination physically overlap')

        run_copy = prepare_byte_rows(grain=0)
        for copy, (_, _, storage) in zip(copies, sources, strict=True):
            shape = (1, copy.bytes)
            source = torch.empty(0, dtype=torch.uint8, device='cpu').set_(storage, 0, shape, (copy.bytes, 1))
            run_copy(source, self.tensor(copy.buffer, shape, torch.uint8))

    def materialize(self, *, external=None):
        with self._lock:
            if self._closed:
                raise RuntimeError('prepared program is closed')
            if self.binding is not None:
                raise RuntimeError('prepared program is already materialized')
            inputs = dict(external or {})
            missing = {binding.external for binding in self.program.bindings.values()
                       if binding.external is not None} - inputs.keys()
            missing.update(copy.external for copy in self.program.initializations if copy.external not in inputs)
            if missing:
                raise ValueError(f'missing external memory bindings: {sorted(missing)}')
            self.admit()
            backing = None
            try:
                if self._parts:
                    from ._residency import ScratchBinding
                    backing = binding = ScratchBinding(self.runtime, self.view, self._parts,
                                                       self.addresses, self._lease)
                else:
                    from ._residency import materialize
                    backing, binding = materialize(self.runtime, self.view, self.recipe,
                                                   self.addresses, self._lease)
            except BaseException:
                backing = None
                raise
            finally:
                # An acquisition attempt may consume only part of a lease.
                # Drop any remainder on both success and failure.
                self._lease = None
            self.backings, self.binding, self.external = backing, binding, inputs
            del backing, binding
            for pin in self._pins:
                pin.binding = self.binding
            try:
                if self.program.initializations:
                    self._initialize_copies()
            except BaseException:
                proof = self.runtime.quiesce(self.binding, [])
                self.runtime.unbind(self.binding, proof)
                self.backings = self.binding = None
                for pin in self._pins:
                    pin.binding = None
                self.external = {}
                raise
            if self._layout_publication is not None:
                self._layout_publication.publish()
                self._layout_publication = None
        return self

    def tensor(self, buffer, shape, dtype, strides=None, *, byte_offset=0):
        with self._lock:
            import torch
            if self._closed:
                raise RuntimeError('prepared program is closed')
            binding = self.program.bindings[buffer]
            if binding.external is not None:
                raise ValueError('borrowed external buffers retain their caller-provided tensor views')
            shape = tuple(_integer(value,'tensor extent') for value in shape)
            if any(value < 0 for value in shape):
                raise ValueError('negative tensor extent')
            itemsize = dtype.itemsize
            strides = tuple(strides) if strides is not None else None
            if strides is not None and (len(strides) != len(shape) or any(value < 0 for value in strides)):
                raise ValueError('invalid tensor strides')
            extent = math.prod(shape) if strides is None else (0 if 0 in shape else 1 + sum((d - 1) * s for d, s in zip(shape, strides)))
            if byte_offset < 0 or byte_offset % itemsize or byte_offset + extent * itemsize > binding.size_bytes:
                raise ValueError('tensor view exceeds its logical buffer')
            # One StorageImpl per logical buffer preserves its aliases while allowing
            # distinct buffers to overlap physically at disjoint proven lifetimes.
            if buffer not in self._views:
                slot = binding.slot
                view = self._slot_views.get(slot)
                if view is None:
                    view = memoryview(self.addresses.slot_buffer(slot))
                    import weakref
                    # Each frombuffer StorageImpl retains this same owner.
                    # Pin the binding once per slot until its last alias dies.
                    pin = _BindingPin(self.binding, self.addresses)
                    self._pins.add(pin)
                    weakref.finalize(view, lambda native_owner=pin: None)
                    self._slot_views[slot] = view
                self._views[buffer] = torch.frombuffer(
                    view, dtype=torch.uint8, count=binding.size_bytes, offset=binding.view_offset_bytes)
            canonical = self._views[buffer]
            remainder = binding.size_bytes % itemsize
            raw = canonical.narrow(0, 0, binding.size_bytes - remainder) if remainder else canonical
            if dtype != torch.uint8:
                raw = raw.view(dtype)
            offset = byte_offset // itemsize
            if strides is None:
                return raw.narrow(0, offset, extent).reshape(shape)
            return raw.as_strided(shape, strides, offset)

    def export_backing_range(self, buffer, *, byte_offset=0, size_bytes=None):
        """Export a page-aligned logical range as owned physical slices.

        Tuple entries carry a backing owner, an offset within that backing,
        and a byte count. The owners retain the physical generation until the
        recipient maps or abandons the range, even after this program closes.
        """
        from vecops.memory._physical import copy_range_conflict

        with self._lock:
            if self._closed or self.backings is None:
                raise RuntimeError('export requires a live materialized program')
            binding = self.program.bindings[buffer]
            if not binding.independent_mapping or binding.external is not None:
                raise ValueError('export requires an owned independently mapped buffer')
            byte_offset = _integer(byte_offset, 'export offset')
            size_bytes = (binding.size_bytes - byte_offset if size_bytes is None else
                          _integer(size_bytes, 'export size'))
            if size_bytes < 0 or byte_offset + size_bytes > binding.size_bytes:
                raise ValueError('export exceeds the logical buffer')
            if not size_bytes:
                return ()
            slot = next(slot for slot in self.recipe.addresses.slots if slot.id == binding.slot)
            start = slot.offset_bytes + binding.view_offset_bytes + byte_offset
            cursor, end = start, start + size_bytes
            mappings = sorted((mapping for mapping in self.recipe.mappings
                               if mapping.region == slot.region), key=lambda m: m.virtual_offset_bytes)
            slices = []
            physical = []
            owners = {}
            for mapping in mappings:
                base = mapping.virtual_offset_bytes
                begin, stop = max(base, start), min(end, base + mapping.size_bytes)
                if stop <= begin:
                    continue
                if begin != cursor:
                    raise ValueError('export mappings overlap or leave a gap')
                count = stop - begin
                offset = mapping.backing_offset_bytes + begin - base
                if mapping.backing not in owners:
                    owners[mapping.backing] = self.backings.owned_backing(mapping.backing)
                backing = owners[mapping.backing]
                info = backing.info
                page = max((info.page_bytes, *info.actual_page_sizes_bytes))
                physical_offset = backing.physical_offset + offset
                if (not info.shareable or not info.remappable or len(info.segments) != 1
                        or info.segments[0].offset_bytes != 0 or info.segments[0].size_bytes != info.mapped_bytes
                        or begin % info.page_bytes or physical_offset % page or count % page
                        or offset + count > info.mapped_bytes):
                    raise ValueError('export requires page-aligned, shareable backing slices')
                slices.append((backing, offset, count))
                physical.append((backing.physical_identity, physical_offset, physical_offset + count))
                cursor = stop
            if cursor != end:
                raise ValueError('export exceeds the mapped backing range')
            if copy_range_conflict((), physical):
                raise ValueError('export repeats physical pages')
            return tuple(slices)

    def retain_binding(self, binding):
        """Close derived transport mappings before releasing their roots."""
        with self._lock:
            if self._closed or self.backings is None:
                raise RuntimeError('derived mappings require a materialized program')
            self._derived_bindings.append(binding)

    def placement(self,buffer,*,byte_offset=0,size_bytes=None):
        """Describe an actually materialized logical subrange by offsets/pools.

        This does not sample arbitrary pointers. Use planned_placement to inspect
        a proposal before physical backing; it does not certify resident pages.
        """
        with self._lock:
            if self._closed or self.binding is None:
                raise RuntimeError('placement query requires a live materialized program')
            return self.planned_placement(buffer,byte_offset=byte_offset,size_bytes=size_bytes)

    def planned_placement(self,buffer,*,byte_offset=0,size_bytes=None):
        """Inspect an offset-only placement proposal without backing or admission.

        Returned endpoints describe the recipe, not observed physical residency.
        Cold communication planning may use them before reserving graph capacity.
        Borrowed external storage has no placement certified by this recipe.
        """
        with self._lock:
            if self._closed:
                raise RuntimeError('planned placement query requires a live program')
            binding=self.program.bindings[buffer]
            if binding.slot is None:
                raise ValueError('borrowed external placement is not described by this program')
            return _placement_subrange(self.program._native, self._placements[binding.slot],
                                       binding.size_bytes, binding.view_offset_bytes, byte_offset, size_bytes)

    def describe_planned_placement(self, buffer, **subrange):
        """Describe a planned range, returning None for unmanaged buffers."""
        binding = self.program.bindings.get(buffer)
        if binding is None or binding.slot is None:
            return None
        return self.planned_placement(buffer, **subrange)

    def record_use(self, token):
        with self._lock:
            if self.binding is None:
                raise RuntimeError('program is not materialized')
            self.binding.record_use(token)

    def completed(self, *, succeeded=True):
        with self._lock:
            if self.binding is None:
                raise RuntimeError('program is not materialized')
            m = self.program._native
            stamp = _object(m, 'InvocationStamp', id=f'graph-{next(self._invocations)}',
                            binding_generation=self.binding.generation)
            status = _object(m, 'EventStatus', state=m.EventState.succeeded if succeeded else m.EventState.failed,
                             accesses_stopped=True)
            return self.runtime.events.complete(stamp, status)

    def close(self):
        with self._lock:
            if self._closed:
                return
            while self._derived_bindings:
                self._derived_bindings[-1].close()
                self._derived_bindings.pop()
            self._views.clear()
            self._slot_views.clear()
            if self.binding is not None:
                if self._parts:
                    self.binding.pending.clear()
                    if not self._pins:
                        self.binding.close()
                elif not self._pins:
                    proof = self.runtime.quiesce(self.binding, [])
                    self.runtime.unbind(self.binding, proof)
            self.binding = self.backings = self._lease = None
            self.addresses = None
            self.external = {}
            self._layout_publication = None
            self._closed = True


def _event_weights(graph):
    from vecops.graph import event_execution_weights
    weights=event_execution_weights(graph)
    return {event.index:weights[event.id] for event in graph.events}


def _graph_requirement(identity, storage, reads, writes, role, read_only, retained, pools, agents, owned_outputs):
    return BufferRequirement(identity, storage.bytes, lifetimes=((storage.lifetime_start,
        storage.lifetime_end + 1),), allowed_pools=pools, consumers=agents,
        read_bytes=reads, write_bytes=writes, boundary='external' if role is not None else 'internal',
        external_role=role, ownership='runtime_owned' if role is None or (owned_outputs and role == 'output')
        else 'borrowed', read_only=read_only, retained=retained,
        placement_hints=tuple((tuple(required), tuple(preferred), locality)
            for required, preferred, locality in storage.annotations.get('placement_hints', ())))


def _restore_graph_requirements(graph, rows, *, owned_outputs=False):
    """Rebuild a verified template's logical requirements with current geometry.

    The caller attests the capture and the applied storage rewrites. Only
    properties derived by walking tensor aliases and events are cached here.
    Capacity, lifetimes, and output ownership are taken from the live plan.
    """
    if not isinstance(rows, list):
        return None
    storages = tuple((key, storage) for key, storage in graph.storages.items() if storage.bytes != 0)
    if len(rows) != len(storages):
        return None
    result = []
    for (key, storage), row in zip(storages, rows, strict=True):
        if not isinstance(row, list) or len(row) != 6:
            return None
        identity, reads, writes, role, read_only, retained = row
        if (identity != key or type(reads) is not int or reads < 0
                or type(writes) is not int or writes < 0
                or (role is not None and role not in ('input', 'output', 'state'))
                or (role is None and (storage.external or storage.persistent))
                or (storage.persistent and role != 'state')
                or type(read_only) is not bool or type(retained) is not bool
                or (read_only and writes)):
            return None
        result.append(_graph_requirement(key, storage, reads, writes, role, read_only, retained,
            (), (), owned_outputs))
    graph.validate()
    return tuple(result)


def requirements_from_graph(graph, *, allowed_pools=(), consumers=(), owned_outputs=False):
    """Normalize captured tensors to external/internal storage requirements.

    TensorKind is frontend provenance only. All tensor views of one storage
    share one requirement; operator workspaces can be appended without another
    allocation category. State remains borrowed until an explicit redirect is
    supplied by graph policy.
    """
    graph.validate()
    outputs = set(graph.outputs)
    result = []
    weights=_event_weights(graph)
    traffic=defaultdict(lambda: [0,0])
    # Visit each event once. Per-storage rescans make metadata preparation
    # quadratic in large captured graphs; aliases still count only the maximum
    # logical payload of each access mode within the event.
    for event in graph.events:
        touched=defaultdict(lambda: [0,0])
        for use in event.uses:
            mode=event.payload_access(use)
            if mode not in {'read','write','read_write'}:
                continue
            tensor=graph.tensors[use.tensor_id]
            logical=tensor.metadata.logical_bytes
            size=logical if isinstance(logical,int) else graph.storages[tensor.storage_id].bytes
            amounts=touched[tensor.storage_id]
            if mode in {'read','read_write'}:
                amounts[0]=max(amounts[0],size)
            if mode in {'write','read_write'}:
                amounts[1]=max(amounts[1],size)
        weight=weights[event.index]
        numerator,denominator=weight.numerator,weight.denominator
        # Round once per mode, storage and event with the exact sample weight.
        # Ordinary integer counts need no Fraction multiplication or division.
        for identity,(reads,writes) in touched.items():
            totals=traffic[identity]
            if denominator == 1:
                totals[0]+=reads*numerator
                totals[1]+=writes*numerator
            else:
                totals[0]+=(reads*numerator+denominator-1)//denominator
                totals[1]+=(writes*numerator+denominator-1)//denominator
    pools, agents = tuple(allowed_pools), tuple(consumers)
    for storage_id, storage in graph.storages.items():
        if storage.bytes == 0:
            continue
        escaping, state, retained, read_only = False, storage.persistent, False, True
        for identity in storage.tensors:
            tensor = graph.tensors[identity]
            escaping = escaping or tensor.escapes or identity in outputs
            state = state or _plain_enum(tensor.kind) in ('parameter', 'buffer')
            retained = retained or tensor.annotations.get('retained', False)
            read_only = read_only and tensor.read_only
        external = storage.external or storage.persistent or escaping
        role = ('state' if state else
                'output' if escaping else 'input') if external else None
        read_bytes,write_bytes=traffic.get(storage_id,(0,0))
        result.append(_graph_requirement(storage_id, storage, read_bytes, write_bytes, role, bool(read_only),
            bool(retained), pools, agents, owned_outputs))
    return tuple(result)


def _workspace_descriptors(lease):
    descriptors=tuple(lease.buffer_requirements)
    names=set()
    for descriptor in descriptors:
        name=descriptor['name']
        if not isinstance(name,str) or not name:
            raise ValueError('native workspace identity must be a nonempty string')
        if name in names:
            raise ValueError(f'duplicate native workspace identity: {name}')
        names.add(name)
    return descriptors


def native_workspace_requirements(lease, *, prefix, lifetime=(0, 1), allowed_pools=(), consumers=(),
                                  execution_count=1):
    """Describe native workspaces without constructing their physical storage.

    Replicas share one logical requirement whose stride is provider-defined.
    Without an explicit graph subinterval proof all native local lifetimes are
    conservatively covered by the enclosing call's half-open lifetime.
    ``execution_count`` weights per-call traffic only; storage size, replica
    count and lifetime do not grow with the number of synchronous calls. Pass
    the complete logical count, including any enclosing recurrence, once.
    """
    _integer(execution_count, 'native execution count', positive=True)
    result = []
    for descriptor in _workspace_descriptors(lease):
        size = _integer(descriptor['bytes'], 'workspace bytes')
        replicas = _integer(descriptor['replicas'], 'workspace replicas', positive=True)
        stride = _integer(descriptor['replica_stride'], 'replica stride')
        alignment = _integer(descriptor['alignment'], 'workspace alignment', positive=True)
        if replicas > 1 and (stride < size or stride % alignment):
            raise ValueError('workspace replica stride violates size/alignment')
        if descriptor['domain'] not in {'global', 'worker_local'}:
            raise ValueError('unknown native workspace domain')
        total = (replicas - 1) * stride + size
        traffic = descriptor.get('traffic_bytes', 0)
        if not math.isfinite(traffic) or traffic < 0:
            raise ValueError('invalid native workspace traffic')
        read_bytes = _integer((math.ceil(traffic) if traffic else total) * execution_count,
                              'native workspace read traffic')
        result.append(BufferRequirement(f'{prefix}/{descriptor["name"]}', max(1, total), alignment,
            lifetimes=(tuple(lifetime),), allowed_pools=tuple(allowed_pools), consumers=tuple(consumers),
            read_bytes=read_bytes, retained=descriptor.get('retained',True),
            traffic_assumed=not bool(traffic)))
    return tuple(result)


class ScopedNativeLease:
    """An explicit activation-to-stop lifetime for a prepared native instance.

    Native ``retained`` means state survives calls while its instance is active.
    This adapter may lower it to a bounded Program range only because activate
    delays construction/initialization, and suspend destroys the state before
    another range reuses its pages. Callers must order both lifecycle operations
    around every use; a mere list of observed call times is insufficient.
    """
    def __init__(self,lease,*,prefix,lifetime,allowed_pools=(),consumers=(),execution_count=1):
        begin,end=lifetime
        _integer(begin,'activation begin')
        _integer(end,'activation end',positive=True)
        if begin>=end:
            raise ValueError('native activation lifetime must be nonempty')
        if not hasattr(lease,'suspend_buffers'):
            raise ValueError('scoped native lease requires an explicit stop operation')
        _integer(execution_count, 'native execution count', positive=True)
        self.lease,self.prefix,self.lifetime=lease,prefix,(begin,end)
        self.allowed_pools,self.consumers=tuple(allowed_pools),tuple(consumers)
        self.execution_count=execution_count
        self.active=False

    def requirements(self):
        return tuple(replace(requirement,retained=False) for requirement in native_workspace_requirements(
            self.lease,prefix=self.prefix,lifetime=self.lifetime,
            allowed_pools=self.allowed_pools,consumers=self.consumers,
            execution_count=self.execution_count))

    def activate(self,prepared):
        if self.active:
            return
        activate_native_buffers(self.lease,prepared,prefix=self.prefix)
        self.active=True

    def suspend(self):
        if self.active:
            self.lease.suspend_buffers()
            self.active=False


def activate_native_buffers(lease,prepared,*,prefix,bindings=None):
    """Activate under the same lock as materialization and explicit close."""
    with prepared._lock:
        return _activate_native_buffers_locked(lease,prepared,prefix=prefix,bindings=bindings)


def _activate_native_buffers_locked(lease, prepared, *, prefix, bindings=None):
    """Activate a described kernel with compiler-chosen root ownership."""
    if prepared.binding is None:
        raise RuntimeError('materialize the program before activating native buffers')
    names = bindings or {}
    mapping = {}
    for descriptor in _workspace_descriptors(lease):
        name = descriptor['name']
        identity = names.get(name, f'{prefix}/{name}')
        binding = prepared.program.bindings[identity]
        if binding.slot is None:
            raise ValueError('native workspace must have runtime-owned storage')
        address = prepared.addresses.slot(binding.slot).value + binding.view_offset_bytes
        total = (descriptor['replicas'] - 1) * descriptor['replica_stride'] + descriptor['bytes']
        if total > binding.size_bytes or address % descriptor['alignment']:
            raise ValueError('native workspace binding violates its descriptor')
        mapping[name] = dict(address=address, bytes=total, replica_stride=descriptor['replica_stride'])
    pin = _BindingPin(prepared.binding, prepared.addresses)
    prepared._pins.add(pin)
    lease.activate_buffers(mapping, pin)
    return lease


def framework_budget_recipe(requirements,pool,*,participant,native_module=None):
    """Create a backing-only pending-budget recipe, never physical placement.

    The caller selects the pool whose capacity is reserved for framework malloc.
    Real OS pages may differ. Keeping this lease while OS free samples already
    include those mallocs deliberately yields a conservative double reservation.
    """
    m=native_module or importlib.import_module('vecops.memory').native
    if not getattr(pool,'id',None) or not pool.page_sizes_bytes:
        raise ValueError('framework budget requires an explicit concrete MemoryPool')
    requirements=tuple(requirements)
    finish=max((end for req in requirements for _begin,end in req.lifetimes),default=1)
    storages={}
    for requirement in requirements:
        requirement.validate()
        begin=0 if requirement.retained else min(begin for begin,_end in requirement.lifetimes)
        end=finish if requirement.retained else max(end for _begin,end in requirement.lifetimes)
        if requirement.id in storages:
            size,old_begin,old_end=storages[requirement.id]
            if size!=requirement.bytes:
                raise ValueError(f'linked framework storage {requirement.id} changes capacity: '
                                 f'{size} versus {requirement.bytes} bytes')
            begin,end=min(begin,old_begin),max(end,old_end)
        storages[requirement.id]=(requirement.bytes,begin,end)
    changes=Counter()
    for size,begin,end in storages.values():
        changes[begin]+=size
        changes[end]-=size
    current=peak=0
    for event in sorted(changes):
        current+=changes[event]
        peak=max(peak,current)
    backings=[]
    if peak:
        quantum=max([pool.granularity_bytes or 1,*pool.page_sizes_bytes])
        backings=[_object(m,'BackingRequest',id='framework-budget',owner=participant,pool=pool.id,
            bytes=_align(peak,quantum),page_bytes=quantum,mode=m.BackingMode.private_memory,export_to=[])]
    return _object(m,'MemoryRecipe',participant=participant,layout_generation=1,backings=backings,
                   addresses=_object(m,'AddressLayout',regions=[],slots=[]),mappings=[])
