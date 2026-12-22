# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""One stopped model preparation. A layout proposal carries no resource authority."""
from dataclasses import dataclass


@dataclass
class LayoutPublication:
    store: object
    key: str
    payload: dict

    def publish(self):
        self.store.save(self.key, self.payload)


class LayoutTrial:
    """Scope a cache write to the winning proposal, not to a solver iteration."""

    def __init__(self, store):
        self.store = store
        self.pending = None
        self.rejected = set()
        self.selected = None
        self.event = None

    def begin(self, event):
        self.pending = self.selected = None
        self.event = event
        if isinstance(self.store, CohortLayouts):
            self.store.pending = None

    def reject(self, error):
        if self.event is None:
            return
        if error is None:
            self.event['admission'] = 'withdrawn'
            return
        self.event.update(admission='rejected', rejection=str(error))
        if self.selected is not None:
            self.rejected.add(self.selected)

    def stage(self, key, entry, variants, limit):
        # A failed cached plan must not stay ahead of the plan that replaces it.
        retained = [item for item in variants if item != entry and
                    (key, item.get('recipe')) not in self.rejected]
        self.pending = LayoutPublication(self.store, key, dict(variants=[entry, *retained[:limit-1]]))

    def accept(self):
        if self.event is not None:
            self.event['admission'] = 'accepted'
        return self.pending


class CohortLayouts:
    """Only publish the ordered digest vector after every local shard exists.

    Index replicas may live on different filesystems. A torn index update, a
    concurrent writer or a lost shard invalidates the *whole* read. No control
    traffic occurs in load/save, whose call counts may differ across ranks.
    """

    def __init__(self, store, control, index):
        self.store = store
        self.identity = store.identity
        self.budget_quantum_bytes = store.budget_quantum_bytes
        self.headroom_slack_bytes = store.headroom_slack_bytes
        self.control = control
        self.transport = True
        self.index = index
        self.shard = self.payload = self.pending = self.previous = None

    @classmethod
    def open(cls, store, control, participant):
        from hashlib import sha256
        import json

        local = [store.identity, participant] if store is not None and store.identity else None
        members = control.gather('layout-members', local)
        if None in members:
            return None
        key = 'layout-' + sha256(json.dumps(members, sort_keys=True).encode()).hexdigest()
        result = cls(store, control, key)
        index = store.load(key)
        try:
            if isinstance(index, list) and len(index) == len(members):
                name, shard = index[control.rank]
                if isinstance(name, str) and isinstance(shard, str) and shard.startswith(name + '-'):
                    payload = store.load(shard)
                    if isinstance(payload, dict) and store.loaded_entry == (shard, shard[len(name)+1:]):
                        result.previous = index
                        result.shard, result.payload = [name, shard], payload
        except (ValueError, TypeError, KeyError, IndexError):
            pass
        receipts = control.gather('layout-shards', result.shard)
        if not control.agree('layout-index', None not in receipts and receipts == result.previous):
            result.previous = result.shard = result.payload = None
        return result

    def load(self, key):
        self.pending = None
        if self.shard is not None and self.shard[0] == key:
            self.pending = self.shard
            return self.payload
        return None

    def save(self, key, payload):
        shard = self.store.save(key, payload, content_addressed=True)
        self.pending = [key, shard] if shard else None

    def commit(self):
        shards = self.control.gather('layout-commit', self.pending)
        if None not in shards and shards != self.previous:
            self.store.save(self.index, shards)

    def independent_grant(self, compiler, failed, *, coupled, separate=False):
        """Intersect the complete allocation domains, including shared quotas."""
        groups = {compiler.pools[pool].capacity_group for pool in compiler.pool_order}
        # A pool may reference a quota omitted from its group's row. Keep
        # the quota ID as an edge even if a peer sees only a partial view.
        constraints = {c.id: set(c.capacity_groups) for c in compiler.budgets.constraints}
        for pool in compiler.budgets.pools:
            for key in pool.shared_constraints:
                constraints.setdefault(key, set()).add(pool.capacity_group)
        closed = False
        while not closed:
            size = len(groups)
            for members in constraints.values():
                if groups & members:
                    groups.update(members)
            closed = len(groups) == size
        scope = ['group:' + g for g in sorted(groups)]
        scope.extend('quota:' + key for key, members in constraints.items() if groups & members)
        records = self.control.gather('layout-conflicts', [failed, (self.transport or coupled) and not separate, scope])
        return _unaffected(records, self.control.rank)


def _unaffected(records, rank):
    if not any(failed for failed, _, _ in records):
        return False
    # Withdraw every coupled grant, even if another component failed.
    # A disconnected, fully private grant cannot block those participants.
    affected = {i for i, (failed, coupled, _) in enumerate(records) if failed or coupled}
    while True:
        denied = {group for i in affected for group in records[i][2]}
        overlap = {i for i, (_, _, groups) in enumerate(records) if denied.intersection(groups)}
        if overlap <= affected:
            return rank not in affected
        affected.update(overlap)
