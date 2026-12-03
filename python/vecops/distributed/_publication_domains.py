# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Collective eligibility checks for producer-owned page publication."""

from ._publication import _context, _exchange


def readonly_domain_page_bytes(preferred_pool, *, group=None, eligible=True):
    """Common page quantum if one configured domain can serve all readers."""
    from vecops.distributed import backend
    if not backend(group).is_local:
        return None
    _, planner, runtime = _context(group)
    with planner.lock:
        ordinal = planner.next_ordinal()
        view = runtime.view()

        def local():
            if not eligible:
                return None
            if not preferred_pool:
                raise ValueError('missing preferred pool for shared publication')
            arena = runtime.configured_pool(preferred_pool)
            if arena is None:
                raise ValueError('preferred publication pool has no configured arena')
            return dict(domain=arena.native.domain, access=view.accessible_pools,
                        candidates=arena.allocation_pools(preferred_pool=preferred_pool),
                        page=arena.page_bytes)

        rows = _exchange(planner, f'vecops/readonly/{ordinal}/domain/', local)
        if any(row is None for row in rows):
            return None
        common = set.intersection(*(set(row['access']) for row in rows))
        if len({row['domain'] for row in rows}) == 1 and all(
                set(row['candidates']).issubset(common) for row in rows):
            return max(row['page'] for row in rows)
        return None
