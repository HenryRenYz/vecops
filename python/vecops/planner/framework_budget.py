# SPDX-FileCopyrightText: 2026 HenryRenYz and af3-torchneo contributors
# SPDX-License-Identifier: MIT
"""Conservative logical-byte upper bounds for two proved phase timelines.

The interval calculator creates no resources, addresses or physical placement.
Incomplete clock/sequence evidence returns None so callers retain the old sum.
"""
from collections import Counter


def _natural(value, name):
    if type(value) is not int or not 0 <= value < 1 << 64:
        raise ValueError(name + ' must be an exact uint64')
    return value


def _interval(begin, end):
    begin = _natural(begin, 'begin')
    end = _natural(end, 'end')
    if begin >= end:
        raise ValueError('nonempty half-open lifetime required')
    return begin, end


def _peak(intervals):
    changes = Counter()
    for size, begin, end in intervals:
        changes[begin] += size
        changes[end] -= size
    current = peak = 0
    for tick in sorted(changes):
        current += changes[tick]
        peak = max(peak, current)
    return peak


def _envelopes(rows, *, finish):
    """Same-ID min(begin)/max(end) and retained semantics of the old recipe."""
    merged = {}
    for row in rows:
        begin = 0 if row['retained'] else min(a for a, _ in row['lifetimes'])
        end = finish if row['retained'] else max(b for _, b in row['lifetimes'])
        old = merged.get(row['id'])
        if old is not None:
            if old[0] != row['bytes']:
                raise ValueError('same captured id changes capacity: ' + row['id'])
            begin, end = min(begin, old[1]), max(end, old[2])
        merged[row['id']] = (row['bytes'], begin, end)
    return merged


def phase_budget_bound(captured_rows, observer_export, windows, *, observer_end,
                       partition_complete=False, captured_sequence_verified=False):
    """Return safe logical-byte bounds, or None when phase proof is incomplete.

    captured_rows are the ACTUAL framework_budget_recipe input primitives:
    id, bytes, lifetimes, retained, external_role, plus phase. phase is an opaque
    nonempty string, None (unknown, carried globally), or a sequence of opaque
    labels (multiple labels, carried globally). No output/ownership is filtered.

    windows is a complete contiguous partition [0, observer_end), containing
    {begin, end, phase}; phase=None explicitly represents unscoped gaps. Each
    named phase has exactly one window. The caller must prove that every
    captured call assigned a single phase executes wholly in that phase, and
    that the observer windows cover the same whole model execution in order.
    These proof flags are not inferred from equal names, sizes or shapes.

    Retained requirements keep the old begin=0/end=model-finish rule. Same IDs
    spanning phases or with any unknown phase are charged once in every window.
    Two clocks remain independent WITHIN each phase: their peaks are still
    summed there. Observer intervals are clipped to each real window, not
    shortened to a phase by a label. The legacy global sum is independently
    reconstructed; min of the two valid bounds remains a valid bound.

    Values are unrounded logical bytes. Backend/pool page quantization and
    shared/native accounting are deliberately outside this calculator.
    """
    if partition_complete is not True or captured_sequence_verified is not True:
        return None
    if observer_end is None:
        return None
    observer_end = _natural(observer_end, 'observer_end')
    if not observer_end:
        return None
    windows = tuple(windows)
    phase_names = set()
    normalized_windows = []
    cursor = 0
    for window in windows:
        if not isinstance(window, dict) or not {'begin', 'end', 'phase'} <= window.keys():
            return None
        begin, end = _interval(window['begin'], window['end'])
        phase = window['phase']
        if phase is not None and (not isinstance(phase, str) or not phase):
            raise ValueError('phase labels must be opaque nonempty strings or None')
        if begin != cursor or end > observer_end or (phase is not None and phase in phase_names):
            return None
        if phase is not None:
            phase_names.add(phase)
        normalized_windows.append(dict(begin=begin, end=end, phase=phase))
        cursor = end
    if cursor != observer_end:
        return None
    rows = []
    identities = {}
    for source in captured_rows:
        if not isinstance(source['id'], str) or not source['id']:
            raise ValueError('explicit captured allocation id required')
        size = _natural(source['bytes'], 'bytes')
        if type(source['retained']) is not bool:
            raise ValueError('retained must be bool')
        spans = tuple(_interval(a, b) for a, b in source['lifetimes'])
        if not spans:
            raise ValueError('captured lifetimes are missing')
        value = source.get('phase')
        labels = (value,) if isinstance(value, str) else tuple(value) if isinstance(value, (list, tuple)) else ()
        if value is not None and not isinstance(value, (str, list, tuple)):
            raise ValueError('invalid phase label(s)')
        if any(not isinstance(label, str) or not label for label in labels):
            raise ValueError('invalid phase label(s)')
        if any(label not in phase_names for label in labels):
            return None
        row = dict(id=source['id'], bytes=size, lifetimes=spans,
                   retained=source['retained'], external_role=source.get('external_role'))
        rows.append(row)
        record = identities.setdefault(row['id'], dict(bytes=size, phases=set(), carry=False, rows=[]))
        if record['bytes'] != size:
            raise ValueError('same captured id changes capacity: ' + row['id'])
        record['phases'].update(labels)
        record['carry'] |= row['retained'] or not labels or len(set(labels)) != 1
        record['rows'].append(row)
    if (not isinstance(observer_export, dict) or observer_export.get('version') != 2
            or not isinstance(observer_export.get('records'), (list, tuple))):
        return None
    uncaptured = []
    for row in observer_export['records']:
        size = _natural(row['bytes'], 'observer bytes')
        begin, end = _interval(row['begin'], row['end'])
        if end > observer_end:
            return None
        uncaptured.append((size, begin, end))
    finish = max((end for row in rows for _, end in row['lifetimes']), default=1)
    legacy_captured = _peak(_envelopes(rows, finish=finish).values())
    legacy_uncaptured = _peak(uncaptured)
    legacy_sum = legacy_captured + legacy_uncaptured
    carry = {}
    local = {phase: [] for phase in phase_names}
    for identity, record in identities.items():
        if record['carry'] or len(record['phases']) != 1:
            carry[identity] = record['bytes']
        else:
            local[next(iter(record['phases']))].extend(record['rows'])
    carry_bytes = sum(carry.values())
    local_peaks = {phase: _peak(_envelopes(items, finish=finish).values())
                   for phase, items in local.items()}
    combined_windows = []
    for window in normalized_windows:
        begin, end = window['begin'], window['end']
        clipped = [(size, max(a, begin), min(b, end)) for size, a, b in uncaptured
                   if max(a, begin) < min(b, end)]
        c_peak = carry_bytes + local_peaks.get(window['phase'], 0)
        u_peak = _peak(clipped)
        combined_windows.append(window | dict(captured_upper_bytes=c_peak,
            uncaptured_peak_bytes=u_peak,combined_upper_bytes=c_peak + u_peak))
    phase_upper = max((w['combined_upper_bytes'] for w in combined_windows), default=0)
    return dict(schema='common-phase-budget-bound/1',
        legacy_captured_peak_bytes=legacy_captured,
        legacy_uncaptured_peak_bytes=legacy_uncaptured,
        legacy_sum_bytes=legacy_sum,phase_upper_bound_bytes=phase_upper,
        upper_bound_bytes=min(legacy_sum, phase_upper),
        globally_carried_captured_ids=sorted(carry),globally_carried_captured_bytes=carry_bytes,
        windows=combined_windows,units='unrounded logical bytes',
        allocation_identity_policy='exact captured id only; no cross-clock deduplication')


def framework_phase_recipe(requirements, phases, observer, phase_order, pool, *, participant):
    """Build a single malloc budget only with complete paired phase evidence.

    The frontend owns alignment of the two clocks. The resource compiler still
    sees ordinary BufferRequirements and a MemoryRecipe, never model phases.
    Missing clocks return None and preserve the caller's independent peak sum.
    """
    from .compiler import BufferRequirement, framework_budget_recipe
    timeline = getattr(observer, 'phase_timeline', lambda: None)()
    if timeline is None or not phase_order:
        return None
    windows = timeline['windows']
    if tuple(row['phase'] for row in windows if row['phase'] is not None) != tuple(phase_order):
        return None
    if len(requirements) != len(phases):
        raise ValueError('captured phase membership differs from requirements')
    captured = [dict(id=req.id, bytes=req.bytes, lifetimes=req.lifetimes,
                     retained=req.retained, external_role=req.external_role, phase=phase)
                for req, phase in zip(requirements, phases)]
    value = phase_budget_bound(captured, observer.export(), windows,
        observer_end=timeline['end'], partition_complete=True,
        captured_sequence_verified=True)
    if value is None:
        return None
    bound = value['upper_bound_bytes']
    rows = (BufferRequirement('joint-framework-budget', bound, lifetimes=((0, 1),)),) if bound else ()
    # Pool quantization is applied once, using the same public recipe builder.
    recipe = framework_budget_recipe(rows, pool, participant=participant)
    return recipe, value
