# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Graph requirements and cold bindings for collective staging."""

from collections import defaultdict
from bisect import bisect_left
import json
from time import perf_counter

from vecops._build_session import current_build_session

from vecops.memory import native
from vecops.planner import BufferRequirement
from vecops.planner.compiler import call_time_domains


def export_range(program, buffer, **subrange):
    """Borrow the backend-neutral slices for the native communication binding."""
    return tuple((native._export_shared_backing(backing), offset, count)
                 for backing, offset, count in program.export_backing_range(buffer, **subrange))


class ProviderStages:
    """A fixed order for one preparation batch's live communication groups."""

    def __init__(self, entries, cohort, *, include_idle=False):
        if cohort is None:
            self.preparation = None
            self.groups = tuple(item for _, item, _ in entries)
            return
        from . import broadcast_metadata
        from vecops.graph._preparation import GraphPreparation
        import torch.distributed as dist

        preparation = GraphPreparation(cohort, 'graph-resource-preparation')
        local, error = {}, None
        try:
            for group, item, signature in entries:
                if group is None:
                    raise ValueError('communication provider has no live preparation group')
                members = tuple(dist.get_process_group_ranks(group))
                name = dist.distributed_c10d._get_process_group_name(group)
                key = members, name
                if key in local or not set(members) <= preparation.members:
                    raise ValueError('duplicate communication provider or provider outside its preparation cohort')
                local[key] = json.dumps(signature, sort_keys=True, separators=(',', ':'), allow_nan=False), item
        except BaseException as failure:
            error = failure
        with preparation.phase('provider-descriptors'):
            if error is not None:
                raise error
        started = perf_counter()
        schedule = {}
        rank, size = dist.get_rank(cohort), dist.get_world_size(cohort)
        ranks = dist.get_process_group_ranks(cohort)
        entries = [[list(members), name, signature] for (members, name), (signature, _) in local.items()]
        for source in range(size):
            records = broadcast_metadata(entries if source == rank else None, src=source, group=cohort)
            for members, name, signature in records:
                selector = tuple(members), name
                schedule.setdefault(selector, {})[ranks[source]] = signature
        for (members, _), records in schedule.items():
            if (not records.keys() <= set(members) or (not include_idle and set(members) != records.keys())
                    or len(set(records.values())) != 1):
                raise ValueError(f'preparation cohort disagrees on communication sites for ranks {members}')
        if include_idle:
            with preparation.phase('provider-membership'):
                for key in schedule:
                    members, name = key
                    if key not in local and ranks[rank] in members:
                        group = dist.distributed_c10d._resolve_process_group(name)
                        if tuple(dist.get_process_group_ranks(group)) != members:
                            raise ValueError(f'communication provider {name} belongs to a different membership')
                        local[key] = None, group
        self.preparation = preparation
        self.groups = tuple(sorted(schedule))
        self.local = {group: item for group, (_, item) in local.items()}
        if session := current_build_session():
            session.record_timing('graph-transport-cohort-discovery', started)

    def run(self, phase, invoke):
        """Visit each group once; completion is agreed before the next group."""
        if self.preparation is None:
            return [invoke(item) for item in self.groups]
        started = perf_counter()
        results = []
        try:
            for group in self.groups:
                with self.preparation.phase(('provider-step', phase, group)):
                    if group in self.local:
                        results.append(invoke(self.local[group]))
        finally:
            if session := current_build_session():
                session.record_timing('graph-transport-provider-stages', started)
        return results


def run_provider_stages(entries, cohort, phase, invoke, *, include_idle=False):
    return ProviderStages(entries, cohort, include_idle=include_idle).run(phase, invoke)


class CollectiveWorkspaces:
    """Bind collective scratch planned in the graph's ordinary buffer layout."""

    def __init__(self, plans, programs, calls, consensus, *, consumers, cohort=None):
        clock = call_time_domains(programs, calls, serialized=True)
        self.entries = defaultdict(list)
        for call, plan in plans:
            base, _ = clock[call]
            for ordinal, (begin, end), provider in plan.collective_workspace_sites():
                self.entries[provider.capacity_provider_id].append((plan, ordinal, provider, (base+begin,base+end)))
        self.consensus = consensus
        self.cohort = cohort
        self.consumers = tuple(consumers)
        self.bindings = ()

    def requirements(self):
        requirements = []
        bindings = []
        for group_index, group in enumerate(self.entries.values()):
            prefix = f'collective-workspace:{group_index}'
            sites = []
            for site_index, (plan, ordinal, lease, lifetime) in enumerate(group):
                if plan.has_shared_page_site(ordinal):
                    continue
                sizes = lease.workspace_sizes()
                if not sizes:
                    continue
                pools = tuple(lease.workspace_pools)
                names = []
                for segment, size in enumerate(sizes):
                    name = f'{prefix}/{site_index}/{segment}' if size else None
                    names.append(name)
                    if name is not None:
                        requirements.append(BufferRequirement(
                            name, size, alignment=lease.payload_page, lifetimes=(lifetime,),
                            allowed_pools=pools, preferred_pools=pools[:1],
                            consumers=self.consumers, read_bytes=size, write_bytes=size,
                            independent_mapping=True, backing=native.BackingMode.shareable_remappable))
                sites.append((lease, tuple(names)))
            if sites:
                bindings.append(tuple(sites))
        self.bindings = tuple(bindings)
        return requirements

    def _retirement_fences(self, program):
        # Reuse by another buffer is safe after this site's remote readers
        # retire. For successive collectives on the same communicator, the
        # next collective already waits for the prior epoch's readers.
        owners = {name: group_index
                  for group_index, group in enumerate(self.bindings)
                  for _, names in group for name in names if name is not None}
        slots = {slot.id: slot for slot in program.recipe.addresses.slots}
        mappings = defaultdict(list)
        for mapping in program.recipe.mappings:
            mappings[mapping.region].append(mapping)
        spans = defaultdict(list)
        workspace_spans = defaultdict(list)
        for name, binding in program.program.bindings.items():
            if binding.slot is None:
                continue
            slot = slots[binding.slot]
            start = slot.offset_bytes + binding.view_offset_bytes
            end = start + binding.size_bytes
            owner = owners.get(name)
            for mapping in mappings[slot.region]:
                lo = max(start, mapping.virtual_offset_bytes)
                hi = min(end, mapping.virtual_offset_bytes + mapping.size_bytes)
                if lo < hi:
                    begin = mapping.backing_offset_bytes + lo - mapping.virtual_offset_bytes
                    finish = begin + hi - lo
                    spans[mapping.backing].append((begin, finish, owner))
                    if owner is not None:
                        workspace_spans[name].append((mapping.backing, begin, finish))
        result = []
        for group_index, group in enumerate(self.bindings):
            group_ranges = {backing for _, names in group for name in names
                            for backing, _, _ in workspace_spans.get(name, ())}
            foreign = {}
            for backing in group_ranges:
                starts, ends = [], []
                for begin, finish in sorted((begin, finish) for begin, finish, owner in spans[backing]
                                            if owner != group_index):
                    starts.append(begin)
                    ends.append(max(finish, ends[-1]) if ends else finish)
                foreign[backing] = starts, ends
            def overlaps(backing, begin, finish):
                starts, ends = foreign[backing]
                index = bisect_left(starts, finish) - 1
                return index >= 0 and ends[index] > begin
            result.append(tuple(any(overlaps(*span) for name in names
                                    for span in workspace_spans.get(name, ()))
                                for _, names in group))
        return tuple(result)

    def materialize(self, program, *, external=None):
        from . import load_communication
        error = None
        try:
            fences = self._retirement_fences(program)
            program.materialize(external=external)
            ranges = [tuple(tuple(() if name is None else export_range(program, name)
                                  for name in names) for _, names in group) for group in self.bindings]
        except Exception as failure:
            error = failure
        if self.consensus is not None and not self.consensus(error is None):
            raise error if error is not None else RuntimeError('peer communication workspace binding failed')
        if error is not None:
            raise error
        def bind(item):
            group, remote_ranges, retire = item
            binding = load_communication().bind_graph_workspace(
                [lease.native for lease, _ in group], remote_ranges, retire)
            program.retain_binding(binding)

        stages = tuple((group[0][0].process_group, (group, remote_ranges, retire),
                        [lease.logical_site for lease, _ in group])
                       for group, remote_ranges, retire in zip(self.bindings, ranges, fences, strict=True))
        run_provider_stages(stages, self.cohort, 'transport-workspace', bind)
