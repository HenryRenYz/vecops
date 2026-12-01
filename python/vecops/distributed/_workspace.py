# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Graph requirements and cold bindings for collective staging."""

from collections import defaultdict

from vecops.memory import native
from vecops.planner import BufferRequirement
from vecops.planner.compiler import call_time_domains


class CollectiveWorkspaces:
    """Keep collective scratch in the participant domain that orders its reuse."""

    def __init__(self, plans, programs, calls, consensus):
        clock = call_time_domains(programs, calls, serialized=True)
        self.entries = defaultdict(list)
        for call, plan in plans:
            base, _ = clock[call]
            for ordinal, (begin, end), provider in plan.collective_workspace_sites():
                self.entries[provider.capacity_provider_id].append((plan, ordinal, provider, (base+begin,base+end)))
        self.ids = frozenset(self.entries)
        self.consensus = consensus
        self.bindings = ()

    def requirements(self):
        requirements = []
        bindings = []
        for group_index, group in enumerate(self.entries.values()):
            domain = f'collective-workspace:{group_index}'
            sites = []
            for site_index, (plan, ordinal, lease, lifetime) in enumerate(group):
                if plan.has_shared_page_site(ordinal):
                    continue
                sizes = lease.workspace_sizes()
                if not sizes:
                    continue
                names = []
                for segment, size in enumerate(sizes):
                    name = f'{domain}/{site_index}/{segment}' if size else None
                    names.append(name)
                    if name is not None:
                        requirements.append(BufferRequirement(
                            name, size, alignment=lease.payload_page, lifetimes=(lifetime,),
                            allowed_pools=(lease.payload_pool,), read_bytes=size, write_bytes=size,
                            independent_mapping=True, backing=native.BackingMode.shareable_remappable,
                            reuse_domain=domain))
                sites.append((lease, tuple(names)))
            if sites:
                bindings.append(tuple(sites))
        self.bindings = tuple(bindings)
        return requirements

    def materialize(self, program, *, external=None):
        from . import load_communication
        error = None
        try:
            program.materialize(external=external)
            ranges = [tuple(tuple((None, 0) if name is None else program.export_shared_range(name)
                                  for name in names) for _, names in group) for group in self.bindings]
        except Exception as failure:
            error = failure
        if self.consensus is not None and not self.consensus(error is None):
            raise error if error is not None else RuntimeError('peer communication workspace binding failed')
        if error is not None:
            raise error
        for group, remote_ranges in zip(self.bindings, ranges, strict=True):
            binding = load_communication().bind_graph_workspace(
                [lease for lease, _ in group], remote_ranges)
            program.retain_binding(binding)
