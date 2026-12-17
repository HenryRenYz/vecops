# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Synthetic Linux runtime and allocation fixtures."""

import gc
import os

import pytest

from vecops.memory import native as m

Q = os.sysconf("SC_PAGESIZE")


def make(name, **fields):
    value = getattr(m, name)()
    for name, item in fields.items():
        setattr(value, name, item)
    return value

@pytest.fixture
def runtime(request, tmp_path):
    pools = [make("MemoryPool", id=p, capacity_bytes=32 * Q, address_space="host",
                  granularity_bytes=Q, page_sizes_bytes=[Q], capacity_group=f"cap-{p}")
             for p in ("a", "b")]
    graph = make("ResourceGraph", agents=[make("Agent", id="executor", capabilities=["host_load_store"],
                                             address_space="host")], pools=pools,
                 capacity_groups=[make("CapacityGroup", id=f"cap-{p}", capacity_bytes=32 * Q)
                                  for p in ("a", "b")],
                 domains=[make("AllocationDomain", id="domain", rule="opaque", members=["a", "b"])],
                 access=[make("AccessConnection", id=f"direct-{p}", rule="opaque", agent="executor",
                              pool=p, access=[m.AccessMode.read, m.AccessMode.write], mapping=m.MappingMode.direct)
                         for p in ("a", "b")],
                 methods=[make("Method", id="copy", request_executor=True, bandwidth=10.0, startup_us=0.0,
                               routes=[make("Route", id=a+b, source=a, target=b) for a in ("a", "b")
                                       for b in ("a", "b")])])
    scope = make("Scope", executable_agents=["executor"], allocatable_pools=["a", "b"],
                 accessible_pools=["a", "b"], execution_slots={"executor": 1})
    discovery = make("LinuxDiscovery", graph=graph, scope=scope,
                     pool_bindings=[make("LinuxPoolBinding", pool=p, numa_nodes=[]) for p in ("a", "b")],
                     pool_available_bytes={"a": 32 * Q, "b": 32 * Q})
    options = make("LinuxRuntimeOptions", participant="p0", cpu_queues={"main": "executor"},
                   cpu_copy_methods=["copy"])
    if getattr(request, "param", False):
        authority = tmp_path / "capacity"
        authority.mkdir(mode=0o700)
        options.capacity_directory = str(authority)
    return m.make_linux_runtime(discovery, options)

def view(runtime):
    return runtime.view(runtime.current_scope())

def committed(runtime):
    gc.collect()
    return sum(group.committed_bytes for group in runtime.snapshot(view(runtime)).groups)

def arena(runtime, pages=4):
    return runtime.create_arena(view(runtime), make("ArenaOptions", domain="domain",
        hard_limit=make("Limit", bytes_or_capacity_fraction=pages * Q),
        initial=make("Preallocate", bytes_or_limit_fraction=pages * Q), grow_by_bytes=pages * Q,
        retain_idle_bytes=pages * Q, page_bytes=Q, backing=m.BackingMode.shareable_remappable,
        allow_growth=True))
