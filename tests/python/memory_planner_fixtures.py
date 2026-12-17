# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Synthetic Linux pool geometry for memory planning tests."""

from vecops.planner import compiler

from memory_runtime_fixtures import m as native, make as obj

Buffer = compiler.BufferRequirement
Q = 4096


def packing_runtime(*, page_bytes=(Q,Q), capacity_bytes=8*Q, read_rates=(100.0, 20.0),
                    pools=('uma', 'cowos_superdie'), tiers=None, capacity_directory=None, borrow_pools=()):
    """Logical Linux pools; compilation tests never acquire their large backing."""
    pools = list(pools)
    graph = obj('ResourceGraph', agents=[obj('Agent', id='compute', capabilities=['host_load_store'], address_space='host')])
    graph.capacity_groups = [obj('CapacityGroup', id=f'capacity:{pool}', capacity_bytes=capacity_bytes) for pool in pools]
    graph.pools = [obj('MemoryPool', id=pool, capacity_bytes=capacity_bytes, address_space='host',
                      granularity_bytes=quantum, page_sizes_bytes=[quantum], capacity_group=f'capacity:{pool}',
                      read_service=f'infinity_fabric:{pool}', write_service=f'infinity_fabric:{pool}')
                   for pool,quantum in zip(pools,page_bytes)]
    graph.resources = [obj('Resource', id=f'infinity_fabric:{pool}', rule='custom-service',
                          read=read_rates[index], write=50.0,
                          sharing=native.SharingMode.read_write, kind=native.ResourceKind.bandwidth)
                       for index, pool in enumerate(pools)]
    graph.access = [obj('AccessConnection', id=f'direct:{pool}', rule='opaque', agent='compute', pool=pool,
                        access=[native.AccessMode.read, native.AccessMode.write], mapping=native.MappingMode.direct)
                    for pool in pools]
    discovery = obj('LinuxDiscovery', graph=graph,
                    scope=obj('Scope', executable_agents=['compute'], allocatable_pools=pools,
                              accessible_pools=pools, execution_slots={'compute':1}),
                    pool_bindings=[obj('LinuxPoolBinding', pool=pool, numa_nodes=[], address_space='host') for pool in pools],
                    pool_available_bytes={pool:capacity_bytes for pool in pools})
    if tiers:
        scope = discovery.scope
        scope.allocation_tiers = tiers
        scope.borrow_pools = list(borrow_pools)
        discovery.scope = scope
    options = obj('LinuxRuntimeOptions', participant='p0')
    if capacity_directory is not None:
        options.capacity_directory = str(capacity_directory)
    value = native.make_linux_runtime(discovery, options)
    view = value.view(value.current_scope())
    return value, view
