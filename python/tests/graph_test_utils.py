# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Private UMA authorities and live-capacity probes for graph tests."""

import gc

import pytest


def memory_value(name, **fields):
  from vecops.memory import native

  result = getattr(native, name)()
  for key, item in fields.items():
    setattr(result, key, item)
  return result


def resource_runtime(*, pool="uma", eager_domain=True):
  from vecops.memory import native

  capacity = 1 << 20
  graph = memory_value(
    "ResourceGraph",
    agents=[memory_value("Agent", id="executor", capabilities=["host_load_store"], address_space="host")],
    pools=[memory_value("MemoryPool", id=pool, capacity_bytes=capacity, address_space="host", granularity_bytes=4096,
                        page_sizes_bytes=[4096], capacity_group="capacity")],
    capacity_groups=[memory_value("CapacityGroup", id="capacity", capacity_bytes=capacity)],
    access=[memory_value("AccessConnection", id="access" if eager_domain else "direct",
                         rule="custom" if eager_domain else "arbitrary", agent="executor", pool=pool,
                         access=[native.AccessMode.read, native.AccessMode.write], mapping=native.MappingMode.direct)],
  )
  if eager_domain:
    graph.domains = [memory_value("AllocationDomain", id="eager", rule="arbitrary", members=[pool])]
  discovery = memory_value(
    "LinuxDiscovery", graph=graph,
    scope=memory_value("Scope", executable_agents=["executor"], allocatable_pools=[pool], accessible_pools=[pool],
                       execution_slots={"executor": 1}),
    pool_bindings=[memory_value("LinuxPoolBinding", pool=pool, numa_nodes=[])], pool_available_bytes={pool: capacity},
  )
  return native.make_linux_runtime(discovery, memory_value("LinuxRuntimeOptions", participant="test"))


@pytest.fixture
def graph_resource_runtime(monkeypatch):
  monkeypatch.setenv("VECOPS_NUM_THREADS", "1")
  monkeypatch.setenv("VECOPS_THREAD_POOL", "native")
  return resource_runtime(pool="opaque-bank", eager_domain=False)


def committed_bytes(runtime):
  view = runtime.view(runtime.current_scope())
  return sum(group.committed_bytes for group in runtime.snapshot(view).groups)


def committed_after_collection(runtime):
  gc.collect()
  return committed_bytes(runtime)
