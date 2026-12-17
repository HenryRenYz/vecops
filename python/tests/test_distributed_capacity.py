# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Real transport roots use one authority; imports and shutdown do not leak."""
import os
from pathlib import Path
from types import SimpleNamespace

import pytest


def _capacity_worker(rank, size, rendezvous, case):
  os.environ['VECOPS_NUM_THREADS']='1'
  import torch
  import torch.distributed as dist
  from vecops import distributed, memory
  torch.set_num_threads(1)
  options=memory.native.LinuxRuntimeOptions()
  options.participant=f'capacity-rank-{rank}'
  directory=Path(os.environ['VECOPS_MEMORY_CAPACITY_DIRECTORY'])
  if case=='different':
    directory=directory/f'rank-{rank}'
    directory.mkdir(mode=0o700)
  if case!='independent':options.capacity_directory=str(directory)
  runtime=memory.Runtime.discover(options=options)
  def committed():return sum(group.committed_bytes for group in runtime.snapshot().groups)
  assert committed()==0
  distributed.register_backend()
  with memory.use_runtime(runtime):
    if case!='shared':
      with pytest.raises(ValueError,match='one shared MemoryRuntime capacity authority'):
        dist.init_process_group('vecops',init_method='file://'+rendezvous,rank=rank,world_size=size)
      assert committed()==0
      return
    dist.init_process_group('vecops',init_method='file://'+rendezvous,rank=rank,world_size=size)
    try:
      startup_bytes=committed()
      assert startup_bytes>0
      assert distributed.statistics()['p2p_staging_slots']>0
      exchange=distributed.PageExchange((17,),torch.float32,slots=2)
      stride=exchange.producer().stride(0)*4
      exchange_bytes = 2*size*stride
      assert committed()==startup_bytes+exchange_bytes
      for iteration in range(3):
        exchange.begin()
        exchange.producer().fill_(rank+iteration)
        exchange.publish()
        for peer,row in enumerate(exchange.consumer()):
          assert torch.all(row==peer+iteration)
        exchange.retire()
      gather=distributed.PageExchange((17,),torch.float32,slots=2,operation='all_gather')
      gather_stride=gather.consumer().stride(0)*4
      assert committed()==startup_bytes+exchange_bytes+2*gather_stride
      for slot in (0,1):
        gather.begin(slot)
        gather.producer(slot).fill_(rank+slot*100)
        gather.publish(slot)
      for slot in (1,0):
        for peer,row in enumerate(gather.consumer(slot)):
          assert torch.all(row==peer+slot*100)
        gather.retire(slot)
    finally:
      dist.destroy_process_group()
    # The PageExchange object still exists, but shutdown has certified stopped
    # access and removed its imported aliases before refunding the owned roots.
    assert committed()==0


@pytest.mark.parametrize('case',['shared','different','independent'])
def test_transport_capacity_authority_and_shutdown(tmp_path,case):
  import torch.multiprocessing as mp
  from vecops.distributed._build import load
  load()
  mp.spawn(_capacity_worker,args=(2,str(tmp_path/'store'),case),nprocs=2,join=True)


@pytest.mark.parametrize('local_cost,override,expected,fallbacks',[
    (1.0, '', 'near', ['far']),
    (2.0, '', 'far', ['near']),
    (1.0, 'far', 'far', []),
])
def test_payload_pool_prefers_cpu_locality_on_cost_ties(monkeypatch,local_cost,override,expected,fallbacks):
  from vecops import distributed, memory
  from vecops.memory import placement

  # The IDs are opaque and the far pool comes first in discovery order.
  pools=[SimpleNamespace(id=name,address_space='host') for name in ('far','near')]
  cpu=SimpleNamespace(id='process',capabilities=['host_load_store'])
  bindings=[
      SimpleNamespace(object='process',backend='linux_cpu',labels={'os_numa':'9'}),
      SimpleNamespace(object='near',backend='linux_numa',labels={'os_numa':'9'}),
      SimpleNamespace(object='far',backend='linux_numa',labels={'os_numa':'2'}),
  ]
  view=SimpleNamespace(graph=SimpleNamespace(pools=pools,agents=[cpu]),
      allocatable_pools={'near','far'},executable_agents={'process'},epoch=1,
      execution_slots={},allocation_tiers={})
  capability=SimpleNamespace(shareable=True,remappable=True,partial_backing_map=True,page_bytes=4096)

  def resolve_placement(view, plan, *_):
    segment=memory.native.PlacedSegment()
    segment.pool=next(iter(plan.weights))
    segment.offset_bytes=0
    segment.size_bytes=4096
    return SimpleNamespace(address_space=plan.address_space,segments=[segment])

  def estimate_access(view, query, context):
    return SimpleNamespace(quality=memory.native.CostQuality.incomplete,missing_facts=[],
                           total_us=local_cost if query.memory.segments[0].pool=='near' else 1.0)

  native=SimpleNamespace(describe_bindings=lambda:bindings,
      mapping_capabilities=lambda *_:capability,
      resolve_placement=resolve_placement,
      costs=SimpleNamespace(estimate_access=estimate_access))
  runtime=SimpleNamespace(native=native,view=lambda:view)
  monkeypatch.setattr(memory,'current_runtime',lambda:runtime)
  monkeypatch.setattr(placement,'default_working_pools',lambda _: ('far','near'))
  request = memory.require(override) if override else None
  assert distributed._payload_runtime(request)==(runtime,expected,4096,fallbacks)
