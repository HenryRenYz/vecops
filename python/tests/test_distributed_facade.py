# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""The same logical collective facade must replay on native and Gloo groups."""
import os
import pytest


def _facade(rank,size,store,backend):
  os.environ['VECOPS_NUM_THREADS']='2'
  if lists := os.environ.get('VECOPS_TEST_CPU_LISTS'):
    import json
    os.sched_setaffinity(0, json.loads(lists)[rank])
  import torch
  import torch.distributed as dist
  import vecops.distributed as vd
  from vecops.graph import GraphCapture
  torch.set_num_threads(2)
  vd.register_backend()
  dist.init_process_group(backend,init_method='file://'+store,rank=rank,world_size=size)
  try:
    group=vd.group()
    class Program(torch.nn.Module):
      def forward(self,x):
        return (group.all_gather(x,dim=1,hints=vd.Hints(reuse='once',copy_levels=(0,))),
                group.reshard(x,source_axis=0,target_axis=1))
    def reference(i):
      sources=[torch.arange(2*size*3).reshape(2,size*3)+r*1000+i for r in range(size)]
      return torch.cat(sources,dim=1),torch.cat([x[:,rank*3:(rank+1)*3] for x in sources],dim=0)
    source=torch.arange(2*size*3).reshape(2,size*3)+rank*1000
    program=Program()
    expected=reference(0)
    for result,ref in zip(program(source),expected):
      assert torch.equal(result,ref)
    capture=GraphCapture('portable-collectives')
    capture.capture_torch(program,source)
    executable=capture.compile_torch(native_operators=vd.native_operators())
    for i in (1,7):
      actual=executable(source+i)
      for result,ref in zip(actual,reference(i)):
        assert torch.equal(result,ref)
    if backend=='vecops':
      pending_output=torch.empty(size)
      pending=dist.all_gather_into_tensor(pending_output,torch.tensor([float(rank)]),async_op=True)
      if rank==0:
        pending.wait()
      actual=executable(source+9)  # Other ranks must drain the earlier eager Work.
      pending.wait()
      assert torch.equal(pending_output,torch.arange(float(size)))
      for result,ref in zip(actual,reference(9)):
        assert torch.equal(result,ref)
  finally:
    dist.destroy_process_group()


@pytest.mark.parametrize('backend',['vecops','gloo'])
def test_portable_facade_graph(tmp_path,backend):
  import torch.multiprocessing as mp
  if backend=='vecops':
    from vecops.distributed._build import load
    load()
  mp.spawn(_facade,args=(3,str(tmp_path/'store'),backend),nprocs=3,join=True)


def _symbolic_worker(rank, world, store, backend):
  import torch
  import torch.distributed as dist
  import vecops
  import vecops.distributed as vd
  torch.set_num_threads(2)
  vd.register_backend()
  dist.init_process_group(backend, init_method='file://' + store, rank=rank, world_size=world)
  try:
    group = vd.group()
    def forward(x):
      y = group.reshard(x + 1, source_axis=-2, target_axis=-1)
      return group.all_gather(x, dim=1), y, group.all_gather(y - 1, dim=-1)
    axis = vecops.Dim('columns', min=4, alignment=2, max=16)
    with vecops.compile(forward, dynamic_shapes={'x': {1: axis}}) as run:
      for n in (6, 16, 4, 8):
        sources = [torch.arange(3*n).reshape(3, n) + 100*r for r in range(world)]
        gather, shard, recovered = run(sources[rank])
        assert torch.equal(gather, torch.cat(sources, dim=1))
        assert torch.equal(shard, torch.cat([t.chunk(world, dim=1)[rank] for t in sources]) + 1)
        assert torch.equal(recovered, torch.cat(sources))
        assert run.explain(sources[rank])['exports'] == 1
      with pytest.raises(ValueError, match='peer collective'):
        run(torch.ones(3, 8 + 2 * rank, dtype=torch.long))
      with pytest.raises(ValueError, match='violates|peer collective'):
        run(torch.ones(3, 8 + rank, dtype=torch.long))
      run(torch.ones(3, 8, dtype=torch.long))
    def counted(x):
      return group.all_gather(torch.nonzero(x), dim=0)
    with vecops.compile(counted, dynamic_shapes={'x': {1: axis}}) as run:
      with pytest.raises(ValueError, match='data-dependent collective'):
        run.prepare(torch.ones(3, 8, dtype=torch.long))
  finally:
    dist.destroy_process_group()


@pytest.mark.parametrize('backend', ['vecops', 'gloo'])
def test_dynamic_collectives(tmp_path, backend):
  import torch.multiprocessing as mp
  if backend == 'vecops':
    from vecops.distributed._build import load
    load()
  mp.spawn(_symbolic_worker, args=(2, str(tmp_path / 'store'), backend), nprocs=2, join=True)
