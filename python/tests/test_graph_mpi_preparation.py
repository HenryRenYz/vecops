# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Cold graph rejection and recovery on a launcher-provided mixed MPI group."""

import mmap
import os
from pathlib import Path
import traceback

import pytest


def _compile_all_to_all(group, args):
  import torch
  from vecops import distributed as vd
  from vecops.graph import GraphCapture
  from vecops.graph._metadata import bind_metadata, metadata_mode

  def body(target, source, independent):
    work = vd.launch('all_to_all_single',[target],[source],output=target,group=group,async_op=True)
    clone = independent.clone()
    return work.wait(),clone

  capture = GraphCapture('mixed-all-to-all-preparation')
  with torch.inference_mode(), metadata_mode() as mode:
    capture.capture_torch_metadata(body, *(mode.from_tensor(value) for value in args))
  bind_metadata(capture,args)
  return capture.compile_torch(native_operators=vd.native_operators(group))


def _recover(group, rank, size):
  import torch

  source = torch.arange(4*size,dtype=torch.float32) + rank*4*size
  target = torch.empty_like(source)
  independent = torch.full_like(source,31+rank)
  args = target,source,independent
  graph = _compile_all_to_all(group,args)
  try:
    assert [row[1] for row in graph.native_graph_actions()] == ['comm.submit','comm.await']
    result,clone = graph.run_tensors(args)
    values = torch.tensor([4*size*peer+4*rank+i for peer in range(size) for i in range(4)],
                          dtype=torch.float32)
    torch.testing.assert_close(result,values)
    torch.testing.assert_close(clone,independent)
  finally:
    graph.close()


def _physical_alias(size):
  import torch

  fd = os.memfd_create('vecops-mixed-graph-preparation')
  try:
    os.ftruncate(fd,mmap.PAGESIZE)
    mappings = [mmap.mmap(fd,mmap.PAGESIZE) for _ in range(2)]
  finally:
    os.close(fd)
  target,alias = [torch.frombuffer(region,count=4*size,dtype=torch.float32) for region in mappings]
  assert target.data_ptr() != alias.data_ptr()
  return target,alias


def _compile_sum(value):
  import torch
  from vecops import distributed as vd
  from vecops.graph import GraphCapture
  from vecops.graph._metadata import bind_metadata, metadata_mode

  def body(target):
    vd.launch('sum',[target],[target])
    return target

  capture = GraphCapture('mixed-reduction-preparation')
  with torch.inference_mode(), metadata_mode() as mode:
    capture.capture_torch_metadata(body,mode.from_tensor(value))
  bind_metadata(capture,(value,))
  return capture.compile_torch(native_operators=vd.native_operators())


def _prepare_model_with_empty_rank(rank, size, runtime):
  import torch
  from vecops import distributed as vd
  from vecops.graph.prepared import PreparedSession, SessionPolicy

  pool = runtime.view().allocatable_pools[0]

  class Model(torch.nn.Module):
    def __init__(self, owner, options):
      super().__init__()
      self.owner = owner
      self.options = options

    def forward(self, x):
      if rank == 0:
        return x
      return self.owner.call('square',self,torch.square,x,native_pointwise=False,
                             native_operators=self.options)

  owner = PreparedSession(policy=SessionPolicy(framework_pool=lambda:pool))
  with pytest.raises(RuntimeError,match='binding-schedule'):
    with torch.inference_mode(),owner.scope(prepare=True):
      owner.prepare_metadata_model(Model(owner,vd.native_operators()),torch.ones(8))
  assert owner._closed

  owner = PreparedSession(policy=SessionPolicy(framework_pool=lambda:pool))
  try:
    model = Model(owner,None)
    example = torch.arange(8,dtype=torch.float32)
    with torch.inference_mode(),owner.scope(prepare=True):
      owner.prepare_metadata_model(model,example)
    with torch.inference_mode(),owner.scope():
      torch.testing.assert_close(model(example),example if rank == 0 else example.square())
  finally:
    owner.close()

  class ModelWithCollective(Model):
    def reduce(self, value):
      vd.launch('sum',[value],[value])
      return value

    def forward(self, args):
      x,reduction_value = args
      local = super().forward(x)
      remote = self.owner.call('reduce',self,self.reduce,reduction_value,native_pointwise=False,
                               native_operators=vd.native_operators())
      return local,remote

  owner = PreparedSession(policy=SessionPolicy(framework_pool=lambda:pool))
  try:
    model = ModelWithCollective(owner,None)
    example = torch.arange(8,dtype=torch.float32)
    values = torch.full((32,),float(rank+1))
    with torch.inference_mode(),owner.scope(prepare=True):
      owner.prepare_metadata_model(model,(example,values))
    with torch.inference_mode(),owner.scope():
      local,remote = model((example,values))
    torch.testing.assert_close(local,example if rank == 0 else example.square())
    assert remote.eq(size*(size+1)/2).all()
  finally:
    owner.close()


@pytest.mark.skipif(os.environ.get('VECOPS_TEST_MPI_GRAPH_PREPARATION') != '1',
                    reason='requires an explicit mixed MPI test allocation')
def test_collective_graph_preparation_rejects_and_recovers():
  import torch
  import torch.distributed as dist
  from vecops import distributed as vd, memory
  from vecops.distributed._reduction_resident import _ReductionAction
  from vecops.graph import _replay

  options = memory.native.LinuxRuntimeOptions()
  boot_id = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
  options.capacity_directory = str(Path(os.environ['VECOPS_MEMORY_CAPACITY_DIRECTORY']) / boot_id)
  options.participant = 'graph-vote-' + os.environ.get('PMI_RANK',os.environ.get('OMPI_COMM_WORLD_RANK','0'))
  runtime = memory.Runtime.discover(options=options)
  with memory.use_runtime(runtime):
    session = vd.initialize_mpi()
    try:
      rank,size = session.rank,session.size
      native = vd.backend()
      assert size >= 2 and not native.is_local
      assert not native.graph_preparation_consensus(11 if rank == 0 else 12,True)
      assert native.graph_preparation_consensus(13,True)
      source = torch.arange(4*size,dtype=torch.float32)
      if rank == 0:
        destination,interfering = _physical_alias(size)
      else:
        destination,interfering = torch.empty_like(source),torch.empty_like(source)
      destination.fill_(-29)
      error = 'reason=physical-overlap' if rank == 0 else 'physical-effects'
      with pytest.raises((ValueError,RuntimeError),match=error):
        _compile_all_to_all(None,(destination,source,interfering))
      assert destination.eq(-29).all()
      _recover(None,rank,size)

      # Prove a separate local binding exception is shared before a graph is
      # returned. The bad rank never creates a native executable.
      real_executor = _replay._load_executor()
      with pytest.MonkeyPatch.context() as patch:
        if rank == 0:
          def fail(*_args):
            raise ValueError('injected local executor rejection')
          patch.setattr(_replay,'_load_executor',lambda:fail)
        error = 'injected local executor rejection' if rank == 0 else 'executable-binding'
        with pytest.raises((ValueError,RuntimeError),match=error):
          _compile_all_to_all(None,(torch.empty_like(source),source,torch.empty_like(source)))
      assert real_executor is _replay._load_executor()
      _recover(None,rank,size)

      value = torch.full((32,),float(rank+1))
      with pytest.MonkeyPatch.context() as patch:
        if rank == 0:
          def fail_workspace(_action, bindings, _owner):
            assert bindings
            raise ValueError('injected mixed reduction workspace binding failure')
          patch.setattr(_ReductionAction,'activate_buffers',fail_workspace)
        error = 'injected mixed reduction workspace' if rank == 0 else 'physical-effects'
        with pytest.raises((ValueError,RuntimeError),match=error):
          _compile_sum(value)
      reduction = _compile_sum(value)
      try:
        assert [row[1] for row in reduction.native_graph_actions()] == ['comm.reduce']
        assert reduction.run_tensors((value,)).eq(size*(size+1)/2).all()
      finally:
        reduction.close()

      _prepare_model_with_empty_rank(rank,size,runtime)
      _recover(None,rank,size)

      if size > 2:
        pair = dist.new_group([0,size-1])
        if rank in (0,size-1):
          _recover(pair,int(rank != 0),2)
        # The nonmembers wait here while only the declared subgroup compiles.
        dist.barrier()
    except BaseException:
      traceback.print_exc()
      session.abort()
      raise
    dist.destroy_process_group()
    session.finalize()
