# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Exercise compiled SHM publication on CPU, without requiring a device."""
import os

import pytest


def worker(rank, rendezvous, capacity, failed):
  from vecops import memory

  options = memory.native.LinuxRuntimeOptions()
  options.capacity_directory = capacity
  options.participant = f'publication-rank-{rank}'
  with memory.use_runtime(memory.Runtime.discover(options=options)):
    exercise_publication(rank, rendezvous, failed)


def exercise_publication(rank, rendezvous, failed):
  import torch
  import torch.distributed as dist
  import vecops.distributed as vd
  from vecops.graph import GraphCapture
  from vecops.graph._metadata import bind_metadata, metadata_mode
  from vecops.graph._template import export_capture, restore_metadata_capture

  os.environ.update(VECOPS_THREAD_POOL='native', VECOPS_NUM_THREADS='2')
  torch.set_num_threads(2)
  vd.register_backend()
  dist.init_process_group('vecops', init_method='file://'+rendezvous, rank=rank, world_size=2,
                          pg_options=vd.Options(timeout_ms=10000))
  source = torch.arange(24, dtype=torch.float32).view(2, 12) + rank*100
  indexes = torch.tensor([0, 1])

  def record(x, ids, *, nested=False, immediate=False, gather=False, pointwise=False):
    if gather:
      first = torch.empty((x.shape[0],2,x.shape[1]),dtype=x.dtype)
      work = vd.launch('all_gather', list(first.unbind(1)), [x], async_op=True)
    else:
      first = torch.empty_like(x)
      work = vd.launch('all_to_all_single', [first], [x], async_op=True)
    if nested:
      second = torch.empty_like(x)
      inner = vd.launch('all_to_all_single', [second], [x], async_op=True)
    if immediate:
      work.wait()
    side = x * 2 if pointwise else torch.index_select(x, 0, ids)
    if nested:
      inner.wait()
    work.wait()
    return (first, side, second) if nested else (first, side)

  def prepare(name, **variant):
    graph = GraphCapture(name)
    with metadata_mode() as mode:
      graph.capture_torch_metadata(lambda x, ids: record(x, ids, **variant),
          mode.from_tensor(source), mode.from_tensor(indexes))
    bind_metadata(graph, (source,indexes))
    return graph

  def compile_graph(graph):
    return graph.compile_torch(native_operators=vd.native_operators(), borrow_outputs=True,
                               native_pointwise=True)

  def assert_native_actions(graph, count):
    assert [row[1] for row in graph.native_graph_actions()] == ['comm.submit','comm.await'] * count
    assert 'vecops_comm::start_publication(' not in graph.ir
    assert 'vecops_comm::wait_publication(' not in graph.ir
    for effect in graph.allocator_policy.get('native_action_metadata', ()):
      assert all(not row['kind'].startswith('mpi-') for row in effect['edges'])

  expected = torch.stack([torch.arange(24).view(2, 12)[rank]+peer*100 for peer in range(2)])
  try:
    simple = prepare('split-all-to-all')
    with torch.inference_mode():
      executable = compile_graph(simple)
      try:
        assert_native_actions(executable,1)
        for step in range(3):
          first, side = executable(source+step,indexes)
          torch.testing.assert_close(first, (expected+step).to(first.dtype))
          torch.testing.assert_close(side, source+step)
      finally:
        executable.close()

      executable = compile_graph(prepare('split-all-gather',gather=True,pointwise=True))
      try:
        assert_native_actions(executable,1)
        assert max(executable.allocator_policy['resident_island_sizes']) >= 3
        edges = [edge for effect in executable.allocator_policy['native_action_metadata']
                 for edge in effect['edges']]
        assert not any(edge['kind'] == 'layout-unpack' for edge in edges)
        assert any(edge['kind'] == 'shared-read' and edge['data_action'] == 'graph-strided-grid'
                   for edge in edges)
        for step in range(3):
          first, side = executable(source+step,indexes)
          expected_gather = torch.stack([source-rank*100+peer*100+step for peer in range(2)],dim=1)
          torch.testing.assert_close(first,expected_gather)
          torch.testing.assert_close(side,(source+step)*2)
      finally:
        executable.close()

      # Joining along an interior axis creates overlapping tensor envelopes.
      # Padding on the last axis must survive the native receive/unpack grid.
      values = (torch.arange(17 * 3 * 37).reshape(17, 3, 37) % 97).to(torch.bfloat16)
      shard = values + rank * 100
      backing = torch.full((17, 6, 74), -11, dtype=shard.dtype)

      def padded_gather(x, out):
        destination = out[..., ::2]
        work = vd.launch('all_gather', list(destination.split(x.shape[1], dim=1)), [x], async_op=True)
        side = x * 2
        work.wait()
        return destination, side

      padded = GraphCapture('split-padded-all-gather')
      with metadata_mode() as mode:
        padded.capture_torch_metadata(padded_gather, mode.from_tensor(shard), mode.from_tensor(backing))
      bind_metadata(padded, (shard, backing))
      executable = compile_graph(padded)
      try:
        assert_native_actions(executable,1)
        for step in range(3):
          first, side = executable(shard + step, backing)
          expected_gather = torch.cat([values + peer * 100 + step for peer in range(2)], dim=1)
          torch.testing.assert_close(first, expected_gather, rtol=0, atol=0)
          torch.testing.assert_close(side, (shard + step) * 2, rtol=0, atol=0)
          assert (backing[..., 1::2] == -11).all()
      finally:
        executable.close()

      template_owner = torch.nn.Module()
      packet = export_capture(simple,template_owner,(source,indexes))
      restored = GraphCapture('split-all-to-all-restored')
      with metadata_mode() as mode:
        restore_metadata_capture(restored,packet,template_owner,
            (mode.from_tensor(source),mode.from_tensor(indexes)),return_outputs=False)
      bind_metadata(restored,(source,indexes))
      executable = compile_graph(restored)
      try:
        assert_native_actions(executable,1)
        torch.testing.assert_close(executable(source,indexes)[0],expected.to(source.dtype))
      finally:
        executable.close()

      for name, variant, split_count in (
          ('no-overlap', {'immediate':True}, 0),
          ('rank-dependent-overlap', {'immediate':rank==0}, 0),
          ('nested', {'nested':True}, 1)):
        executable = compile_graph(prepare(name, **variant))
        try:
          assert_native_actions(executable,split_count)
          outputs = executable(source,indexes)
          for result in outputs[::2]:
            torch.testing.assert_close(result, expected.to(result.dtype))
        finally:
          executable.close()

      cancelling = compile_graph(prepare('split-cancel'))
      try:
        if rank == 0:
          with pytest.raises(RuntimeError, match='[Ii]ndex|out of range'):
            cancelling(source,torch.tensor([0, 2]))
          failed.set()
        else:
          assert failed.wait(timeout=10)
          # Once a participant fails, its peer cannot reopen the schedule.
          for _ in range(2):
            with pytest.raises(RuntimeError, match='communicator stopped'):
              cancelling(source,indexes)
      finally:
        # Interpreter unwinding must release the active generation before
        # closing the executable unbinds its communication arena.
        cancelling.close()
  finally:
    dist.destroy_process_group()


def test_workspace_bound_publication_and_unwind(tmp_path):
  torch = pytest.importorskip('torch')
  capacity = tmp_path / 'capacity'
  capacity.mkdir(mode=0o700)
  failed = torch.multiprocessing.get_context('spawn').Event()
  torch.multiprocessing.spawn(
      worker, (str(tmp_path / 'publish-store'), str(capacity), failed), nprocs=2, join=True)
