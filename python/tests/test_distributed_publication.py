# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Exercise compiled SHM publication on CPU, without requiring a device."""
import os

import pytest


def worker(rank, rendezvous):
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
  native = vd.load_communication()
  qualify = native.qualifies_deferred
  native.qualifies_deferred = lambda plan: True
  source = torch.arange(24, dtype=torch.float32).view(2, 12) + rank*100
  indexes = torch.tensor([0, 1])

  def record(x, ids, *, nested=False, immediate=False, gather=False):
    if gather:
      first = torch.empty((2,*x.shape),dtype=x.dtype)
      work = vd.launch('all_gather', list(first.unbind()), [x], async_op=True)
    else:
      first = torch.empty_like(x)
      work = vd.launch('all_to_all_single', [first], [x], async_op=True)
    if nested:
      second = torch.empty_like(x)
      inner = vd.launch('all_to_all_single', [second], [x], async_op=True)
    if immediate:
      work.wait()
    side = torch.index_select(x, 0, ids)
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
    return graph.compile_torch(native_operators=vd.native_operators(), borrow_outputs=True)

  expected = torch.stack([torch.arange(24).view(2, 12)[rank]+peer*100 for peer in range(2)])
  try:
    simple = prepare('split-all-to-all')
    with torch.inference_mode():
      executable = compile_graph(simple)
      try:
        assert executable.ir.count('vecops_comm::start_publication') == 1
        assert executable.ir.count('vecops_comm::wait_publication') == 1
        assert executable.ir.index('start_publication') < executable.ir.index('aten::index_select')
        assert executable.ir.index('aten::index_select') < executable.ir.index('wait_publication')
        for step in range(3):
          first, side = executable(source+step,indexes)
          torch.testing.assert_close(first, (expected+step).to(first.dtype))
          torch.testing.assert_close(side, source+step)
      finally:
        executable.close()

      executable = compile_graph(prepare('split-all-gather',gather=True))
      try:
        assert executable.ir.count('vecops_comm::start_publication') == 1
        assert executable.ir.index('start_publication') < executable.ir.index('aten::index_select')
        assert executable.ir.index('aten::index_select') < executable.ir.index('wait_publication')
        for step in range(3):
          first, side = executable(source+step,indexes)
          expected_gather = torch.stack([source-rank*100+peer*100+step for peer in range(2)])
          torch.testing.assert_close(first,expected_gather)
          torch.testing.assert_close(side,source+step)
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
        assert executable.ir.count('vecops_comm::start_publication') == 1
        torch.testing.assert_close(executable(source,indexes)[0],expected.to(source.dtype))
      finally:
        executable.close()

      for name, variant, split_count in (
          ('no-overlap', {'immediate':True}, 0), ('nested', {'nested':True}, 1)):
        executable = compile_graph(prepare(name, **variant))
        try:
          assert executable.ir.count('vecops_comm::start_publication') == split_count
          outputs = executable(source,indexes)
          for result in outputs[::2]:
            torch.testing.assert_close(result, expected.to(result.dtype))
        finally:
          executable.close()

      native.qualifies_deferred = lambda plan: rank==0
      executable = compile_graph(prepare('asymmetric-device'))
      try:
        assert 'vecops_comm::start_publication' not in executable.ir
        torch.testing.assert_close(executable(source,indexes)[0], expected.to(source.dtype))
      finally:
        executable.close()
      native.qualifies_deferred = lambda plan: True

      failing = compile_graph(prepare('split-cancel'))
      try:
        with pytest.raises(RuntimeError, match='[Ii]ndex|out of range'):
          failing(source,torch.tensor([0, 2]))
      finally:
        # Closing would reject an outstanding publication. The ticket must
        # have drained during interpreter unwinding, before arena unbinding.
        failing.close()
  finally:
    native.qualifies_deferred = qualify
    dist.destroy_process_group()


def test_workspace_bound_publication_and_unwind(tmp_path):
  torch = pytest.importorskip('torch')
  torch.multiprocessing.spawn(worker, (str(tmp_path / 'publish-store'),), nprocs=2, join=True)
