# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Ordinary collective lowering is geometry-, lifetime- and evidence-gated."""
import gc
import json
import os
import time
from pathlib import Path
from unittest.mock import Mock, patch

import pytest


def _worker(rank, directory):
  os.environ.update(VECOPS_NUM_THREADS='2', VECOPS_THREAD_POOL='native',
                    VECOPS_SHARED_PAGE_AUDIT=directory+'/audit')
  import torch
  import torch.distributed as dist
  from vecops import distributed as vd
  from vecops.distributed import _progress
  from vecops.distributed._routing import for_backend
  from vecops.graph import GraphCapture
  from vecops.graph._pointwise import kernel
  from vecops._arm_vector_state import get_vector_state
  torch.set_num_threads(2)
  vd.register_backend()
  dist.init_process_group('vecops', init_method='file://'+directory+'/store', rank=rank, world_size=2,
                          pg_options=vd.Options(timeout_ms=15000))
  try:
    native = vd.backend()
    planner = for_backend(native)
    count = native.payload_page//4

    def neg(shape):
      sample = torch.zeros(shape)
      out = torch.empty_like(sample)
      impl = kernel(6, shape, sample.stride(), 'float32', shape, sample.stride(), 'float32',
                    shape, out.stride(), 'float32', 2, get_vector_state().env_token)
      impl.explicit_torch_function()(sample,sample,out,0.)
      op, specs = impl.explicit_torch_binding()
      return lambda x, y: op(x,x,y,0.,*specs)

    neg_rows = neg((2,count))
    neg_row = neg((count,))
    scope = 'first-use'
    for kind in ('all_gather','all_to_all','all_gather_into_tensor','all_to_all_single','all_gatherv'):
      gathered = kind.startswith('all_gather')
      split = kind == 'all_to_all_single'
      def program():
        inp = torch.empty((count,) if gathered else (2,count))
        sender = torch.empty_like(inp)
        receiver = torch.empty((2,count))
        result = torch.empty_like(receiver)
        independent = torch.empty_like(inp) if split else None
        inp.fill_(rank+10)
        if gathered:
          neg_row(inp,sender)
        else:
          neg_rows(inp,sender)
        outputs = list(receiver.unbind()) if kind in ('all_gather','all_to_all') else [receiver]
        inputs = list(sender.unbind()) if kind == 'all_to_all' else [sender]
        options = {'output_splits':[count,count]} if kind == 'all_gatherv' else {}
        with vd.calibration_scope(scope):
          if split:
            work = vd.launch(kind,outputs,inputs,async_op=True)
            neg_rows(inp,independent)
            work.wait()
          else:
            vd.launch(kind,outputs,inputs,**options)
        neg_rows(receiver,result)
        if kind == 'all_gather':
          vd.launch('barrier', [], [])
        return result

      def compile_graph():
        graph = GraphCapture('ordinary-'+kind)
        graph.capture_torch(program)
        return graph.compile_torch(borrow_outputs=True,native_operators=vd.native_operators())

      planner.shared_profile.clear()
      original = compile_graph()
      assert original.allocator_policy['shared_page_collectives'] == []
      if split:
        assert [row[1] for row in original.native_graph_actions()] == ['comm.submit','comm.await']
      audit = [json.loads(line) for line in Path(f'{directory}/audit.{rank}.jsonl').read_text().splitlines()]
      row = audit[-1]
      assert row['case'] is not None, row
      # Controlled samples exercise compiler selection. The physical ARM
      # benchmark supplies the timings used to qualify a production case.
      planner.shared_profile[row['case']] = {'copy':[100,102,101], 'source':[110,101,90]}
      fallback = compile_graph()
      assert fallback.allocator_policy['shared_page_collectives'] == []
      planner.shared_profile[row['case']] = {'copy':[100,102,101], 'source':[70,72,71],
                                             'destination':[50,51,52]}
      shared = compile_graph()
      if split:
        assert not shared.native_graph_actions()
      expected = torch.arange(10,12,dtype=torch.float32)[:,None].expand(2,count)
      choice, = shared.allocator_policy['shared_page_collectives']
      assert choice['route'] == ('source' if gathered else 'destination')
      assert choice['uses_existing_barrier'] == (kind == 'all_gather')
      assert max(shared.allocator_policy['native_island_sizes']) >= 4
      if kind == 'all_to_all_single':
        scope = 'other-use'
        other = compile_graph()
        assert other.allocator_policy['shared_page_collectives'] == []
        scope = 'first-use'
      for step in range(3):
        if rank == step % 2:
          time.sleep(.01)
        assert torch.equal(original(),expected)
        assert torch.equal(fallback(),expected)
        before = vd.statistics()['copy_bytes']
        assert torch.equal(shared(),expected)
        assert vd.statistics()['copy_bytes'] == before
      if kind == 'all_gather':
        from vecops.planner.compiler import GraphMemoryCompiler, _PlanningCapacityError

        pack = GraphMemoryCompiler._compile_linked_model
        pressure = []

        def pack_with_copy_pressure(compiler, linked, *args, **kwargs):
          requirements, bindings, _ = linked
          bound = {key for row in bindings.values() for key in row.values()}
          if not bound.difference(req.id for req in requirements):
            pressure.append(rank)
            if rank == 1:
              raise _PlanningCapacityError('rank has room for only the shared backing')
          return pack(compiler, linked, *args, **kwargs)

        with patch.object(GraphMemoryCompiler, '_compile_linked_model', pack_with_copy_pressure):
          under_pressure = compile_graph()
        assert pressure == [rank]
        assert under_pressure.allocator_policy['shared_page_collectives'][0]['route'] == 'source'
        before = vd.statistics()['copy_bytes']
        assert torch.equal(under_pressure(), expected)
        assert vd.statistics()['copy_bytes'] == before
        under_pressure.close()
        for route in ('copy','source'):
          planner.shared_measure = route
          progress = Mock(dedicated=True)
          progress.replay_hooks.return_value = (0, 0, 0, 0)
          with patch.object(_progress, '_context', progress):
            measured = compile_graph()
            assert torch.equal(measured(),expected)
          progress.replay_hooks.assert_called_once_with(True)
          sample_path = Path(f'{directory}/audit.samples.{os.getpid()}.jsonl')
          samples = [json.loads(line) for line in sample_path.read_text().splitlines()]
          frame = samples[-1]
          assert frame['complete'] is True
          (ordinal, case, measured_route, measured_rank, size, executions), = frame['sites']
          assert (case, measured_route, measured_rank, size, executions) == (row['case'], route, rank, 2, 1)
          (site, elapsed), = frame['samples']
          assert site == ordinal and elapsed > 0

          from vecops.graph import scan
          from vecops.graph._structured_loop import compile_structured_loop

          def step_fragment(carry):
            program()
            return carry

          initial = torch.tensor(3)
          fragment = GraphCapture('scan-' + kind)
          fragment.capture_torch(step_fragment, initial)
          scanned = fragment.compile_torch(borrow_outputs=True, native_operators=vd.native_operators())

          def build(builder, initial):
            def body(carry):
              return builder.call(scanned, carry)[0]
            return (scan(body, initial, length=3),)

          replay = compile_structured_loop(build, inputs=(initial,))
          assert torch.equal(replay(initial)[0], initial)
          repeated, = [json.loads(line) for line in sample_path.read_text().splitlines()[len(samples):]]
          assert repeated['graph'] == scanned.graph.name and repeated['complete'] is True
          (ordinal, _, measured_route, measured_rank, size, executions), = repeated['sites']
          assert (measured_route, measured_rank, size, executions) == (route, rank, 2, 3)
          assert len(repeated['samples']) == 3
          assert all(site == ordinal and elapsed > 0 for site, elapsed in repeated['samples'])
          scanned.close()
          measured.close()
        planner.shared_measure = None
      region, = shared.memory_program._derived_bindings
      if rank:
        time.sleep(.02)
      shared.close()
      assert region._binding is None
      assert not shared.memory_program._derived_bindings
      with pytest.raises(RuntimeError, match='closed'):
        shared()

    neg_tiles = neg((2,2,count))
    def tiled():
      inp = torch.empty((2,2,count))
      results = []
      for step in (0,1000):
        sender = torch.empty_like(inp)
        receiver = torch.empty_like(inp)
        result = torch.empty_like(inp)
        inp.fill_(rank+10+step)
        inp[1].add_(100)
        inp[:,1].add_(200)
        neg_tiles(inp,sender)
        vd.launch('all_to_all',list(receiver.unbind(0)),list(sender.unbind(1)))
        neg_tiles(receiver,result)
        results.append(result)
      return tuple(results)

    def compile_tiled():
      graph = GraphCapture('interleaved-all-to-all')
      graph.capture_torch(tiled)
      return graph.compile_torch(borrow_outputs=True,native_operators=vd.native_operators())

    planner.shared_profile.clear()
    baseline = compile_tiled()
    audit = Path(f'{directory}/audit.{rank}.jsonl')
    cases = {json.loads(line)['case'] for line in audit.read_text().splitlines()[-2:]}
    assert cases and None not in cases
    expected = (torch.arange(10,12)[:,None,None] + torch.arange(2)[None,:,None]*100 +
                rank*200).expand(2,2,count).to(torch.float32)
    assert all(torch.equal(output,expected+step) for output,step in zip(baseline(),(0,1000)))
    for route in ('source','destination'):
      planner.shared_profile.update({case:{'copy':[100,102,101],route:[50,51,52]} for case in cases})
      shared = compile_tiled()
      assert [row['route'] for row in shared.allocator_policy['shared_page_collectives']] == [route,route]
      backing = [json.loads(line)['shared_backing'] for line in audit.read_text().splitlines()[-2:]]
      assert backing[0] == backing[1] and backing[0] is not None
      before = vd.statistics()['copy_bytes']
      for _ in range(3):
        assert all(torch.equal(output,expected+step) for output,step in zip(shared(),(0,1000)))
      assert vd.statistics()['copy_bytes'] == before
      shared.close()

    import vecops.language as T

    @T.jit(out_idx=[1])
    def pack_factory(peers, size, delay):
      Delay = delay
      @T.template(source=str(Path(__file__).with_name('ResidentPeerPack.cpp')))
      def pack(addresses: T.Tensor((peers,), (1,), T.int64),
               out: T.Tensor((peers, size), (size, 1), T.float32)):
        Delay
      return pack

    pack = pack_factory(2, count, int(rank == 1))
    sample = torch.full((count,), rank+10, dtype=torch.float32)
    pack.explicit_torch_function()(torch.tensor([sample.data_ptr()]*2), torch.empty(2,count))
    operation, specs = pack.explicit_torch_binding()

    def borrowed(step):
      inp = torch.empty((count,))
      inp.fill_(-(rank+10)).sub_(step)
      sender = torch.empty_like(inp)
      result = torch.empty((2,count))
      neg_row(inp,sender)
      vd.consume_all_gather(sender,result,operation._schema.name,specs,owners=(pack,))
      return result

    def compile_borrowed():
      graph = GraphCapture('borrowed-shared-producer')
      graph.capture_torch(borrowed, torch.zeros(()))
      return graph.compile_torch(borrow_outputs=True,native_operators=vd.native_operators())

    planner.shared_profile.clear()
    baseline = compile_borrowed()
    row = json.loads(audit.read_text().splitlines()[-1])
    assert row['case'] is not None, row
    planner.shared_profile[row['case']] = {'copy':[100,101,102], 'source':[50,51,52]}
    direct = compile_borrowed()
    choice, = direct.allocator_policy['shared_page_collectives']
    assert choice['route'] == 'source'
    expected = baseline(torch.zeros(())).clone()
    before = vd.statistics()['copy_bytes']
    for step in range(7):
      # A native reader is delayed on rank 1. Distinct payloads make it
      # possible to detect a producer that overwrites the previous replay.
      assert torch.equal(direct(torch.tensor(float(step))),expected+step)
    assert vd.statistics()['copy_bytes'] == before

    # Rank zero destroys the graph before its peer is allowed to do so.
    if not rank:
      del direct
      gc.collect()
    dist.barrier()
    if rank:
      del direct
      gc.collect()
    dist.barrier()
  finally:
    dist.destroy_process_group()


def test_ordinary_collectives_compile_to_shared_pages(tmp_path):
  from vecops.distributed._build import load
  import torch.multiprocessing as mp
  load()
  mp.spawn(_worker, args=(str(tmp_path),), nprocs=2, join=True)
