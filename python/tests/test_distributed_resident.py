# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Compute/collective islands: repeated plans, rebinding and lease readers."""
import os
from pathlib import Path
import time
import pytest


def _worker(rank, size, store, provider):
  os.environ.update(VECOPS_THREAD_POOL=provider, VECOPS_NUM_THREADS='2',
                    VECOPS_COMM_CONFIG=store+'.toml',
                    OMP_WAIT_POLICY='PASSIVE', GOMP_SPINCOUNT='0')
  if lists := os.environ.get('VECOPS_TEST_CPU_LISTS'):
    import json
    os.sched_setaffinity(0, json.loads(lists)[rank])
  import torch
  import torch.distributed as dist
  import vecops.distributed as vd
  from vecops.graph import GraphCapture
  torch.set_num_threads(2)
  vd.register_backend()
  dist.init_process_group('vecops', init_method='file://'+store,
                          rank=rank, world_size=size,
                          pg_options=vd.Options(timeout_ms=int(os.environ.get('VECOPS_TEST_COMM_TIMEOUT_MS', '15000'))))
  try:
    class Chain(torch.nn.Module):
      def __init__(self):
        super().__init__()
        self.a = torch.empty(size, 17)
        self.b = torch.empty(size, 17)

      def forward(self, x):
        vd.launch('all_gather', list(self.a.unbind()), [x+1])
        self.a.mul_(2)
        # Same cached collective plan, different pointers at BOTH call sites.
        vd.launch('all_gather', list(self.b.unbind()), [x+3])
        return self.a+self.b

    with torch.inference_mode():
      model = Chain()
      source = torch.arange(17, dtype=torch.float32)+rank*100
      capture = GraphCapture('resident-collective-chain')
      capture.capture_torch(model, source)
      executable = capture.compile_torch(native_pointwise=True, borrow_outputs=True,
                                          native_operators=vd.native_operators())
      assert max(executable.allocator_policy['native_island_sizes']) >= 5
      layout = executable.memory_program.program
      windows = [binding for name,binding in layout.bindings.items()
                 if name.startswith('collective-workspace:')]
      assert len(windows) == 2
      assert (windows[0].slot,windows[0].view_offset_bytes) == (windows[1].slot,windows[1].view_offset_bytes)
      before = vd.statistics()
      for iteration in range(4):
        if size > 1 and rank == iteration % size:
          time.sleep(0.001)
        actual = executable(source+iteration)
        expected = torch.stack([3*(torch.arange(17)+peer*100+iteration)+5 for peer in range(size)])
        assert torch.equal(actual, expected)
      after = vd.statistics()
      assert after['calls']-before['calls'] == 8
      assert after['capacity_growths'] == before['capacity_growths']

      # Model-level admission must skip provider-owned capacity provisioning
      # for workspaces already included in its joint graph memory plan.
      from vecops.graph.prepared import PreparedSession

      class Gather(torch.nn.Module):
        def forward(self, x):
          result = torch.empty((size, x.numel()), dtype=x.dtype, device=x.device)
          vd.launch('all_gather', list(result.unbind()), [x])
          return result

      session, gather = PreparedSession(), Gather()

      def model_gather(x):
        return session.call('model-gather', gather, gather.forward, x,
                            native_operators=vd.native_operators())

      try:
        with session.scope(prepare=True):
          session.prepare_metadata_model(model_gather, source)
        assert any(name.startswith('collective-workspace:') for name in session.resource_program.bindings)
        with session.scope():
          expected = torch.stack([torch.arange(17) + peer*100 for peer in range(size)])
          assert torch.equal(model_gather(source), expected)
      finally:
        session.close()
      # Closing another graph on this group must neither replace nor clear
      # the standalone graph's imported workspace.
      assert torch.equal(executable(source),torch.stack(
          [3*(torch.arange(17)+peer*100)+5 for peer in range(size)]))

      # Ragged/zero traffic also retains strided destination semantics.
      class Ragged(torch.nn.Module):
        def __init__(self):
          super().__init__()
          self.out = [torch.empty((peer+rank)%3, 6)[:, ::2] for peer in range(size)]

        def forward(self, x):
          vd.launch('all_to_all', self.out, list(x))
          return self.out

      sends = [torch.full(((rank+peer)%3, 3), rank*10+peer, dtype=torch.float32) for peer in range(size)]
      ragged = GraphCapture('resident-ragged')
      ragged.capture_torch(Ragged(), sends)
      replay = ragged.compile_torch(native_operators=vd.native_operators())
      assert any(name.startswith('collective-workspace:') for name in replay.memory_program.program.bindings)
      seen_growths = vd.statistics()['capacity_growths']
      for iteration in range(3):
        result = replay([x+iteration for x in sends])
        for peer, x in enumerate(result):
          assert torch.equal(x, torch.full_like(x, peer*10+rank+iteration))
      assert vd.statistics()['capacity_growths'] == seen_growths
      replay.close()
      assert not replay.memory_program._derived_bindings

      def sum_and_barrier(x):
        vd.launch('sum', [x], [x])
        vd.launch('barrier', [], [])
        return x
      summed = GraphCapture('resident-sum-and-barrier')
      summed.capture_torch(sum_and_barrier, source.clone())
      reduce_replay = summed.compile_torch(native_operators=vd.native_operators())
      assert max(reduce_replay.allocator_policy['native_island_sizes']) >= 2
      for iteration in range(3):
        expected = sum(torch.arange(17)+peer*100+iteration for peer in range(size))
        assert torch.equal(reduce_replay(source+iteration), expected)

      import vecops.language as T

      @T.jit(out_idx=[1])
      def pack_factory(peers, delay):
        Peers, Delay = peers, delay
        Count, Stride = T.dynamic(lower=0), T.dynamic(lower=0)
        @T.template(source=str(Path(__file__).with_name('ResidentPeerPack.cpp')))
        def kernel(addresses: T.Tensor((Peers,), (1,), T.int64),
                   out: T.Tensor((Peers, Count), (Stride, 1), T.float32)):
          Delay
        return kernel

      pack = pack_factory(size, int(rank == size-1))
      for count in (0, 17):
        sample = torch.arange(count, dtype=torch.float32)+rank*100
        # Materialize the real consumer bridge before graph capture.
        pack.explicit_torch_function()(torch.tensor([sample.data_ptr()]*size), torch.empty(size, count))
        operation, specs = pack.explicit_torch_binding()

        class Borrowed(torch.nn.Module):
          def __init__(self):
            super().__init__()
            self.a, self.b = torch.empty(size, count), torch.empty(size, count)

          def forward(self, x):
            vd.consume_all_gather(x+1, self.a, operation._schema.name, specs, owners=(pack,), read_passes=1)
            vd.consume_all_gather(x+3, self.b, operation._schema.name, specs, owners=(pack,), read_passes=1)
            return self.a+self.b

        borrowed = GraphCapture('resident-borrowed-consumers')
        borrowed.capture_torch(Borrowed(), sample)
        replay = borrowed.compile_torch(native_pointwise=True, borrow_outputs=True,
                                        native_operators=vd.native_operators())
        assert max(replay.allocator_policy['native_island_sizes']) >= (4 if count == 0 else 5), (rank, count, replay.allocator_policy)
        for iteration in range(3):
          actual = replay(sample+iteration)
          expected = torch.stack([2*(torch.arange(count)+peer*100+iteration)+4 for peer in range(size)])
          assert torch.equal(actual, expected)

      # Native producers write shared pages directly. The consumer reads the
      # page-padded view and computes a private result before lease retirement.
      from vecops.graph._pointwise import kernel
      from vecops._arm_vector_state import get_vector_state

      def neg_into(source, destination):
        compiled = kernel(6, source.shape, source.stride(), 'float32',
                          source.shape, source.stride(), 'float32',
                          destination.shape, destination.stride(), 'float32',
                          2, get_vector_state().env_token)
        sample = torch.empty_strided(source.shape, source.stride(), dtype=source.dtype).zero_()
        out = torch.empty_strided(destination.shape, destination.stride(), dtype=destination.dtype)
        compiled.explicit_torch_function()(sample, sample, out, 0.)
        operation, specs = compiled.explicit_torch_binding()
        return lambda x, out: operation(x, x, out, 0., *specs)

      for kind, placement in (('all_gather', 'source'), ('all_to_all', 'source'),
                              ('all_to_all', 'destination')):
        region = vd.PageExchange((4097,), torch.float32, slots=2,
                                 operation=kind, placement=placement)
        producer, consumer = region.producer(1), region.consumer(1)
        assert consumer.stride(0)*4 % os.sysconf('SC_PAGE_SIZE') == 0
        gathered = kind == 'all_gather'
        assert producer.shape == ((4097,) if gathered else (size, 4097))
        row = torch.arange(4097, dtype=torch.float32)
        inp = row + rank*10000 if gathered else row + rank*10000 + torch.arange(size)[:, None]*5000
        result = torch.empty_like(consumer, memory_format=torch.contiguous_format)
        produce, consume = neg_into(inp, producer), neg_into(consumer, result)

        def exchange_graph(x):
          region.begin(1)
          produce(x, producer)
          region.publish(1)
          consume(consumer, result)
          region.retire(1)
          return result

        graph = GraphCapture('resident-page-exchange')
        graph.capture_torch(exchange_graph, inp)
        exchange_replay = graph.compile_torch(native_operators=vd.native_operators())
        assert max(exchange_replay.allocator_policy['native_island_sizes']) >= 5
        before = vd.statistics()
        for iteration in range(9):
          expected = row + torch.arange(size)[:, None]*10000 + (0 if gathered else rank*5000) + iteration
          assert torch.equal(exchange_replay(inp+iteration), expected)
        after = vd.statistics()
        assert after['copy_bytes'] == before['copy_bytes']
        assert after['capacity_growths'] == before['capacity_growths']
      dist.barrier()
      if size == 1:
        vd.backend().abort()
      else:
        # Only the delayed rank fails, on lane 1 reading rank 1's snapshot.
        # Its peers reach the next collective and must observe the abort;
        # its other local lane must leave the cancelled barrier as well.
        failed_source = sample-1000 if rank == 1 else sample
        with pytest.raises(RuntimeError, match='aborted|cancelled|failed|failure'):
          replay(failed_source)
      with pytest.raises(RuntimeError, match='aborted|cancelled|failed'):
        executable(source)
  finally:
    dist.destroy_process_group()


@pytest.mark.parametrize('size', [1, 3])
@pytest.mark.parametrize('provider', ['native', 'torch-resident'])
def test_resident_collectives(size, provider, tmp_path):
  import torch.multiprocessing as mp
  from vecops.distributed._build import load
  load()
  early_snapshot = 'false' if size > 1 and provider == 'native' else 'true'
  (tmp_path/'store.toml').write_text(f'[communication]\nearly_snapshot={early_snapshot}\n')
  mp.spawn(_worker, args=(size, str(tmp_path/'store'), provider), nprocs=size, join=True)
