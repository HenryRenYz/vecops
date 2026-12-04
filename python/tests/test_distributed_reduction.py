# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
import os


def _reduce(rank, size, store, policy, capacity):
  import torch
  import torch.distributed as dist
  import vecops.distributed as vd

  os.environ['VECOPS_MEMORY_CAPACITY_DIRECTORY'] = capacity
  torch.set_num_threads(2)
  vd.register_backend()
  dist.init_process_group('vecops', rank=rank, world_size=size, init_method=f'file://{store}',
                          pg_options=vd.Options(config=policy, threads=2))
  try:
    cases = (
        (torch.int64, dist.ReduceOp.SUM, 6),
        (torch.int32, dist.ReduceOp.PRODUCT, 6),
        (torch.float64, dist.ReduceOp.MIN, 1),
        (torch.float32, dist.ReduceOp.MAX, 3),
        (torch.float32, dist.ReduceOp.SUM, 6),
        (torch.float16, dist.ReduceOp.SUM, 6),
        (torch.bfloat16, dist.ReduceOp.PRODUCT, 6))
    for dtype, operation, expected in cases:
      backing = torch.full((5, 46), -7, dtype=dtype)
      values = backing[:, ::2]
      for generation in range(2):
        values.fill_(rank + 1)
        dist.all_reduce(values, op=operation)
        assert torch.equal(values, torch.full_like(values, expected)), (rank, dtype, operation, generation)
        assert (backing[:, 1::2] == -7).all()
      dist.all_reduce(values[:0], op=operation)
    backing = torch.full((98,), rank + 1, dtype=torch.int64)
    source, destination = backing[:-1], backing[1:]
    plan = vd.backend().prepare('sum', [destination], [source], [], [], 0)
    torch.ops.vecops_comm.run.default(plan, [destination], [source])
    assert torch.equal(destination, torch.full_like(destination, 6))
    assert backing[0].item() == rank + 1
  finally:
    dist.destroy_process_group()


def test_host_reduction_uses_bounded_tiles_and_preserves_strided_destinations(tmp_path):
  import torch.multiprocessing as mp
  from vecops.distributed._build import load

  load()
  capacity = tmp_path / 'capacity'
  capacity.mkdir(mode=0o700)
  policy = tmp_path / 'comm.toml'
  policy.write_text('schema = "communication-policy/0.1"\n[communication]\nchunk_bytes = 128\n')
  mp.spawn(_reduce, args=(3, str(tmp_path / 'store'), str(policy), str(capacity)), nprocs=3, join=True)


def _resident_sum(rank, store, policy, capacity, cpu_lists):
  import time
  os.sched_setaffinity(0, cpu_lists[rank])
  os.environ.update(VECOPS_THREAD_POOL='torch-resident', VECOPS_NUM_THREADS='2',
                    OMP_WAIT_POLICY='PASSIVE',
                    VECOPS_THREAD_POOL_CPU_LIST=','.join(map(str, cpu_lists[rank])),
                    VECOPS_MEMORY_CAPACITY_DIRECTORY=capacity)
  import torch
  import torch.distributed as dist
  import vecops.distributed as vd
  from vecops.graph import GraphCapture
  from vecops.graph._metadata import bind_metadata, metadata_mode

  torch.set_num_threads(2)
  vd.register_backend()
  dist.init_process_group('vecops', rank=rank, world_size=3, init_method=f'file://{store}',
                          pg_options=vd.Options(config=policy, threads=2))
  try:
    vd.backend().configure_routes({}, {16393 * 4: 2})
    legacy_plans = vd.statistics()['plans']
    executables = []
    for count in (17, 16393):
      def operands(round, count=count):
        backing = torch.empty(count+2)
        source = backing[1:-1]
        target = source if count == 17 else backing[2:]
        source.fill_(rank+round)
        source[0] = (2**24, -2**24, 1)[rank]
        source[1] = -0.0
        source[2] = (float('inf'), -float('inf'), 0)[rank]
        source[3] = float('nan') if rank == 1 else 1
        return target, source

      def reduce(target, source):
        vd.launch('sum', [target], [source])
        return target

      examples = operands(0)
      eager_plan = vd.backend().prepare('sum', [examples[0]], [examples[1]], [], [], 0)
      capture = GraphCapture(f'resident-sum-{count}')
      with metadata_mode() as mode:
        # Preserve the exact alias relationship even for input and output
        # whose storage offsets differ.
        fakes = tuple(mode.from_tensor(value) for value in examples)
        capture.capture_torch_metadata(reduce, *fakes)
      bind_metadata(capture, examples)
      graph = capture.compile_torch(native_operators=vd.native_operators())
      executables.append((graph, eager_plan, operands, count))

    typed = []
    for dtype, kind in ((torch.uint8, 'sum'), (torch.int8, 'product'), (torch.int16, 'min'),
                        (torch.int32, 'max'), (torch.int64, 'sum'), (torch.float32, 'max'),
                        (torch.float64, 'min'), (torch.float32, 'sum'), (torch.float16, 'sum'),
                        (torch.float16, 'max'), (torch.bfloat16, 'product'), (torch.bfloat16, 'min')):
      def views(dtype=dtype, source_rank=rank):
        storage = torch.full((13, 34), 71, dtype=dtype)
        target, source = storage[:, 1::2], storage[:, ::2]
        source.fill_(120 - source_rank * 3)
        if dtype.is_floating_point:
          source[0, 0] = float('nan') if source_rank == 1 else 1.0
          source[0, 1] = -0.0 if source_rank % 2 == 0 else 0.0
        return target, source

      def operation(target, source, kind=kind):
        return vd.launch(kind, [target], [source], output=target)

      examples = views()
      eager = vd.backend().prepare(kind, [examples[0]], [examples[1]], [], [], 0)
      capture = GraphCapture(f'strided-resident-{str(dtype)}-{kind}')
      with metadata_mode() as mode:
        capture.capture_torch_metadata(operation, *(mode.from_tensor(value) for value in examples))
      bind_metadata(capture, examples)
      graph = capture.compile_torch(native_operators=vd.native_operators())
      typed.append((graph, eager, views, kind))

    def twice(value):
      vd.launch('sum', [value], [value])
      return vd.launch('sum', [value], [value], output=value)

    input_example = torch.empty(19)[1:-1]
    same_shape = GraphCapture('reused-reduction-transport')
    with metadata_mode() as mode:
      same_shape.capture_torch_metadata(twice, mode.from_tensor(input_example))
    bind_metadata(same_shape, (input_example,))
    repeated = same_shape.compile_torch(native_operators=vd.native_operators())
    assert vd.statistics()['plans'] == legacy_plans
    vd.seal()
    before = vd.statistics()['capacity_growths']
    for graph, eager_plan, operands, count in executables:
      for round in range(4):
        reference_input = operands(round)[1].clone()
        reference = torch.empty_like(reference_input)
        torch.ops.vecops_comm.run.default(eager_plan, [reference], [reference_input])
        target, source = operands(round)
        if rank == round % 3:
          time.sleep(0.001)
        result = graph(target, source)
        assert result.data_ptr() == target.data_ptr()
        assert torch.equal(result.isnan(), reference.isnan())
        valid = ~reference.isnan()
        assert torch.equal(result.view(torch.int32)[valid], reference.view(torch.int32)[valid])
        assert result[0] == 1 and result.view(torch.int32)[1] == 0
      actions = graph.native_graph_actions()
      assert len(actions) == 1 and actions[0][1] == 'comm.reduce', actions
      assert actions[0][-1] == 4 * (2 if count == 17 else 3), actions
      graph.close()
    for graph, eager, views, kind in typed:
      reference, reference_input = views()
      torch.ops.vecops_comm.run.default(eager, [reference], [reference_input])
      target, source = views()
      saved = source.clone()
      actual = graph(target, source)
      assert actual.data_ptr() == target.data_ptr()
      operands_by_rank = [views(source_rank=peer)[1] for peer in range(3)]
      combine = {'sum': torch.add, 'product': torch.mul, 'min': torch.minimum, 'max': torch.maximum}[kind]
      expected = operands_by_rank[0]
      if actual.dtype == torch.float32 and kind == 'sum':
        expected = torch.zeros_like(expected) + expected
      for operand in operands_by_rank[1:]:
        expected = combine(expected, operand)
      assert torch.allclose(reference, expected, rtol=0, atol=0, equal_nan=True)
      assert torch.allclose(actual, expected, rtol=0, atol=0, equal_nan=True)
      assert torch.allclose(source, saved, rtol=0, atol=0, equal_nan=True)
      if actual.dtype.is_floating_point:
        assert torch.equal(actual.signbit(), reference.signbit())
      assert any(binding.endswith('/reduction-scratch') for binding in graph.memory_program.program.bindings)
      actions = graph.native_graph_actions()
      assert len(actions) == 1 and actions[0][1] == 'comm.reduce' and actions[0][-1] >= 3, actions
      graph.close()
    for generation in range(3):
      value = torch.empty(19)[1:-1].fill_(rank+generation)
      expected = 3 * (3 * generation + 3)
      assert torch.equal(repeated(value), torch.full_like(value, expected))
    assert [action[1] for action in repeated.native_graph_actions()] == ['comm.reduce', 'comm.reduce']
    repeated.close()
    assert vd.statistics()['capacity_growths'] == before
  finally:
    dist.destroy_process_group()


def test_resident_float32_sum_keeps_order_and_runs_visible_grids(tmp_path):
  import pytest
  import torch.multiprocessing as mp
  from vecops.distributed._build import load

  cpus = sorted(os.sched_getaffinity(0))
  if len(cpus) < 6:
    pytest.skip('resident reduction requires two compute CPUs per rank')
  capacity = tmp_path / 'capacity'
  capacity.mkdir(mode=0o700)
  policy = tmp_path / 'comm.toml'
  policy.write_text('schema = "communication-policy/0.1"\n[communication]\nchunk_bytes = 4096\n')
  cpu_lists = [cpus[2*rank:2*rank+2] for rank in range(3)]
  load()
  mp.spawn(_resident_sum,
           args=(str(tmp_path / 'store'), str(policy), str(capacity), cpu_lists),
           nprocs=3, join=True)
