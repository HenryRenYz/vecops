# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""One loaded variant, many concrete inputs and explicit guard failures."""
import gc
import weakref

import pytest
import torch
import vecops


def test_static_invocation_guards_retirement_and_lifetime():
  @vecops.region
  def step(x, y):
    return (x + y).relu()

  x = torch.rand(3, 5)
  ref = weakref.ref(x)
  y = torch.ones_like(x)
  with vecops.compile(step) as run:
    assert run.explain(x, y)['reason'] == 'empty'
    handle = run.prepare(x, y)
    out = handle(x, y)
    before = out.clone()
    assert run.prepare(x + 1, y) is handle
    torch.testing.assert_close(run(x + 1, y), before + 1)
    torch.testing.assert_close(out, before)
    with pytest.raises(ValueError, match='guard'):
      handle(y, y)
    with pytest.raises(ValueError, match='guard'):
      handle(x[:2], y[:2])
    del x
    gc.collect()
    assert ref() is None
    run(y[:2], torch.ones_like(y)[:2])
    with pytest.raises(RuntimeError, match='retired'):
      handle(y, y)
  with pytest.raises(RuntimeError, match='closed'):
    run(y, y)


def test_dynamic_workspace_and_views_keep_one_native_executable():
  size = vecops.Dim('M', min=0, max=33)
  def f(x, y):
    return {'rows': ((x + y).relu() * 2).reshape(x.shape[0], 2, 4)}

  with vecops.compile(f, dynamic_shapes={'x': {0: size}, 'y': {0: size}}) as run:
    handle = None
    for rows in (0, 1, 15, 16, 17, 32, 33, 1):
      x, y = torch.randn(rows, 8), torch.randn(rows, 8)
      if handle is None:
        handle = run.prepare(x, y)
      assert run.prepare(x, y) is handle
      torch.testing.assert_close(handle(x, y), f(x, y), rtol=0, atol=0)
    stats = run.explain(x, y)
    assert stats['loads'] == 1 and stats['workspace_bytes'] > 0 and stats['invocations'] == 8
    with pytest.raises(ValueError, match='violates'):
      handle(torch.randn(34, 8), torch.randn(34, 8))
    with pytest.raises(ValueError, match='violates'):
      handle(x, torch.randn(4, 8))
    with pytest.raises(ValueError, match='overlap'):
      handle(x, x)
    with pytest.raises(ValueError, match='compact'):
      handle(torch.randn(2, 8)[1:], y)
    with pytest.raises(ValueError, match='guard'):
      handle(torch.randn(1, 9), torch.randn(1, 9))
    torch.testing.assert_close(handle(x, y), f(x, y))


def test_dynamic_internal_axis_multidimensional_output_and_state():
  size = vecops.Dim('N', min=1, max=24)
  model = torch.nn.Linear(8, 6).eval()
  with vecops.compile(model, dynamic_shapes={'input': {1: size}}) as run:
    for n in (5, 17, 1):
      x = torch.randn(3, n, 8)
      torch.testing.assert_close(run(x), model(x))
    handle = run.prepare(x)
    with torch.no_grad():
      model.weight.add_(1)
    assert run.explain(x)['reason'] == 'bindings'
    with pytest.raises(ValueError, match='bindings'):
      handle(x)
    torch.testing.assert_close(run(x), model(x))


def test_guard_python_branch_before_zero_one_specialization():
  def f(x):
    return x + 1 if x.shape[0] == 1 else x - 1
  with vecops.compile(f, dynamic_shapes={'x': {0: vecops.Dim('M', max=12)}}, max_variants=2) as run:
    handle = run.prepare(torch.ones(1, 4))
    for n in (1, 0, 2, 8, 1, 12):
      x = torch.ones(n, 4)
      torch.testing.assert_close(run(x), f(x))
    assert run.explain(x)['exports'] == 2
    with pytest.raises(ValueError, match='inputs'):
      handle(x)


def test_scan_invariants_and_empty_rows():
  calls = []
  def body(carry, row, scale):
    calls.append(row)
    return carry + row * scale
  assert vecops.scan(body, 0, torch.arange(0), invariants=(2,)) == 0 and not calls
  assert vecops.scan(body, 0, torch.arange(4), invariants=(2,)) == 12 and len(calls) == 4


@pytest.mark.parametrize('dsl', [False, True])
def test_alignment_bound_is_native_and_capacity_uses_last_valid_extent(dsl):
  import vecops.language as T

  dim = (T.dynamic(T.Const(8), T.Const(6), T.Const(37)) if dsl else
         vecops.Dim('M', alignment=8, min=6, max=37))

  def f(x, y):
    return (x + y).relu()
  with vecops.compile(f, dynamic_shapes={'x': {0: dim}, 'y': {0: dim}}) as run:
    def operands(n):
      return torch.randn(n, 32), torch.randn(n, 32)
    handle = run.prepare(*operands(8))
    for n in [8, 16, 24, 32]:
      args = operands(n)
      torch.testing.assert_close(handle(*args), f(*args))
    program = run._program
    assert program.bound[0].numel() == 32 * 32
    for n in [0, 7, 9, 33, 40]:
      args = operands(n)
      with pytest.raises(ValueError, match='violates'):
        handle(*args)
      # Exercise the C++ ABI even with the high-level checks bypassed.
      with pytest.raises(RuntimeError, match='dynamic axis guard'):
        program.executor.run([*args, *program.bound])
    with pytest.raises(RuntimeError, match='dynamic axis guard'):
      program.executor.run([operands(8)[0], operands(24)[1], *program.bound])
    assert handle is run.prepare(*operands(32))


@pytest.mark.parametrize('bounds,sizes', [
    ((16, 0, 16), (0, 16)), ((16, 10, 19), (16,)), ((1, 0, 1), (1, 0)),
    ((4,), (0, 4, 1024))])
def test_dsl_profile_edges(bounds, sizes):
  import vecops.language as T

  with vecops.compile(lambda x: (x + 2).relu(), dynamic_shapes={'x': {0: T.dynamic(*bounds)}}) as run:
    for n in sizes:
      x = torch.rand(n, 7)
      torch.testing.assert_close(run(x), x + 2)
    assert run.explain(x)['loads'] == 1
    if len(bounds) == 1:
      assert run.explain(x)['workspace_bytes'] == 0


@pytest.mark.parametrize('alignment,lo,hi', [(3, 0, 16), (0, 0, 16), (8, 9, 15), (4, 10, 8)])
def test_empty_or_invalid_axis_contract(alignment, lo, hi):
  with pytest.raises(ValueError):
    vecops.Dim('M', alignment=alignment, min=lo, max=hi)


def test_aligned_axis_drives_native_blocked_reshape():
  import vecops.language as T

  def f(x):
    return x.reshape(x.shape[0] // 8, 8, 4).sum(dim=1)

  with vecops.compile(f, dynamic_shapes={'x': {0: T.dynamic(8, 0, 35)}}) as run:
    handle = run.prepare(torch.rand(8, 4))
    for n in (0, 8, 32, 16):
      x = torch.rand(n, 4)
      torch.testing.assert_close(handle(x), f(x), atol=0, rtol=0)
      assert run.prepare(x) is handle


def test_two_independent_axes_broadcast_and_dynamic_alias_guard():
  import vecops.language as T

  def f(x, y):
    return (x + y).relu() - 1

  rows, cols = T.dynamic(2, 0, 10), vecops.Dim('N', alignment=4, min=1, max=19)
  with vecops.compile(f, dynamic_shapes={'x': {0: rows}, 'y': {1: cols}}) as run:
    for n, m in [(2, 4), (0, 4), (2, 16), (8, 12), (10, 8)]:
      x, y = torch.rand(n, 1), torch.rand(1, m)
      torch.testing.assert_close(run(x, y), f(x, y), rtol=0, atol=0)
    assert run.explain(x, y)['loads'] == 1
    backing = bytearray(32)
    x = torch.frombuffer(backing, dtype=torch.float32).reshape(8, 1)
    y = torch.frombuffer(backing, dtype=torch.float32).reshape(1, 8)
    with pytest.raises(ValueError, match='overlap'):
      run(x, y)
    with pytest.raises(RuntimeError, match='alias'):
      run._program.executor.run([x, y, *run._program.bound])


def test_decorated_function_survives_preparation_and_repeated_invocations():
  from vecops.graph.prepared import PreparedSession, SessionPolicy

  @vecops.region(name='functional', invariants=('bias',), borrow_outputs=True)
  def f(x, bias=1):
    return (x + bias).relu()

  class Model(torch.nn.Module):
    def forward(self, x):
      return f(bias=1, x=x)

  pool, *_ = vecops.memory.default_runtime().view().allocatable_pools
  session = PreparedSession(policy=SessionPolicy(framework_pool=lambda: pool))
  model = Model()
  try:
    with torch.inference_mode(), vecops.BuildSession(parallelism=2) as build:
      with session.scope(prepare=True):
        session.prepare_metadata_model(model, torch.randn(8))
      build.seal()
      for _ in range(2):
        x = torch.randn(8)
        with session.scope():
          torch.testing.assert_close(model(x), (x + 1).relu())
          stats = vecops.region_stats()
          assert stats['managed'] and stats['regions']['functional']['calls'] >= 1
      assert vecops.region_stats()['regions'] == {}
  finally:
    session.close()


def test_blocked_intermediate_uses_aligned_capacity_and_current_quotient():
  dim = vecops.Dim('M', alignment=8, min=0, max=35)

  def f(x):
    return (x.reshape(x.shape[0] // 8, 8, 4) + 2).relu().sum(dim=1)

  with vecops.compile(f, dynamic_shapes={'x': {0: dim}}) as run:
    handle = run.prepare(torch.rand(8, 4))
    assert [x.numel() for x in run._program.bound] == [32 * 4, 32 * 4]
    for n in (0, 8, 32, 16):
      x = torch.randn(n, 4)
      torch.testing.assert_close(handle(x), f(x), atol=0, rtol=0)


def test_dynamic_method_uses_owner_state_and_scalar_overload():
  class Block(torch.nn.Module):
    def __init__(self):
      super().__init__()
      self.register_buffer('bias', torch.arange(4))

    @vecops.region
    def update(self, x):
      return (x + self.bias) // 2

  block = Block()
  with vecops.compile(block.update, dynamic_shapes={'x': {0: vecops.Dim('M', max=12)}}) as run:
    for n in (0, 1, 4, 12):
      x = torch.randint(-8, 8, (n, 4))
      torch.testing.assert_close(run(x), block.update(x))
    assert run.explain(x)['loads'] == 1
    block.bias.add_(2)
    assert run.explain(x)['reason'] == 'bindings'


def test_dynamic_slice_zero_start_with_aligned_quotient():
  def f(x):
    return x[:x.shape[0] // 2]

  with vecops.compile(f, dynamic_shapes={'x': {0: vecops.Dim('M', alignment=2, max=10)}}) as run:
    for n in (2, 0, 6, 10):
      x = torch.randn(n, 4)
      torch.testing.assert_close(run(x), f(x))
    assert run.explain(x)['loads'] == 1


def test_graph_dimension_matches_dsl_constraint_order_and_rejects_transform_contexts():
  dim = vecops.Dim('M', 4, -8, 13)
  assert [n for n in range(-8, 17) if dim.accepts(n)] == [0, 4, 8, 12]
  with vecops.compile(lambda x: x + 1, dynamic_shapes={'x': {0: dim}}) as run:
    x = torch.randn(4, 8)
    handle = run.prepare(x)
    with torch.autocast('cpu'), pytest.raises(RuntimeError, match='autocast'):
      handle(x)
    torch.testing.assert_close(handle(x), x + 1)


def test_multiple_static_variants_are_retired_in_lru_order():
  with vecops.compile(torch.relu, max_variants=2) as worker:
    a, b, c = (torch.randn(n) for n in (5, 11, 23))
    ha = worker.prepare(a)
    hb = worker.prepare(b)
    assert worker.explain(a)['hit']
    torch.testing.assert_close(ha(a), a.relu())
    worker(c)
    with pytest.raises(RuntimeError, match='retired'):
      hb(b)
    assert worker.prepare(a) is ha
    assert worker.explain(a)['loads'] == 3


def test_bounded_buckets_select_independent_workspace_and_guard_native_lengths():
  n = vecops.Dim('n', alignment=8, min=1, max=96, buckets=(32, 64))
  def run(x, y):
    return (x + y).relu()
  with vecops.compile(run, dynamic_shapes={'x': {0: n}, 'y': {0: n}}, max_variants=2) as worker:
    def inputs(count):
      return torch.randn(count, 256), torch.randn(count, 256)
    for size in (16, 32, 40, 64, 8, 48):
      args = inputs(size)
      torch.testing.assert_close(worker(*args), run(*args))
    assert worker.explain(*inputs(8))['loads'] == 2
    assert worker.explain(*inputs(16))['workspace_bytes'] < worker.explain(*inputs(48))['workspace_bytes']
    with pytest.raises(ValueError, match='violates'):
      worker(*inputs(33))
    with pytest.raises(ValueError, match='violates'):
      worker(*inputs(104))
    with pytest.raises(ValueError, match='violates'):
      worker(inputs(16)[0], inputs(32)[1])
  for caps in ((7,), (64, 8), (8, 8), (104,)):
    with pytest.raises(ValueError, match='capacities'):
      vecops.Dim('n', alignment=8, max=96, buckets=caps)


def test_rejected_handle_call_does_not_promote_a_variant():
  with vecops.compile(torch.relu, max_variants=2) as run:
    a, b, c = (torch.randn(n) for n in (5, 11, 23))
    ha, hb = run.prepare(a), run.prepare(b)
    with pytest.raises(ValueError, match='inputs'):
      ha(b)
    run.prepare(c)
    with pytest.raises(RuntimeError, match='retired'):
      ha(a)
    torch.testing.assert_close(hb(b), b.relu())


def test_capacity_pressure_retries_without_retained_variants(monkeypatch):
  from vecops.graph import compiled
  original = compiled._static
  calls = []
  def limited(*args):
    calls.append(1)
    if len(calls) == 2:
      raise MemoryError('temporary capacity')
    return original(*args)
  monkeypatch.setattr(compiled, '_static', limited)
  with vecops.compile(torch.relu, max_variants=2) as run:
    a, b = torch.randn(5), torch.randn(11)
    ha = run.prepare(a)
    torch.testing.assert_close(run(b), b.relu())
    assert len(calls) == 3
    with pytest.raises(RuntimeError, match='retired'):
      ha(a)


@pytest.mark.parametrize('size', [0, 16])
def test_dynamic_guards_observable_strides_even_on_empty_and_unit_axes(size):
  def body(x):
    return x + x.stride(1)
  bad = torch.ones(size).as_strided((size, 1), (1, 53))
  with vecops.compile(body, dynamic_shapes={'x': {0: vecops.Dim('N', max=64)}}) as run:
    with pytest.raises(ValueError, match='compact'):
      run.prepare(bad)
    handle = run.prepare(torch.ones(8, 1))
    assert not run.explain(bad)['hit']
    with pytest.raises(ValueError, match='compact'):
      handle(bad)
    with pytest.raises(RuntimeError, match='layout guard'):
      run._program.executor.run([bad, *run._program.bound])


def test_anonymous_dimension_is_not_a_user_symbol():
  import vecops.language as T
  shapes = {'x': {0: T.any}, 'y': {0: vecops.Dim('_axis_x_0', min=-2**63)}}
  with vecops.compile(lambda x, y: (x + 1, y + 2), dynamic_shapes=shapes) as run:
    a, b = torch.randn(2), torch.randn(3)
    torch.testing.assert_close(run(a, b), (a + 1, b + 2))


def test_shape_facts_prune_branch_and_reuse_export_across_evictions():
  def body(x):
    if x.size(0) % 8 == 0 and x.shape[0] >= 8:
      return (x[::2] + 1).relu()
    return x - 1
  axis = vecops.Dim('N', 8, 1, 1024, buckets=(32, 64))
  with vecops.compile(body, dynamic_shapes={'x': {0: axis}}, max_variants=2) as run:
    for n in (8, 48, 128, 8):
      x = torch.randn(n, 64)
      torch.testing.assert_close(run(x), body(x))
      assert run.explain(x)['workspace_bytes'] > 0
    info = run.explain(x)
    assert info['exports'] == 1 and info['loads'] == 4


def test_dynamic_growth_and_aliased_lifetimes():
  def body(x):
    y = (x + 1).view(-1)
    z = (x * 5).view(-1)
    return y - z
  with vecops.compile(body, dynamic_shapes={'x': {0: vecops.Dim('n', 8, buckets=(64,))}}) as run:
    for n in (80, 88, 96, 128, 136, 256):
      x = torch.randn(n, 16)
      torch.testing.assert_close(run(x), body(x))
      assert run.explain(x)['workspace_bytes'] > 0
    assert run.explain(x)['loads'] == 2 and run.explain(x)['exports'] == 1


def test_dynamic_scan_specializes_fixed_trip_counts_before_replay():
  def body(x, start):
    return vecops.scan(lambda carry, row: carry + row, start, x)
  with vecops.compile(body, dynamic_shapes={'x': {0: vecops.Dim('n', 2, 2, 16)}}, max_variants=2) as run:
    for n in (4, 6, 4):
      x, start = torch.randn(n, 16), torch.randn(16)
      torch.testing.assert_close(run(x, start), body(x, start))
    assert run.explain(x, start)['loads'] == 2
    assert run.explain(x, start)['specialization'] == 'scan'
    assert run.explain(x, start)['exports'] == 1
    with pytest.raises(ValueError, match='violates'):
      run(torch.randn(3, 16), start)


def test_dense_permutation_and_symbolic_scalar_relocation():
  def body(x):
    return (x + x.stride(1)).relu()

  with vecops.compile(body, dynamic_shapes={'x': {0: vecops.Dim('n', min=2, max=64)}},
                      max_variants=2) as run:
    for n in (4, 16, 32):
      x = torch.randn(16, n).T
      torch.testing.assert_close(run(x), body(x))
    assert run.explain(x)['loads'] == 1
    with pytest.raises(RuntimeError, match='layout guard'):
      run._program.executor.run([x.contiguous(), *run._program.bound])
    torch.testing.assert_close(run(x.contiguous()), body(x.contiguous()))
    assert run.explain(x)['loads'] == 2


@pytest.mark.parametrize('counted', [torch.nonzero, lambda x: x.masked_select(x > 0)])
def test_counted_outputs_use_actual_length_in_bounded_followers(counted):
  def body(x):
    return (counted(x) + 1).abs()

  with vecops.compile(body, dynamic_shapes={'x': {0: vecops.Dim('n', min=2, max=64)}}) as run:
    held = []
    for x in (torch.ones(5, 8), torch.zeros(5, 8), torch.randn(64, 8), torch.ones(2, 8)):
      held.append((run(x), body(x)))
    for actual, expected in held:
      torch.testing.assert_close(actual, expected)
    info = run.explain(x)
    assert info['loads'] == 1 and info['workspace_bytes'] > 0 and info['framework_outputs']


def test_shape_pruning_is_sound_over_aligned_domains():
  """Every value represented by an aligned axis must survive each refinement."""
  import operator
  from vecops.graph._shape_facts import IntegerFacts, binary, literal

  def check(fact, value):
    assert fact.lower <= value <= fact.upper
    assert (value - fact.residue) % fact.divisor == 0 if fact.divisor else value == fact.residue

  for alignment in (1, 2, 4, 8, 16):
    for low, high in ((-5, 35), (1, 48), (16, 16)):
      axis = vecops.Dim('rows', alignment, low, high)
      values = range(axis.first, axis.last + 1, axis.alignment)
      domain = IntegerFacts(axis.first, axis.last, alignment)
      for offset in (-9, 0, 3):
        shifted = binary('add', domain, literal(offset))
        for k in (1, 2, 3, 7, 8, 16):
          for op, evaluate in (('mod', operator.mod), ('floordiv', operator.floordiv),
                               ('bit_and', operator.and_), ('min', min), ('max', max)):
            result = binary(op, shifted, literal(k))
            proof = binary('eq', result, literal(0))
            for n in values:
              value = evaluate(n + offset, k)
              check(result, value)
              if proof is not None and proof.constant is not None:
                assert bool(proof.constant) == (value == 0)
  assert binary('mul', IntegerFacts(0, 2**62), literal(2)) is None
  assert binary('floordiv', domain, IntegerFacts(0, 1)) is None


def test_dynamic_tree_keeps_one_symbolic_program_across_lengths():
  import vecops
  dim = vecops.Dim('tokens', min=4, max=32, alignment=4)
  def model(batch):
    return (batch['x'] + batch['extra'][0]).relu()
  from vecops.graph import ShapeDomain
  domain = ShapeDomain({('batch', 'x'): {0: dim}, ('batch', 'extra', 0): {0: dim}})
  with vecops.compile(model, dynamic_shapes=domain) as run:
    for n in (4, 16, 32):
      batch = {'x': torch.randn(n, 2), 'extra': (torch.randn(n, 2),)}
      torch.testing.assert_close(run(batch), model(batch))
      assert run.explain(batch)['exports'] == 1
    with pytest.raises(ValueError, match='violates'):
      run({'x': torch.randn(8, 2), 'extra': (torch.randn(12, 2),)})


def test_shape_program_arithmetic_projection_and_relations():
  from vecops.graph import ShapeDomain
  n = vecops.Dim('n', 8, 0, 1024)
  m = vecops.Dim('m', min=0, max=10240)
  domain = ShapeDomain({'x': {0: n}, 'y': {0: m}}, relations=lambda v: {'m': v['n'] * 10})
  program = domain.compile(lambda v: {
      'rows': v['n'] // 8, 'rounded': v['n'].ceildiv(12),
      'cap': (v['n'] < 16).select(16, v['n']),
      'offset': (v['n'] - 3) % 8, 'count': v['n'] * v['m']})
  assert program.dependencies('rows') == ('n',)
  assert program.dependencies('count') == ('n', 'm')
  for length in (0, 8, 16, 768, 1024):
    sizes = domain.bind(dict(x=torch.empty(length), y=torch.empty(10*length)))
    assert program(sizes) == dict(rows=length//8, rounded=(length+11)//12,
        cap=max(length,16), offset=5, count=length*length*10)
  with pytest.raises(ValueError, match='relation'):
    domain.bind(dict(x=torch.empty(8), y=torch.empty(16)))
  for length in (-1, 9, 1032):
    with pytest.raises(ValueError):
      program({'n': length, 'm': 10})
  with pytest.raises(OverflowError):
    domain.compile(lambda x: {'overflow': x['n'] * (2**62)})({'n': 8, 'm': 80})


def test_shape_branch_compound_guard_rejects_tensor_data():
  def guarded(x):
    if x.size(0) > 2 and x.shape[0] % 3 == 1:
      return x + 2
    return x - 2
  with vecops.compile(guarded, dynamic_shapes={'x': {0: vecops.Dim('n', max=64)}},
                      max_variants=3) as run:
    for n in (1, 4, 3, 10, 0, 9):
      x = torch.ones(n)
      torch.testing.assert_close(run(x), guarded(x))
    assert run.explain(x)['exports'] == 3

  def rejected(x):
    return x if x.sum() > 0 else -x
  with vecops.compile(rejected, dynamic_shapes={'x': {0: vecops.Dim('n', max=64)}}) as run:
    with pytest.raises(ValueError, match='control flow'):
      run(torch.ones(4))


def test_tensor_factory_specializes_without_retracing_index_or_view():
  import vecops.language as T
  traces, layouts = [], []

  class Kernel:
    def explicit_torch_function(self):
      return lambda x, out: torch.add(x, x, out=out)

  def factory(specs, length):
    layouts.append((specs[0][0], length))
    return Kernel()

  def body(x):
    traces.append(None)
    n = x.size(0)
    rows = x.view(n // 2, 2, 4)[:, 0]
    out = torch.empty_like(rows)
    T.invoke_torch(factory, (n // 2,), (rows, out), tensor_specializations=True)
    return out + 1

  with vecops.compile(body, dynamic_shapes={'x': {0: vecops.Dim('n', 2, 2, 16)}}, max_variants=2) as run:
    for n in (4, 6, 4, 10):
      x = torch.randn(n, 4)
      torch.testing.assert_close(run(x), x[::2] * 2 + 1)
    assert len(traces) == 1
    assert run.explain(x)['exports'] == 1
    assert layouts == [((n, 4), n) for n in (2, 3, 5)]


def test_dynamic_initialization_scan_and_sliced_kernel_share_one_trace():
  """Two independent extents, immutable state and an explicit recurrent input."""
  import vecops.language as T
  traces = []

  class Kernel:
    def explicit_torch_function(self):
      return lambda x, scale, out: torch.mul(x, scale, out=out)

  def factory(specs, count):
    assert specs[0][0] == (count, 4)
    return Kernel()

  class Network(torch.nn.Module):
    def __init__(self):
      super().__init__()
      self.register_buffer('scale', torch.tensor([1., -2., 3., -4.]))

    def forward(self, batch):
      traces.append(1)
      source = batch['features']
      n = source.shape[0] // 2
      rows = source[::2]
      base = torch.empty_like(rows)
      T.invoke_torch(factory, (n,), (rows, self.scale, base), tensor_specializations=True)
      selected = base.index_select(0, batch['indices'])
      result = vecops.scan(lambda carry, row: carry + row, base[0].clone(), selected)
      return result, base.transpose(0, 1)

  domain = vecops.graph.ShapeDomain({
      ('batch', 'features'): {0: vecops.Dim('n', min=2, max=32, alignment=2)},
      ('batch', 'indices'): {0: vecops.Dim('steps', min=1, max=8)}})
  model = Network()
  with vecops.compile(model, dynamic_shapes=domain, max_variants=2) as run:
    for n, steps in ((4, 1), (4, 5), (12, 5), (32, 8), (12, 5)):
      batch = dict(features=torch.arange(n * 4.).reshape(n, 4), indices=torch.arange(steps) % (n // 2))
      actual, transposed = run(batch)
      ref = batch['features'][::2] * model.scale
      torch.testing.assert_close(transposed, ref.T)
      torch.testing.assert_close(actual, ref[0] + ref[batch['indices']].sum(0))
    assert traces == [1] and run.explain(batch)['loads'] == 4
    with pytest.raises(ValueError, match='violates'):
      run(dict(batch, indices=torch.arange(9)))
    assert run.explain(batch)['hit']
    model.scale.add_(3.)
    actual, transposed = run(batch)
    assert traces == [1, 1]
    ref = batch['features'][::2] * model.scale
    torch.testing.assert_close(actual, ref[0] + ref[batch['indices']].sum(0))
    torch.testing.assert_close(transposed, ref.T)
