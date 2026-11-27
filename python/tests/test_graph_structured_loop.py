# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Structured loop control and tensor cache dataflow."""

from collections import Counter
import pytest

from vecops import graph

torch = pytest.importorskip("torch")


def _fragment(function, *inputs):
  capture = graph.GraphCapture()
  capture.capture_torch(function, *inputs)
  return capture.compile_torch()


@torch.inference_mode()
def test_nested_scan_reuses_managed_scratch_with_explicit_carry_outputs():
  initial, even, odd = torch.zeros(8), torch.empty(8), torch.empty(8)
  groups = tuple(tuple(torch.full_like(initial, 1.0 + group * 4 + layer)
                       for layer in range(4)) for group in range(6))

  def layer(carry, weight, destination):
    scratch = torch.empty_like(carry)
    torch.mul(weight, 2, out=scratch)
    return torch.add(carry, scratch, out=destination)

  capture = graph.GraphCapture("structured-carry-scratch")
  capture.capture_torch(layer, initial, groups[0][0], even)
  fragment = capture.compile_torch(native_pointwise=True)
  assert fragment.planned_factory_count > 0

  staged = Counter()

  def build(p, carry, first, second):
    destinations = (first, second, first, second)
    rows = tuple(tuple(zip(weights, destinations, strict=True)) for weights in groups)
    def superblock(carry, row):
      staged["superblock"] += 1
      def block(carry, row):
        staged["block"] += 1
        weight, destination = row
        updated, = p.call(fragment, carry, weight, destination)
        return updated
      return graph.scan(block, carry, graph.ScanRows(row))
    return (graph.scan(superblock, carry, graph.ScanRows(rows)),)

  program = graph.compile_structured_loop(build, inputs=(initial, even, odd))
  assert staged == {"superblock": 1, "block": 1}
  assert program.ir.count("prim::Loop") == 2
  assert program.ir.count("prim::CallMethod") == 1
  for starting_value in (1., 3.):
    carry = torch.full_like(initial, starting_value)
    first, second = torch.empty_like(even), torch.empty_like(odd)
    result, = program(carry, first, second)
    torch.testing.assert_close(result, torch.full_like(initial, starting_value + 600.), rtol=0, atol=0)
    assert result is second
    torch.testing.assert_close(carry, torch.full_like(initial, starting_value), rtol=0, atol=0)
  with pytest.raises(RuntimeError, match="alias guard"):
    program(initial, initial, odd)


@torch.inference_mode()
def test_structured_scan_rejects_fragment_with_borrowed_carry_output():
  initial = torch.ones(8)
  capture = graph.GraphCapture("structured-borrowed-carry")

  def layer(value):
    return torch.add(value, 1, out=torch.empty_like(value))

  capture.capture_torch(layer, initial)
  borrowed = capture.compile_torch(native_pointwise=True, borrow_outputs=True)
  assert borrowed.allocator_policy["retained_output_tensor_count"] > 0
  with pytest.raises(ValueError, match="independently owned output"):
    graph.compile_structured_loop(lambda builder, value: builder.call(borrowed, value),
                                  inputs=(initial,))


@torch.inference_mode()
def test_replay_scan_preserves_arena_outputs_resident_islands_and_row_writes():
  layers = 4
  initial = torch.arange(8, dtype=torch.float32)
  weights = tuple(torch.full_like(initial, i / 4) for i in range(layers))

  def compile_variant(structured, with_boundary=True):
    maps = tuple(torch.zeros_like(initial) for _ in weights)
    capture = graph.GraphCapture()

    def run(value, *slots):
      def step(carry, row):
        weight, cache_slot = row
        result = (carry + weight).mul_(1.25)
        cache_slot.copy_(result)
        return result.sin() if with_boundary else result

      return graph.scan(step, value, graph.ScanRows(tuple(zip(weights, slots))),
                        structured_replay=structured)

    capture.capture_torch(run, initial, *maps)
    return capture.compile_torch(native_pointwise=True, borrow_outputs=True)

  ordinary, folded = (compile_variant(structured) for structured in (False, True))
  scans = folded.allocator_policy["structured_scans"]
  assert scans[0]["iterations"] == layers, scans
  assert folded.ir.count("prim::Loop") == 1
  assert folded.ir.count("vecops_scan_plan_addresses") >= 2
  assert "vecops_scan_fixed_table" in folded.ir
  ordinary_islands = ordinary.allocator_policy["resident_island_sizes"]
  assert ordinary_islands
  assert folded.allocator_policy["resident_island_sizes"] == ordinary_islands
  old_maps = tuple(torch.empty_like(initial) for _ in weights)
  new_maps = tuple(torch.empty_like(initial) for _ in weights)
  old = ordinary(initial, *old_maps)
  new = folded(initial, *new_maps)
  torch.testing.assert_close(new, old, rtol=0, atol=0)
  for left, right in zip(old_maps, new_maps, strict=True):
    torch.testing.assert_close(left, right, rtol=0, atol=0)
  fused = compile_variant(True, with_boundary=False)
  assert fused.ir.count("vecops_scan_resident") == 1
  assert fused.allocator_policy["structured_scans"][0]["iterations"] == layers
  assert fused.allocator_policy["resident_island_sizes"] == [3 * layers]


@torch.inference_mode()
def test_replay_scan_keeps_heterogeneous_body_linear():
  capture = graph.GraphCapture()
  initial = torch.ones(4)

  def run(x):
    return graph.scan(lambda i, carry: carry.cos() if i == 2 else carry.sin(),
                      x, length=4, indexed=True,
                      structured_replay=True)

  expected = capture.capture_torch(run, initial)
  replay = capture.compile_torch()
  assert "prim::Loop" not in replay.ir
  assert replay.allocator_policy["structured_scans"][0]["fallback"]
  torch.testing.assert_close(replay(initial), expected, rtol=0, atol=0)


@torch.inference_mode()
def test_replay_scan_binds_per_iteration_scalars():
  initial = torch.ones(4)
  capture = graph.GraphCapture()

  def run(x):
    return graph.scan(lambda i, value: value * 2 + i, x, length=4,
                      indexed=True, reverse=True, structured_replay=True)

  expected = capture.capture_torch(run, initial)
  replay = capture.compile_torch()
  assert replay.allocator_policy["structured_scans"][0]["iterations"] == 4
  torch.testing.assert_close(replay(initial), expected, rtol=0, atol=0)


@torch.inference_mode()
def test_replay_scan_rotates_native_islands_across_iteration_boundaries():
  initial = torch.arange(8, dtype=torch.float32)
  weights = tuple(torch.full_like(initial, i / 4) for i in range(4))

  def compile_variant(structured):
    capture = graph.GraphCapture()
    slots = tuple(torch.zeros_like(initial) for _ in weights)

    def run(value, *maps):
      def step(carry, row):
        weight, slot = row
        result = (carry + weight).sin().mul_(1.25)
        slot.copy_(result)
        return result

      return graph.scan(step, value, graph.ScanRows(tuple(zip(weights, maps))),
                        structured_replay=structured)

    capture.capture_torch(run, initial, *slots)
    return capture.compile_torch(native_pointwise=True, borrow_outputs=True)

  ordinary, folded = (compile_variant(structured) for structured in (False, True))
  scans = folded.allocator_policy["structured_scans"]
  assert scans[0]["iterations"] == 4, scans
  assert folded.ir.count("prim::Loop") == folded.ir.count("aten::sin") == 1
  expected = Counter({3: 3, 2: 1})
  for replay in (ordinary, folded):
    assert Counter(replay.allocator_policy["resident_island_sizes"]) == expected
  maps = [tuple(torch.empty_like(initial) for _ in weights) for _ in range(2)]
  old = ordinary(initial, *maps[0])
  new = folded(initial, *maps[1])
  torch.testing.assert_close(new, old, rtol=0, atol=0)
  for left, right in zip(*maps, strict=True):
    torch.testing.assert_close(left, right, rtol=0, atol=0)
  boundary = folded.allocator_policy["resident_island_sizes"].index(3)
  output, profile = folded.run_tensors((initial, *maps[1]), profile_native_island=boundary)
  torch.testing.assert_close(output, old, rtol=0, atol=0)
  assert {row[0] for row in profile} == {0, 1, 2}


@torch.inference_mode()
def test_resident_scan_preserves_owned_final_iteration_output():
  initial = torch.arange(8, dtype=torch.float32)
  weights = torch.arange(4, dtype=torch.float32).view(4,1).expand(4,8).clone()
  rows = tuple(weights[index].clone() for index in range(len(weights)))
  capture = graph.GraphCapture()

  def run(x):
    def step(index, carry, weight):
      value = (carry + weight).mul_(1.25)
      if index == len(rows) - 1:
        return torch.empty_like(value).copy_(value)
      return value

    return graph.scan(step, x, graph.ScanRows(rows), indexed=True, structured_replay=True)

  expected = capture.capture_torch(run, initial)
  replay = capture.compile_torch(native_pointwise=True)
  scans = replay.allocator_policy["structured_scans"]
  assert scans[0]["iterations"] == 3, scans
  assert scans[0]["fallback"] == "final iteration retains its output allocations"
  result = replay(initial)
  other = replay(initial + 1)
  torch.testing.assert_close(result, expected, rtol=0, atol=0)
  torch.testing.assert_close(other, run(initial + 1), rtol=0, atol=0)
  assert result.untyped_storage()._cdata != other.untyped_storage()._cdata


def test_eager_scan_slices_tensor_tree_and_records_actual_indexes():
  xs = {"value": torch.arange(12).reshape(2, 3, 2)}
  initial = torch.zeros(2, 2, dtype=torch.long)
  capture = graph.GraphCapture("scan")

  def run(carry, values):
    return graph.scan(lambda i, acc, row: 2 * acc + row["value"] + i,
                      carry, values, dim=1, reverse=True, indexed=True, sample_limit=2)

  result = capture.capture_torch(run, initial, xs)
  torch.testing.assert_close(result, 2 * (xs["value"][:, 2] + 2) + xs["value"][:, 1] + 1)
  assert capture.loops[0].trip_count == 3
  assert capture.loops[0].observed_iterations == [2, 1]
  assert graph.scan(lambda value: value + 1, initial, length=0) is initial


@pytest.mark.parametrize("layers", (2, 8, 48))
def test_structured_scan_binds_independent_layer_weights_once(layers):
  with torch.inference_mode():
    carry = torch.tensor([[2., 3.]])
    weights = tuple(torch.tensor([[1., i / 16], [0., 1.]]) for i in range(layers))
    linear = _fragment(torch.nn.functional.linear, carry, weights[0])
    staging_calls = []

    def build(p, initial, *rows):
      def layer(state, row):
        staging_calls.append(row)
        value, = p.call(linear, state["value"], row["weight"])
        return {"value": value}

      values = graph.ScanRows(tuple({"weight": weight} for weight in rows))
      return (graph.scan(layer, {"value": initial}, values)["value"],)

    replay = graph.compile_structured_loop(build, inputs=(carry, *weights))
    assert len(staging_calls) == 1
    assert replay.ir.count("prim::Loop") == replay.ir.count("prim::CallMethod") == 1
    result, = replay(carry, *weights)
    expected = carry
    for weight in weights:
      expected = torch.nn.functional.linear(expected, weight)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


def _scripted_linear(carry: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
  return torch.nn.functional.linear(carry, weight)


@pytest.mark.parametrize("fixed", (False, True))
@torch.inference_mode()
def test_scripted_scan_binds_packed_weight_views_without_copy(fixed):
  body = torch.jit.script(_scripted_linear)
  carry = torch.tensor([[2., 3.]])
  bank = torch.eye(2).repeat(48, 1, 1)
  bank[:, 0, 1] = torch.arange(48) / 16
  weights = tuple(bank.unbind())

  def build(_p, state, *rows):
    return (graph.scan(body, state, graph.ScanRows(weights if fixed else rows)),)

  inputs = () if fixed else weights
  replay = graph.compile_structured_loop(build, inputs=(carry, *inputs))
  assert replay.ir.count("prim::Loop") == replay.ir.count("aten::linear") == 1
  assert "aten::clone" not in replay.ir
  if fixed:
    assert "prim::ListConstruct" not in replay.ir
  for value in (carry, carry + 1):
    result, = replay(value, *inputs)
    expected = graph.scan(body, value, graph.ScanRows(weights))
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    bank[47, 0, 1] += 1


def test_structured_scan_compiles_stacked_aten_body_without_copy():
  body = torch.jit.script(_scripted_linear)
  carry = torch.tensor([[2., 3.]])
  weights = torch.tensor([[[1., 2.], [0., 1.]], [[2., 1.], [1., 1.]]])

  def build(_p, state, table):
    return (graph.scan(body, state, table, reverse=True),)

  replay = graph.compile_structured_loop(build, inputs=(carry, weights))
  assert replay.ir.count("prim::Loop") == 1
  assert replay.ir.count("aten::linear") == 1
  assert replay.ir.count("aten::select") == 1
  assert "aten::clone" not in replay.ir
  with torch.inference_mode():
    torch.testing.assert_close(replay(carry, weights)[0], graph.scan(body, carry, weights, reverse=True))

  # A native fragment specialized to one absolute view offset cannot silently
  # consume later rows with a different offset.
  linear = _fragment(torch.nn.functional.linear, carry, weights[0])

  def with_fixed_offset(p, state, table):
    return (graph.scan(lambda value, row: p.call(linear, value, row)[0], state, table),)

  with pytest.raises(ValueError, match="varying storage offsets"):
    graph.compile_structured_loop(with_fixed_offset, inputs=(carry, weights))


def test_structured_scan_cache_rechecks_selected_row_bindings():
  carry = torch.zeros(1)
  a, b = torch.tensor([2.]), torch.tensor([3.])
  add = _fragment(torch.add, carry, a)

  @graph.cacheable(scope="layers")
  def square(weight):
    return weight.square()

  def build(p, initial, left, right):
    rows = graph.ScanRows((left, right, right, left))
    with graph.cache_scope("layers"):
      def step(value, weight):
        return p.call(add, value, square(weight))[0]

      return (graph.scan(step, initial, rows),)

  replay = graph.compile_structured_loop(build, inputs=(carry, a, b))
  assert replay.ir.count("prim::Loop") == 1
  assert replay.ir.count("aten::__isnot__") == 1
  with torch.inference_mode():
    torch.testing.assert_close(replay(carry, a, b)[0], torch.tensor([26.]))


def test_nested_loop_skips_before_first_reach_and_shares_one_body():
  prototype = torch.zeros(1)
  square = _fragment(torch.square, prototype)
  add = _fragment(torch.add, prototype, prototype.clone())

  def build(p, key, carried):
    cached = p.cache(square, key)

    def outer(_i, carries):
      def inner(j, carry):
        return p.when(p.equal(j, 0), lambda: carry, lambda: p.call(add, *carry, cached()))

      return p.repeat(3, carries, inner)

    return p.repeat(2, (carried,), outer)

  replay = graph.compile_structured_loop(build, inputs=2)
  assert replay.ir.count("prim::Loop") == 2
  assert replay.ir.count("aten::__is__") == 1
  assert replay.ir.count("prim::CallMethod") == 2
  with torch.inference_mode():
    torch.testing.assert_close(replay(torch.tensor([2.]), prototype)[0], torch.tensor([16.]))
    torch.testing.assert_close(replay(torch.tensor([3.]), prototype)[0], torch.tensor([36.]))


def test_alias_write_folds_recomputation_after_skip():
  example = torch.zeros(4)
  square = _fragment(torch.square, example)
  add = _fragment(torch.add, example, example.clone())

  def mutate(x):
    return x.view(-1).add_(1)

  write = _fragment(mutate, example.clone())

  def build(p, key, carry):
    read = p.cache(square, key)

    def body(i, current):
      def execute():
        p.call(write, key)
        value = read()
        return p.call(add, *current, value)

      return p.when(p.equal(i, 0), lambda: current, execute)

    return p.repeat(4, (carry,), body)

  replay = graph.compile_structured_loop(build, inputs=2)
  assert "aten::__is__" not in replay.ir
  with torch.inference_mode():
    x = torch.ones(4)
    torch.testing.assert_close(replay(x, example)[0], torch.full_like(x, 29))
    torch.testing.assert_close(x, torch.full_like(x, 4))


def test_conditional_alias_write_invalidates_only_when_executed():
  example = torch.ones(1)
  square = _fragment(torch.square, example)
  add = _fragment(torch.add, example, example.clone())
  write = _fragment(lambda x: x.view(-1).add_(1), example.clone())

  def build(p, key, initial):
    lookup = p.cache(square, key)

    def body(i, carry):
      def update():
        p.call(write, key)
        return ()

      p.when(p.equal(i, 2), update, lambda: ())
      return p.call(add, *carry, lookup())

    return p.repeat(4, (initial,), body)

  replay = graph.compile_structured_loop(build, inputs=2)
  assert replay.ir.count("aten::__is__") == 1
  with torch.inference_mode():
    torch.testing.assert_close(replay(example.clone(), torch.zeros(1))[0], torch.tensor([10.]))


def test_skipped_cache_never_invokes_its_producer():
  square = _fragment(torch.square, torch.ones(1))

  def build(p, key, carry):
    lookup = p.cache(square, key)

    def body(i, default):
      return p.when(p.equal(i, 0), lambda: default, lambda: (lookup(),))

    return p.repeat(1, (carry,), body)

  replay = graph.compile_structured_loop(build, inputs=2)
  value = torch.ones(1)
  # If the skip accidentally materializes the slot, the producer would
  # reject this incompatible input shape before running.
  assert replay(torch.ones(2), value)[0] is value


def test_zero_trip_and_scope_reentry():
  example = torch.ones(1)
  square = _fragment(torch.square, example)
  add = _fragment(torch.add, example, example.clone())

  def build(p, x):
    def body(_i, carry):
      fresh = p.cache(square, *carry)
      return p.call(add, *carry, fresh())

    return p.repeat(2, p.repeat(0, (x,), body), body)

  replay = graph.compile_structured_loop(build, inputs=1)
  assert replay.ir.count("prim::Loop") == 1
  assert "aten::__is__" not in replay.ir
  with torch.inference_mode():
    torch.testing.assert_close(replay(example)[0], torch.tensor([6.]))


def test_decorated_cache_lowers_at_first_actual_reach():
  example = torch.zeros(1)
  add = _fragment(torch.add, example, example.clone())

  def build(p, key, initial):
    @graph.cacheable(scope="sampling")
    def square():
      return key.square()

    with graph.cache_scope("sampling"):
      def step(i, carry):
        with graph.cache_scope("step"):
          return p.when(p.equal(i, 0), lambda: carry,
                        lambda: p.call(add, *carry, square()))

      return graph.scan(step, (initial,), length=4, indexed=True)

  replay = graph.compile_structured_loop(build, inputs=(example, example))
  assert replay.ir.count("prim::Loop") == 1
  assert replay.ir.count("aten::__is__") == 1
  assert replay.ir.count("prim::CallMethod") == 2
  with torch.inference_mode():
    torch.testing.assert_close(replay(torch.tensor([2.]), example)[0], torch.tensor([12.]))
    torch.testing.assert_close(replay(torch.tensor([3.]), example)[0], torch.tensor([27.]))


def test_decorated_cache_invalidates_after_conditional_alias_write():
  example = torch.ones(1)
  add = _fragment(torch.add, example, example.clone())
  write = _fragment(lambda x: x.view(-1).add_(1), example.clone())

  @graph.cacheable(scope="diffusion")
  def square(key):
    return key.square()

  def build(p, key, initial):
    with graph.cache_scope("diffusion"):
      def step(i, carry):
        def update():
          p.call(write, key)
          return ()

        p.when(p.equal(i, 2), update, lambda: ())
        return p.call(add, *carry, square(key))

      return graph.scan(step, (initial,), length=4, indexed=True)

  replay = graph.compile_structured_loop(build, inputs=(example, example))
  assert replay.ir.count("aten::__is__") == 1
  with torch.inference_mode():
    torch.testing.assert_close(replay(example.clone(), torch.zeros_like(example))[0],
                               torch.tensor([10.]))


def test_decorated_cache_skipped_on_every_step():
  example = torch.zeros(1)

  @graph.cacheable(scope="diffusion")
  def identity(key):
    return key + 1

  def build(p, key, carry):
    with graph.cache_scope("diffusion"):
      return p.repeat(1, (carry,), lambda i, state:
          p.when(p.equal(i, 0), lambda: state, lambda: (identity(key),)))

  replay = graph.compile_structured_loop(build, inputs=(example, example))
  # The producer's executor would reject the incompatible shape if run.
  assert replay(torch.zeros(2), example)[0] is example


def test_decorated_cache_rechecks_loop_carried_keys():
  example = torch.ones(1)
  add = _fragment(torch.add, example, example.clone())
  advance = _fragment(lambda x: x + 1, example)

  @graph.cacheable(scope="diffusion")
  def conditioning(key):
    return key.square(), -key

  def build(p, key, total):
    with graph.cache_scope("diffusion"):
      def step(_i, state):
        key, total = state
        square, negative = conditioning(key)
        updated, = p.call(add, total, square)
        updated, = p.call(add, updated, negative)
        return (*p.call(advance, key), updated)

      return p.repeat(3, (key, total), step)

  replay = graph.compile_structured_loop(build, inputs=(example, example))
  assert replay.ir.count("aten::__isnot__") == 1
  with torch.inference_mode():
    key, total = replay(example, torch.zeros_like(example))
    torch.testing.assert_close(key, torch.tensor([4.]))
    torch.testing.assert_close(total, torch.tensor([8.]))
