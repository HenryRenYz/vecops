# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Structured loop control and tensor cache dataflow."""

from collections import Counter
import pytest

from vecops import graph

torch = pytest.importorskip("torch")


@pytest.mark.parametrize("count", (2, 48, 200))
@torch.inference_mode()
def test_metadata_scan_captures_one_body_and_executes_all_iterations(count):
  from vecops.graph._metadata import bind_metadata, metadata_mode
  from vecops.graph._execution_weights import event_execution_weights

  initial = torch.zeros(4)
  body_calls = []
  capture = graph.GraphCapture("scan")

  def body(value):
    body_calls.append(1)
    return (value + 1).relu()

  with metadata_mode() as mode:
    capture.capture_torch_metadata(lambda value: graph.scan(body, value, length=count),
                                   mode.from_tensor(initial))
  assert body_calls == [1]
  assert len(capture._torch_replay_tape.instructions) == 2
  weights = event_execution_weights(capture._torch_execution_graph)
  assert all(weights[op.event_id] == count for op in capture._torch_replay_tape.instructions)
  bind_metadata(capture, (initial,))
  replay = capture.compile_torch()
  assert replay.ir.count("prim::Loop") == 1
  assert replay.ir.count("aten::add") == replay.ir.count("aten::relu") == 1
  torch.testing.assert_close(replay(initial), torch.full_like(initial, count), rtol=0, atol=0)
  torch.testing.assert_close(initial, torch.zeros_like(initial), rtol=0, atol=0)


@torch.inference_mode()
def test_metadata_scan_preserves_nested_loop_boundaries():
  from vecops.graph._metadata import bind_metadata, metadata_mode

  initial = torch.ones(4)
  capture = graph.GraphCapture("nested scan")

  def run(value):
    return graph.scan(lambda carry: graph.scan(lambda item: item + 2, carry, length=3),
                      value, length=5)

  with metadata_mode() as mode:
    capture.capture_torch_metadata(run, mode.from_tensor(initial))
  assert len(capture._torch_replay_tape.instructions) == 1
  bind_metadata(capture, (initial,))
  replay = capture.compile_torch()
  assert replay.ir.count("prim::Loop") == 2
  torch.testing.assert_close(replay(initial), torch.full_like(initial, 31), rtol=0, atol=0)


@pytest.mark.parametrize("reverse", (False, True))
@torch.inference_mode()
def test_metadata_scan_selects_each_packed_input_inside_the_loop(reverse):
  from vecops.graph._metadata import bind_metadata, metadata_mode

  initial, rows = torch.zeros(2), torch.arange(12, dtype=torch.float32).reshape(2, 6)
  capture = graph.GraphCapture("scan rows")

  def body(value, row):
    return value * 2 + row["weight"]

  def run(value, weight):
    return graph.scan(body, value, {"weight": weight}, dim=1, reverse=reverse)

  with metadata_mode() as mode:
    capture.capture_torch_metadata(run, mode.from_tensor(initial), mode.from_tensor(rows))
  assert len(capture._torch_replay_tape.instructions) == 3
  bind_metadata(capture, (initial, rows))
  replay = capture.compile_torch()
  assert replay.ir.count("prim::Loop") == replay.ir.count("aten::select") == 1
  expected = initial
  order = reversed(range(rows.size(1))) if reverse else range(rows.size(1))
  changed = rows + 5
  for index in order:
    expected = expected * 2 + changed[:, index]
  torch.testing.assert_close(replay(initial, changed), expected, rtol=0, atol=0)


def test_metadata_scan_rejects_external_mutation():
  from vecops.graph._metadata import metadata_mode

  with metadata_mode() as mode:
    initial = mode.from_tensor(torch.zeros(2))
    with pytest.raises(ValueError, match="writes to storage owned by its caller"):
      graph.GraphCapture().capture_torch_metadata(
          lambda value: graph.scan(lambda carry: carry.add_(1), value, length=2), initial)


def test_metadata_scan_rejects_a_python_index_before_tracing_the_body():
  from vecops.graph._metadata import metadata_mode

  def body(index, carry):
    pytest.fail("an unsupported scan should fail before tracing its body")

  with metadata_mode() as mode:
    initial = mode.from_tensor(torch.zeros(2))
    with pytest.raises(ValueError, match="indices must be supplied as a Tensor"):
      graph.GraphCapture().capture_torch_metadata(
          lambda value: graph.scan(body, value, length=2, indexed=True), initial)


@pytest.mark.parametrize('reverse', [False, True])
@torch.inference_mode()
def test_metadata_scan_writes_through_each_independent_row(reverse):
  from vecops.graph._metadata import bind_metadata, metadata_mode

  initial = torch.zeros(4)
  rows = tuple(torch.full((4,), float(i)) for i in range(4))

  def run(initial, rows):
    def update(carry, row):
      tail = row[1:]
      tail.add_(2)
      tail.sub_(1)
      return carry + row
    return graph.scan(update, initial, graph.ScanRows(rows), reverse=reverse)

  capture = graph.GraphCapture()
  with metadata_mode() as mode:
    capture.capture_torch_metadata(run, mode.from_tensor(initial), tuple(map(mode.from_tensor, rows)))
  bind_metadata(capture, (initial, rows))
  event, = (event for event in capture.events if event.kind == 'loop_write')
  assert len(event.uses) == len(rows) - 1
  assert all(use.version_after - use.version_before == 2 for use in event.uses)
  replay = capture.compile_torch()
  for repeat in range(1, 3):
    expected = torch.tensor([6., 6. + 4 * repeat, 6. + 4 * repeat, 6. + 4 * repeat])
    torch.testing.assert_close(replay(initial, rows), expected, rtol=0, atol=0)
    for i, row in enumerate(rows):
      torch.testing.assert_close(row, torch.tensor([i, i + repeat, i + repeat, i + repeat], dtype=row.dtype))


@torch.inference_mode()
def test_metadata_scan_binds_boolean_scalar_overloads():
  from vecops.graph._metadata import bind_metadata, metadata_mode

  initial = torch.zeros(2, dtype=torch.bool)
  rows = tuple(torch.ones((), dtype=torch.bool) for _ in range(3))

  def run(carry, states):
    def update(value, state):
      state.fill_(False)
      return torch.ops.aten.add.Scalar(value, True)

    return graph.scan(update, carry, graph.ScanRows(states))

  capture = graph.GraphCapture()
  with metadata_mode() as mode:
    capture.capture_torch_metadata(run, mode.from_tensor(initial), tuple(map(mode.from_tensor, rows)))
  bind_metadata(capture, (initial, rows))
  replay = capture.compile_torch()
  assert replay.ir.count('prim::Loop') == 1
  torch.testing.assert_close(replay(initial, rows), torch.ones_like(initial))
  for state in rows:
    torch.testing.assert_close(state, torch.zeros_like(state))


@pytest.mark.parametrize('alias_invariant', [False, True])
@torch.inference_mode()
def test_metadata_scan_rejects_writable_rows_that_alias_other_bindings(alias_invariant):
  from vecops.graph._metadata import metadata_mode

  def run(initial, row0, row1):
    def update(carry, row):
      row.add_(1)
      return carry + (row1 if alias_invariant else row)
    rows = (row0, row1) if alias_invariant else (row0, row0.view_as(row0))
    return graph.scan(update, initial, graph.ScanRows(rows))

  with metadata_mode():
    with pytest.raises(ValueError, match='writable scan rows require independent'):
      graph.GraphCapture().capture_torch_metadata(run, torch.ones(4), torch.zeros(4), torch.zeros(4))


@torch.inference_mode()
def test_metadata_scan_rejects_writing_through_a_read_only_parameter_view():
  from vecops.graph._metadata import metadata_mode

  class Model(torch.nn.Module):
    def __init__(self):
      super().__init__()
      self.weight = torch.nn.Parameter(torch.ones(4))

    def forward(self, carry):
      def step(value, row):
        row.add_(1)
        return value + row
      return graph.scan(step, carry, graph.ScanRows((self.weight.view_as(self.weight),)))

  model = Model()
  with metadata_mode():
    with pytest.raises(ValueError, match='writable scan rows require independent'):
      graph.GraphCapture().capture_torch_metadata(model, torch.zeros(4))


@pytest.mark.parametrize("reverse", (False, True))
@torch.inference_mode()
def test_metadata_scan_captures_independent_rows_as_iteration_bindings(reverse):
  from vecops.graph._metadata import bind_metadata, metadata_mode

  initial = torch.ones(2)
  rows = tuple(torch.full_like(initial, i) for i in range(5))
  capture = graph.GraphCapture("row table")
  visits = []

  def body(carry, weight):
    visits.append(1)
    return carry * 2 + weight

  def run(carry, weights):
    return graph.scan(body, carry, graph.ScanRows(weights), reverse=reverse)

  with metadata_mode() as mode:
    capture.capture_torch_metadata(run, mode.from_tensor(initial),
                                   tuple(mode.from_tensor(value) for value in rows))
  assert visits == [1]
  assert len(capture._torch_replay_tape.instructions) == 3
  bind_metadata(capture, (initial, rows))
  replay = capture.compile_torch()
  assert replay.ir.count("prim::Loop") == replay.ir.count("aten::__getitem__") == 1
  expected = initial
  changed = tuple(value + 1 for value in rows)
  for weight in reversed(changed) if reverse else changed:
    expected = expected * 2 + weight
  torch.testing.assert_close(replay(initial, changed), expected, rtol=0, atol=0)


@torch.inference_mode()
def test_metadata_scan_template_restores_current_module_state():
  import json
  from vecops.graph._metadata import bind_metadata, metadata_mode
  from vecops.graph._template import export_capture, restore_metadata_capture

  class Layer(torch.nn.Module):
    def __init__(self, value):
      super().__init__()
      self.weight = torch.nn.Parameter(torch.full((2,), value), requires_grad=False)
      self.register_buffer('bias', torch.full((2,), -value // 2))

    def forward(self, value):
      return value + self.weight + self.bias

  class Model(torch.nn.Module):
    def __init__(self, rows):
      super().__init__()
      self.layers = torch.nn.ModuleList([Layer(row) for row in rows])

    def forward(self, value):
      prototype = self.layers[0]
      state = graph.ScanRows(tuple({'weight': layer.weight, 'bias': layer.bias} for layer in self.layers))
      return graph.scan(lambda carry, row: torch.func.functional_call(prototype, row, (carry,)), value, state)

  value = torch.ones(2, dtype=torch.int64)
  source = Model([1, 2, 3])
  capture = graph.GraphCapture("rows")
  with metadata_mode() as mode:
    capture.capture_torch_metadata(source, mode.from_tensor(value))
  bind_metadata(capture, (value,))
  payload = json.loads(json.dumps(export_capture(capture, source, (value,))))

  target = Model([4, 5, 6])
  expected = value
  for layer in target.layers:
    expected = layer(expected)
  restored = graph.GraphCapture("restored rows")
  with metadata_mode() as mode:
    restore_metadata_capture(restored, payload, target, (mode.from_tensor(value),))
  bind_metadata(restored, (value,))
  restored._executor_recipe_enabled = True
  restored._torch_replay_tape.resource_output_prototypes = torch.empty_like(value)
  for warm in (False, True):
    replay = restored.compile_torch()
    try:
      assert restored._executor_recipe_hit is warm
      assert replay.ir.count("prim::Loop") == 1
      assert replay.allocator_policy['structured_scans'][0]['iterations'] == 3
      torch.testing.assert_close(replay(value), expected, rtol=0, atol=0)
    finally:
      replay.close()


@pytest.mark.parametrize("steps", (3, 4))
@torch.inference_mode()
def test_metadata_scan_managed_outputs_have_two_carry_banks(steps):
  from vecops.graph._metadata import bind_metadata, metadata_mode

  initial = torch.arange(32, dtype=torch.float32)
  capture = graph.GraphCapture("managed scan")

  def body(value):
    output = torch.empty_like(value)
    torch.add(value, 2., out=output)
    return output

  with metadata_mode() as mode:
    capture.capture_torch_metadata(lambda value: graph.scan(body, value, length=steps),
                                   mode.from_tensor(initial))
  bind_metadata(capture, (initial,))
  plan = capture.prepare_torch(borrow_outputs=True)
  assert sum(req.id.startswith("scan:") for req in plan.memory_requirements()) == 1
  replay = plan.compile()
  assert replay.ir.count("prim::Loop") == 1
  result = replay(initial)
  prototype = replay.metadata_outputs
  assert result.data_ptr() == prototype.data_ptr()
  torch.testing.assert_close(result, torch.arange(32, dtype=torch.float32) + 2 * steps, rtol=0, atol=0)
  torch.testing.assert_close(initial, torch.arange(32, dtype=torch.float32), rtol=0, atol=0)
  changed = initial * 3
  torch.testing.assert_close(replay(changed), changed + 2 * steps, rtol=0, atol=0)


@torch.inference_mode()
def test_metadata_scan_keeps_every_row_and_invariant_live_through_exit():
  from vecops.graph._metadata import metadata_mode

  initial = torch.ones(4)
  capture = graph.GraphCapture('scan storage lifetime')
  invariant_id = None

  def run(value):
    nonlocal invariant_id
    invariant = value.clone()
    invariant_id = capture.tensor_id(invariant)
    rows = graph.ScanRows(tuple(value * index for index in range(4)))
    return graph.scan(lambda carry, row: carry + row + invariant, value, rows)

  with metadata_mode() as mode:
    capture.capture_torch_metadata(run, mode.from_tensor(initial))
  recorded = capture._torch_execution_graph
  loop, = recorded.loops
  loop_exit = next(event.index for event in recorded.events if event.id == loop.end_event)
  row_ids, = loop.attributes['scan_rows']
  for ident in [*row_ids, invariant_id]:
    storage = recorded.storages[recorded.tensors[ident].storage_id]
    assert storage.lifetime_end >= loop_exit


@torch.inference_mode()
def test_metadata_scan_keeps_repeated_carry_leaves_aliased():
  from vecops.graph._metadata import bind_metadata, metadata_mode

  initial = torch.arange(4, dtype=torch.float32)
  capture = graph.GraphCapture('alias in scan carry')

  def run(value):
    def update(pair):
      output = pair[0] + pair[1]
      return output, output
    return graph.scan(update, (value, value), length=3)

  with metadata_mode() as mode:
    capture.capture_torch_metadata(run, mode.from_tensor(initial))
  bind_metadata(capture, (initial,))
  first, second = capture.compile_torch()(initial)
  assert first.data_ptr() == second.data_ptr()
  torch.testing.assert_close(first, initial * 8, rtol=0, atol=0)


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


def test_eager_scan_slices_tensor_tree_and_records_actual_indexes():
  xs = {"value": torch.arange(12).reshape(2, 3, 2)}
  initial = torch.zeros(2, 2, dtype=torch.long)
  capture = graph.GraphCapture("scan")

  def run(carry, values):
    return graph.scan(lambda i, acc, row: 2 * acc + row["value"] + i,
                      carry, values, dim=1, reverse=True, indexed=True, sample_limit=2)

  with capture:
    result = run(initial, xs)
  torch.testing.assert_close(result, 2 * (xs["value"][:, 2] + 2) + xs["value"][:, 1] + 1)
  assert capture.loops[0].trip_count == 3
  assert capture.loops[0].observed_iterations == [2, 1]
  with pytest.raises(ValueError, match='executable scan requires metadata capture'):
    graph.GraphCapture("numeric scan").capture_torch(run, initial, xs)
  assert graph.scan(lambda value: value + 1, initial, length=0) is initial


@pytest.mark.parametrize("layers", (2, 8, 48))
def test_structured_scan_binds_independent_layer_weights_once(layers):
  with torch.inference_mode():
    carry = torch.tensor([[2., 3.]])
    weights = tuple(torch.tensor([[1., i / 16], [0., 1.]]) for i in range(layers))
    linear = _fragment(torch.nn.functional.linear, carry, weights[0])
    staging_calls = []

    def build(p, initial, rows):
      def layer(state, row):
        staging_calls.append(row)
        value, = p.call(linear, state["value"], row["weight"])
        return {"value": value}

      return (graph.scan(layer, {"value": initial}, rows)["value"],)

    row_inputs = graph.ScanRows(tuple({"weight": weight} for weight in weights))
    replay = graph.compile_structured_loop(build, inputs=(carry, row_inputs))
    assert len(staging_calls) == 1
    assert replay.ir.count("prim::Loop") == replay.ir.count("prim::CallMethod") == 1
    assert "prim::ListConstruct" not in replay.ir.split("prim::Loop", 1)[0]
    result, = replay(carry, row_inputs)
    expected = carry
    for weight in weights:
      expected = torch.nn.functional.linear(expected, weight)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


def _scripted_linear(carry: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
  return torch.nn.functional.linear(carry, weight)


def _scripted_mixed_rows(carry: torch.Tensor, row: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
  return carry * row[0] + row[1]


@torch.inference_mode()
def test_structured_scan_binds_packed_and_independent_rows_together():
  carry = torch.ones(4)
  rows = tuple(torch.full_like(carry, value) for value in (1, 2, 3))
  pack = torch.arange(12, dtype=torch.float32).reshape(3, 4)
  body = torch.jit.script(_scripted_mixed_rows)

  def build(_builder, carry, source):
    return (graph.scan(body, carry, source, reverse=True),)

  source = graph.ScanRows(rows, packed=pack)
  replay = graph.compile_structured_loop(build, inputs=(carry, source))
  assert replay.ir.count('prim::Loop') == replay.ir.count('aten::select') == 1
  expected = carry
  changed = pack + 5
  for row, addition in reversed(tuple(zip(rows, changed, strict=True))):
    expected = expected * row + addition
  result, = replay(carry, graph.ScanRows(rows, packed=changed))
  torch.testing.assert_close(result, expected, rtol=0, atol=0)
  with pytest.raises(ValueError, match='packed scan input changed'):
    replay(carry, graph.ScanRows(rows, packed=changed[:-1]))


@torch.inference_mode()
def test_structured_scan_runtime_rows_keep_the_graph_size_constant():
  initial = torch.tensor([[2., 3.]])
  linear = torch.jit.script(_scripted_linear)

  def build(_builder, carry, table):
    return (graph.scan(linear, carry, table),)

  sizes = []
  for length in (2, 48, 200):
    staging_bank = torch.eye(2).repeat(length, 1, 1)
    runtime_bank = staging_bank.clone()
    staging_rows = graph.ScanRows(tuple(staging_bank.unbind()))
    runtime_rows = graph.ScanRows(tuple(runtime_bank.unbind()))
    replay = graph.compile_structured_loop(build, inputs=(initial, staging_rows))
    assert replay.ir.count("prim::Loop") == replay.ir.count("aten::linear") == 1
    assert "aten::clone" not in replay.ir and "prim::ListConstruct" not in replay.ir
    sizes.append(len(replay.ir.splitlines()))

    runtime_bank[:, 0, 1] = 0.125
    expected = initial
    for weight in runtime_rows.rows:
      expected = torch.nn.functional.linear(expected, weight)
    result, = replay(initial, runtime_rows)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    assert all(row.untyped_storage()._cdata == runtime_bank.untyped_storage()._cdata
               for row in runtime_rows.rows)
  assert sizes[0] == sizes[1] == sizes[2]


@torch.inference_mode()
def test_structured_scan_checks_every_rebound_row_before_execution():
  initial = torch.tensor([[2., 3.]])
  bank = torch.eye(2).repeat(2, 1, 1)
  rows = graph.ScanRows(tuple(bank.unbind()))
  linear = torch.jit.script(_scripted_linear)
  replay = graph.compile_structured_loop(
      lambda _, carry, table: (graph.scan(linear, carry, table),), inputs=(initial, rows))

  with pytest.raises(ValueError, match="row 1"):
    replay(initial, graph.ScanRows((rows.rows[0], rows.rows[1].clone())))
  with pytest.raises(ValueError, match="requires 2 ScanRows entries"):
    replay(initial, graph.ScanRows(rows.rows[:1]))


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
