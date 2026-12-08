# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT

import pytest
from pathlib import Path

torch = pytest.importorskip("torch")

from vecops.graph import GraphCapture
from vecops.graph._metadata import metadata_mode
from vecops.graph._torch_effects import effects
from vecops.planner.compiler import requirements_from_graph


@pytest.fixture(autouse=True)
def native_pool(monkeypatch):
  monkeypatch.setenv("VECOPS_THREAD_POOL", "native")


@pytest.mark.parametrize("factory", [
  lambda x: torch.empty_like(x),
  lambda x: x.new_empty(x.shape),
  lambda x: x.new_empty_strided(x.shape, (1, 7)),
])
@pytest.mark.parametrize("metadata", [False, True])
def test_factory_shape_and_payload_are_independent(factory, metadata):
  def function(x):
    result = factory(x)
    result.fill_(2)
    return result.t()

  with torch.inference_mode():
    x = torch.zeros(7, 6)
    capture = GraphCapture("factory-geometry")
    if metadata:
      with metadata_mode() as mode:
        capture.capture_torch_metadata(function, mode.from_tensor(x))
      plan = capture.prepare_torch(borrow_outputs=True)
      plan.bind_metadata((x,))
      replay = plan.compile()
    else:
      capture.capture_torch(function, x)
      replay = capture.compile_torch(borrow_outputs=True)
    result = replay(x)
    assert result.stride() == function(x).stride()
    assert torch.equal(result, torch.full((6, 7), 2.))
    assert replay.planned_factory_count == 1
    assert "aten::new_empty" not in replay.ir and "aten::t[" not in replay.ir
    requirements = requirements_from_graph(replay.graph)
    source = next(requirement for requirement in requirements if requirement.external_role == "input")
    assert source.read_bytes == source.write_bytes == 0


@pytest.mark.parametrize("factory", [
  lambda x: x.new_full(x.shape, 0.25),
  lambda x: torch.zeros_like(x),
  lambda x: x.new_ones(x.shape),
])
def test_initialized_factory_writes_its_planned_result_on_every_replay(factory):
  with torch.inference_mode():
    x = torch.randn(3, 17)
    capture = GraphCapture("initialized-factory")
    expected = capture.capture_torch(factory, x)
    replay = capture.compile_torch(borrow_outputs=True, native_pointwise=True)
    assert replay.allocator_policy["native_pointwise_nodes"] == 1
    result = replay(x)
    assert torch.equal(result, expected)
    result.fill_(8)
    assert torch.equal(replay(x), expected)
    requirements = requirements_from_graph(replay.graph)
    source = next(requirement for requirement in requirements if requirement.external_role == "input")
    output = next(requirement for requirement in requirements if requirement.external_role == "output")
    assert source.read_bytes == 0
    assert output.write_bytes == result.numel() * result.element_size()


@pytest.mark.parametrize("operation,shape,native", [
  (torch.ops.aten.relu.out, (3, 17), True),
  (torch.ops.aten.neg.out, (3, 17), True),
  (torch.ops.aten.sqrt.out, (), True),
  (torch.ops.aten.clone.out, (3, 17), True),
  (torch.ops.aten._to_copy.out, (3, 17), True),
])
def test_out_schema_preserves_destination_and_version(operation, shape, native):
  def function(x, out):
    return operation(x, out=out)

  x, out = torch.full(shape, 4.), torch.empty(shape)
  capture = GraphCapture("fixed-out")
  expected = capture.capture_torch(function, x, torch.empty_like(out))
  replay = capture.compile_torch(borrow_outputs=True, native_pointwise=True)
  version = out._version
  result = replay(x, out)
  assert result is out
  assert out._version == version + 1
  assert torch.equal(result, expected)
  assert replay.allocator_policy["native_pointwise_nodes"] == int(native)


@pytest.mark.parametrize("native", [False, True])
def test_replayed_external_mutation_invalidates_saved_tensor(native):
  def function(x):
    return x.add_(3)

  source = torch.ones(3, requires_grad=True)
  capture = GraphCapture("ordinary-mutation")
  with torch.inference_mode():
    capture.capture_torch(function, torch.ones_like(source, requires_grad=True))
    replay = capture.compile_torch(native_pointwise=native)
  saved = source.square().sum()
  version = source._version
  assert replay(source) is source
  assert source._version == version + 1
  assert torch.equal(source, torch.full_like(source, 4))
  with pytest.raises(RuntimeError, match="modified by an inplace operation"):
    saved.backward()


def test_out_resize_fails_at_capture():
  with torch.inference_mode(), pytest.raises(ValueError, match="fixed out= storage and geometry"):
    capture = GraphCapture("resizing-out")
    capture.capture_torch(lambda x, out: torch.add(x, x, out=out), torch.ones(4), torch.empty(0))


def test_resident_sequence_preserves_version_counter_shared_with_an_input_view():
  def function(x):
    return x.view(3, 17).add_(3).neg_()

  x = torch.ones(51)
  capture = GraphCapture("resident-mutation")
  capture.capture_torch(function, torch.ones_like(x))
  replay = capture.compile_torch(native_pointwise=True)
  assert replay.allocator_policy["resident_island_sizes"] == [2]
  version = x._version
  output = replay(x)
  assert torch.equal(output, torch.full((3, 17), -4.))
  assert output.data_ptr() == x.data_ptr()
  assert x._version == output._version == version + 2


def test_serial_dsl_resident_failure_releases_team_for_next_replay():
  import vecops.language as T

  @T.jit(out_idx=[1])
  def checked_copy():
    @T.template
    def kernel(
      x: T.Tensor((65536,), dtype=T.float32),
      out: T.Tensor((65536,), dtype=T.float32, access="output"),
    ):
      assert T.load(x[0]) >= 0, "negative resident input"
      T.store(out, T.load(x))
    return kernel

  def function(x, intermediate, out):
    torch.neg(x, out=intermediate)
    checked_copy().explicit_torch_function()(intermediate, out)
    return out

  x = torch.full((65536,), -2.0)
  intermediate, out = torch.empty_like(x), torch.empty_like(x)
  with torch.inference_mode():
    capture = GraphCapture("serial-dsl-resident-failure")
    capture.capture_torch(function, x, intermediate, out)
    replay = capture.compile_torch(native_pointwise=True)
    assert replay.allocator_policy["resident_island_sizes"] == [2]
    x[0] = 1
    with pytest.raises(RuntimeError, match="negative resident input"):
      replay(x, intermediate, out)
    x.fill_(-3)
    assert torch.equal(replay(x, intermediate, out), torch.full_like(out, 3))


def test_out_broadcast_reduction_and_tensor_fill_select_matching_kernels():
  def function(x, row, broad, reduction, fill_value):
    torch.mul(x, row, out=broad)
    torch.sum(broad, dim=-2, out=reduction)
    row.fill_(fill_value)
    return broad, reduction, row

  def arguments():
    return (torch.arange(192, dtype=torch.float32).view(3, 64), torch.ones(1, 64)*2,
            torch.empty(3, 64), torch.empty(64), torch.tensor(5.))

  x = arguments()
  capture = GraphCapture("native-out-and-tensor-scalar")
  expected = capture.capture_torch(function, *arguments())
  replay = capture.compile_torch(native_pointwise=True)
  assert replay.allocator_policy["native_pointwise_nodes"] == 3
  for actual, wanted, destination in zip(replay(*x), expected, (x[2], x[3], x[1])):
    assert actual is destination
    assert torch.equal(actual, wanted)


def test_deterministic_empty_keeps_fill_and_guards_elided_variants():
  def function(x):
    return x.new_empty(x.shape)

  initial = (torch.are_deterministic_algorithms_enabled(),
             torch.is_deterministic_algorithms_warn_only_enabled(),
             torch.utils.deterministic.fill_uninitialized_memory)
  try:
    torch.use_deterministic_algorithms(False)
    torch.utils.deterministic.fill_uninitialized_memory = True
    x = torch.zeros(7)
    capture = GraphCapture("elided-empty")
    capture.capture_torch(function, x)
    elided = capture.compile_torch(borrow_outputs=True)
    assert elided.planned_factory_count == 1
    torch.use_deterministic_algorithms(True)
    with pytest.raises(RuntimeError, match="deterministic uninitialized-memory"):
      elided(x)
    capture = GraphCapture("deterministic-empty")
    capture.capture_torch(function, x)
    filled = capture.compile_torch(borrow_outputs=True)
    assert torch.isnan(filled(x)).all()
    assert filled.planned_factory_count == 0
  finally:
    torch.use_deterministic_algorithms(initial[0], warn_only=initial[1])
    torch.utils.deterministic.fill_uninitialized_memory = initial[2]


def test_wrapped_scalar_alpha_matches_eager_bitwise():
  def function(x):
    return torch.add(x, .17, alpha=.3)

  x = torch.linspace(-2, 2, 2003)
  capture = GraphCapture("wrapped-scalar-alpha")
  eager = capture.capture_torch(function, x)
  replay = capture.compile_torch(borrow_outputs=True, native_pointwise=True)
  assert torch.equal(replay(x).view(torch.int32), eager.view(torch.int32))


def test_dispatcher_effects_match_torchgen_operator_families():
  import torchgen
  from torchgen.gen import get_grouped_native_functions, parse_native_yaml
  from torchgen.model import NativeFunctionsGroup

  aten = Path(torchgen.__file__).parent / "packaged" / "ATen" / "native"
  functions = parse_native_yaml(str(aten / "native_functions.yaml"), str(aten / "tags.yaml"))
  families = {"add", "sub", "mul", "div", "relu", "neg", "pow", "clone", "fill", "sum", "new_empty"}
  visited = set()
  for group in get_grouped_native_functions(functions.native_functions):
    if not isinstance(group, NativeFunctionsGroup):
      continue
    name = str(group.functional.func.name.name)
    if name not in families:
      continue
    visited.add(name)
    for native in group.functions():
      op_name, _, overload = str(native.func.name).partition(".")
      packet = getattr(torch.ops.aten, op_name)
      schema = getattr(packet, overload or "default")._schema
      contract = effects(schema)
      assert bool(contract.mutations) == (native is not group.functional), str(schema)
      assert bool(contract.explicit_outputs) == (native is group.out), str(schema)
  assert visited == families


def test_schema_cache_accepts_list_defaults():
  schema = torch.ops.aten.amax.default._schema
  contract = effects(schema)
  assert contract.options == ("self", "dim", "keepdim")
  assert effects(schema) is contract
