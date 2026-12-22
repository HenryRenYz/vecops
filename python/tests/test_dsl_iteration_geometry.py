# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Cross-consumer contracts for lexical iteration facts and clipped windows."""

import pytest
import vecops.language as T
from vecops.language._compiler import ir as I
from vecops.language._compiler.analysis.facts import IntegerFacts, ValueFacts, grid_coordinate, induction_facts
from vecops.language._compiler.analysis.scoped_geometry import ScopedGeometry
from vecops.language._compiler.backends.cpu.partitions import walk_lexical_scopes
from vecops.language._compiler.ir.traversal import lexical_blocks
from vecops.language._compiler.ir.verification import verify_kernel
from vecops.language._compiler.passes.manager import PassContext
from vecops.language._compiler.pipeline import kernel_pipeline
from vecops.language._debug.interpreter import Interpreter


def local(name):
  return I.Expr(I.ScalarType(T.int64), "local", data=name)


@pytest.mark.parametrize("kind", ["branch", "loop", "grid", "nested"])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("incremental", [False, True])
def test_shared_assert_survives_all_incoming_edges(kind, reverse, incremental):
  i = local("i")
  condition = I.binary("lt", i, I.literal(1))
  witness = I.Block([I.Assert(condition, "second coordinate")])
  shared = witness
  if kind == "nested":
    shared = I.Block([I.For("j", I.literal(0), I.literal(1), I.literal(1), witness, unroll=1)])
  if kind == "branch":
    test = I.binary("ge", i, I.literal(1)) if reverse else condition
    body = I.Block([I.If(test, shared, shared)])
    owners = [I.For("i", I.literal(0), I.literal(2), I.literal(1), body, unroll=1)]
  elif kind == "grid":
    owners = [I.Grid(("i",), (I.literal(n),), shared) for n in (1, 2)]
  else:
    owners = [I.For("i", I.literal(n), I.literal(n + 1), I.literal(1), shared, unroll=1) for n in (0, 1)]
  kernel = I.KernelIR(I.Block(owners[::-1] if reverse else owners), {}, {})
  assert id(witness) in lexical_blocks(kernel.body).shared
  pipeline = kernel_pipeline()
  if not incremental:
    pipeline._cleanup_worklist = None
  kernel = pipeline.run(kernel)
  verify_kernel(kernel)
  with pytest.raises(AssertionError, match="second coordinate"):
    Interpreter(kernel, {}).block(kernel.body)


@pytest.mark.parametrize("start,stop,step", [(0, 127, 16), (112, -1, -16), (2, 19, 4), (5, 6, 9)])
def test_loop_consumers_agree_on_reachable_coordinates(start, stop, step):
  i = local("i")
  body = I.Block([I.Assign("x", i)])
  loop = I.For("i", I.literal(start), I.literal(stop), I.literal(step), body)
  kernel = I.KernelIR(I.Block([loop]), {}, {})
  expected = induction_facts(loop, ValueFacts())
  actual = range(start, stop, step)
  assert (expected.lower, expected.upper) == (min(actual), max(actual))
  assert expected.divisor == abs(step) and expected.residue == start % abs(step)
  geometry = ScopedGeometry(kernel)
  assert geometry.at(body, 0).value_facts({}).infer(i) == expected
  seen = []
  walk_lexical_scopes(kernel, lambda s, scope: seen.append(scope.facts.infer(i)) if isinstance(s, I.Assign) else None)
  assert seen == [expected]
  assert geometry.at(kernel.body, 1).value_facts({}).infer(i) is None


def test_no_facts_from_empty_or_overflowing_iteration():
  assert grid_coordinate(0) is grid_coordinate(-1) is grid_coordinate(1 << 63) is None
  for start, stop, step in ((0, 0, 1), (2**63 - 2, 2**63 - 1, 2), (1 - 2**63, -(2**63), -2)):
    loop = I.For("i", I.literal(start), I.literal(stop), I.literal(step), I.Block())
    assert induction_facts(loop, ValueFacts()) is None


def test_geometry_rechecks_sibling_writes_and_negative_lookups():
  body = I.Block()
  grid = I.Grid(("i",), (I.literal(1),), body)
  kernel = I.KernelIR(I.Block([grid]), {}, {})
  context = PassContext("kernel-cleanup")
  first = ScopedGeometry.for_kernel(kernel, context)
  assert ScopedGeometry.for_kernel(kernel, context) is first
  assert first.at(body, 0).value_facts({}).infer(local("n")) is None
  assert I.constant(first.at(body, 0).normalized(local("i"))) == 0
  body.statements.append(I.Assign("n", I.literal(3)))
  second = ScopedGeometry.for_kernel(kernel, context)
  assert first is not second and second.at(body, 1).value_facts({}).infer(local("n")).constant == 3
  kernel.body.statements.append(I.Grid(("i",), (I.literal(4),), body))
  third = ScopedGeometry.for_kernel(kernel, context)
  assert third is not second and third.at(body, 0).value_facts({}).infer(local("i")) is None
  assert third.at(kernel.body, 2).value_facts({}).infer(local("i")) is None


def clipped_length(width, extent):
  start = I.binary("mul", local("i"), I.literal(width))
  last = I.binary("min", I.binary("add", start, I.literal(width)), extent)
  begin = I.binary("max", I.literal(0), I.binary("min", start, extent))
  return I.binary("sub", I.binary("max", begin, I.binary("min", last, extent)), begin)


def test_clipped_lengths_and_padding_cover_every_coordinate_including_excess_blocks():
  for width in (1, 2, 3, 5, 8, 16, 128):
    for size in (*range(3 * min(width, 16) + 2), 977, 1022):
      count = (size + width - 1) // width
      for blocks in (1, count, count + 2):
        if not blocks:
          continue
        facts = ValueFacts({("local", "i"): grid_coordinate(blocks)})
        length = clipped_length(width, I.literal(size))
        padded = I.binary("mul", I.binary("ceildiv", length, I.literal(16)), I.literal(16))
        actual = {max(0, min(width, size - i * width)) for i in range(blocks)}
        for expr, values in ((length, actual), (padded, {(v + 15) // 16 * 16 for v in actual})):
          result = facts.infer(expr)
          assert (result.lower, result.upper) == (min(values), max(values))
          assert all(result.restrict(v, v) is not None for v in values)
          if blocks == count and len(values) == 2:
            assert result.divisor == max(values) - min(values)


def test_dynamic_window_may_include_both_empty_and_partial_blocks():
  facts = ValueFacts({("local", "i"): grid_coordinate(8), ("local", "n"): IntegerFacts(0, 997)})
  result = facts.infer(clipped_length(128, local("n")))
  assert all(result.restrict(n, n) is not None for n in range(129))


@pytest.mark.parametrize("width", [2, 3, 16, 128])
def test_last_tile_selection_requires_exact_grid_and_signed_native_values(width):
  from vecops.language._compiler.analysis.view_footprints import tile_length

  i = local("i")
  for size in (0, 1, width, width + 1, 2 * width - 1, 2 * width, 3 * width + 1, 2**63 - 1):
    count = (size + width - 1) // width
    for difference in (
      I.binary("sub", I.literal(size), I.binary("mul", i, I.literal(width))),
      I.binary("add", I.binary("mul", I.literal(-width), i), I.literal(size)),
    ):
      expression = I.binary("min", difference, I.literal(width))
      assert tile_length(expression, {"i": count + 1}) is None
      assert tile_length(expression, {"i": count - 1}) is None
      assert tile_length(expression, {}) is None
      result = tile_length(expression, {"i": count})
      if size <= width or size % width == 0:
        assert result is None
      else:
        assert result.coordinate is i
        for coordinate in (0, count - 2, count - 1):
          expected = min(width, size - width * coordinate)
          assert (result.tail if coordinate == result.last else result.full) == expected
  for limit in (local("n"), I.literal(2 * width - 1, dtype=T.uint64)):
    difference = I.binary("sub", limit, I.binary("mul", i, I.literal(width)))
    assert tile_length(I.binary("min", I.literal(width), difference), {"i": 2}) is None


def test_grid_emission_forgets_modified_coordinate_and_restores_outer_scope():
  from vecops.language._compiler.backends.cpu.cpp.grid import GridEmitter

  body = I.Block([I.Assign("j", I.literal(0), declare=False)])
  inner = I.Grid(("j",), (I.literal(8),), body)
  outer = I.Grid(("i",), (I.literal(8),), I.Block([inner]))
  emitter = GridEmitter()
  emitter.ir = I.KernelIR(I.Block([outer]), {}, {})
  with emitter.grid_coordinates(outer):
    assert emitter.coordinate_extents == {"i": 8}
    with emitter.grid_coordinates(inner):
      assert not emitter.coordinate_extents
    assert emitter.coordinate_extents == {"i": 8}
  assert emitter.coordinate_extents is None


def test_layout_proof_preserves_whole_output_and_exception_checks():
  from dataclasses import replace

  from vecops.language._compiler.operations import current

  body = I.Block()
  geometry = ScopedGeometry(I.KernelIR(body, {}, {}))
  scope = geometry.at(body, 0)
  view = I.View("out", T.float32, (I.literal(8), I.literal(7)), (I.literal(7), I.literal(1)), I.literal(0))
  assert scope.writable_layout(view, {}, current())
  for stride in (I.literal(6), I.literal(0), local("n"), I.Expr(I.ScalarType(T.int64), "floordiv", (I.literal(7), I.literal(0))),
                 I.literal(-(2**63)), I.literal(2**62)):
    assert not scope.writable_layout(replace(view, strides=(stride, I.literal(1))), {}, current())


@pytest.mark.parametrize("length", [0, 32, 64, 31, 33, 48])
def test_literal_vector_groups_check_unroll_and_compiled_width(length):
  from types import SimpleNamespace

  from vecops.language._compiler.backends.cpu.cpp.vectors import VectorsEmitter

  lines = []
  emitter = SimpleNamespace(hardware_scope=None, line=lines.append, unique=lambda s: s, vector_size=lambda _: "lanes")
  region = SimpleNamespace(shape=(I.literal(length),), dtype=T.float32, unroll=2, full_chunks=True, extent_fact=None)
  emit = VectorsEmitter.exact_vector_group
  assert emit(emitter, region, None, 0, 64, peel=True) is None
  assert emit(emitter, region, None, 0, None, peel=False) is None
  assert not lines
  token = emit(emitter, region, None, 0, 64, peel=False)
  if length % 32:
    assert token is None and not lines
  else:
    assert token is not None
    assert any(f"{length}ULL % (lanes * 2)" in line for line in lines)
    assert any("VECOPS_KERNEL_SVE_BYTES" in line for line in lines)
    assert f"constexpr bool {token} = false;" in lines
