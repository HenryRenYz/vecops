# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Hardware loops retain one owner and preflight all metadata before entry."""

import re

import numpy as np
import pytest
import vecops.language as T
from dsl_test_utils import amx_tile_available_for_test, assert_hardware_preflight, make_compiler
from vecops._arm_vector_state import get_vector_state
from vecops.language._compiler import ir as I
from vecops.language._compiler.analysis.affine import (
  canonical_integer,
  interval,
  positive_extent,
)
from vecops.language._compiler.backends.cpu.backend import CPUBackend
from vecops.language._compiler.backends.cpu.hardware import amx_initializes_tiles
from vecops.language._compiler.backends.cpu.instruction_metadata import (
  bind_instruction_metadata,
  simplify_loop_metadata,
)
from vecops.language._compiler.frontend.parser import lower
from vecops.language._debug.interpreter import Interpreter


@T.func
def copy_amx_tiles(source, destination):
  for tile in T.serial(source.shape[0], unroll=2):
    value = T.amx.load(0, source[tile, :, :])
    T.amx.store(value, destination[tile, :, :])


def amx_template():
  count = T.dynamic(lower=0)

  @T.template
  def kernel(
    A: T.Tensor((count, 2, 2), dtype=T.int32),
    C: T.Tensor((count, 2, 2), dtype=T.int32, access="inout"),
    D: T.Tensor((count, 2, 2), dtype=T.int32, access="output"),
    enabled: bool = True,
  ):
    original = T.load(C)
    with T.amx.region(((2, 8),)):
      if enabled:
        copy_amx_tiles(A, C)
    T.store(D, original)

  return kernel


def test_hardware_loop_preflight_source():
  artifact = CPUBackend().lower(amx_template().ir, (), target="AVX512")
  source = artifact.source
  assert source.count(".with_resources(") == 1
  assert source.count(".with_configuration(") == 1
  owner = source.split(".with_configuration(", 1)[1].split("#else", 1)[0]
  assert "throw" not in owner and "check_writable" not in owner
  assert "for (vecops::nint_t" in owner
  assert "#pragma clang loop unroll_count(2)" in owner
  assert "vecops::vec::amx::load<0>" in owner
  assert "vecops::vec::amx::store<0>" in owner
  assert "hardware view index is outside" not in source
  assert "VECOPS_INLINE_LAMBDA_NOEXCEPT" in owner


def test_amx_configuration_reuse_requires_tile_initialization_on_all_paths():
  zero = I.ArchitectureCall("amx.zero", 0)
  store = I.ArchitectureCall("amx.store", 0)
  condition = I.Expr(I.ScalarType(T.bool_), "local", data="condition")
  branch = I.If(condition, I.Block([zero]), I.Block([zero]))
  assert amx_initializes_tiles(I.Block([branch, store])) == {0}
  branch = I.If(condition, I.Block([zero]), I.Block([]))
  assert amx_initializes_tiles(I.Block([branch, store])) is None
  loop = I.For("i", I.literal(0), I.literal(4), I.literal(1), I.Block([zero]))
  assert amx_initializes_tiles(I.Block([loop, store])) is None


def test_native_amx_serial_owner_reloads_changed_configuration(tmp_path):
  if not amx_tile_available_for_test():
    pytest.skip("native AMX tile support required")

  @T.template
  def kernel(A: T.Tensor((2, 2), dtype=T.int32),
             C: T.Tensor((3, 2, 2), dtype=T.int32, access="output"),
             D: T.Tensor((3, 2), dtype=T.int32, access="output")):
    for i in T.serial(3, unroll=1):
      with T.amx.region(((2, 8),)):
        T.amx.load(0, A)
        T.amx.store(0, C[i, :, :])
      with T.amx.region(((1, 8),)):
        T.amx.load(0, A[0:1, :])
        T.amx.store(0, D[i:i + 1, :])
      with T.amx.region(((1, 8),)):
        T.amx.load(0, A[1:2, :])
        T.amx.store(0, D[i:i + 1, :])

  compiler = make_compiler(cache_dir=tmp_path / "cache", build_dir=tmp_path / "build")
  compiled = T.compile(kernel, compiler=compiler)
  a = np.arange(4, dtype=np.int32).reshape(2, 2)
  c, d = np.empty((3, 2, 2), np.int32), np.empty((3, 2), np.int32)
  compiled(a, c, d)
  np.testing.assert_array_equal(c, np.broadcast_to(a, c.shape))
  np.testing.assert_array_equal(d, np.broadcast_to(a[1], d.shape))
  assert re.findall(r"\.configure\(dsl_c_tilecfg_\d+, (\d+), true\)", compiled.generated_source) == ["1", "2", "2"]


def test_sme_full_za_rows_drop_runtime_clamps_but_tail_keeps_its_mask():
  from vecops._arm_vector_state import VectorState

  @T.template
  def kernel(A: T.Tensor((37,), dtype=T.float32),
             C: T.Tensor((37,), dtype=T.float32, access="output")):
    with T.sme.region():
      for tile in T.serial(A.shape[0] // 16):
        start = tile * 16
        T.sme.load_hor(0, 0, A[start:start + 16])
        T.sme.store_hor(0, 0, C[start:start + 16])
      T.sme.load_hor(0, 0, A[32:48])
      T.sme.store_hor(0, 0, C[32:48])

  source = CPUBackend().lower(kernel.ir, (1,), target="SME",
                              options={"_vector_state": VectorState(64, 64)}).source
  masks = [line for line in source.splitlines() if "auto dsl_c_za_slice_mask" in line]
  assert ["mtrue" in line for line in masks] == [True, True, False, False]
  stores = [line for line in source.splitlines() if "vecops::vec::sme::store_hor" in line]
  assert "?" not in stores[0]
  assert "48" not in stores[1]


@pytest.mark.parametrize("runtime_guard", [False, True])
def test_adjacent_sme_regions_share_an_owner_only_after_static_preflight(runtime_guard):
  from vecops._arm_vector_state import VectorState

  @T.template
  def kernel(A: T.Tensor((2, 16), dtype=T.float32),
             C: T.Tensor((16,), dtype=T.float32, access="output"), index: int):
    with T.sme.region():
      T.sme.load_hor(0, 0, A[0, :])
    with T.sme.region():
      if runtime_guard:
        T.sme.load_hor(0, 0, A[index, :])
      T.sme.store_hor(0, 0, C)

  source = CPUBackend().lower(kernel.ir, (1,), target="SME",
                              options={"_vector_state": VectorState(64, 64)}).source
  assert source.count(".with_resources(") == (2 if runtime_guard else 1)
  if not runtime_guard:
    assert source.index("coalesced SME instruction region") < source.index("vecops::vec::sme::zero_za();")


def test_adjacent_sme_regions_keep_historical_snapshot_boundary():
  from vecops._arm_vector_state import VectorState

  @T.template
  def kernel(C: T.Tensor((16,), dtype=T.float32, access="inout"),
             D: T.Tensor((16,), dtype=T.float32, access="output")):
    old = T.load(C)
    with T.sme.region():
      T.sme.zero_za()
    with T.sme.region():
      T.sme.store_hor(0, 0, C)
    T.store(D, old)

  source = CPUBackend().lower(kernel.ir, (0, 1), target="SME",
                              options={"_vector_state": VectorState(64, 64)}).source
  assert source.count(".with_resources(") == 2
  assert "coalesced SME instruction region" not in source


@pytest.mark.parametrize("gap", ["private", "dependent", "external", "numeric", "checked_consumer"])
def test_sme_deferral_preserves_preflight_and_store_dependencies(gap):
  from vecops._arm_vector_state import VectorState

  @T.template
  def kernel(A: T.Tensor((2, 16), dtype=T.float32),
             C: T.Tensor((16,), dtype=T.float32, access="output"),
             D: T.Tensor((16,), dtype=T.float32, access="output"), index: int):
    panel = T.alloc((16,), dtype=T.float32)
    intervening = T.alloc((16,), dtype=T.float32)
    with T.sme.region():
      if gap == "numeric":
        T.sme.store(T.sme.load(A[index, :]), panel)
      else:
        T.sme.load_hor(0, 0, A[index, :])
        T.sme.store_hor(0, 0, panel)
    if gap == "external":
      T.store(D, T.full((16,), 2, dtype=T.float32))
    elif gap == "dependent":
      T.store(intervening, T.load(panel))
    else:
      T.store(intervening, T.full((16,), 2, dtype=T.float32))
    with T.sme.region():
      if gap == "checked_consumer":
        T.sme.load_hor(1, 0, A[index, :])
      T.sme.load_hor(0, 0, panel)
      T.sme.store_hor(0, 0, C)
    if gap != "external":
      T.store(D, T.load(intervening))

  source = CPUBackend().lower(kernel.ir, (1, 2), target="SME",
                              options={"_vector_state": VectorState(64, 64)}).source
  assert source.count(".with_resources(") == (1 if gap == "private" else 2)
  if gap == "private":
    assert source.index("hardware view index is outside") < source.index("/* deferred SME producer */")
    assert source.index("/* deferred SME producer */") < source.index("vecops::vec::sme::load_hor<0>")


@pytest.mark.parametrize("start, stop, step, single", [(2, 4, 2, True), (5, 3, -3, True), (2, 5, 2, False)])
def test_instruction_metadata_propagates_a_single_trip_coordinate(start, stop, step, single):
  coordinate = I.Expr(I.ScalarType(T.int64), "local", data="coordinate")
  loop = I.For("coordinate", I.literal(start), I.literal(stop), I.literal(step),
               I.Block([I.Assign("offset", I.binary("mul", coordinate, I.literal(16)))]))
  rewritten, = simplify_loop_metadata(I.Block([loop])).statements
  assert I.constant(rewritten.body.statements[0].value) == (start * 16 if single else None)


def test_streaming_geometry_is_reconstructed_but_runtime_extent_stays_captured():
  count = T.dynamic(lower=1)

  @T.template
  def kernel(A: T.Tensor((count,), dtype=T.int32), C: T.Tensor((count,), dtype=T.int32, access="output")):
    width = (2 * T.sme.streaming_lanes(T.int32)) // 2
    extent = A.shape[0]
    with T.sme.region():
      for i in T.serial(0, extent):
        value = T.sme.load(A[i:i + width])
        T.sme.store(value, C[i:i + width])

  source = CPUBackend().lower(kernel.ir, (), target="SME").source
  owner = source.split("VECOPS_INLINE_LAMBDA_NOEXCEPT", 1)[1].split("#else", 1)[0]
  assert "vecops_dsl::streaming_lanes<std::int32_t>()" in owner
  assert "hardware_metadata" in owner
  assert "throw" not in owner
  # A runtime shape cannot be substituted by the observed native lane count.
  assert re.search(r"hardware_metadata_\d+ = (?!vecops_dsl::streaming_lanes)[^;]+;", owner)


def test_mutable_streaming_geometry_is_not_reconstructed_from_its_initializer():
  count = T.dynamic(lower=1)

  @T.template
  def kernel(A: T.Tensor((count,), dtype=T.int32), C: T.Tensor((count,), dtype=T.int32, access="output"),
             short: bool):
    width = T.sme.streaming_lanes(T.int32)
    if short:
      width = 1
    with T.sme.region():
      for i in T.serial(0, A.shape[0]):
        value = T.sme.load(A[i:i + width])
        T.sme.store(value, C[i:i + width])

  source = CPUBackend().lower(kernel.ir, (), target="SME").source
  owner = source.split("VECOPS_INLINE_LAMBDA_NOEXCEPT", 1)[1].split("#else", 1)[0]
  assert "= vecops_dsl::streaming_lanes<std::int32_t>();" not in owner
  assert re.search(r"hardware_metadata_\d+ = dsl_f_width_\d+;", owner)


def test_owned_hardware_view_and_immutable_metadata():
  @T.template
  def kernel(A: T.Tensor((7, 2, 2), dtype=T.int32), C: T.Tensor((7, 2, 2), dtype=T.int32, access="output")):
    scratch = T.alloc((7, 2, 2), dtype=T.int32)
    T.copy(A, scratch)
    with T.amx.region(((2, 8),)):
      stop = scratch.shape[0]
      for i in T.serial(0, stop, 3, unroll=1):
        T.amx.load(0, scratch[i, :, :])
        T.amx.store(0, C[i, :, :])

  source = CPUBackend().lower(kernel.ir, (), target="AVX512").source
  assert ".with_configuration(" in source
  assert "#pragma GCC unroll 1" in source
  # Constant trip/layout intervals already prove the indexed accesses.
  assert "hardware view index is outside" not in source


def test_hardware_square_transpose_loops_are_not_fused():
  @T.template
  def kernel(A: T.Tensor((4, 4), dtype=T.float32, access="inout")):
    with T.sme.region():
      T.sme.transpose_tile(A, A)

  artifact = CPUBackend().lower(kernel.ir, (), target="SME")
  regions = [s for s in artifact.lowered.kernel.body.statements if isinstance(s, I.HardwareRegion)]
  assert len(regions) == 1
  assert len([s for s in regions[0].body.statements if isinstance(s, I.For)]) == 2


@pytest.mark.parametrize("dtype", ("int8", "float16", "bfloat16", "float32", "float64"))
def test_sme_transpose_tile_is_source_parsed(dtype):
  @T.template
  def kernel(A: T.Tensor((3, 5), dtype=dtype), C: T.Tensor((5, 3), dtype=dtype, access="output")):
    with T.sme.region():
      T.sme.transpose_tile(A, C)

  ir = lower(kernel.ir)
  region = ir.body.statements[0]
  assert isinstance(region, I.HardwareRegion)
  assert [s.body.statements[0].operation for s in region.body.statements if isinstance(s, I.For)] == [
    "sme.load_hor",
    "sme.store_ver",
  ]
  source = CPUBackend().lower(kernel.ir, (), target="SME").source
  assert source.count(".with_resources(") == 1
  owner = source.split("VECOPS_INLINE_LAMBDA_NOEXCEPT", 1)[1].split("#else", 1)[0]
  assert "throw" not in owner and "std::vector" not in owner
  assert "vecops::vec::sme::load_hor<0>" in source
  assert "vecops::vec::sme::store_ver<0>" in source
  assert "std::array<vecops::vec::" not in source


@pytest.mark.parametrize("extent", [1, 7, 16, 17, 33])
def test_correlated_nested_interval_proves_clipped_root(extent):
  outer = I.Expr(I.ScalarType(T.int64), "local", data="outer")
  inner = I.Expr(I.ScalarType(T.int64), "local", data="inner")
  total = I.literal(extent)
  bound = I.binary("min", I.literal(16), I.binary("sub", total, outer))
  lo, hi = interval(
    I.binary("add", outer, inner),
    {"outer": (I.literal(0), I.literal(extent - 1)), "inner": (I.literal(0), I.binary("sub", bound, I.literal(1)))},
  )
  assert I.constant(lo) == 0
  assert I.constant(hi) == extent - 1


def test_hardware_affine_interval_preserves_cancellation():
  i = I.Expr(I.ScalarType(T.int64), "local", data="i")
  width = I.literal(16)
  value = I.binary("sub", I.binary("add", i, width), i)
  lo, hi = interval(value, {"i": (I.literal(0), I.literal(1023))})
  assert I.constant(lo) == I.constant(hi) == 16


def test_integer_metadata_simplification_is_domain_scoped_and_keeps_ssa():
  extent = I.Expr(I.ScalarType(T.int64), "raw", data="M")
  index = I.Expr(I.ScalarType(T.int64), "local", data="i")
  clipped = I.binary("max", I.literal(0), I.binary("min", index, extent))
  width = I.Expr(I.ScalarType(T.int64), "local", data="width")
  operation = I.Assign("address", I.binary("add", clipped, width))
  first = I.For("i", I.literal(0), extent, I.literal(1), I.Block([operation]))
  second = I.For("i", I.literal(-2), extent, I.literal(1), I.Block([operation]))
  rewritten = simplify_loop_metadata(I.Block([first, second]))
  a, b = (loop.body.statements[0].value for loop in rewritten.statements)
  assert I.same_expr(a, I.binary("add", index, width))
  assert not I.same_expr(a, b)
  assert any(v.op == "local" and v.data == "width" for v in I.traversal.walk(a))
  assert first.body.statements[0] is operation


def test_metadata_clamps_do_not_expand_into_cartesian_arms():
  from vecops.language._compiler.ir.traversal import nodes

  i = I.Expr(I.ScalarType(T.int64), "local", data="i")
  value = I.literal(0)
  for offset in range(12):
    value = I.binary("add", value, I.binary("min", I.binary("add", i, I.literal(offset)), I.literal(20)))
  normalized = canonical_integer(value)
  assert len(tuple(nodes(normalized))) < 150
  reference = Interpreter(I.KernelIR(I.Block([]), {}, {}), {})
  for index in (-30, -1, 0, 12, 25):
    reference.environment["i"] = index
    assert reference.value(normalized) == sum(min(index + offset, 20) for offset in range(12))


def test_interval_keeps_nested_invariant_transforms_compact():
  from vecops.language._compiler.ir.traversal import nodes

  raw = lambda name: I.Expr(I.ScalarType(T.int64), "raw", data=name)
  index = I.Expr(I.ScalarType(T.int64), "local", data="i")
  limit = raw("limit")
  value = index
  for _ in range(12):
    value = I.binary("add", I.binary("min", limit, I.binary("max", I.literal(0), value)), I.literal(2))
    value = I.binary("mul", I.literal(3), value)
  low, high = interval(value, {"i": (I.literal(0), I.literal(17))})
  assert sum(isinstance(node, I.Expr) for node in nodes(high)) < 90
  for n in (0, 3, 611):
    reference = Interpreter(I.KernelIR(I.Block([]), {}, {}), {"limit": n})
    reference.environment.update(limit=n, i=0)
    assert reference.value(low) == reference.value(value)
    reference.environment["i"] = 17
    assert reference.value(high) == reference.value(value)


def test_native_extent_products_are_positive_but_unknown_parameters_are_not():
  from vecops.language._compiler.operations import snapshot

  width = I.Expr(I.ScalarType(T.int64), "streaming_lanes", data=T.uint32)
  assert positive_extent(I.binary("mul", I.literal(2), width), snapshot())
  assert not positive_extent(I.binary("mul", I.literal(-1), width), snapshot())
  assert not positive_extent(I.Expr(I.ScalarType(T.int64), "raw", data="unknown"), snapshot())


def test_instruction_metadata_ssa_stays_in_its_loop_and_branch_scope():
  i = I.Expr(I.ScalarType(T.int64), "local", data="i")
  repeated = I.binary("mul", I.binary("add", i, I.literal(1)), I.literal(4))
  view = I.View("A", T.uint8, (repeated,), (I.literal(1),), repeated)
  move = I.ArchitectureCall("sme.load_hor", view=view, operands=("uint32",), slice_index=i)
  condition = I.Expr(I.ScalarType(T.bool_), "raw", data="enabled")
  branch = I.If(condition, I.Block([move, move]), I.Block([move]))
  loop = I.For("i", I.literal(0), I.literal(3), I.literal(1), I.Block([branch]))
  result = bind_instruction_metadata(I.Block([loop]))
  assert len(result.statements) == 1 and isinstance(result.statements[0], I.For)
  changed = result.statements[0].body.statements[0]
  assert isinstance(changed, I.If)
  first, second = changed.body.statements[-2:]
  other = changed.otherwise.statements[-1]
  assert first.view.offset.op == "local"
  assert first.view.offset is first.view.shape[0] is second.view.offset
  assert other.view.offset.data != first.view.offset.data
  assert all(isinstance(s, I.Assign) for s in changed.body.statements[:-2])
  assert move.view.offset is repeated


def test_instruction_metadata_ssa_preserves_literal_geometry():
  width = I.literal(16, dtype=T.int32)
  vector = I.SMEVector("word", T.uint32, width, 1)
  move = I.ArchitectureCall("sme.read_ver", 0, slice_index=I.literal(0), vector=vector)
  result = bind_instruction_metadata(I.Block([I.Assign("width", width), move]))
  extent = result.statements[-1].vector.extent
  assert extent.op == "literal" and extent.data == 16 and extent.type == width.type


@pytest.mark.parametrize("svl", [None, 16, 64, 128])
def test_streaming_full_mask_requires_actual_svl_not_ordinary_vl(svl):
  from types import SimpleNamespace

  from vecops._arm_vector_state import VectorState
  from vecops.language._compiler.backends.cpu.cpp.hardware_sme import SMEInstructionEmitter

  class Emitter(SMEInstructionEmitter):
    environment = SimpleNamespace(vector_state=VectorState(256, svl))

    def scalar(self, expression):
      return str(expression.data)

  emitter = Emitter()
  for dtype in (T.uint8, T.uint16, T.uint32, T.uint64):
    size = dtype.itemsize
    explicit = I.Expr(I.ScalarType(T.int64), "streaming_lanes", data=dtype)
    assert emitter.streaming_mask("Tag", dtype, explicit) == "vecops::vec::mtrue(Tag{})"
    for count in (0, 256 // size, (svl // size if svl is not None else 3)):
      full = svl is not None and count == svl // size
      result = emitter.streaming_mask("Tag", dtype, I.literal(count))
      assert ("mtrue" in result) == full
      assert ("mwhilelt" in result) != full
    wider = I.Expr(I.ScalarType(T.int64), "streaming_lanes", data=T.uint64 if size < 8 else T.uint8)
    assert "mwhilelt" in emitter.streaming_mask("Tag", dtype, wider)


@T.func
def streaming_prefix(count):
  return T.sme.mask(count, dtype=T.uint32)


def test_streaming_mask_is_constructed_once_before_its_consumer_loop():
  from vecops._arm_vector_state import VectorState
  from vecops.language._compiler.ir.traversal import nodes

  @T.template
  def kernel(A: T.Tensor((4, 4), dtype=T.uint32), O: T.Tensor((4, 4), dtype=T.uint32, access="output")):
    with T.sme.region():
      prefix = streaming_prefix(4)
      T.static_assert(prefix.dtype == T.uint32)
      for row in T.serial(4):
        T.sme.load_hor(0, row, A[row, :])
      for column in T.serial(4):
        value = T.sme.read_ver(0, column, prefix)
        T.sme.store_bits(value, O[column, :])

  artifact = CPUBackend().lower(kernel.ir, (), target="SME", options={"_vector_state": VectorState(64, 64)})
  source = artifact.source
  graph = tuple(nodes(artifact.lowered.kernel.body))
  mask = next(node.vector for node in graph if isinstance(node, I.ArchitectureCall) and node.operation == "sme.mask")
  consumer = [node for node in graph if isinstance(node, I.For)][-1]
  declaration = source.index(f"const auto {mask.name} =")
  loop = source.index(f"for (vecops::nint_t {consumer.target}", declaration)
  assert declaration < loop
  assert "mwhilelt" not in source[loop : source.index("vecops::vec::sme::read_ver<0>", loop)]
  assert "std::array<vecops::vec::" not in source


@pytest.mark.parametrize("other_region", [False, True])
def test_streaming_mask_rejects_wrong_width_and_cross_owner_reuse(other_region):
  @T.template
  def kernel(A: T.Tensor((4,), dtype=T.uint32)):
    with T.sme.region():
      prefix = T.sme.mask(4, dtype=T.uint32)
      if not other_region:
        T.sme.read_ver(0, 0, prefix, dtype=T.uint16)
    if other_region:
      with T.sme.region():
        T.sme.read_ver(0, 0, prefix)

  message = "unbound kernel name 'prefix'" if other_region else "same lane width.*this region"
  with pytest.raises(TypeError, match=message):
    CPUBackend().lower(kernel.ir, (), target="SME")


@pytest.mark.parametrize("divisor", [3, 0])
def test_hardware_ceildiv_requires_positive_divisor(divisor):
  @T.template
  def kernel(count: T.int64):
    with T.sme.region():
      if T.ceildiv(count, divisor) > 0:
        T.sme.zero_za()

  if divisor == 0:
    with pytest.raises(TypeError, match="pure integer/boolean metadata"):
      CPUBackend().lower(kernel.ir, (), target="SME")
    return

  source = CPUBackend().lower(kernel.ir, (), target="SME").source
  owner = source[source.index("void __kernel__("):]
  assert not any(helper in owner for helper in ("vecops_dsl::ceildiv(", "vecops_dsl::ceildiv_positive<"))
  assert "% (std::int64_t{3})" in owner and "> 0" in owner


def test_sme_full_word_packing_is_source_parsed_and_operation_ordered():
  from vecops.language._compiler.frontend.helpers import expand_helper
  from vecops.language._compiler.ir.traversal import nodes
  from vecops.language._compiler.operations import snapshot
  from vecops.language._library.sme_packing import pack_full_words

  def raw(name):
    return I.Expr(I.ScalarType(T.int64), "raw", data=name)

  source = I.View("source", T.float16, (raw("M"), raw("K")), (raw("pitch"), I.literal(1)), I.literal(0))
  elements = I.binary("mul", raw("width"), I.literal(4))
  destination = I.View("output", T.float16, (raw("groups"), elements), (elements, I.literal(1)), I.literal(0))
  result, body = expand_helper(
    pack_full_words,
    (source, destination),
    catalog=snapshot(),
    prefix="packing_library",
    keyword_arguments={name: raw(name) for name in ("origin", "width", "chunk", "chunks")},
    hardware_kind="sme",
  )
  assert result is None
  graph = tuple(nodes(I.Block(body)))
  assert any(isinstance(node, I.Prefetch) for node in graph)
  moves = [node for node in graph if isinstance(node, I.ArchitectureCall)]
  assert {node.tile for node in moves} == {0, 1, 2, 3}
  assert all(node.operands == (T.uint32,) for node in moves)
  assert not any(isinstance(node, I.Control) for node in graph)
  transfer = next(
    node
    for node in graph
    if isinstance(node, I.For)
    and any(
      isinstance(child, I.ArchitectureCall) and child.operation == "sme.store_ver" for child in node.body.statements
    )
  )
  instructions = [node.operation for node in transfer.body.statements if isinstance(node, I.ArchitectureCall)]
  assert instructions == ["sme.load_hor", "sme.load_hor", "sme.store_ver", "sme.store_ver"]
  row_loops = [
    node
    for node in graph
    if isinstance(node, I.For)
    and any(
      isinstance(child, I.ArchitectureCall) and child.operation == "sme.load_hor" for child in node.body.statements
    )
  ]
  assert row_loops
  assert all(not any(isinstance(child, I.If) for child in nodes(loop.body)) for loop in row_loops), (
    "prefetch dispatch belongs outside the hot row loop"
  )


def test_sme_packing_stages_executable_library_before_emission(monkeypatch):
  from vecops.language._compiler.backends.cpu.cpp.emitter import generate
  from vecops.language._compiler.frontend import helpers
  from vecops.language._compiler.ir.traversal import nodes

  capacity = T.dynamic(lower=0)

  @T.template
  def kernel(A: T.Tensor((37, 129), dtype=T.float16), O: T.Tensor((capacity,), dtype=T.float16, access="output")):
    T.pack_into(A, O, side="A", format="sme")

  artifact = CPUBackend().lower(kernel.ir, (), target="SME")
  assert "staged 1 packed-layout recipe" in "\n".join(artifact.kernel.diagnostics)
  # Native source recipes may own hardware regions. Every such region is
  # planned before printing; the emitter must not stage another algorithm.
  assert set(artifact.backend_ir.hardware) == {
    id(value) for value in nodes(artifact.kernel.body) if isinstance(value, I.HardwareRegion)
  }

  def forbidden(*args, **kwargs):
    raise AssertionError("packing algorithms must be staged before terminal printing")

  monkeypatch.setattr(helpers, "expand_helper", forbidden)
  source, _ = generate(artifact.backend_ir)
  assert "dsl_pack_" in source
  assert "vecops::vec::" in source
  assert "std::array<vecops::vec::" not in source


def test_sme_packing_uses_all_external_packed_dimensions():
  @T.template
  def kernel(A: T.Tensor((37, 129), dtype=T.uint8), O: T.Tensor((2, 33, 32, 4), dtype=T.uint8, access="output")):
    T.pack_into(A, O, side="A", format="sme")

  source = CPUBackend().lower(kernel.ir, (), target="SME").source
  actual = "std::int64_t{2}, std::int64_t{33}, std::int64_t{32}, std::int64_t{4}"
  assert "packed_storage_valid<4>(" in source and "{" + actual + "}" in source
  assert "packed output buffer too small" in source
  assert "sme_pack_capacity_value" not in source, "packed logical axes replace per-store capacity clamps"


def test_two_sme_library_programs_keep_separate_lexical_names():
  @T.template
  def kernel(
    A: T.Tensor((16, 16), dtype=T.float32),
    B: T.Tensor((16, 16), dtype=T.float32),
    C: T.Tensor((16, 16), dtype=T.float32, access="output"),
    D: T.Tensor((16, 16), dtype=T.float32, access="output"),
  ):
    with T.sme.region():
      T.copy(T.transpose(A), C, implementation="sme")
      T.copy(T.transpose(B), D, implementation="sme")

  source = CPUBackend().lower(kernel.ir, (), target="SME").source
  assert source.count(".with_resources(") == 1
  assert source.count("/* library instruction program */ {") == 2


def test_proven_hardware_prefetch_needs_no_preflight_check():
  extent = T.dynamic(lower=0)

  @T.template
  def kernel(A: T.Tensor((extent,), dtype=T.float32)):
    with T.sme.region():
      for i in T.serial(extent, unroll=1):
        T.prefetch(A[i])

  source = CPUBackend().lower(kernel.ir, (), target="SME").source
  assert "hardware view index is outside" not in source
  owner = source.split("VECOPS_INLINE_LAMBDA_NOEXCEPT", 1)[1].split("#else", 1)[0]
  assert "vecops::vec::prefetch" in owner
  assert "throw" not in owner


def test_hardware_prefetch_retains_scalar_index_bounds():
  @T.template
  def kernel(A: T.Tensor((8,), dtype=T.float32)):
    with T.sme.region():
      for i in T.serial(8, unroll=1):
        T.prefetch(A[i + 1])

  artifact = CPUBackend().lower(kernel.ir, (), target="SME")
  plans = tuple(artifact.backend_ir.hardware.values())
  assert len(plans) == 1
  reference = Interpreter(artifact.lowered.kernel, {"A": np.empty(8, dtype=np.float32)})
  with pytest.raises(AssertionError, match="hardware view index is outside"):
    assert_hardware_preflight(reference, plans[0])


@pytest.mark.parametrize("extra", [0, 1])
def test_hardware_preflight_correlated_empty_tail(extra):
  @T.template
  def kernel(A: T.Tensor((48,), dtype=T.float32)):
    with T.sme.region():
      for panel in T.serial(2, unroll=1):
        for row in T.serial(T.min(16, 32 - 32 * panel), unroll=1):
          T.prefetch(A[32 * panel + 32 + row + extra])

  artifact = CPUBackend().lower(kernel.ir, (), target="SME")
  plan, = artifact.backend_ir.hardware.values()
  reference = Interpreter(artifact.lowered.kernel, {"A": np.empty(48, dtype=np.float32)})
  if extra:
    with pytest.raises(AssertionError, match="hardware view index is outside"):
      assert_hardware_preflight(reference, plan)
  else:
    assert_hardware_preflight(reference, plan)


def test_hardware_preflight_uses_enclosing_runtime_step_bounds():
  @T.template
  def kernel(A: T.Tensor((8,), dtype=T.float32), step: T.int64):
    for i in T.serial(0, 8, T.max(1, T.min(step, 4))):
      with T.sme.region():
        T.prefetch(A[i])
        T.prefetch(A[i + 1])

  artifact = CPUBackend().lower(kernel.ir, (), target="SME")
  plan, = artifact.backend_ir.hardware.values()
  assert len(plan.checks) == 1
  assert plan.checks[0][2] == "hardware view index is outside its tensor"


@pytest.mark.parametrize("dtype", ["uint8", "int8", "float16", "float32", "float64"])
@pytest.mark.parametrize("side", ["A", "B"])
def test_native_sme_dsl_full_word_packing(dtype, side, tmp_path, matrix_recipe=False):
  from vecops.language._library.sme_matmul import _pack_dense

  state = get_vector_state()
  if state.sme_bytes is None:
    pytest.skip("actual SME target required")
  panel = 2 * (state.sme_bytes // (8 if dtype == "float64" else 4))
  quantum = max(1, 4 // T.DType(dtype).itemsize)
  spatial, k = panel + 5, 5 * (state.sme_bytes // T.DType(dtype).itemsize) + 1
  capacity = ((spatial + panel - 1) // panel) * ((k + quantum - 1) // quantum) * panel * quantum
  shape, strides = ((spatial, k), (k, 1)) if side == "A" else ((k, spatial), (1, k))

  @T.template
  def kernel(A: T.Tensor(shape, strides, dtype), O: T.Tensor((capacity,), dtype=dtype, access="output")):
    if matrix_recipe:
      packed = T.reshape(O, ((spatial + panel - 1) // panel, (k + quantum - 1) // quantum, panel * quantum))
      _pack_dense(T.load(A), side, packed, dtype, quantum)
    else:
      T.pack_into(A, O, side=side, format="sme")

  compiler = make_compiler(target="Native", jobs=4, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build")
  compiled = T.compile(kernel, compiler=compiler)
  data = ((np.arange(spatial * k) % 13) / (4 if dtype.startswith("float") else 1)).astype(dtype).reshape(spatial, k)
  if dtype == "float64":
    # Raw 64-bit ZA transposes must not quiet a signaling NaN, flush a tiny
    # value or change negative zero. Compare storage bits, not float equality.
    payloads = np.array([0x8000000000000000, 1, 0x0010000000000000,
                         0x7ff0000000000000, 0x7ff8000000001234, 0x7ff0000000004321], np.uint64)
    data.view(np.uint64).reshape(-1)[:len(payloads)] = payloads
  output = np.empty(capacity, dtype=dtype)
  compiled.operator.native(data if side == "A" else data.T, output, **compiled._core.specialization_values)
  expected = np.zeros(((spatial + panel - 1) // panel, (k + quantum - 1) // quantum, panel, quantum), dtype=dtype)
  for row in range(spatial):
    for column in range(k):
      if dtype == "float64":
        expected.view(np.uint64)[row // panel, column // quantum, row % panel, column % quantum] = data.view(np.uint64)[row, column]
      else:
        expected[row // panel, column // quantum, row % panel, column % quantum] = data[row, column]
  np.testing.assert_array_equal(output.view(np.uint64) if dtype == "float64" else output,
                                expected.reshape(-1).view(np.uint64) if dtype == "float64" else expected.reshape(-1))
  if matrix_recipe:
    assert "sme::load_hor<" in compiled.generated_source


@pytest.mark.parametrize("side", ["A", "B"])
def test_native_sme_recipe_float64_packing_preserves_storage_bits(side, tmp_path):
  test_native_sme_dsl_full_word_packing("float64", side, tmp_path, matrix_recipe=True)


@pytest.mark.parametrize(
  "source_dtype,output_dtype,compute",
  [
    ("float16", "float32", "float32"),
    ("float32", "float16", "float32"),
    ("float16", "float64", "float64"),
    ("float64", "float32", "float64"),
  ],
)
def test_sme_dsl_transpose_conversion_source(source_dtype, output_dtype, compute):
  @T.template
  def kernel(A: T.Tensor((3, 5), dtype=source_dtype), C: T.Tensor((5, 3), dtype=output_dtype, access="output")):
    with T.sme.region():
      T.sme.transpose_tile(A, C, compute_dtype=compute)

  source = CPUBackend().lower(kernel.ir, (), target="SME").source
  owner = source.split("VECOPS_INLINE_LAMBDA_NOEXCEPT", 1)[1].split("#else", 1)[0]
  assert "throw" not in owner and "check_writable" not in owner
  if source_dtype != compute:
    assert "vecops::vec::load_convert" in owner and "vecops::vec::sme::write_hor" in owner
  if output_dtype != compute:
    assert "vecops::vec::sme::read_ver" in owner and "vecops::vec::store_convert" in owner
  assert "std::array<vecops::vec::" not in source


def test_sme_matrix_transpose_has_one_owner_and_correlated_tail_bounds():
  m, n = T.dynamic(lower=0), T.dynamic(lower=0)

  @T.template
  def kernel(A: T.Tensor((m, n), dtype=T.float32), C: T.Tensor((n, m), dtype=T.float32, access="output")):
    with T.sme.region():
      T.sme.transpose_matrix(A, C)

  source = CPUBackend().lower(kernel.ir, (), target="SME").source
  assert source.count(".with_resources(") == 1
  assert "SME matrix transpose requires disjoint operands" in source
  assert "vecops::vec::sme::load_hor<0>" in source
  assert "vecops::vec::sme::store_ver<0>" in source
  assert "std::array<vecops::vec::" not in source


@pytest.mark.parametrize("dtype,compute", [("uint8", "uint8"), ("float16", "float32"), ("float32", "float64")])
@pytest.mark.parametrize("streaming_bytes", [16, 32, 64, 128])
def test_sme_matrix_preflight_accepts_empty_and_clipped_tiles(dtype, compute, streaming_bytes):

  m, n = T.dynamic(lower=0), T.dynamic(lower=0)

  @T.template
  def kernel(A: T.Tensor((m, n), dtype=dtype), C: T.Tensor((n, m), dtype=compute, access="output")):
    with T.sme.region():
      T.sme.transpose_matrix(A, C, compute_dtype=compute)

  artifact = CPUBackend().lower(kernel.ir, (), target="SME")
  plan = next(iter(artifact.backend_ir.hardware.values()))

  class MetadataInterpreter(Interpreter):
    def value(self, expression):
      if isinstance(expression, I.Expr) and expression.op == "streaming_lanes":
        return streaming_bytes // T.DType(expression.data).itemsize
      return super().value(expression)

  for rows, columns in ((0, 31), (31, 0), (3, 5), (31, 65), (129, 63)):
    reference = MetadataInterpreter(
      artifact.lowered.kernel,
      {"A": np.empty((rows, columns), dtype=dtype), "C": np.empty((columns, rows), dtype=compute)},
    )
    assert_hardware_preflight(reference, plan)


def test_automatic_transpose_stages_dsl_before_cpp_emission(monkeypatch):
  from vecops.language._compiler.backends.cpu.cpp.emitter import generate
  from vecops.language._compiler.frontend import helpers

  m, n = T.dynamic(lower=0), T.dynamic(lower=0)

  @T.template
  def kernel(A: T.Tensor((m, n), dtype=T.float16), C: T.Tensor((n, m), dtype=T.float32, access="output")):
    T.library.transpose_copy(A, C, compute_dtype=T.float32, implementation="sme")

  artifact = CPUBackend().lower(kernel.ir, (), target="SME")
  plans = tuple(artifact.backend_ir.transposes.values())
  assert len(plans) == 1 and isinstance(plans[0].sme_program, I.Block)

  def forbidden(*args, **kwargs):
    raise AssertionError("DSL staging leaked into terminal printing")

  monkeypatch.setattr(helpers, "expand_helper", forbidden)
  source, _ = generate(artifact.backend_ir)
  assert "sme_library_" in source
  assert "vecops::vec::sme::write_hor<0>" in source
  assert "vecops::vec::sme::store_ver<0>" in source
  assert "std::array<vecops::vec::" not in source


@pytest.mark.parametrize(
  "size,input_dtype,output_dtype,compute,pairs,static",
  [
    (1024, "uint8", "uint8", "uint8", True, False),
    (1024, "float32", "float32", "float32", True, False),
    (128, "float32", "float16", "float32", True, True),
    (16, "float16", "float64", "float64", False, False),
  ],
)
def test_automatic_sme_dsl_preserves_pair_and_static_schedules(size, input_dtype, output_dtype, compute, pairs, static):
  from vecops._arm_vector_state import VectorState
  from vecops.language._compiler.ir.traversal import nodes

  @T.template
  def kernel(
    A: T.Tensor((size, size), dtype=input_dtype), C: T.Tensor((size, size), dtype=output_dtype, access="output")
  ):
    T.library.transpose_copy(A, C, compute_dtype=compute, implementation="sme")

  artifact = CPUBackend().lower(
    kernel.ir,
    (),
    target="SME",
    options={
      "_vector_state": VectorState(64, 64),
      "cpu_transpose_sme_const_half_output": static,
      "cpu_transpose_sme_const_half_full_input": static,
    },
  )
  plan = next(iter(artifact.backend_ir.transposes.values()))
  assert plan.sme_pairs == pairs and plan.sme_program is not None
  loops = [node for node in nodes(plan.sme_program) if isinstance(node, I.For)]
  assert any(I.constant(loop.step) == 2 for loop in loops) == pairs
  assert any(isinstance(node, I.If) for node in nodes(plan.sme_program)) == static
  assert "std::array<vecops::vec::" not in artifact.source


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_streaming_mopa_loop_codegen(dtype):
  @T.template
  def kernel(
    A: T.Tensor((2, 7), (1, 2), dtype),
    B: T.Tensor((7, 2), dtype=dtype),
    C: T.Tensor((2, 2), dtype=dtype, access="output"),
  ):
    with T.sme.region():
      T.sme.zero_za()
      for k in T.serial(7, unroll=2):
        a = T.sme.load(A[:, k])
        b = T.sme.load(B[k, :])
        T.sme.mopa(0, a, b)
      T.sme.store_tile(0, C)

  source = CPUBackend().lower(kernel.ir, (), target="SME").source
  assert "vecops::vec::sme::mopa<0" in source
  assert "#pragma clang loop unroll_count(2)" in source
  assert "std::array<vecops::vec::" not in source


def test_sme_compute_dtype_uses_shared_normalizer():
  @T.template
  def kernel(A: T.Tensor((3, 5), dtype=T.float16), C: T.Tensor((5, 3), dtype=T.float32, access="output")):
    with T.sme.region():
      T.sme.transpose_tile(A, C, compute_dtype=T.float32)

  source = CPUBackend().lower(kernel.ir, (), target="SME").source
  assert "ScalableTag<float, 0>" in source
  assert "vecops::vec::sme::write_hor" in source


def test_sme_rank_one_store_retains_preflight_and_write_effect():
  @T.template
  def kernel(C: T.Tensor((3, 5), dtype=T.float32, access="inout")):
    with T.sme.region():
      T.sme.store_hor(0, 7, C[2, :])

  artifact = CPUBackend().lower(kernel.ir, (), target="SME")
  plan = next(iter(artifact.backend_ir.hardware.values()))
  assert len(plan.writes) == 1
  source = artifact.source
  owner = source.index(".with_resources(")
  for message in (
    "SME operand must fit one streaming word/tile",
    "SME ZA slice index is outside its streaming tile",
  ):
    assert source.index(message) < owner


def word_reinterpret_template():
  extent = T.dynamic(lower=0)

  @T.template
  def kernel(A: T.Tensor((extent,), dtype=T.uint8), C: T.Tensor((extent,), dtype=T.uint8, access="output")):
    with T.sme.region():
      T.sme.load_hor(2, 0, A, word_dtype=T.uint32)
      T.sme.store_hor(2, 0, C, word_dtype=T.uint32)

  return kernel


def test_raw_za_memory_word_width_is_independent_of_storage_elements():
  source = CPUBackend().lower(word_reinterpret_template().ir, (), target="SME").source
  assert "ScalableTag<std::uint32_t, 0>" in source
  assert "vecops::vec::sme::load_hor<2>" in source
  assert "vecops::vec::sme::store_hor<2>" in source
  assert " / std::int64_t{4})" in source
  assert "load_convert" not in source.split("void __kernel__", 1)[1]


def test_native_raw_za_word_prefix_preserves_fractional_suffix(tmp_path):
  state = get_vector_state()
  if state.sme_bytes is None:
    pytest.skip("actual SME target required")
  compiler = make_compiler(target="Native", jobs=4, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build")
  compiled = T.compile(word_reinterpret_template(), compiler=compiler)
  for count in (0, 1, 3, 7, state.sme_bytes - 1, state.sme_bytes, state.sme_bytes + 3):
    a = np.arange(count, dtype=np.uint8)
    c = np.full(count, 0xA5, dtype=np.uint8)
    compiled.operator.native(a, c, **compiled._core.specialization_values)
    expected = np.full(count, 0xA5, dtype=np.uint8)
    expected[: count // 4 * 4] = a[: count // 4 * 4]
    np.testing.assert_array_equal(c, expected)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_native_sme_mopa_loop(dtype, tmp_path):
  if get_vector_state().sme_bytes is None:
    pytest.skip("actual SME target required")

  @T.template
  def kernel(
    A: T.Tensor((2, 7), (1, 2), dtype),
    B: T.Tensor((7, 2), dtype=dtype),
    C: T.Tensor((2, 2), dtype=dtype, access="output"),
  ):
    with T.sme.region():
      T.sme.zero_za()
      for k in T.serial(7, unroll=2):
        a = T.sme.load(A[:, k])
        b = T.sme.load(B[k, :])
        T.sme.mopa(0, a, b)
      T.sme.store_tile(0, C)

  compiler = make_compiler(target="Native", jobs=4, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build")
  a = (np.arange(14).reshape(7, 2) / 4).astype(dtype).T.copy(order="F")
  b = (np.arange(14).reshape(7, 2) / 8).astype(dtype)
  c = np.empty((2, 2), dtype=dtype)
  compiled = T.compile(kernel, compiler=compiler)
  compiled.operator.native(a, b, c, **compiled._core.specialization_values)
  np.testing.assert_array_equal(c, a @ b)


@pytest.mark.parametrize("mode", ("ordinary_load", "allocation", "unbounded", "divide", "mutable"))
def test_unsafe_hardware_control_rejected(mode):
  @T.template
  def kernel(A: T.Tensor((4, 2, 2), dtype=T.int32), C: T.Tensor((4, 2, 2), dtype=T.int32, access="output")):
    with T.amx.region(((2, 8),)):
      if mode == "ordinary_load":
        for i in T.serial(4):
          T.store(C[i, :, :], T.load(A[i, :, :]))
      elif mode == "allocation":
        T.alloc((2, 2), dtype=T.int32)
      elif mode == "unbounded":
        while True:
          T.amx.zero(0)
      elif mode == "divide":
        for i in T.serial(T.load(A[0, 0, 0])):
          T.amx.zero(0)
      else:
        i = 0
        for j in T.serial(4):
          i += 1  # noqa: SIM113 -- intentionally rejected mutable instruction-region state
          T.amx.zero(0)

  with pytest.raises(TypeError, match="hardware"):
    CPUBackend().lower(kernel.ir, (), target="AVX512")


def test_native_amx_loop_preserves_captures(tmp_path):
  if not amx_tile_available_for_test():
    pytest.skip("native AMX tile support required")
  compiler = make_compiler(
    target="Native", cc="gcc", cxx="g++", cache_dir=tmp_path / "cache", build_dir=tmp_path / "build"
  )
  compiled = T.compile(amx_template(), compiler=compiler)
  for count in (0, 1, 7):
    a = np.arange(count * 4, dtype=np.int32).reshape(count, 2, 2)
    for enabled in (False, True):
      c = np.full_like(a, 73)
      d = np.empty_like(a)
      compiled.operator.native(a, c, d, enabled, **compiled._core.specialization_values)
      np.testing.assert_array_equal(c, a if enabled else np.full_like(a, 73))
      np.testing.assert_array_equal(d, np.full_like(a, 73))


@pytest.mark.parametrize(
  "dtype,out_dtype,compute,width",
  [
    ("int8", "int8", "int8", 1),
    ("float16", "float16", "float16", 2),
    ("bfloat16", "bfloat16", "bfloat16", 2),
    ("float32", "float32", "float32", 4),
    ("float64", "float64", "float64", 8),
    ("float16", "float32", "float32", 4),
    ("float32", "float16", "float32", 4),
    ("float16", "float64", "float64", 8),
    ("float64", "float32", "float64", 8),
  ],
)
def test_native_sme_dsl_transpose_tile(dtype, out_dtype, compute, width, tmp_path):
  state = get_vector_state()
  if state.sme_bytes is None:
    pytest.skip("actual SME target required")
  lanes = state.sme_bytes // width
  m, n = T.dynamic(lower=0), T.dynamic(lower=0)
  source_pitch, target_pitch = T.dynamic(), T.dynamic()

  @T.template
  def kernel(
    A: T.Tensor((m, n), (source_pitch, 1), dtype),
    C: T.Tensor((n, m), (target_pitch, 1), out_dtype, access="output"),
  ):
    with T.sme.region():
      T.sme.transpose_tile(A, C, compute_dtype=compute)

  numpy_dtype = np.dtype(pytest.importorskip("ml_dtypes").bfloat16) if dtype == "bfloat16" else np.dtype(dtype)
  input_width = numpy_dtype.itemsize
  output_dtype = np.dtype(pytest.importorskip("ml_dtypes").bfloat16) if out_dtype == "bfloat16" else np.dtype(out_dtype)
  bits = np.dtype(f"uint{output_dtype.itemsize * 8}")
  raw = dtype == out_dtype == compute
  compiler = make_compiler(target="Native", jobs=4, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build")
  compiled = T.compile(kernel, compiler=compiler)
  rng = np.random.default_rng(531)
  for rows, columns in ((0, lanes), (lanes, 0), (1, 1), (min(3, lanes), min(5, lanes)), (lanes, lanes)):
    payload = rng.integers(0, 256, size=rows * columns * input_width, dtype=np.uint8)
    a = (
      payload.view(numpy_dtype).reshape(rows, columns)
      if raw
      else ((np.arange(rows * columns) % 17 - 8) / 4).astype(numpy_dtype).reshape(rows, columns)
    )
    for negative in (False, True):
      source = a[::-1] if negative else a
      c = np.empty((columns, rows), dtype=output_dtype)
      target = c[::-1] if negative else c
      compiled.operator.native(source, target, **compiled._core.specialization_values)
      expected = source.T.copy() if raw else source.astype(np.dtype(compute)).astype(output_dtype).T.copy()
      np.testing.assert_array_equal(target.view(bits), expected.view(bits))
    if rows == columns and raw:
      expected = a.T.copy().view(bits)
      compiled.operator.native(a, a, **compiled._core.specialization_values)
      np.testing.assert_array_equal(a.view(bits), expected)
  # A rejected capacity must fail before the owner, not corrupt ZA state.
  a = np.ones((lanes + 1, 1), dtype=numpy_dtype)
  c = np.full((1, lanes + 1), 7, dtype=output_dtype)
  with pytest.raises(Exception, match="streaming"):
    compiled.operator.native(a, c, **compiled._core.specialization_values)
  np.testing.assert_array_equal(c, np.full_like(c, 7))


@pytest.mark.parametrize(
  "dtype,output_dtype,compute",
  [
    ("uint8", "uint8", "uint8"),
    ("float16", "float32", "float32"),
    ("float32", "float16", "float32"),
    ("float64", "float32", "float32"),
  ],
)
def test_native_sme_matrix_transpose(dtype, output_dtype, compute, tmp_path):
  if get_vector_state().sme_bytes is None:
    pytest.skip("actual SME target required")
  m, n = T.dynamic(lower=0), T.dynamic(lower=0)
  source_pitch, target_pitch = T.dynamic(), T.dynamic()

  @T.template
  def kernel(
    A: T.Tensor((m, n), (source_pitch, 1), dtype), C: T.Tensor((n, m), (target_pitch, 1), output_dtype, access="output")
  ):
    with T.sme.region():
      T.sme.transpose_matrix(A, C, compute_dtype=compute)

  compiler = make_compiler(target="Native", jobs=4, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build")
  compiled = T.compile(kernel, compiler=compiler)
  for rows, columns in ((0, 31), (31, 0), (3, 5), (31, 65), (129, 63)):
    a = np.zeros((rows, columns + 3), dtype=dtype)[:, :columns]
    a[:] = ((np.arange(rows * columns) % 17) / 4).reshape(rows, columns)
    for negative in (False, True):
      source = a[::-1] if negative else a
      output = np.empty((columns, rows + 5), dtype=output_dtype)[:, :rows]
      target = output[::-1] if negative else output
      compiled.operator.native(source, target, **compiled._core.specialization_values)
      np.testing.assert_array_equal(target, source.astype(compute).astype(output_dtype).T)
