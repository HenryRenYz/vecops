# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Scratch replay consumes lexical iteration-domain capacity proofs."""

import re

import numpy as np
import pytest
import vecops.language as T
from dsl_test_utils import make_compiler
from vecops.language._compiler.backends.cpu.backend import CPUBackend

OPTIONS = {"private_store_forwarding": False}
CAPACITY_FOUR = re.compile(r"scratch_bytes<[^>]+>\(std::int64_t\{4\}\)")


def scratch_request(source):
  request, = (line for line in source.splitlines() if "dsl_workspace.request(" in line)
  assert not re.search(r"\bdsl_f_\w+\b", request.partition(".bytes=")[2])
  return request


@pytest.mark.parametrize("relation", ("loop_bound", "branch_bound"))
def test_nested_quotient_capacity_and_lexical_branch_refinement(tmp_path, relation):
  branch = relation == "branch_bound"

  @T.func
  def work(i, j, y):
    n = i + j // 2 + 1
    scratch = T.alloc((n,), dtype=T.int64)
    T.store(scratch, i + 4 * j)
    T.compiler_fence()
    T.store(y, T.load(scratch[n - 1]))

  @T.template
  def kernel(Y: T.Tensor((4, 8), dtype=T.int64, access="output")):
    for i in T.serial(4):
      if branch:
        for j in T.serial(8):
          if j < 8 - 2 * i:
            work(i, j, Y[i, j])
      else:
        for j in T.serial(8 - 2 * i):
          work(i, j, Y[i, j])

  lowered = CPUBackend().lower(kernel.ir, (), target="Native", options=OPTIONS)
  assert CAPACITY_FOUR.search(scratch_request(lowered.source))
  assert ".require(" not in lowered.source
  assert [interval.capacity for interval in lowered.backend_ir.storage.intervals] == [4]
  compiler = make_compiler(jobs=2, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build")
  compiled = T.compile(kernel, compiler=compiler, pass_options=OPTIONS)
  assert CAPACITY_FOUR.search(scratch_request(compiled.generated_source))
  assert ".require(" not in compiled.generated_source
  result = np.full((4, 8), -1, dtype=np.int64)
  expected = result.copy()
  for i in range(4):
    for j in range(8 - 2 * i):
      expected[i, j] = i + 4 * j
  compiled(result)
  np.testing.assert_array_equal(result, expected)


def test_empty_scratch_domain_has_no_payload_capacity_obligation(tmp_path):
  @T.template
  def kernel(
    N: T.Tensor((1,), dtype=T.int64),
    Y: T.Tensor((1,), dtype=T.int64, access="output"),
    cap: T.int64,
  ):
    T.store(Y, 17)
    for i in T.serial(4):
      for j in T.serial(i, T.min(i, cap)):
        n = T.load(N[0])
        scratch = T.alloc((n,), dtype=T.int64)
        T.store(scratch, i + j)
        T.compiler_fence()
        T.store(Y[0], T.load(scratch[0]))

  lowered = CPUBackend().lower(kernel.ir, (), target="Native", options=OPTIONS)
  assert ".require(" not in lowered.source
  assert re.search(r"scratch_bytes<std::int64_t>\(std::u?int64_t\{0\}\)", scratch_request(lowered.source))
  compiler = make_compiler(jobs=2, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build")
  compiled = T.compile(kernel, compiler=compiler, pass_options=OPTIONS)
  result = np.empty(1, dtype=np.int64)
  for cap in (3, 4, 5, 9, 16):
    compiled(np.array([-1], dtype=np.int64), result, cap)
    assert result[0] == 17


@pytest.mark.parametrize("form, alignment", (
  ("view", 1), ("nested", 1), ("difference", 1), ("select", 1),
  ("ceildiv", 3), ("add_first", 3), ("sub_first", 3), ("combined", 3),
))
def test_worker_scratch_does_not_reserve_the_whole_clipped_matrix(tmp_path, form, alignment):
  rows, cols, workers, tile = 859, 3, 5, 8

  @T.template
  def kernel(A: T.Tensor((rows, cols), dtype=T.float32),
             Y: T.Tensor((rows, cols), dtype=T.float32, access="output")):
    for worker in T.grid(workers):
      first = rows * worker // workers
      last = rows * (worker + 1) // workers
      for start in T.serial(first, last, tile):
        if form == "select":
          stop = T.where(last >= start + tile, start + tile, last)
        elif form == "nested":
          stop = start + T.min(tile, last - start)
        else:
          stop = T.min(start + tile, last)
        source, target = A[start:stop, :], Y[start:stop, :]
        n = source.shape[0]
        if form == "difference":
          scratch = T.alloc((stop - start, cols))
        elif form == "ceildiv":
          scratch = T.alloc((T.ceildiv(n, alignment), cols))
        elif form == "add_first":
          scratch = T.alloc(((n + alignment - 1) // alignment, cols))
        elif form == "sub_first":
          scratch = T.alloc(((n - 1 + alignment) // alignment, cols))
        elif form == "combined":
          scratch = T.alloc(((n + (alignment - 1)) // alignment, cols))
        else:
          scratch = T.alloc(source.shape)
        scratch_rows = scratch.shape[0]
        T.store(scratch, T.load(source[:scratch_rows, :]) + 1)
        T.compiler_fence()
        T.store(target[:scratch_rows, :], T.load(scratch) * 2)
        T.store(target[scratch_rows:, :], (T.load(source[scratch_rows:, :]) + 1) * 2)

  lowered = CPUBackend().lower(kernel.ir, (), target="Native", options=OPTIONS)
  assert [interval.capacity for interval in lowered.backend_ir.storage.intervals] == [
      (tile + alignment - 1) // alignment * cols]
  if form not in ("view", "select", "sub_first"):
    return
  compiler = make_compiler(jobs=2, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build")
  compiled = T.compile(kernel, compiler=compiler, pass_options=OPTIONS)
  source = np.arange(rows * cols, dtype=np.float32).reshape(rows, cols)
  target = np.full_like(source, -1)
  compiled(source, target)
  np.testing.assert_array_equal(target, (source + 1) * 2)


def test_clipped_native_lane_tile_retains_its_small_workspace(compiler):
  from vecops.workspace_observer import drain, tracking

  @T.template
  def kernel(A: T.Tensor((1152,), dtype=T.float32), B: T.Tensor((1152,), dtype=T.float32, access="output")):
    tile = T.max(T.lanes(T.Vector(T.float32)), 512)
    for start in T.serial(0, 1152, tile):
      source = A[start:start + tile]
      scratch = T.alloc(source.shape, dtype=T.float32)
      T.store(scratch, T.load(source) + 1)
      T.compiler_fence()
      T.store(B[start:start + tile], T.load(scratch))

  compiled = T.compile(kernel, compiler=compiler, pass_options=OPTIONS)
  source = np.arange(1152, dtype=np.float32)
  result = np.full_like(source, -1)
  compiled(source, result)
  result.fill(-1)
  with tracking():
    drain()
    compiled(source, result)
    events = drain()
  np.testing.assert_array_equal(result, source + 1)
  assert [event["bytes"] for event in events] == [512 * source.itemsize]


@pytest.mark.parametrize("execution", ("serial", "grid"))
def test_metadata_empty_loop_does_not_evaluate_capacity_and_active_shape_is_checked(tmp_path, execution):
  N = T.dynamic(lower=0)
  loop = T.serial if execution == "serial" else T.grid

  @T.template
  def kernel(A: T.Tensor((N,), dtype=T.int64), Y: T.Tensor((8,), dtype=T.int64, access="output")):
    T.store(Y, -1)
    for i in loop(N):
      scratch = T.alloc((4 // N - 1,), dtype=T.int64)
      T.store(scratch, i)
      T.compiler_fence()
      if N < 4:
        T.store(Y[i], T.load(scratch[0]))

  compiler = make_compiler(jobs=2, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build")
  compiled = T.compile(kernel, compiler=compiler, pass_options=OPTIONS)
  result = np.empty(8, dtype=np.int64)
  compiled(np.empty(0, dtype=np.int64), result)
  np.testing.assert_array_equal(result, [-1] * 8)
  compiled(np.empty(2, dtype=np.int64), result)
  np.testing.assert_array_equal(result, [0, 1, *([-1] * 6)])
  with pytest.raises((OverflowError, RuntimeError), match="DSL scratch shape overflow"):
    compiled(np.empty(8, dtype=np.int64), result)


def test_lattice_proof_retains_origin_after_symbolic_branch_refinement():
  from vecops.language._compiler import ir as I
  from vecops.language._compiler.analysis.constraints import IterationConstraints

  dtype = I.ScalarType(T.int64)
  position = I.Expr(dtype, "local", data="position")
  lanes = I.Expr(dtype, "streaming_lanes", data=T.float32)
  lower = I.binary("max", I.binary("sub", I.literal(11), lanes), I.literal(3))
  domain = IterationConstraints({"position": (lower, I.literal(15))})
  for left, right in ((lower, I.literal(3)), (I.literal(3), lower)):
    signed = I.binary("mul", I.literal(-2), I.binary("max", left, right))
    assert domain.predicate(I.binary("le", signed, I.literal(-6))) is True
  clipped = I.binary("max", I.literal(3), I.binary("min", I.literal(16), position))
  end = I.binary("min", I.binary("add", position, I.literal(4)), I.literal(16))
  capacity = domain.extent_endpoint(I.binary("sub", end, clipped))
  assert IterationConstraints({}).predicate(I.binary("le", capacity, I.literal(4))) is True
  assert domain.predicate(I.binary("lt", position, I.literal(15))) is not True


@pytest.mark.parametrize("format_name,step", [("dense", 1), ("dense", 2), ("native", 1)])
def test_dynamic_pack_grain_bounds_clipped_worker_scratch(compiler, format_name, step):
  import platform

  import vecops
  from dsl_test_utils import amx_tile_available_for_test
  from vecops._arm_vector_state import get_vector_state
  from vecops.workspace_observer import drain, tracking

  panel, group = 4, 1
  if format_name == "native":
    architecture = platform.machine().lower()
    if architecture in {"amd64", "x86_64"} and amx_tile_available_for_test():
      format_name, panel, group = "amx", 16, 32
    elif architecture in {"arm64", "aarch64"} and (svl := get_vector_state().sme_bytes):
      format_name, panel, group = "sme", svl // 2, 2
    else:
      pytest.skip("requires AMX-TILE or SME")
  rows, inner = T.dynamic(lower=0), T.dynamic(lower=0)

  @T.template
  def kernel(A: T.Tensor((rows, inner), dtype=T.float32),
             C: T.Tensor((rows, inner), dtype=T.float32, access="output")):
    elements = T.packed_size((A.shape[1], panel), dtype=T.bfloat16, side="B", format=format_name)
    width = T.max(1, 256 // T.max(1, elements)) * panel
    for block in T.grid(T.ceildiv(A.shape[0], width), workers=4):
      start = block * width
      length = T.min(width, A.shape[0] - start)
      source = A[start:start + length:step, :]
      target = C[start:start + length:step, :]
      scratch = T.alloc(source.shape)
      T.store(scratch, T.load(source) + 2)
      T.compiler_fence()
      T.store(target, T.load(scratch) * 3)

  compiled = T.compile(kernel, compiler=compiler, pass_options=OPTIONS)
  with vecops.cpu_thread_limit(4), tracking():
    for n, k in ((0, 9), (3, 17), (251, 7), (263, 129)):
      x = np.arange(n * k, dtype=np.float32).reshape(n, k)
      y = np.full_like(x, -1)
      expected = y.copy()
      padded_k = (k + group - 1) // group * group
      width = max(1, 256 // max(1, panel * padded_k)) * panel
      for start in range(0, n, width):
        indices = slice(start, min(n, start + width), step)
        expected[indices] = (x[indices] + 2) * 3
      drain()
      compiled(x, y)
      events = drain()
      if n:
        [event] = events
        assert event["bytes"] == ((min(n, width) + step - 1) // step) * k * x.itemsize
        assert event["replicas"] == min((n + width - 1) // width, 4, vecops.cpu_thread_pool_capacity())
      else:
        assert not events or all(event["bytes"] == 0 for event in events)
      np.testing.assert_array_equal(y, expected)


def test_projection_drops_overflowing_dominated_lane_arm():
  """A tail bounded by a tile does not need INT64_MAX + lanes at entry."""
  from types import SimpleNamespace
  from vecops.language._compiler import ir as I
  from vecops.language._compiler.analysis.constraints import IterationConstraints
  from vecops.language._compiler.backends.cpu.workspace import ScratchGeometry

  dtype = I.ScalarType(T.int64)
  size = I.Expr(dtype, "local", data="size")
  width = I.binary("mul", I.literal(2), I.Expr(dtype, "streaming_lanes", data=T.float32))
  domain = IterationConstraints({"size": (I.literal(1), I.literal(2**63 - 1))})
  geometry = ScratchGeometry.__new__(ScratchGeometry)
  geometry.entry = SimpleNamespace(metadata=lambda value: value is not expression)
  geometry.domain = lambda scope: domain
  geometry._structural_upper = lambda value, scope: None
  bias = I.binary("sub", width, I.literal(1))
  for args in ((size, I.literal(16)), (I.literal(16), size)):
    expression = I.binary("add", I.binary("min", *args), bias)
    capacity = geometry._upper(expression, None)
    expected = I.binary("max", I.literal(0), I.binary("add", I.literal(15), width))
    assert I.same_expr(capacity, expected)
