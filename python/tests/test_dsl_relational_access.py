# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Executable access contracts at grid, vector and packed boundaries."""

import platform

import numpy as np
import pytest
import vecops.language as T
from dsl_test_utils import amx_tile_available_for_test, make_compiler
from vecops._arm_vector_state import get_vector_state
from vecops.language._compiler import ir as I
from vecops.language._compiler.analysis.constraints import local_references
from vecops.language._compiler.analysis.scoped_geometry import ScopedGeometry
from vecops.language._compiler.backends.cpu.backend import CPUBackend
from vecops.language._compiler.backends.cpu.grid import plan_grid, plan_resident_grid
from vecops.language._compiler.backends.cpu.workspace import ScratchGeometry
from vecops.language._compiler.environment import freeze
from vecops.language._compiler.frontend.parser import lower
from vecops.language._compiler.ir.traversal import nodes


@T.func
def prefetch_panels(view):
  for panel in T.serial(T.ceildiv(view.shape[0], 32)):
    start = panel * 32
    for lane in T.serial(T.min(16, view.shape[0] - start)):
      T.prefetch(view[start + lane])
    for lane in T.serial(T.min(16, view.shape[0] - start - 16)):
      T.prefetch(view[start + 16 + lane])


def grid_tail_template(arm):
  rows = T.dynamic(lower=0, upper=768)

  @T.template
  def kernel(A: T.Tensor((rows,), dtype=T.float32), C: T.Tensor((rows,), dtype=T.float32, access="output")):
    for shard in T.grid(3, workers=1):
      start = shard * 256
      stop = T.min(start + 256, A.shape[0])
      view = A[start:stop]
      if arm:
        with T.sme.region():
          prefetch_panels(view)
      else:
        with T.amx.region(((1, 4),)):
          prefetch_panels(view)
      T.copy(view, C[start:stop])

  return kernel


def test_tail_views_across_grid_programs(tmp_path):
  arm = platform.machine() in {"aarch64", "arm64"}
  state = get_vector_state()
  if not (state.sme_bytes if arm else amx_tile_available_for_test()):
    pytest.skip("requires a native SME or AMX tile target")
  template = grid_tail_template(arm)
  options = {"_vector_state": state} if arm else {}
  lowered = CPUBackend().lower(template.ir, (), target="Native", options=options)
  program = lowered.backend_ir.vectors.kernel
  region = next(node for node in nodes(program.body) if isinstance(node, I.HardwareRegion))
  plan = lowered.backend_ir.hardware[id(region)]
  counters = {loop.target for loop in nodes(region.body) if type(loop) is I.For}
  references = local_references(plan.checks)
  assert not (counters & references)
  assert not plan.checks and plan.fallback is None
  print(f"grid tail preflight checks={len(plan.checks)} owner_local_references={sorted(counters & references)}")

  compiler = make_compiler(jobs=1, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build")
  compiled = T.compile(template, compiler=compiler)
  for rows in (768, 767, 0):
    data = np.arange(rows, dtype=np.float32)
    output = np.empty_like(data)
    compiled(data, output)
    np.testing.assert_array_equal(output, data)
    print(f"grid tail rows={rows} passed")


def test_logical_vector_index_keeps_the_loop_relation(tmp_path):
  @T.template
  def kernel(A: T.Tensor((4, 2), dtype=T.float32),
             C: T.Tensor((4, 8, 2), dtype=T.float32, access="output")):
    value = T.load(A)
    for i in T.serial(4, unroll=1):
      for j in T.serial(8 - 2 * i, unroll=1):
        T.store(C[i, j, :], value[i + j // 2, :])

  compiler = make_compiler(jobs=1, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build")
  compiled = T.compile(kernel, compiler=compiler)
  assert "logical tile index out of bounds" not in compiled.generated_source
  data = np.arange(8, dtype=np.float32).reshape(4, 2)
  output, expected = (np.full((4, 8, 2), -1, np.float32) for _ in range(2))
  for i in range(4):
    for j in range(8 - 2 * i):
      expected[i, j, :] = data[i + j // 2, :]
  compiled(data, output)
  np.testing.assert_array_equal(output, expected)


def test_resident_preflight_substitutes_only_dominating_definitions():
  @T.template
  def kernel(C: T.Tensor((2,), dtype=T.int64, access="output"), requested: T.int64):
    bound = T.min(requested, 2)
    assert bound > 0
    for row in T.grid(2):
      C[row] = row

  program = lower(kernel.ir)
  declaration, check, grid = program.body.statements
  environment = freeze(target="Native")
  plans = {id(grid): plan_grid(grid, environment)}

  def resident():
    scope = ScopedGeometry(program)
    geometry = ScratchGeometry(program, environment.operations)
    return plan_resident_grid(program, plans, {}, lambda: scope, geometry.entry.metadata)

  plan = resident()
  assert plan is not None and len(plan.preflight) == 1
  assert not local_references(plan.preflight[0].condition)

  # Exercise the planner directly with an IR reference that cannot be
  # evaluated at the preflight point, regardless of later declarations.
  program.body.statements = [check, declaration, grid]
  assert resident() is None


def test_grid_workers_admit_dominating_conditional_metadata(tmp_path):
  rows, cols = T.dynamic(lower=0), T.dynamic(lower=0)

  @T.template
  def kernel(A: T.Tensor((rows, cols), dtype=T.float32),
             C: T.Tensor((rows, cols), dtype=T.float32, access="output")):
    elements = A.shape[0] * A.shape[1]
    workers = T.where(elements <= 32, 1, 0)
    for i in T.grid(A.shape[0], workers=workers):
      T.copy(A[i, :], C[i, :])

  artifact = CPUBackend().lower(kernel.ir, (), target="Native")
  assert artifact.backend_ir.resident_grid is not None
  compiler = make_compiler(jobs=1, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build")
  compiled = T.compile(kernel, compiler=compiler)
  for shape in ((4, 5), (8, 8)):
    source = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    result = np.empty_like(source)
    compiled(source, result)
    np.testing.assert_array_equal(result, source)


def test_packed_validation_shared_by_equivalent_decoders(tmp_path):
  capacity, stride = T.dynamic(lower=0), T.dynamic()

  @T.template
  def kernel(P: T.Tensor((capacity,), (stride,), T.float32),
             C: T.Tensor((3, 4), dtype=T.float32, access="output")):
    first = T.packed_view(P, (3, 4), side="A", format="dense")
    second = T.packed_view(P, (3, 4), side="A", format="dense")
    T.store(C, first + second)

  compiler = make_compiler(jobs=1, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build")
  compiled = T.compile(kernel, compiler=compiler)
  assert compiled.generated_source.count("packed_storage_valid<") == 1
  data = np.arange(24, dtype=np.float32)
  output = np.empty((3, 4), np.float32)
  compiled(data[:12], output)
  np.testing.assert_array_equal(output, 2 * data[:12].reshape(3, 4))
  aliased = data[:12].copy()
  compiled(aliased, aliased.reshape(3, 4))
  np.testing.assert_array_equal(aliased, 2 * data[:12])
  for invalid in (data[:11], data[::2]):
    with pytest.raises((ValueError, RuntimeError), match="packed input buffer too small or invalid storage layout"):
      compiled(invalid, output)
