# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Hardware instructions retain their lexical state and phase effects inside grids."""

import pytest
import vecops.language as T
from dsl_test_utils import matrix_test_target
from vecops._arm_vector_state import VectorState
from vecops.language._compiler import ir as I
from vecops.language._compiler.backends.cpu.backend import CPUBackend
from vecops.language._compiler.backends.cpu.grid import plan_grid
from vecops.language._compiler.environment import freeze
from vecops.language._compiler.frontend.parser import lower
from vecops.language._compiler.ir.traversal import nodes


def amx_copy_template():
  @T.template
  def kernel(A: T.Tensor((8, 16, 16), dtype=T.float32), C: T.Tensor((8, 16, 16), dtype=T.float32, access="output")):
    for batch in T.grid(8):
      with T.amx.region(((16, 64),)):
        tile = T.amx.load(0, A[batch, :, :])
        T.amx.store(tile, C[batch, :, :])

  return kernel


def sme_copy_template():
  @T.template
  def kernel(A: T.Tensor((8, 16, 16), dtype=T.float32), C: T.Tensor((8, 16, 16), dtype=T.float32, access="output")):
    for batch in T.grid(8):
      with T.sme.region():
        for row in T.serial(16):
          T.sme.load_hor(0, row, A[batch, row, :])
        for row in T.serial(16):
          T.sme.store_hor(0, row, C[batch, row, :])

  return kernel


@pytest.mark.parametrize("kind", ["amx", "sme"])
def test_lexical_hardware_memory_effects_are_visible_to_grid_phases(kind):
  kernel = amx_copy_template() if kind == "amx" else sme_copy_template()
  options = {"_vector_state": VectorState(64, 64)} if kind == "sme" else {}
  artifact = CPUBackend().lower(kernel.ir, (), target="SME" if kind == "sme" else "AVX512", options=options)
  plans = tuple(artifact.backend_ir.grids.values())
  assert len(plans) == 1 and not plans[0].opaque
  assert plans[0].reads == {"A"} and plans[0].writes == {"C"}
  assert "dsl_invocation.lanes" in artifact.source


def test_hardware_preflight_establishes_grid_phase_edges():
  n = T.dynamic(lower=0, upper=16)

  @T.template
  def kernel(A: T.Tensor((8, n), dtype=T.float32),
             B: T.Tensor((8,), dtype=T.int64, access="output"),
             C: T.Tensor((8,), dtype=T.int64, access="output")):
    for i in T.grid(8):
      B[i] = 1
    for i in T.grid(8):
      with T.sme.region():
        T.prefetch(A[i, 1])
    for i in T.grid(8):
      C[i] = 2

  artifact = CPUBackend().lower(kernel.ir, (), target="SME", options={"_vector_state": VectorState(64, 64)})
  assert [phase.may_fail for phase in artifact.backend_ir.grids.values()] == [False, True, False]
  assert "before a checked phase" in artifact.source
  assert "assertion completion" in artifact.source


def test_unknown_hardware_effect_prevents_sharing_a_team():
  program = lower(amx_copy_template().ir)
  grid = next(s for s in nodes(program.body) if isinstance(s, I.Grid))
  environment = freeze(target="AVX512")
  grid.body.statements = [I.HardwareRegion("amx", I.Block([I.ArchitectureCall("amx.unknown")]), ((16, 64),))]
  assert plan_grid(grid, environment).opaque


def test_hardware_slice_index_payload_read_is_a_phase_effect():
  from dataclasses import replace

  program = lower(sme_copy_template().ir)
  grid = next(s for s in nodes(program.body) if isinstance(s, I.Grid))
  loop = next(
    s for s in nodes(grid.body) if isinstance(s, I.For)
    and any(isinstance(call, I.ArchitectureCall) and call.operation == "sme.store_hor" for call in s.body.statements)
  )
  destination = next(s.view for s in loop.body.statements if isinstance(s, I.ArchitectureCall))
  # A scalar read outside this program's batch partition is still an effect,
  # even when its only use is a ZA slice index rather than a vector operand.
  region = replace(destination.region, starts=(I.literal(0),) * 3, exact_starts=(I.literal(0),) * 3)
  foreign = replace(destination, offset=I.literal(0), region=region)
  load = I.Expr(I.TileType(T.float32, foreign.shape), "load", data=foreign)
  index = I.Expr(I.ScalarType(T.int64), "element_at", (load, I.literal(0)))
  store = I.ArchitectureCall("sme.store_hor", view=destination, operands=("float32",), slice_index=index)
  grid.body.statements = [
    I.HardwareRegion("sme", I.Block([replace(loop, body=I.Block([store]))]))
  ]
  result = plan_grid(grid, freeze(target="SME", options={"_vector_state": VectorState(64, 64)}))
  assert result.reads == {"C"} and result.writes == {"C"}


def test_grid_effect_scan_visits_shared_expression_dag_once():
  from dataclasses import replace

  environment = freeze(target="AVX512")

  class CountingOperations:
    calls = 0

    def get(self, expression):
      self.calls += 1
      return environment.operations.get(expression)

    def has(self, expression, trait):
      return environment.operations.has(expression, trait)

  operations = CountingOperations()
  expression = I.literal(1)
  for _ in range(18):
    expression = I.Expr(I.ScalarType(T.int64), "add", (expression, expression))
  program = lower(amx_copy_template().ir)
  grid = next(s for s in nodes(program.body) if isinstance(s, I.Grid))
  grid.body.statements = [I.Assign("shared", expression)]
  assert not plan_grid(grid, replace(environment, operations=operations)).opaque
  assert operations.calls == 19


def native_batch_template(a_dtype="bfloat16", b_dtype="bfloat16", acc_dtype="float32"):
  batch, m, n, k = 8, 32, 128, 65

  @T.template
  def kernel(
    A: T.Tensor((batch, m, k), (T.dynamic(), T.dynamic(), T.dynamic()), acc_dtype),
    B: T.Tensor((k, n), (T.dynamic(), T.dynamic()), acc_dtype),
    Prior: T.Tensor((1, 1, n), (T.dynamic(), T.dynamic(), T.dynamic()), acc_dtype),
    C: T.Tensor((batch, m, n), (T.dynamic(), T.dynamic(), T.dynamic()), acc_dtype, access="output"),
  ):
    a = T.cast(T.load(A) * 2 + 1, a_dtype)
    b = T.cast(T.load(B) - 1, b_dtype)
    value = T.library.batched_matmul(
      a,
      b,
      acc=T.load(Prior),
      acc_dtype=acc_dtype,
      strategy="grid",
      shared_packing=True,
      batch_size=C.shape[0],
    )
    T.store(C, value * 2 + 1)

  return kernel


@pytest.mark.parametrize("target", ["AVX512", "SME"])
def test_native_batch_launch_geometry_is_program_invariant(target):
  artifact = CPUBackend().lower(
    native_batch_template().ir, (), target=matrix_test_target(target), options={"_vector_state": VectorState(64, 64)}
  )
  plan = next(iter(artifact.backend_ir.grids.values()))
  assert not plan.opaque
  grid = next(s for s in nodes(artifact.kernel.body) if isinstance(s, I.Grid))
  locals_ = {s.target for s in nodes(grid.body) if isinstance(s, (I.For, I.Assign))}
  assert not any(
    isinstance(s, I.Expr) and s.op in {"local", "frozen"} and s.data in locals_
    for s in nodes(grid.extents)
  )
  assert "grid_lanes" in artifact.source


def test_native_multi_output_grid_preserves_task_local_aliases(tmp_path):
  import ml_dtypes
  import numpy as np
  import vecops
  from dsl_test_utils import make_compiler

  @T.template
  def kernel(A: T.Tensor((8, 32, 32), dtype=T.bfloat16),
             B: T.Tensor((32, 32), dtype=T.bfloat16),
             Bias: T.Tensor((8, 32), (1024, 1), T.float32),
             C: T.Tensor((8, 32, 32), dtype=T.float32, access="output"),
             D: T.Tensor((8, 32, 32), dtype=T.float32, access="output")):
    for task in T.grid(8):
      a = A[task, :, :]
      bias = T.load(Bias[task, :])
      T.store(C[task, :, :], T.dot(a, B) + bias)
      T.store(D[task, :, :], T.dot(a, B) - bias)

  compiled = T.compile(
    kernel,
    compiler=make_compiler(jobs=2, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build"),
  )
  if not compiled.backend_ir.hardware:
    pytest.skip("requires native matrix instructions")
  assert compiled.generated_source.count("dsl_invocation.lanes(") == 1
  assert "disjoint task-local memory path" in compiled.generated_source

  a = (np.arange(8 * 32 * 32).reshape(8, 32, 32) % 5 - 2).astype(ml_dtypes.bfloat16)
  b = (np.arange(32 * 32).reshape(32, 32) % 7 - 3).astype(ml_dtypes.bfloat16)
  product = a.astype(np.float32) @ b.astype(np.float32)
  original = np.broadcast_to(np.arange(32, dtype=np.float32), (8, 32))
  for workers in (2, 4):
    with vecops.cpu_thread_limit(workers):
      for aliased in (False, True):
        c, d = np.empty_like(product), np.empty_like(product)
        bias = (c if aliased else np.empty_like(product))[:, 0, :]
        bias[:] = original
        compiled(a, b, bias, c, d)
        np.testing.assert_array_equal(c, product + original[:, None, :])
        np.testing.assert_array_equal(d, product - original[:, None, :])


@pytest.mark.parametrize("family", [("bfloat16", "bfloat16", "float32"), ("uint8", "int8", "int32")])
def test_native_matrix_batch_grid_owns_private_state_on_two_and_four_workers(family, tmp_path):
  import numpy as np
  import vecops
  from dsl_test_utils import make_compiler
  from vecops.workspace_observer import drain_memory, tracking

  compiled = T.compile(
    native_batch_template(*family),
    compiler=make_compiler(jobs=2, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build"),
    debug=T.DebugOptions(memory=True, timeline=True),
  )
  batch, m, n, k = 8, 32, 128, 65
  memory_dtype = np.dtype(family[2])
  for workers in (2, 4):
    for reverse, alias in [(False, None), (True, None), (False, "A"), (True, "B")]:
      backing = np.full((batch, m, max(k, n) + 7), -111, memory_dtype)
      c = backing[:, :, :n]
      a = backing[:, :, :k] if alias == "A" else np.empty((batch, m, k), memory_dtype)
      b = backing.reshape(-1, backing.shape[-1])[:k, :n] if alias == "B" else np.empty((k, n), memory_dtype)
      a[:] = (
        np.arange(a.size).reshape(a.shape) % 4 if family[0] == "uint8" else np.arange(a.size).reshape(a.shape) % 5 - 2
      )
      b[:] = np.arange(b.size).reshape(b.shape) % 5 - 2
      if reverse:
        a, b, c = a[..., ::-1], b[::-1, ::-1], c[..., ::-1]
      prior = c[:1, :1, :]
      prior[:] = np.arange(n) % 5
      # Small integer conversion, products and sums are exact in BF16/FP32.
      expected = ((a.copy().astype(np.int64) * 2 + 1) @ (b.copy().astype(np.int64) - 1) + prior.copy()) * 2 + 1
      before = backing.copy()
      outside = np.ones(backing.shape, bool)
      outside[:, :, :n] = False
      with vecops.cpu_thread_limit(workers), tracking():
        drain_memory()
        compiled(a, b, prior, c)
        events = drain_memory()
      np.testing.assert_array_equal(c, expected.astype(memory_dtype))
      np.testing.assert_array_equal(backing[outside], before[outside])
      active = {e["worker"] for e in events if e["site"] == "grid-program" and e["action"] == 2}
      assert len(active) == workers, events
