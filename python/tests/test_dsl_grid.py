# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Grid ownership, scheduling and native multi-stage execution regressions."""

import numpy as np
import pytest
import vecops
import vecops.language as T
from dsl_test_utils import assert_no_vec_mask_arrays, make_compiler
from vecops.language._compiler.backends.cpu.backend import CPUBackend
from vecops._arm_vector_state import VectorState


@pytest.fixture(scope="module")
def compiler(tmp_path_factory):
  directory = tmp_path_factory.mktemp("dsl-grid")
  return make_compiler(target="Native", jobs=4, cache_dir=directory / "cache", build_dir=directory / "build")


def test_default_schedule_groups_static_reduction_rows():
  @T.template
  def kernel(A: T.Tensor((1024, 16), dtype=T.float32), C: T.Tensor((1024, 16), dtype=T.float32, access="output")):
    for row in T.grid(1024):
      value = T.load(A[row, :])
      T.store(C[row, :], value + T.reduce_add(value))

  source = CPUBackend().lower(kernel.ir, (), target="AVX512").source
  assert "dispatch_programs" in source


def test_host_ceildiv_uses_python_integer_precision():
  assert T.ceildiv((1 << 80) + 1, 2) == (1 << 79) + 1
  assert T.ceildiv(-5, 2) == -2
  assert T.ceildiv(5, -2) == -2
  with pytest.raises(ZeroDivisionError):
    T.ceildiv(1, 0)


@pytest.mark.parametrize("schedule", ["static", "dynamic"])
def test_grid_rows_dynamic_sizes_layouts_and_private_scratch(compiler, monkeypatch, schedule):
  monkeypatch.setenv("VECOPS_NUM_THREADS", "4")
  M, N, S0, S1 = (T.dynamic(lower=0), T.dynamic(lower=0), T.dynamic(), T.dynamic())

  @T.template
  def kernel(A: T.Tensor((M, N), (S0, S1), T.float32), C: T.Tensor((M, N), dtype=T.float32, access="output")):
    for row in T.grid(M, schedule=schedule, chunk=3):
      scratch = T.alloc((N,), dtype=T.float32)
      T.store(scratch, T.load(A[row, :]) + 1)
      T.store(C[row, :], T.softmax(T.load(scratch)))

  compiled = T.compile(kernel, compiler=compiler)
  assert "grid_lanes" in compiled.generated_source
  rng = np.random.default_rng(1)
  for rows in (0, 1, 3, 4, 5, 9, 41):
    for width in (0, 17, 257):
      x = rng.normal(size=(width, rows)).astype(np.float32).T
      out = np.empty((rows, width), dtype=np.float32)
      compiled(x, out)
      if width and rows:
        exp = np.exp(x - x.max(-1, keepdims=True))
        np.testing.assert_allclose(out, exp / exp.sum(-1, keepdims=True), atol=3e-6, rtol=3e-5)


def test_multigrid_dependencies_and_single_worker_scalar(compiler, monkeypatch):
  monkeypatch.setenv("VECOPS_NUM_THREADS", "4")
  M, N = T.dynamic(lower=0), T.dynamic(lower=0)

  @T.template
  def kernel(
    A: T.Tensor((M, N), dtype=T.float32),
    B: T.Tensor((M, N), dtype=T.float32, access="inout"),
    C: T.Tensor((M, N), dtype=T.float32, access="output"),
    *,
    scale_input: float = 3.0,
  ):
    for row in T.grid(M):
      T.store(B[row, :], T.load(A[row, :]) + 1)
    # A compile-time literal needs no worker publication. Keep this test
    # about actual runtime serial content between the parallel phases.
    scale = scale_input
    for row in T.grid(M, schedule="dynamic", chunk=2):
      T.store(C[row, :], T.load(B[row, :]) * scale)
    for row in T.grid(M):
      T.store(B[row, :], T.load(C[row, :]) - 2)

  compiled = T.compile(kernel, compiler=compiler)
  assert "publish single-worker scalar" in compiled.generated_source
  rng = np.random.default_rng(4)
  for rows in (0, 1, 5, 13, 37):
    a = rng.normal(size=(rows, 129)).astype(np.float32)
    b, c = np.empty_like(a), np.empty_like(a)
    for _ in range(5):
      compiled(a, b, c)
      np.testing.assert_allclose(c, (a + 1) * 3, atol=1e-6)
      np.testing.assert_allclose(b, (a + 1) * 3 - 2, atol=1e-6)


def test_serial_loop_preserves_order_for_shifted_alias(compiler):
  M = T.dynamic(lower=0)

  @T.template
  def kernel(A: T.Tensor((M,), dtype=T.float32), C: T.Tensor((M,), dtype=T.float32, access="output")):
    for i in T.serial(M, unroll=1):
      C[i] = T.load(A[i]) + 1

  a = np.arange(65, dtype=np.float32) * 2
  T.compile(kernel, compiler=compiler)(a[:-1], a[1:])
  np.testing.assert_array_equal(a, np.arange(65, dtype=np.float32))


def test_grid_rejects_removed_parallel_option():
  @T.template
  def kernel(C: T.Tensor((1,), dtype=T.float32, access="output")):
    for i in T.grid(1, parallel="require"):
      C[i] = 1

  with pytest.raises(TypeError, match="unsupported grid keyword.*parallel"):
    CPUBackend().lower(kernel.ir, ())


def test_grid_constant_single_worker_and_single_program_have_no_executor():
  for rows, workers in ((5, 1), (1, 0), (0, 0)):
    @T.template
    def kernel(C: T.Tensor((rows,), dtype=T.float32, access="output")):
      for i in T.grid(rows, workers=workers, schedule="dynamic"):
        C[i] = 1

    source = CPUBackend().lower(kernel.ir, ()).source
    assert "vecops::execution::grid_lanes(" not in source
    assert "dsl_grid_pool" not in source
    assert "std::atomic<vecops::nint_t>" not in source
    assert ("single grid program" in source) == (rows == 1)


def test_grid_metadata_worker_limit_and_serial_workspace(compiler):
  rows = T.dynamic(lower=0)

  @T.template
  def kernel(A: T.Tensor((rows, 3), dtype=T.float32), C: T.Tensor((rows, 3), dtype=T.float32, access="output"),
             limit: T.int64):
    for i, j in T.grid(rows, 3, workers=limit, schedule="dynamic", chunk=3):
      t = T.alloc((1,), dtype=T.float32)
      t[0] = T.load(A[i, j]) + i
      C[i, j] = T.load(t[0])

  compiled = T.compile(kernel, compiler=compiler)
  for n in (0, 1, 13):
    a = np.arange(n * 3, dtype=np.float32).reshape(n, 3)
    out = np.empty_like(a)
    for budget, limit in ((1, 0), (4, 1), (4, 2), (4, 0)):
      with vecops.cpu_thread_limit(budget):
        compiled(a, out, limit)
      np.testing.assert_array_equal(out, a + np.arange(n)[:, None])
  with pytest.raises((ValueError, RuntimeError), match="grid worker limit"):
    compiled(a, out, -1)


def test_grid_rejects_nested_launch():
  @T.template
  def kernel(C: T.Tensor((2, 2), dtype=T.float32, access="output")):
    for i in T.grid(2):
      for j in T.grid(2):
        C[i, j] = 1

  with pytest.raises(TypeError, match="T.grid cannot launch"):
    CPUBackend().lower(kernel.ir, ())


def test_grid_provenance_for_clipped_rectangular_tiles(compiler):
  @T.template
  def kernel(A: T.Tensor((33, 35), dtype=T.float32), C: T.Tensor((33, 35), dtype=T.float32, access="output")):
    for i, j in T.grid(5, 5):
      T.store(C[i * 8 : (i + 1) * 8, j * 8 : (j + 1) * 8], T.load(A[i * 8 : (i + 1) * 8, j * 8 : (j + 1) * 8]) + 1)

  artifact = CPUBackend().lower(kernel.ir, ())
  assert "vecops::execution::grid_lanes" in artifact.source
  assert not any("retained serial" in message for message in artifact.kernel.diagnostics)
  a = np.arange(33 * 35, dtype=np.float32).reshape(33, 35)
  c = np.empty_like(a)
  T.compile(kernel, compiler=compiler)(a, c)
  np.testing.assert_array_equal(c, a + 1)


def test_static_grid_starts_workers_up_to_program_count_and_budget(compiler):
  from vecops.workspace_observer import drain_memory, tracking

  rows = T.dynamic(lower=0)

  @T.template
  def kernel(A: T.Tensor((rows,), dtype=T.float32), C: T.Tensor((rows,), dtype=T.float32, access="output")):
    for i in T.grid(rows, schedule="static"):
      C[i] = T.load(A[i]) + 1

  compiled = T.compile(kernel, compiler=compiler, debug=T.DebugOptions(timeline=True))
  with vecops.cpu_thread_limit(4), tracking():
    capacity = vecops.cpu_thread_pool_capacity()
    if capacity < 2:
      pytest.skip("test needs at least two available CPU workers")
    for count in (0, 1, capacity - 1, capacity, capacity + 5):
      x = np.arange(count, dtype=np.float32)
      out = np.empty_like(x)
      drain_memory()
      compiled(x, out)
      active = {event["worker"] for event in drain_memory() if event["site"] == "grid-program" and event["action"] == 2}
      assert len(active) == min(count, capacity)
      np.testing.assert_array_equal(out, x + 1)


def test_grid_launch_does_not_depend_on_an_ownership_proof():
  @T.template
  def kernel(C: T.Tensor((1,), dtype=T.float32, access="output")):
    for i in T.grid(12):
      C[0] = i

  # Lower only: this kernel deliberately violates the inter-task contract.
  assert "vecops::execution::grid_lanes" in CPUBackend().lower(kernel.ir, ()).source


def test_grid_region_omits_barrier_only_for_independent_effects():
  @T.template
  def kernel(
    A: T.Tensor((9, 1024), dtype=T.float32),
    B: T.Tensor((9, 1024), dtype=T.float32, access="output"),
    C: T.Tensor((9, 1024), dtype=T.float32, access="output"),
  ):
    for i in T.grid(9):
      T.store(B[i, :], T.load(A[i, :]) + 1)
    for i in T.grid(9):
      T.store(C[i, :], T.load(A[i, :]) + 2)

  source = CPUBackend().lower(kernel.ir, ()).source
  assert "shared grid team" in source
  assert "RAW/WAR/WAW phase edge" in source
  assert "if (true)" not in source.split("shared grid team", 1)[1].split("logical-task-only executor", 1)[0]


def test_thread_budget_nesting_affinity_and_environment(monkeypatch):
  import os

  monkeypatch.setenv("VECOPS_NUM_THREADS", "3")
  assert 1 <= vecops.cpu_thread_pool_capacity() <= 3
  with vecops.cpu_thread_limit(1):
    assert vecops.cpu_thread_pool_capacity() == 1
    with vecops.cpu_thread_limit(2):
      assert 1 <= vecops.cpu_thread_pool_capacity() <= 2
    assert vecops.cpu_thread_pool_capacity() == 1
  assert 1 <= vecops.cpu_thread_pool_capacity() <= 3
  if hasattr(os, "sched_getaffinity"):
    previous = os.sched_getaffinity(0)
    try:
      os.sched_setaffinity(0, {min(previous)})
      assert vecops.cpu_thread_pool_capacity() == 1
    finally:
      os.sched_setaffinity(0, previous)
  for value in (-1, 2**32):
    with pytest.raises(ValueError):
      with vecops.cpu_thread_limit(value):
        pass
  with pytest.raises(TypeError):
    with vecops.cpu_thread_limit(True):
      pass


def test_grid_war_waw_and_runtime_alias_phase_dependencies(compiler, monkeypatch):
  monkeypatch.setenv("VECOPS_NUM_THREADS", "4")
  M, N = 37, 2048

  @T.template
  def kernel(
    A: T.Tensor((M, N), dtype=T.float32, access="inout"),
    B: T.Tensor((M, N), dtype=T.float32, access="inout"),
    C: T.Tensor((M, N), dtype=T.float32, access="output"),
  ):
    for i in T.grid(M, schedule="dynamic", chunk=3):
      T.store(C[i, :], T.load(A[i, :]) + 1)
    for i in T.grid(M):
      T.store(B[i, :], 2)
    for i in T.grid(M):
      T.store(C[i, :], T.load(C[i, :]) + 3)

  compiled = T.compile(kernel, compiler=compiler)
  a = np.arange(M * N, dtype=np.float32).reshape(M, N)
  original = a.copy()
  c = np.empty_like(a)
  for _ in range(8):
    a[:] = original
    compiled(a, a, c)  # A/B alias only across grids: runtime WAR barrier
    np.testing.assert_array_equal(c, original + 4)
    np.testing.assert_array_equal(a, np.full_like(a, 2))


def test_grid_exception_cancels_resident_team_and_recovers(compiler, monkeypatch):
  monkeypatch.setenv("VECOPS_NUM_THREADS", "4")
  M, N = 37, 4096

  @T.template
  def kernel(
    A: T.Tensor((M, N), dtype=T.float32),
    B: T.Tensor((M, N), dtype=T.float32, access="inout"),
    C: T.Tensor((M, N), dtype=T.float32, access="output"),
    fail: bool,
  ):
    for i in T.grid(M):
      assert not fail or i != 0, "grid failure probe"
      T.store(B[i, :], T.load(A[i, :]) + 1)
    for i in T.grid(M):
      T.store(C[i, :], T.load(B[i, :]) + 1)

  compiled = T.compile(kernel, compiler=compiler)
  a = np.ones((M, N), dtype=np.float32)
  b, c = np.empty_like(a), np.empty_like(a)
  with pytest.raises(Exception, match="grid failure probe|cancelled"):
    compiled(a, b, c, True)
  compiled(a, b, c, False)
  np.testing.assert_array_equal(c, np.full_like(c, 3))


def test_grid_metadata_not_hoisted_across_new_scalar():
  @T.template
  def kernel(
    A: T.Tensor((9, 1024), dtype=T.float32),
    C: T.Tensor((9, 1024), dtype=T.float32, access="output"),
    count_input: int,
  ):
    for i in T.grid(9):
      T.store(C[i, :], T.load(A[i, :]))
    count = count_input
    for i in T.grid(count):
      T.store(C[i, :], T.load(C[i, :]) + 1)

  source = CPUBackend().lower(kernel.ir, ()).source
  assert "shared grid team" not in source


def test_grid_data_dependent_permutation_stays_parallel(compiler):
  @T.template
  def kernel(A: T.Tensor((9,), dtype=T.int64), C: T.Tensor((9,), dtype=T.int64, access="output")):
    for i in T.grid(9):
      C[T.load(A[i])] = i

  permutation = np.array([4, 2, 0, 8, 6, 1, 3, 7, 5], dtype=np.int64)
  output = np.empty_like(permutation)
  compiled = T.compile(kernel, compiler=compiler)
  assert "vecops::execution::grid_lanes" in compiled.generated_source
  with vecops.cpu_thread_limit(4):
    compiled(permutation, output)
  np.testing.assert_array_equal(output[permutation], np.arange(9))


def test_third_grid_metadata_cannot_hoist_an_earlier_single_worker_scalar(compiler, monkeypatch):
  monkeypatch.setenv("VECOPS_NUM_THREADS", "4")

  @T.template
  def kernel(
    A: T.Tensor((9, 2048), dtype=T.float32),
    C: T.Tensor((9, 2048), dtype=T.float32, access="output"),
    *,
    count_input: int = 9,
  ):
    for i in T.grid(9):
      T.store(C[i, :], T.load(A[i, :]) + 1)
    count = count_input
    for i in T.grid(9):
      T.store(C[i, :], T.load(C[i, :]) + 2)
    for i in T.grid(count):
      T.store(C[i, :], T.load(C[i, :]) + 3)

  compiled = T.compile(kernel, compiler=compiler)
  assert compiled.generated_source.count("shared grid team") == 1
  a = np.arange(9 * 2048, dtype=np.float32).reshape(9, 2048)
  out = np.empty_like(a)
  compiled(a, out)
  np.testing.assert_array_equal(out, a + 6)


def test_grid_inner_loop_coordinates_retain_serial_order():
  @T.template
  def kernel(C: T.Tensor((9, 17), dtype=T.float32, access="output")):
    for i in T.grid(9):
      for j in T.serial(17):
        C[i, j] = i + j

  # The inner serial axis is not a partition axis, so this remains parallel.
  source = CPUBackend().lower(kernel.ir, ()).source
  assert "vecops::execution::grid_lanes" in source


def test_grid_static_unroll_retains_each_local_coordinate_version(compiler):
  @T.template
  def kernel(A: T.Tensor((64, 16), dtype=T.float32),
             C: T.Tensor((64, 16), dtype=T.float32, access="inout")):
    for task in T.grid(16):
      for offset in T.unroll(4):
        row = 4 * task + offset
        T.store(C[row, :], T.load(A[row, :]) + 1)

  source = np.arange(64 * 16, dtype=np.float32).reshape(64, 16)
  out = np.zeros_like(source)
  T.compile(kernel, compiler=compiler)(source, out)
  np.testing.assert_array_equal(out, source + 1)


@pytest.mark.parametrize("rows, width, batched", [(1024, 16, True), (1025, 16, False), (1024, 32, False)])
def test_grid_batches_only_complete_independent_narrow_folds(rows, width, batched):
  @T.template
  def kernel(A: T.Tensor((rows, width), dtype=T.float32),
             C: T.Tensor((rows, width), dtype=T.float32, access="output")):
    for row in T.grid(rows, schedule="static"):
      val = T.load(A[row, :])
      T.store(C[row, :], val - T.reduce_add(val))

  source = CPUBackend().lower(kernel.ir, (), target="SME",
                              options={"_vector_state": VectorState(64, 64)}).source
  assert ("#pragma GCC unroll 4" in source) == batched


def test_grid_budget_changes_do_not_create_jit_artifacts(compiler):
  @T.template
  def kernel(A: T.Tensor((37, 2048), dtype=T.float32), C: T.Tensor((37, 2048), dtype=T.float32, access="output")):
    for i in T.grid(37):
      T.store(C[i, :], T.softmax(T.load(A[i, :])))

  compiled = T.compile(kernel, compiler=compiler)
  assert compiled.kernel_def.runtime_parallelism
  a = np.ones((37, 2048), dtype=np.float32)
  c = np.empty_like(a)
  # The metadata-only path has no execution context and prepares P=1.
  compiled.operator.compile_for(
    vecops.TensorMeta(a.shape, dtype="float32"),
    vecops.TensorMeta(a.shape, dtype="float32", access=vecops.TensorAccess.output),
  )
  before = set(compiler.cache_dir.rglob("*.so"))
  assert before
  for budget in (1, 2, 4, 8, 1):
    with vecops.cpu_thread_limit(budget):
      compiled(a, c)
      np.testing.assert_allclose(c, np.full_like(c, 1 / 2048), rtol=3e-6)
    assert set(compiler.cache_dir.rglob("*.so")) == before


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_batched_dot_keeps_packing_and_hardware_state_private(compiler, monkeypatch, dtype):
  import ml_dtypes

  monkeypatch.setenv("VECOPS_NUM_THREADS", "4")
  Batch, M, N, K = 17, 32, 128, 128

  @T.template
  def kernel(
    A: T.Tensor((Batch, M, K), dtype=dtype),
    B: T.Tensor((K, N), (1, K), dtype),
    C: T.Tensor((Batch, M, N), dtype=T.float32, access="inout"),
  ):
    for i in T.grid(Batch):
      x = T.dot(T.load(A[i, :, :]), T.load(B), acc=T.load(C[i, :, :]))
      T.store(C[i, :, :], T.max(x, 0))

  storage_dtype = np.float32 if dtype == "float32" else ml_dtypes.bfloat16
  rng = np.random.default_rng(3)
  a = rng.integers(-3, 4, size=(Batch, M, K)).astype(storage_dtype)
  b = rng.integers(-3, 4, size=(N, K)).astype(storage_dtype).T
  c = rng.integers(-3, 4, size=(Batch, M, N)).astype(np.float32)
  expected = np.maximum(a.astype(np.float32) @ b.astype(np.float32) + c, 0)
  compiled = T.compile(kernel, compiler=compiler)
  assert_no_vec_mask_arrays(compiled.generated_source)
  compiled(a, b, c)
  # Grid-local matmul packing must not place target register vectors in arrays.
  # This kernel is executed with multiple workers on both x86 and ARM targets.
  np.testing.assert_allclose(c, expected, rtol=2e-5, atol=2e-5)


def test_grid_transposed_and_negative_stride_outputs(compiler, monkeypatch):
  monkeypatch.setenv("VECOPS_NUM_THREADS", "4")
  M, N = 37, 257
  S0, S1 = T.dynamic(), T.dynamic()

  @T.template
  def kernel(A: T.Tensor((M, N), dtype=T.float32), C: T.Tensor((M, N), (S0, S1), T.float32, access="output")):
    for i in T.grid(M):
      T.store(C[i, :], T.load(A[i, :]) + 1)

  compiled = T.compile(kernel, compiler=compiler)
  a = np.arange(M * N, dtype=np.float32).reshape(M, N)
  for out in (np.empty((N, M), dtype=np.float32).T, np.empty_like(a)[::-1]):
    compiled(a, out)
    np.testing.assert_array_equal(out, a + 1)


@pytest.mark.parametrize("provider", ["torch", "native"])
def test_torch_logical_tasks_and_native_team_fallbacks(compiler, monkeypatch, provider):
  import torch

  monkeypatch.setenv("VECOPS_THREAD_POOL", provider)
  monkeypatch.setenv("VECOPS_NUM_THREADS", "4")
  M, N = 37, 2048
  previous = torch.get_num_threads()
  schedule = "dynamic" if provider == "native" else "static"
  torch.set_num_threads(4)
  try:

    @T.template
    def kernel(
      A: T.Tensor((M, N), dtype=T.float32),
      B: T.Tensor((M, N), dtype=T.float32, access="inout"),
      C: T.Tensor((M, N), dtype=T.float32, access="output"),
    ):
      for i in T.grid(M, schedule=schedule):
        T.store(B[i, :], T.softmax(T.load(A[i, :])))
      for i in T.grid(M, schedule=schedule):
        T.store(C[i, :], T.load(B[i, :]) * 2)

    compiled = T.compile(kernel, compiler=compiler)
    a = torch.randn(M, N)
    b, c = torch.empty_like(a), torch.empty_like(a)
    compiled(a, b, c)
    torch.testing.assert_close(c, a.softmax(-1) * 2, rtol=4e-5, atol=3e-6)
  finally:
    torch.set_num_threads(previous)


def test_grid_extent_read_cannot_move_before_an_earlier_write(compiler):
  @T.template
  def kernel(B: T.Tensor((9,), dtype=T.int64, access="inout"), C: T.Tensor((5,), dtype=T.int64, access="output")):
    for i in T.grid(9):
      B[i] = 5
    for i in T.grid(T.load(B[0])):
      C[i] = i + 1

  compiled = T.compile(kernel, compiler=compiler)
  assert "shared grid team" not in compiled.generated_source
  b = np.zeros(9, dtype=np.int64)
  c = np.zeros(5, dtype=np.int64)
  compiled(b, c)
  np.testing.assert_array_equal(b, np.full_like(b, 5))
  np.testing.assert_array_equal(c, np.arange(1, 6, dtype=np.int64))


def test_completed_phase_dependencies_do_not_insert_redundant_barriers():
  @T.template
  def kernel(
    A: T.Tensor((37, 2048), dtype=T.float32),
    B: T.Tensor((37, 2048), dtype=T.float32, access="inout"),
    C: T.Tensor((37, 2048), dtype=T.float32, access="output"),
    D: T.Tensor((37, 2048), dtype=T.float32, access="output"),
  ):
    for i in T.grid(37):
      T.store(B[i, :], T.load(A[i, :]) + 1)
    for i in T.grid(37):
      T.store(C[i, :], T.load(B[i, :]) + 2)
    for i in T.grid(37):
      T.store(D[i, :], T.load(B[i, :]) + 3)

  source = CPUBackend().lower(kernel.ir, ()).source
  assert "shared grid team" in source
  assert "if (true" not in source
  edges = [line for line in source.splitlines() if "RAW/WAR/WAW phase edge" in line]
  assert len(edges) == 2  # One definite edge; C/D runtime alias remains guarded.
  assert sum("if (" not in line for line in edges) == 1
