# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Replay storage follows geometry provenance and lexical execution ownership."""

from types import SimpleNamespace

import numpy as np
import pytest
import vecops.language as T
from vecops.language._compiler import ir as I
from vecops.language._compiler.backends.cpu.backend import CPUBackend
from vecops.language._compiler.backends.cpu.workspace import ScratchGeometry


def lower_scratch(kernel):
  return CPUBackend().lower(
    kernel.ir, (), target="AVX512", options={"private_store_forwarding": False}
  )


def test_top_level_metadata_site_has_replay_without_changing_logical_identity():
  n = T.dynamic(lower=0)

  @T.template
  def kernel(A: T.Tensor((n, 7), dtype=T.float32), C: T.Tensor((n, 7), dtype=T.float32, access="output")):
    scratch = T.alloc(A.shape, dtype=T.float32)
    for row in T.serial(A.shape[0]):
      T.store(scratch[row, :], T.load(A[row, :]) + 1)
    for row in T.serial(C.shape[0]):
      T.store(C[row, :], T.load(scratch[row, :]) * 2)

  source = CPUBackend().lower(
    kernel.ir, (), target="AVX512", options={"private_store_forwarding": False}
  )
  allocation = next(s for s in source.kernel.body.statements if isinstance(s, I.Allocate))
  assert f'dsl_workspace.request("{allocation.view.storage}"' in source.source
  assert "WorkspaceContext& dsl_workspace" in source.source
  assert "__vecops_dsl_scratch__" in source.source


@pytest.mark.parametrize("scope", ["loop", "branch"])
def test_nested_allocation_uses_invocation_scratch(scope):
  use_loop = scope == "loop"

  @T.template
  def kernel(A: T.Tensor((3, 7), dtype=T.float32), C: T.Tensor((3, 7), dtype=T.float32, access="output")):
    if use_loop:
      for row in T.serial(3):
        scratch = T.alloc((7,), dtype=T.float32)
        T.store(scratch, T.load(A[row, :]) + 1)
        T.store(C[row, :], T.load(scratch))
    else:
      if T.element_at(T.load(A), (0, 0)) > 0:
        scratch = T.alloc((3, 7), dtype=T.float32)
        T.store(scratch, T.load(A) + 1)
        T.store(C, T.load(scratch))

  source = lower_scratch(kernel).source
  assert "dsl_workspace.request(" in source
  assert "BufferDomain::Global" in source


def test_payload_extent_is_never_promoted():
  @T.template
  def kernel(A: T.Tensor((1,), dtype=T.int64), C: T.Tensor((7,), dtype=T.float32, access="output")):
    count = T.element_at(T.load(A), (0,))
    scratch = T.alloc((count,), dtype=T.float32)
    for i in T.serial(count):
      T.store(scratch[i : i + 1], 1)
    T.store(C, T.load(scratch[:7]))

  with pytest.raises(TypeError, match="metadata-only capacity bound"):
    lower_scratch(kernel)


@pytest.mark.parametrize("conditional", [False, True])
def test_mutated_metadata_local_is_not_a_replay_extent(conditional):
  @T.template
  def kernel(A: T.Tensor((7,), dtype=T.int64), C: T.Tensor((7,), dtype=T.float32, access="output")):
    count = A.shape[0]
    if conditional:
      if T.element_at(T.load(A), (0,)) > 0:
        count = T.element_at(T.load(A), (1,))
    else:
      count = T.element_at(T.load(A), (1,))
    scratch = T.alloc((count,), dtype=T.float32)
    for i in T.serial(count):
      T.store(scratch[i : i + 1], 1)
    T.store(C, T.load(scratch[:7]))

  with pytest.raises(TypeError, match="metadata-only capacity bound"):
    lower_scratch(kernel)


def test_scratch_after_payload_dependent_return_is_described():
  @T.template
  def kernel(A: T.Tensor((17,), dtype=T.float32), C: T.Tensor((17,), dtype=T.float32, access="output"),
             skip: T.int32):
    if skip:
      return
    scratch = T.alloc((17,), dtype=T.float32)
    T.store(scratch, T.load(A) + 1)
    T.compiler_fence()
    T.store(C, T.load(scratch))

  assert "dsl_workspace.request(" in lower_scratch(kernel).source


def test_native_promoted_scratch_replays_capacity_without_new_heap_site(tmp_path):
  from dsl_test_utils import make_compiler
  from vecops.workspace_observer import drain, tracking

  rows = T.dynamic(lower=0)

  @T.template
  def kernel(A: T.Tensor((rows, 7), dtype=T.float32), C: T.Tensor((rows, 7), dtype=T.float32, access="output")):
    scratch = T.alloc(A.shape, dtype=T.float32)
    for row in T.serial(rows):
      T.store(scratch[row, :], T.load(A[row, :]) + 1)
    for row in T.serial(rows):
      T.store(C[row, :], T.load(scratch[row, :]) * 2)

  compiled = T.compile(
    kernel,
    compiler=make_compiler(jobs=2, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build"),
    pass_options={"private_store_forwarding": False},
  )
  a, c = np.arange(21, dtype=np.float32).reshape(3, 7), np.empty((3, 7), np.float32)
  with tracking():
    drain()
    compiled(a, c)
    first = drain()
    np.testing.assert_array_equal(c, (a + 1) * 2)
    a[:] = a + 3
    compiled(a, c)
    second = drain()
    np.testing.assert_array_equal(c, (a + 1) * 2)
    a = np.arange(35, dtype=np.float32).reshape(5, 7)
    c = np.empty_like(a)
    compiled(a, c)
    resized = drain()
    compiled(a, c)
    resized_replay = drain()
  np.testing.assert_array_equal(c, (a + 1) * 2)
  assert first and second and resized and resized_replay
  assert all(event["tier"] == 3 for event in second), second
  assert all(event["alignment"] == 64 for event in resized_replay), resized_replay
  assert all(event["tier"] == 3 and event["bytes"] == a.nbytes for event in resized_replay), resized_replay


def test_metadata_proof_visits_shared_dag_once_and_rejects_definition_cycles():
  class Catalog:
    calls = 0

    def get(self, value):
      self.calls += 1
      return SimpleNamespace(effects="none")

    def has(self, value, traits):
      return False

  catalog = Catalog()
  extent = I.literal(1)
  for _ in range(18):
    extent = I.Expr(I.ScalarType(T.int64), "add", (extent, extent))
  scratch = I.View("saved", T.float32, (extent,), (I.literal(1),), I.literal(0), owned=True)
  output = I.View("C", T.float32, (extent,), (I.literal(1),), I.literal(0), writable=True)
  program = I.KernelIR(
    I.Block([I.Allocate(scratch), I.Store(output, I.Expr(I.TileType(T.float32, (extent,)), "load", data=scratch))]),
    {},
    {},
  )
  assert ScratchGeometry(program, catalog).capacity(scratch.shape) is not None
  assert catalog.calls == 18

  cycle = I.Expr(I.ScalarType(T.int64), "local", data="cycle")
  scratch = I.View("saved", T.float32, (cycle,), (I.literal(1),), I.literal(0), owned=True)
  output = I.View("C", T.float32, (cycle,), (I.literal(1),), I.literal(0), writable=True)
  program = I.KernelIR(
    I.Block(
      [
        I.Assign("cycle", cycle, declare=True),
        I.Allocate(scratch),
        I.Store(output, I.Expr(I.TileType(T.float32, (cycle,)), "load", data=scratch)),
      ]
    ),
    {},
    {},
  )
  assert ScratchGeometry(program, catalog).capacity(scratch.shape) is None


def test_resident_workers_share_one_entry_capacity_and_bind_independent_replicas(tmp_path):
  import vecops
  from dsl_test_utils import make_compiler
  from vecops.workspace_observer import drain, tracking

  @T.template
  def kernel(C: T.Tensor((8, 19), dtype=T.int64, access="output")):
    with T.team() as worker:
      scratch = T.alloc((19,), dtype=T.int64)
      T.store(scratch, worker + 100 * T.worker_capacity())
      T.compiler_fence()
      T.store(C[worker, :], T.load(scratch))

  compiled = T.compile(
    kernel,
    compiler=make_compiler(jobs=2, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build"),
    pass_options={"private_store_forwarding": False},
  )
  source = compiled.generated_source
  assert source.count("dsl_workspace.parallelism()") == 1
  assert source.index("dsl_workspace.request(") < source.index("vecops::execution::grid_team")
  with tracking():
    for requested in (4, 2, 4):
      with vecops.cpu_thread_limit(requested):
        workers = vecops.cpu_thread_pool_capacity()
        if workers < 2:
          pytest.skip("requires a resident native CPU pool")
        for _ in range(2):
          c = np.full((8, 19), -1, dtype=np.int64)
          drain()
          compiled(c)
          events = drain()
          np.testing.assert_array_equal(c[:workers], np.broadcast_to(
            100 * workers + np.arange(workers)[:, None], (workers, 19)
          ))
          assert np.all(c[workers:] == -1)
        assert len(events) == 1 and events[0]["tier"] == 3
        assert events[0]["replicas"] == workers
        assert events[0]["alignment"] == 64


def test_team_worker_geometry_bounds_private_scratch(tmp_path):
  import vecops
  from dsl_test_utils import make_compiler
  from vecops.workspace_observer import drain, tracking

  @T.template
  def kernel(C: T.Tensor((4, 4), dtype=T.int64, access="output")):
    with T.team(workers=3) as worker:
      width = T.min(worker + 1, T.worker_count())
      scratch = T.alloc((width,), dtype=T.int64)
      T.store(scratch, worker + 11)
      T.compiler_fence()
      T.store(C[worker, :width], T.load(scratch))

  compiled = T.compile(
    kernel,
    compiler=make_compiler(jobs=2, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build"),
    pass_options={"private_store_forwarding": False},
  )
  for requested in (4, 2):
    with vecops.cpu_thread_limit(requested), tracking():
      workers = min(3, vecops.cpu_thread_pool_capacity())
      c = np.full((4, 4), -1, dtype=np.int64)
      expected = c.copy()
      for worker in range(workers):
        expected[worker, :worker + 1] = worker + 11
      drain()
      compiled(c)
      np.testing.assert_array_equal(c, expected)
      [request] = drain()
      assert request["replicas"] == workers
      assert request["bytes"] == workers * np.dtype("int64").itemsize


def test_inactive_metadata_branches_do_not_evaluate_scratch_shapes(tmp_path):
  from dsl_test_utils import make_compiler

  M, N = T.dynamic(lower=0), T.dynamic(lower=0)

  @T.template
  def kernel(
    A: T.Tensor((M, N), dtype=T.float32),
    C: T.Tensor((4,), dtype=T.float32, access="output"),
  ):
    T.store(C, -1)
    if M > 0 and N > 0:
      for program in T.grid(4 // M):
        scratch = T.alloc((16 // M,), dtype=T.float32)
        T.store(scratch, 3)
        T.compiler_fence()
        T.store(C[program], T.element_at(T.load(scratch), 0))
    elif M == 0:
      scratch = T.alloc((16 // (1 - M),), dtype=T.float32)
      T.store(scratch, 7)
      T.compiler_fence()
      T.store(C[0], T.element_at(T.load(scratch), 0))

  compiled = T.compile(
    kernel,
    compiler=make_compiler(jobs=2, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build"),
    pass_options={"private_store_forwarding": False},
  )
  for shape, expected in (
    ((0, 1), [7, -1, -1, -1]),
    ((1, 1), [3, 3, 3, 3]),
    ((1, 0), [-1, -1, -1, -1]),
  ):
    c = np.empty((4,), dtype=np.float32)
    compiled(np.empty(shape, dtype=np.float32), c)
    np.testing.assert_array_equal(c, expected)


def test_grid_scratch_replays_with_empty_smaller_and_full_phases(tmp_path):
  import vecops
  from dsl_test_utils import make_compiler
  from vecops.workspace_observer import drain, tracking

  rows = T.dynamic(lower=0)

  @T.template
  def kernel(A: T.Tensor((rows, 17), dtype=T.float32), C: T.Tensor((rows, 17), dtype=T.float32, access="output"),
             D: T.Tensor((13, 17), dtype=T.float32, access="output")):
    for i in T.grid(rows, schedule="dynamic"):
      scratch = T.alloc((17,), dtype=T.float32)
      T.store(scratch, T.load(A[i, :]) + 2)
      T.compiler_fence()
      T.store(C[i, :], T.load(scratch) * 3)
    for i in T.grid(13, schedule="static"):
      T.store(D[i, :], i)

  compiled = T.compile(
    kernel,
    compiler=make_compiler(jobs=2, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build"),
    pass_options={"private_store_forwarding": False},
  )
  assert "/* shared grid team */" in compiled.generated_source
  assert compiled.generated_source.count("dsl_workspace.request(") == 1
  with vecops.cpu_thread_limit(4), tracking():
    workers = vecops.cpu_thread_pool_capacity()
    for count in (0, 1, 3, 13):
      a = np.arange(count * 17, dtype=np.float32).reshape(count, 17)
      c, d = np.empty_like(a), np.empty((13, 17), np.float32)
      for _ in range(2):
        drain()
        compiled(a, c, d)
        events = drain()
      np.testing.assert_array_equal(c, (a + 2) * 3)
      np.testing.assert_array_equal(d, np.broadcast_to(np.arange(13)[:, None], (13, 17)))
      if count:
        assert len(events) == 1 and events[0]["tier"] == 3 and events[0]["replicas"] == min(workers, count)


def test_grid_scratch_replays_across_disjoint_and_exact_alias_calls(tmp_path):
  from dsl_test_utils import make_compiler
  from vecops.workspace_observer import drain, tracking

  @T.template
  def kernel(A: T.Tensor((17,), dtype=T.int64), C: T.Tensor((17,), dtype=T.int64, access="output")):
    for i in T.grid(17):
      scratch = T.alloc((1,), dtype=T.int64)
      T.store(scratch, T.load(A[i]) + 1)
      T.compiler_fence()
      T.store(scratch, T.load(scratch) * 2)
      T.compiler_fence()
      T.store(C[i], T.load(scratch[0]))

  compiled = T.compile(
    kernel,
    compiler=make_compiler(jobs=2, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build"),
    pass_options={"private_store_forwarding": False},
  )
  assert compiled.generated_source.count("dsl_workspace.request(") == 1
  assert "dsl_c_snapshot_" not in compiled.generated_source
  source = np.arange(34, dtype=np.int64)[::2].copy()
  target = np.empty(17, dtype=np.int64)
  aliased = np.arange(17, dtype=np.int64) * 2
  with tracking():
    drain()
    compiled(source, target)
    np.testing.assert_array_equal(target, (source + 1) * 2)
    drain()
    compiled(aliased, aliased)
    np.testing.assert_array_equal(aliased, (np.arange(17, dtype=np.int64) * 2 + 1) * 2)
    events = drain()
    assert len(events) == 1 and events[0]["tier"] == 3


def test_nonoverlapping_private_allocations_keep_one_replay_slot():
  @T.template
  def kernel(C: T.Tensor((8, 37), dtype=T.float32, access="output")):
    with T.team(workers=2) as worker:
      wide = T.alloc((21,), dtype=T.float32)
      T.store(wide, worker)
      T.compiler_fence()
      T.store(C[worker, :21], T.load(wide))
      narrow = T.alloc((16,), dtype=T.float32)
      T.store(narrow, worker + 2)
      T.compiler_fence()
      T.store(C[worker, 21:], T.load(narrow))

  artifact = CPUBackend().lower(kernel.ir, (), target="AVX512", options={"private_store_forwarding": False})
  slots = artifact.backend_ir.storage.slots
  assert len(slots) == 2 and len(set(slots.values())) == 1
  assert artifact.source.count("dsl_workspace.request(") == 1


def test_clipped_grid_scratch_reserves_the_proven_capacity(tmp_path):
  import vecops
  from dsl_test_utils import make_compiler
  from vecops.workspace_observer import drain, tracking

  @T.template
  def kernel(A: T.Tensor((31, 3), dtype=T.float32), C: T.Tensor((31, 3), dtype=T.float32, access="output")):
    for i in T.grid(4):
      row = i * 8
      end = T.min(row + 8, 31)
      source, target = A[row:end, :], C[row:end, :]
      scratch = T.alloc(source.shape)
      T.store(scratch, T.load(source) + 2)
      T.compiler_fence()
      T.store(target, T.load(scratch) * 3)

  options = {"private_store_forwarding": False}
  artifact = CPUBackend().lower(kernel.ir, (), target="AVX512", options=options)
  assert "scratch_bytes<float>" in artifact.source
  assert "BufferDomain::WorkerLocal" in artifact.source
  compiler = make_compiler(jobs=2, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build")
  compiled = T.compile(kernel, compiler=compiler, pass_options=options)
  a = np.arange(93, dtype=np.float32).reshape(31, 3)
  c = np.empty_like(a)
  with vecops.cpu_thread_limit(4), tracking():
    for _ in range(2):
      drain()
      compiled(a, c)
      events = drain()
    assert len(events) == 1 and events[0]["tier"] == 3
    assert events[0]["bytes"] == 8 * 3 * 4
    assert events[0]["replicas"] == min(4, vecops.cpu_thread_pool_capacity())
  np.testing.assert_array_equal(c, (a + 2) * 3)


def test_unbounded_payload_dependent_grid_extent_requires_capacity():
  @T.template
  def kernel(A: T.Tensor((4,), dtype=T.int64), C: T.Tensor((4,), dtype=T.int64, access="output")):
    for i in T.grid(4):
      bound = T.load(A[i]) + 1
      scratch = T.alloc((bound,), dtype=T.int64)
      T.store(scratch, i)
      T.compiler_fence()
      T.store(C[i], T.load(scratch[0]))

  with pytest.raises(TypeError, match="metadata-only capacity bound"):
    lower_scratch(kernel)


def test_payload_clamp_keeps_metadata_capacity_and_dynamic_logical_extent(tmp_path):
  from dsl_test_utils import make_compiler
  from vecops.workspace_observer import drain, tracking

  @T.template
  def kernel(N: T.Tensor((1,), dtype=T.int64), C: T.Tensor((11,), dtype=T.float32, access="output")):
    size = T.max(0, T.min(T.load(N[0]), 11))
    scratch = T.alloc((size,), dtype=T.float32)
    T.store(C, 0)
    T.store(scratch, 3)
    T.compiler_fence()
    T.store(C[:size], T.load(scratch))

  compiled = T.compile(
    kernel,
    compiler=make_compiler(jobs=2, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build"),
    pass_options={"private_store_forwarding": False},
  )
  c = np.empty(11, dtype=np.float32)
  with tracking():
    for payload in (5, 15, -1, 7):
      drain()
      compiled(np.array([payload], dtype=np.int64), c)
      assert [event["bytes"] for event in drain()] == [44]
      np.testing.assert_array_equal(c, (np.arange(11) < max(0, payload)) * 3)


def test_cache_bounded_scratch_is_exact_on_active_and_empty_inputs(compiler):
  from vecops.workspace_observer import drain, tracking

  count = T.dynamic(lower=0)

  @T.template
  def kernel(A: T.Tensor((count,), dtype=T.float32), C: T.Tensor((count,), dtype=T.float32, access="output"),
             Width: T.Tensor((1,), dtype=T.int64, access="output")):
    tile = T.max(1, T.min(128, T.cache_bytes("L1") // 4096))
    Width[0] = tile
    for start in T.serial(0, A.shape[0], tile):
      stop = T.min(start + tile, A.shape[0])
      source, output = A[start:stop], C[start:stop]
      scratch = T.alloc(source.shape, dtype=T.float32)
      T.store(scratch, T.load(source) + 2)
      T.compiler_fence()
      T.store(output, T.load(scratch))

  compiled = T.compile(kernel, compiler=compiler, pass_options={"private_store_forwarding": False})
  width = np.empty(1, np.int64)
  for size in (193, 3, 0, 261):
    source = np.arange(size, dtype=np.float32)
    output = np.empty_like(source)
    with tracking():
      drain()
      compiled(source, output, width)
      buffers = drain()
    np.testing.assert_array_equal(output, source + 2)
    actual = [event['bytes'] for event in buffers]
    if size:
      assert actual == [min(size, int(width[0])) * source.itemsize]
    else:
      assert not any(actual)


@pytest.mark.parametrize("arithmetic,active_size,inactive_size", [("divide", 16, 0), ("multiply", 0, 3)])
def test_partial_projection_uses_a_total_capacity_when_body_is_inactive(
    compiler, arithmetic, active_size, inactive_size):
  from vecops.workspace_observer import drain, tracking

  count = T.dynamic(lower=0)

  @T.template
  def kernel(A: T.Tensor((count,), dtype=T.uint8), Result: T.Tensor((4,), dtype=T.int64, access="output"),
             execute: T.int64):
    T.store(Result, -1)
    if execute:
      for i in T.serial(4):
        if arithmetic == "divide":
          base = 16 // A.shape[0]
        else:
          base = A.shape[0] * (1 << 62) + 1
        limit = T.min(8, base + i)
        scratch = T.alloc((limit,), dtype=T.int64)
        T.store(scratch, i + 10)
        T.compiler_fence()
        T.store(Result[i], T.load(scratch[limit - 1]))

  compiled = T.compile(kernel, compiler=compiler, pass_options={"private_store_forwarding": False})
  result = np.empty(4, dtype=np.int64)
  with tracking():
    for size, execute, expected, capacity in (
        (active_size, 1, np.arange(10, 14), 4),
        (inactive_size, 0, np.full(4, -1), 8),
        (active_size, 1, np.arange(10, 14), 4),
    ):
      drain()
      compiled(np.empty(size, dtype=np.uint8), result, execute)
      np.testing.assert_array_equal(result, expected)
      assert [buffer["bytes"] for buffer in drain()] == [capacity * result.itemsize]
