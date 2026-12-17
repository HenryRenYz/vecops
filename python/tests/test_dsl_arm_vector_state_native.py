# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Native mixed SVE/SME correctness and JIT cache isolation across VL changes.

Run only on a Linux AArch64 SME compute allocation. No vector or ZA value is
returned to Python: each ordinary-PCS kernel call finishes its streaming owner
before the next prctl, and SVCR is checked immediately before state changes.
The original per-thread length/inheritance flags are restored in finally.
"""

from concurrent.futures import ThreadPoolExecutor
from threading import Event

import numpy as np
import pytest
import vecops
import vecops.language as T
from arm_test_utils import PR_SME_GET_VL, PR_SME_SET_VL, PR_SVE_GET_VL, PR_SVE_SET_VL, native_arm
from dsl_test_utils import assert_no_vec_mask_arrays, make_compiler
from vecops._arm_vector_state import VectorState, get_vector_state
from vecops.language._compiler.backends.cpu.backend import CPUBackend


@native_arm
def test_native_vector_reader_tracks_independent_worker_lengths(arm_vector_control):
  control = arm_vector_control
  sve, sme = control.original_pair
  choices = [length for length in control.supported(PR_SME_SET_VL) if length != sme]
  control.restore()
  if not choices:
    pytest.skip("CPU/OS exposes no different SME streaming vector length")
  worker_sme = choices[0]
  changed = Event()
  observed = Event()

  def read_from_worker():
    original = control.raw(PR_SME_GET_VL)
    try:
      control.select((sve, worker_sme))
      state = get_vector_state()
      changed.set()
      assert observed.wait(5), "caller did not observe both vector states"
      return state
    finally:
      control.set_length(PR_SME_SET_VL, original)

  with ThreadPoolExecutor(max_workers=1) as workers:
    worker = workers.submit(read_from_worker)
    try:
      assert changed.wait(5), "worker did not report its changed SVL"
      assert get_vector_state() == VectorState(sve, sme)
    finally:
      observed.set()
    assert worker.result(timeout=5) == VectorState(sve, worker_sme)


@native_arm
def test_native_jit_distinguishes_vl_svl_and_restores_original_state(tmp_path, arm_vector_control):
  control = arm_vector_control
  probe = control.probe
  select = control.select
  sve, sme = control.supported(PR_SVE_SET_VL), control.supported(PR_SME_SET_VL)
  pairs = [(a, b) for a in sve for b in sme]
  unequal = [pair for pair in pairs if pair[0] != pair[1]]
  if not unequal or len(pairs) < 2:
    pytest.skip("CPU/OS exposes no distinct supported VL/SVL pair")
  first_pair = unequal[0]
  second_pair = (
    next(pair for pair in reversed(unequal or pairs) if pair != first_pair)
    if len(unequal) > 1
    else next(pair for pair in pairs if pair != first_pair)
  )
  compiler = make_compiler(jobs=2, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build")

  @T.jit(compiler=compiler)
  def factory():
    @T.template
    def kernel(
      A: T.Tensor((23, 37), dtype=T.float32),
      V: T.Tensor((851,), dtype=T.float32, access="output"),
      C: T.Tensor((37, 23), dtype=T.float32, access="output"),
    ):
      T.copy(T.reshape(A, (851,)), V)
      with T.sme.region():
        T.library.transpose_copy(A, C, implementation="sme")

    return kernel

  inputs = np.arange(851, dtype=np.float32).reshape(23, 37) - np.float32(200)
  copied, transposed = np.empty(851, dtype=np.float32), np.empty((37, 23), dtype=np.float32)

  def execute():
    selected = factory()
    selected(inputs, copied, transposed)
    assert probe.read_svcr() & 3 == 0, "DSL kernel leaked a streaming/ZA owner"
    np.testing.assert_array_equal(copied, inputs.reshape(-1))
    np.testing.assert_array_equal(transposed, inputs.T)
    return selected

  call_metadata = (
    vecops.TensorMeta((23, 37), dtype="float32"),
    vecops.TensorMeta((851,), dtype="float32"),
    vecops.TensorMeta((37, 23), dtype="float32"),
  )
  with vecops.collect_compile_requests() as collector:
    select(first_pair)
    first_snapshot = factory()
    first_snapshot.operator(*call_metadata, **first_snapshot._core.specialization_values)
    select(second_pair)
    second_snapshot = factory()
    second_snapshot.operator(*call_metadata, **second_snapshot._core.specialization_values)
  assert len(collector) == 2
  assert (get_vector_state().sve_bytes, get_vector_state().sme_bytes) == second_pair
  # Cold requests retain independent captured policies. Preparing first's
  # snapshot while the caller is at second must not reject that snapshot or
  # silently compile it with second's geometry; invocation is guarded later.
  vecops.compile_batch(collector.requests, parallelism=2, execution_parallelism=1)
  assert probe.read_svcr() & 3 == 0
  select(first_pair)
  first = execute()
  select(second_pair)
  with pytest.raises(RuntimeError, match="SVE VL/SME SVL.*calling thread"):
    first(inputs, copied, transposed)
  assert probe.read_svcr() & 3 == 0, "rejected stale kernel changed SM/ZA state"
  second = execute()
  assert first.get_cache_info()["key"] != second.get_cache_info()["key"]
  assert first.operator.compiler.vector_state != second.operator.compiler.vector_state
  select(first_pair)
  restored = execute()
  assert restored is first
  assert restored.get_cache_info()["decorator_hit"]


@T.func
def mixed_worker_program(A, V, C, W, Stats, task):
  # Bounds guards for slicing are throwing ordinary-PCS preparation, not
  # instructions admitted inside the explicit no-throw SME interval.
  input_tile = A[task, :, :]
  output_tile = C[task, :, :]
  # Arithmetic prevents the ordinary-PCS sweeps becoming an opaque memcpy.
  Stats[task, 0] = T.lanes(T.Vector(T.float32))
  Stats[task, 1] = T.sme.streaming_lanes(T.float32)
  T.store(V[task, :], T.load(T.reshape(input_tile, (851,))) + 1)
  transposed_value = T.load(T.transpose(input_tile))
  with T.sme.region():
    T.store(output_tile, transposed_value, implementation="sme")
  Stats[task, 2] = T.lanes(T.Vector(T.float32))
  T.store(W[task, :], T.load(T.reshape(input_tile, (851,))) - 1)


def mixed_worker_template(mode, workers):
  tasks = 2 * workers

  @T.template
  def kernel(
    A: T.Tensor((tasks, 23, 37), dtype=T.float32),
    V: T.Tensor((tasks, 851), dtype=T.float32, access="output"),
    C: T.Tensor((tasks, 37, 23), dtype=T.float32, access="output"),
    W: T.Tensor((tasks, 851), dtype=T.float32, access="output"),
    Stats: T.Tensor((tasks, 3), dtype=T.int64, access="output"),
    Team: T.Tensor((workers, 2), dtype=T.int64, access="output"),
  ):
    if mode == "grid":
      T.store(Team, T.full((workers, 2), 0, dtype=T.int64))
      for task in T.grid(tasks, schedule="static"):
        mixed_worker_program(A, V, C, W, Stats, task)
    else:
      with T.team(workers=workers) as worker:
        Team[worker, 0] = T.worker_count()
        Team[worker, 1] = worker
        for task in T.serial(worker, tasks, workers, unroll=1):
          mixed_worker_program(A, V, C, W, Stats, task)
        T.barrier()

  return kernel


@pytest.mark.parametrize("mode", ["grid", "team"])
def test_worker_vector_state_codegen_has_real_vectors_and_inline_callbacks(mode):
  source = CPUBackend().lower(mixed_worker_template(mode, 4).ir, (), target="SME").source
  assert ("grid_lanes" if mode == "grid" else "grid_team") in source
  assert "VECOPS_INLINE_LAMBDA" in source
  assert "vecops::vec::load_convert" in source
  assert "vecops::vec::sme::load_hor" in source
  assert "vecops::vec::sme::store_ver" in source
  assert_no_vec_mask_arrays(source)


@native_arm
def test_native_workers_reuse_pool_across_vector_pairs(tmp_path, arm_vector_control, monkeypatch):
  monkeypatch.setenv("VECOPS_NUM_THREADS", "4")
  workers = min(4, vecops.cpu_thread_pool_capacity())
  if workers < 2:
    pytest.skip("at least two physical CPU workers are required")
  tasks = 2 * workers
  control = arm_vector_control
  compiler = make_compiler(jobs=2, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build")

  def make_factory(mode):
    @T.jit(compiler=compiler)
    def factory():
      return mixed_worker_template(mode, workers)

    return factory

  factories = {mode: make_factory(mode) for mode in ("grid", "team")}
  inputs = np.arange(tasks * 851, dtype=np.float32).reshape(tasks, 23, 37) - np.float32(200)
  before = np.empty((tasks, 851), dtype=np.float32)
  transposed = np.empty((tasks, 37, 23), dtype=np.float32)
  after = np.empty_like(before)
  stats = np.empty((tasks, 3), dtype=np.int64)
  team = np.empty((workers, 2), dtype=np.int64)

  def execute(mode, pair):
    control.assert_pair(pair)
    configs = control.raw(PR_SVE_GET_VL), control.raw(PR_SME_GET_VL)
    for output in (before, transposed, after, stats, team):
      output.fill(-999)
    kernel = factories[mode]()
    kernel(inputs, before, transposed, after, stats, team)
    control.assert_pair(pair)
    assert (control.raw(PR_SVE_GET_VL), control.raw(PR_SME_GET_VL)) == configs
    np.testing.assert_array_equal(before, inputs.reshape(tasks, -1) + 1)
    np.testing.assert_array_equal(transposed, inputs.transpose(0, 2, 1))
    np.testing.assert_array_equal(after, inputs.reshape(tasks, -1) - 1)
    np.testing.assert_array_equal(stats, np.tile((pair[0] // 4, pair[1] // 4, pair[0] // 4), (tasks, 1)))
    if mode == "team":
      np.testing.assert_array_equal(team[:, 0], np.full(workers, workers))
      np.testing.assert_array_equal(team[:, 1], np.arange(workers))
    else:
      np.testing.assert_array_equal(team, 0)
    assert_no_vec_mask_arrays(kernel.generated_source)
    return kernel

  with vecops.cpu_thread_limit(workers):
    # Warm both facades before any SET_VL. The adaptive pool key is capacity
    # plus unchanged CPU affinity, not VL/SVL, so later calls reuse workers
    # originally born with this pair rather than creating convenient new ones.
    original = {mode: execute(mode, control.original_pair) for mode in factories}
    sve, sme = control.supported(PR_SVE_SET_VL), control.supported(PR_SME_SET_VL)
    pairs = [(a, b) for a in sve for b in sme]
    unequal = [pair for pair in pairs if pair[0] != pair[1]]
    if len(pairs) < 2:
      pytest.skip("CPU/OS exposes only one supported VL/SVL pair")
    first_pair = (unequal or pairs)[0]
    remaining = [pair for pair in unequal if pair != first_pair]
    second_pair = (remaining or [pair for pair in pairs if pair != first_pair])[-1]
    snapshots = {}
    for pair in (first_pair, second_pair, first_pair):
      control.select(pair)
      for mode in factories:
        kernel = execute(mode, pair)
        if (mode, pair) in snapshots:
          assert kernel is snapshots[mode, pair]
        snapshots[mode, pair] = kernel
    for mode in factories:
      assert snapshots[mode, first_pair].get_cache_info()["key"] != snapshots[mode, second_pair].get_cache_info()["key"]
    control.restore()
    for mode in factories:
      assert execute(mode, control.original_pair) is original[mode]
