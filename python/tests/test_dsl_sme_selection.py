# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""SME selection epilogues preserve ordinary vector and captured-read contracts."""
import platform
import re

import numpy as np
import pytest
import vecops.language as T
from dsl_test_utils import matrix_test_target, make_compiler
from vecops._arm_vector_state import VectorState, get_vector_state
from vecops.language._compiler import ir as I
from vecops.language._compiler.backends.cpu.backend import CPUBackend
from vecops.language._compiler.ir.traversal import nodes


@T.func
def select_and_convert(value, dtype):
  return T.cast(T.max(value, 0), dtype)


def selection_kernel(dtype, basis="float32"):
  extent = T.dynamic(lower=0, upper=8 if basis == "float64" else 16)

  @T.template
  def kernel(A: T.Tensor((extent,), dtype=basis),
             C: T.Tensor((extent,), dtype=dtype, access="output"),
             Reference: T.Tensor((extent,), dtype=dtype, access="output")):
    T.store(Reference, T.cast(T.max(T.load(A), 0), dtype))
    with T.sme.region():
      value = T.sme.load(A)
      selected = T.sme.apply(select_and_convert, value, dtype)
      T.sme.store(selected, C)

  return kernel


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_sme_apply_source_is_one_owner_without_memory_staging(dtype):
  artifact = CPUBackend().lower(selection_kernel(dtype).ir, (), target=matrix_test_target("SME"),
                                options={"_vector_state": VectorState(64, 64)})
  assert artifact.source.count(".with_resources(") == 1
  assert any(isinstance(s, I.ArchitectureCall) and s.operation == "sme.apply" for s in nodes(artifact.kernel.body))
  owner = artifact.source.split(".with_resources(", 1)[1]
  assert "vecops::vec::max(" in owner and "vecops::vec::store_convert(" in owner
  assert "throw " not in owner.split("#else", 1)[0]


@pytest.mark.parametrize("column_major", [False, True])
@pytest.mark.parametrize("storage_type", [T.bfloat16, T.float16])
def test_paired_narrow_matrix_writeback_eliminates_result_staging(storage_type, column_major):
  width = 64
  strides = (1, width) if column_major else (width, 1)

  @T.template
  def kernel(
    A: T.Tensor((width, width), dtype=T.bfloat16),
    B: T.Tensor((width, width), dtype=T.bfloat16),
    C: T.Tensor((width, width), strides, storage_type, access="output"),
  ):
    T.store(C, T.dot(A, B, acc_dtype=T.float32, implementation="sme"))

  artifact = CPUBackend().lower(kernel.ir, (), target=matrix_test_target("SME"),
                                options={"_vector_state": VectorState(64, 64)})
  ops = tuple(nodes(artifact.kernel.body, skip=(I.Expr, I.View)))
  assert any(isinstance(op, I.ArchitectureCall) and op.operation == "sme.store" and op.operands for op in ops)
  assert any(
    isinstance(op, I.ArchitectureCall)
    and op.operation == ("sme.read_ver" if column_major else "sme.read_hor")
    for op in ops
  )
  assert not any(isinstance(op, I.Allocate) and op.view.dtype == T.float32 for op in ops)
  assert "vecops::vec::concat(" in artifact.source


def test_sme_paired_store_checks_the_second_word_before_entering():
  count = T.dynamic(lower=0, upper=16)

  @T.template
  def kernel(A: T.Tensor((16,), dtype=T.float32), B: T.Tensor((count,), dtype=T.float32),
             Y: T.Tensor((32,), dtype=T.bfloat16, access="output")):
    with T.sme.region():
      first = T.sme.load(A)
      second = T.sme.load(B)
      T.sme.store((first, second), Y)

  source = CPUBackend().lower(kernel.ir, (), target=matrix_test_target("SME"),
                              options={"_vector_state": VectorState(64, 64)}).source
  assert "SME store pair requires two full streaming words" in source.split(".with_resources(", 1)[0]


@pytest.mark.skipif(platform.machine().lower() not in {"aarch64", "arm64"}, reason="requires native SME")
@pytest.mark.parametrize("storage_type", [T.bfloat16, T.float16])
def test_native_sme_paired_store_preserves_order_and_validates_destination(storage_type, tmp_path):
  torch = pytest.importorskip("torch")
  streaming_bytes = get_vector_state().sme_bytes
  if streaming_bytes is None:
    pytest.skip("SME streaming length is unavailable")
  width = streaming_bytes // T.float32.itemsize
  second_extent = T.dynamic(lower=0, upper=width)
  output_extent = T.dynamic(lower=0, upper=2 * width)

  @T.template
  def kernel(A: T.Tensor((width,), dtype=T.float32), B: T.Tensor((second_extent,), dtype=T.float32),
             Y: T.Tensor((output_extent,), dtype=storage_type, access="output")):
    with T.sme.region():
      first = T.sme.load(A)
      second = T.sme.load(B)
      T.sme.store((first, second), Y)

  compiler = make_compiler(target="Native", jobs=2, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build")
  store = T.compile(kernel, compiler=compiler, out_idx=[2]).explicit_torch_function()
  first = torch.arange(width, dtype=torch.float32) / 3
  second = -first - .25
  dtype = torch.bfloat16 if storage_type == T.bfloat16 else torch.float16
  result = torch.full((2 * width,), 11, dtype=dtype)
  with torch.inference_mode():
    store(first, second, result)
    expected = torch.cat((first, second)).to(dtype)
    torch.testing.assert_close(result, expected, atol=0, rtol=0)
    with pytest.raises(RuntimeError, match="two full streaming words"):
      store(first, second[:-1], result)
    with pytest.raises(RuntimeError, match="destination is shorter"):
      store(first, second, result[:-1])
    torch.testing.assert_close(result, expected, atol=0, rtol=0)


@pytest.mark.parametrize("target,accumulate", [("SME", "sme.mopa"), ("AVX512", "amx.tdp")])
@pytest.mark.parametrize("m,n,k,native", [(48, 8, 192, True), (8, 48, 192, True), (48, 8, 16, False)])
def test_thin_raw_dot_native_selection_is_symmetric(target, accumulate, m, n, k, native):
  @T.template
  def kernel(
    A: T.Tensor((m, k), dtype=T.bfloat16),
    B: T.Tensor((k, n), dtype=T.bfloat16),
    Y: T.Tensor((m, n), dtype=T.float32, access="output"),
  ):
    T.store(Y, T.dot(A, B))

  artifact = CPUBackend().lower(kernel.ir, (), target=matrix_test_target(target),
                                options={"_vector_state": VectorState(64, 64)})
  assert any(isinstance(s, I.ArchitectureCall) and s.operation == accumulate
             for s in nodes(artifact.kernel.body)) == native


@pytest.mark.parametrize("kind, fused", [("relu", True), ("rounding", True), ("arithmetic", True),
                                           ("memory", False), ("wide", False)])
def test_dot_selection_fuses_only_closed_narrow_dags(kind, fused):
  m, n, k = (T.dynamic(lower=0) for _ in range(3))
  dtype = "float64" if kind == "wide" else "float32"

  @T.template
  def kernel(A: T.Tensor((m, k), dtype=T.bfloat16), B: T.Tensor((k, n), dtype=T.bfloat16),
             Prior: T.Tensor((1, n), dtype=T.float32), C: T.Tensor((m, n), dtype=dtype, access="output")):
    value = T.dot(T.load(A), T.load(B), acc=T.load(Prior), implementation="sme")
    if kind == "relu":
      value = T.max(value, 0)
    elif kind == "rounding":
      value = T.cast(T.cast(value, T.float16), T.float32)
    elif kind == "arithmetic":
      value = value * 2
    elif kind == "memory":
      value = T.max(value + T.load(Prior), 0)
    else:
      value = T.max(T.cast(value, T.float64), 0)
    T.store(C, value)

  artifact = CPUBackend().lower(kernel.ir, (), target=matrix_test_target("SME"), options={"_vector_state": VectorState(64, 64)})
  calls = [s for s in nodes(artifact.kernel.body) if isinstance(s, I.ArchitectureCall) and s.operation == "sme.apply"]
  assert bool(calls) == fused


@pytest.mark.parametrize("prior", ["same", "broadcast", "historical"])
@pytest.mark.parametrize("target", ["SME", "AMX"])
def test_dot_writeback_reads_only_current_destination_lanes(prior, target):
  implementation = target.lower()

  @T.template
  def kernel(A: T.Tensor((32, 33), dtype=T.bfloat16), B: T.Tensor((33, 37), dtype=T.bfloat16),
             C: T.Tensor((32, 37), dtype=T.bfloat16, access="inout")):
    if prior == "broadcast":
      old = T.load(C[:1, :], dtype=T.float32)
    else:
      old = T.load(C, dtype=T.float32)
    if prior == "historical":
      T.store(C, 2)
    value = T.dot(A, B, implementation=implementation)
    T.store(C, value * old)

  codegen_target = target if target == "SME" else "AVX512"
  artifact = CPUBackend().lower(kernel.ir, (), target=matrix_test_target(codegen_target), options={"_vector_state": VectorState(64, 64)})
  body = tuple(nodes(artifact.kernel.body))
  if target == "SME":
    calls = [s for s in body if isinstance(s, I.ArchitectureCall)]
    assert any(s.operation == "sme.apply" for s in calls) == (prior == "same")
    assert any(s.operation == "sme.load" and s.view.storage == "C" for s in calls) == (prior == "same")
  else:
    row_loads = [e for e in body if isinstance(e, I.Expr) and e.op == "load" and
                 e.data.storage == "C" and len(e.data.shape) == 1]
    assert bool(row_loads) == (prior == "same")


def test_fp64_full_schedule_uses_all_eight_tiles():
  @T.template
  def kernel(A: T.Tensor((16, 64), dtype=T.float64), B: T.Tensor((64, 32), dtype=T.float64),
             C: T.Tensor((16, 32), dtype=T.float64, access="output")):
    T.store(C, T.dot(T.load(A), T.load(B), implementation="sme"))

  artifact = CPUBackend().lower(kernel.ir, (), target=matrix_test_target("SME"), options={"_vector_state": VectorState(64, 64)})
  assert {s.tile for s in nodes(artifact.kernel.body) if isinstance(s, I.ArchitectureCall) and s.operation == "sme.mopa"} >= set(range(8))


@pytest.mark.parametrize("rows,cols", [(65, 16), (16, 65)])
def test_full_sme_pairs_survive_fringe_on_the_other_axis(rows, cols):
  @T.template
  def kernel(A: T.Tensor((rows, 32), dtype=T.float32),
             B: T.Tensor((32, cols), dtype=T.float32),
             C: T.Tensor((rows, cols), dtype=T.float32, access="output")):
    T.store(C, T.dot(T.load(A), T.load(B), implementation="sme"))

  artifact = CPUBackend().lower(kernel.ir, (2,), target=matrix_test_target("SME"), options={"_vector_state": VectorState(64, 64)})
  assert "paired SME tiles along the complete spatial axis" in artifact.kernel.diagnostics
  calls = (s for s in nodes(artifact.kernel.body) if isinstance(s, I.ArchitectureCall))
  assert any(s.operation == "sme.mopa" and s.tile == 1 for s in calls)


@pytest.mark.parametrize("rows,cols", [(65, 64), (64, 65), (65, 65)])
@pytest.mark.parametrize("side", ["A", "B"])
def test_packed_sme_dot_pairs_the_interior_before_spatial_fringe(rows, cols, side):
  reduction = 33
  lhs_shape = (4096,) if side == "A" else (rows, reduction)
  rhs_shape = (4096,) if side == "B" else (reduction, cols)
  rhs_strides = (1,) if side == "B" else (1, reduction)

  @T.template
  def kernel(A: T.Tensor(lhs_shape, dtype=T.bfloat16),
             B: T.Tensor(rhs_shape, rhs_strides, dtype=T.bfloat16),
             C: T.Tensor((rows, cols), dtype=T.float32, access="output")):
    if side == "A":
      left = T.packed_view(A, (rows, reduction), side="A", format="sme")
      T.store(C, T.dot(left, B, implementation="sme"))
    else:
      right = T.packed_view(B, (reduction, cols), side="B", format="sme")
      T.store(C, T.dot(A, right, implementation="sme"))

  artifact = CPUBackend().lower(kernel.ir, (), target=matrix_test_target("SME"),
                                options={"_vector_state": VectorState(64, 64)})
  compute_tiles = [
    {call.tile for call in nodes(region.body)
     if isinstance(call, I.ArchitectureCall) and call.operation == "sme.mopa"}
    for region in nodes(artifact.kernel.body) if isinstance(region, I.HardwareRegion)
  ]
  assert [tiles for tiles in compute_tiles if tiles] == [{0, 1, 2, 3}]
  raw = "B" if side == "A" else "A"
  assert any(call.operation == "sme.load_hor" and call.view.storage == raw
             for call in nodes(artifact.kernel.body) if isinstance(call, I.ArchitectureCall))


@pytest.mark.skipif(platform.machine() != "aarch64", reason="requires native SME")
def test_packed_sme_fringe_keeps_each_grid_chunk_in_bounds(tmp_path):
  width = get_vector_state().sme_bytes
  if width is None:
    pytest.skip("SME streaming length is unavailable")
  width //= T.float32.itemsize
  rows = T.dynamic(lower=0)
  reduction = 2 * width

  @T.template
  def kernel(A: T.Tensor((rows, reduction), dtype=T.float32),
             B: T.Tensor((reduction * 2 * width,), dtype=T.float32),
             Bias: T.Tensor((width,), dtype=T.float32),
             Y: T.Tensor((rows, width), dtype=T.float32, access="output")):
    packed = T.packed_view(B, (reduction, width), side="B", format="sme")
    for task in T.grid(2, workers=1):
      tiles = T.ceildiv(rows, width)
      start = tiles * task // 2 * width
      stop = T.min(tiles * (task + 1) // 2 * width, rows)
      product = T.dot(T.load(A[start:stop, :]), packed, implementation="sme")
      T.store(Y[start:stop, :], product + T.load(Bias))

  compiled = T.compile(kernel, compiler=make_compiler(
    jobs=2, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build"))
  rng = np.random.default_rng(54)
  weights = rng.normal(size=(reduction, width)).astype(np.float32)
  packed = np.zeros((reduction, 2 * width), dtype=np.float32)
  packed[:, :width] = weights
  bias = rng.normal(size=width).astype(np.float32)
  for count in (6 * width, 6 * width + 1, 7 * width, 7 * width + 3):
    a = rng.normal(size=(count, reduction)).astype(np.float32)
    y = np.full((count, width), np.nan, dtype=np.float32)
    compiled.operator.native(a, packed.reshape(-1), bias, y, **compiled._core.specialization_values)
    np.testing.assert_allclose(y, a @ weights + bias, atol=3e-5, rtol=2e-5)


@pytest.mark.skipif(platform.machine() != "aarch64", reason="requires native SME")
@pytest.mark.parametrize("columns", [16, 17])
def test_fp32_native_pack_keeps_partial_rows_and_reduction(tmp_path, columns):
  rows, reduction = 35, 33

  @T.template
  def kernel(A: T.Tensor((rows, reduction), dtype=T.float32),
             B: T.Tensor((32 * reduction,), dtype=T.float32),
             C: T.Tensor((rows, columns), strides=(T.dynamic(), 1), dtype=T.float32, access="output")):
    weights = T.packed_view(B, (reduction, columns), side="B", format="sme")
    if columns == 16:
      acc = T.alloc((rows, columns), dtype=T.float32)
      T.store(acc, T.dot(A, weights, implementation="sme"))
      T.copy(acc, C)
    else:
      T.store(C, T.dot(A, weights, implementation="sme"))

  compiled = T.compile(kernel, compiler=make_compiler(
    jobs=2, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build"))
  rng = np.random.default_rng(41)
  original = rng.normal(size=(rows, reduction)).astype(np.float32)
  weights = rng.normal(size=(reduction, columns)).astype(np.float32)
  packed = np.full((reduction, 32), np.nan, dtype=np.float32)
  packed[:, :columns] = weights
  expected = original @ weights
  for alias in (False, True):
    a = original.copy()
    output = a[:, :columns] if alias else np.empty((rows, columns), dtype=np.float32)
    compiled.operator.native(a, packed.reshape(-1), output, **compiled._core.specialization_values)
    np.testing.assert_allclose(output, expected, atol=3e-5, rtol=2e-5)


def biased_dot():
  @T.template
  def kernel(A: T.Tensor((32, 32), dtype=T.bfloat16), B: T.Tensor((32, 65), dtype=T.bfloat16),
             Bias: T.Tensor((65,), dtype=T.bfloat16),
             C: T.Tensor((32, 65), dtype=T.bfloat16, access="output")):
    product = T.cast(T.cast(T.dot(A, B, implementation="sme"), T.bfloat16), T.float32)
    T.store(C, product + T.load(Bias, dtype=T.float32))

  return kernel


def test_sme_writeback_uses_guarded_native_load_for_bias_row():
  artifact = CPUBackend().lower(biased_dot().ir, (3,), target=matrix_test_target("SME"), options={"_vector_state": VectorState(64, 64)})
  calls = tuple(s for s in nodes(artifact.kernel.body) if isinstance(s, I.ArchitectureCall))
  assert any(s.operation == "sme.load" and s.view.storage == "Bias" for s in calls)
  assert any(s.operation == "sme.apply" for s in calls)
  assert re.search(r"vecops::vec::opt::masked\(\w+_memory_mask\)", artifact.source)


@pytest.mark.skipif(platform.machine() != "aarch64", reason="requires native SME")
def test_native_sme_bias_row_matches_rounding_with_tail_and_alias(tmp_path):
  from ml_dtypes import bfloat16

  compiled = T.compile(biased_dot(), compiler=make_compiler(
    jobs=2, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build"))
  rng = np.random.default_rng(29)
  a = rng.integers(-3, 4, size=(32, 32)).astype(bfloat16)
  b = (rng.integers(-7, 8, size=(32, 65)) / 16).astype(bfloat16)
  bias = np.linspace(-0.5, 0.5, 65).astype(bfloat16)
  product = (a.astype(np.float32) @ b.astype(np.float32)).astype(bfloat16).astype(np.float32)
  expected = (product + bias.astype(np.float32)).astype(bfloat16)
  result = np.empty_like(expected)
  for aliases in (False, True):
    result[0] = bias
    compiled.operator.native(a, b, result[0] if aliases else bias, result,
                             **compiled._core.specialization_values)
    np.testing.assert_array_equal(result.view(np.uint16), expected.view(np.uint16))


def converted_dot(source, compute, side):
  @T.template
  def kernel(A: T.Tensor((35, 33), dtype=source if side == "A" else compute),
             B: T.Tensor((33, 17), (1, 33), source if side == "B" else compute),
             C: T.Tensor((35, 17), dtype=T.float32, access="output")):
    T.store(C, T.dot(T.load(A, dtype=compute), T.load(B, dtype=compute), implementation="sme"))

  return kernel


@pytest.mark.parametrize("source, compute, side", [
  ("bfloat16", "float32", "A"), ("float16", "float32", "B"),
  ("float32", "bfloat16", "A"), ("float32", "float16", "B"),
])
def test_convert_pack_stages_native_panels_without_dense_producer(source, compute, side):
  kernel = converted_dot(source, compute, side)
  artifact = CPUBackend().lower(kernel.ir, (), target=matrix_test_target("SME"), options={"_vector_state": VectorState(64, 64)})
  assert f"fused native panel conversion for matrix operand {side}" in artifact.kernel.diagnostics
  instructions = [s for s in nodes(artifact.kernel.body) if isinstance(s, I.ArchitectureCall)]
  assert any(s.operation == "sme.load" and s.view.storage == side and s.vector.dtype == T.DType(compute)
             for s in instructions)
  assert any(s.operation == "sme.write_hor" for s in instructions)


def narrow_storage_dot(source, side):
  a_dtype = source if side == "A" else "float32"
  b_dtype = source if side == "B" else "float32"

  @T.template
  def kernel(A: T.Tensor((35, 33), dtype=a_dtype),
             B: T.Tensor((33, 17), (1, 33), b_dtype),
             C: T.Tensor((35, 17), dtype=T.float32, access="output")):
    if side == "A":
      panel = T.pack(B, side="B", format="sme")
      T.store(C, T.dot(T.load(A, dtype=T.float32), panel, implementation="sme"))
    else:
      panel = T.pack(A, side="A", format="sme")
      T.store(C, T.dot(panel, T.load(B, dtype=T.float32), implementation="sme"))

  return kernel


@pytest.mark.parametrize("source", ["bfloat16", "float16"])
@pytest.mark.parametrize("side", ["A", "B"])
def test_narrow_panel_widens_at_contiguous_sme_word_loads(source, side):
  artifact = CPUBackend().lower(narrow_storage_dot(source, side).ir, (), target=matrix_test_target("SME"),
                                options={"_vector_state": VectorState(64, 64)})
  assert f"deferred native panel widening for matrix operand {side}" in artifact.kernel.diagnostics
  instructions = [s for s in nodes(artifact.kernel.body) if isinstance(s, I.ArchitectureCall)]
  assert any(s.operation == "sme.load_hor" and s.view.storage == side for s in instructions)
  assert any(s.operation == "sme.load" and s.view.dtype == T.DType(source) and s.vector.dtype == T.float32
             for s in instructions)


@pytest.mark.skipif(platform.machine() != "aarch64", reason="requires native SME FA64")
@pytest.mark.parametrize("source", ["bfloat16", "float16"])
@pytest.mark.parametrize("side", ["A", "B"])
def test_native_narrow_panel_with_odd_k_and_spatial_tail(source, side, tmp_path):
  import ml_dtypes

  kernel = T.compile(narrow_storage_dot(source, side), compiler=make_compiler(
    jobs=3, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build"))
  rng = np.random.default_rng(8)
  narrow = ml_dtypes.bfloat16 if source == "bfloat16" else np.float16
  a = rng.normal(size=(35, 33)).astype(narrow if side == "A" else np.float32)
  b = np.asfortranarray(rng.normal(size=(33, 17)).astype(narrow if side == "B" else np.float32))
  c = np.full((35, 17), np.nan, dtype=np.float32)
  kernel(a, b, c)
  np.testing.assert_allclose(c, a.astype(np.float32) @ b.astype(np.float32), rtol=2e-5, atol=3e-5)


@pytest.mark.skipif(platform.machine() != "aarch64", reason="requires native SME FA64")
@pytest.mark.parametrize("source, compute, side", [("bfloat16", "float32", "A"), ("float32", "bfloat16", "B")])
def test_native_convert_pack_odd_reduction_and_spatial_tails(source, compute, side, tmp_path):
  import ml_dtypes

  dtype = {"bfloat16": ml_dtypes.bfloat16, "float32": np.float32}
  compiled = T.compile(converted_dot(source, compute, side), compiler=make_compiler(
    jobs=2, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build"))
  rng = np.random.default_rng(24)
  a = rng.normal(size=(35, 33)).astype(dtype[source if side == "A" else compute])
  b = np.asfortranarray(rng.normal(size=(33, 17)).astype(dtype[source if side == "B" else compute]))
  c = np.full((35, 17), np.nan, dtype=np.float32)
  compiled(a, b, c)
  expected = a.astype(dtype[compute]).astype(np.float32) @ b.astype(dtype[compute]).astype(np.float32)
  np.testing.assert_allclose(c, expected, rtol=2e-5, atol=3e-5)


@pytest.mark.skipif(platform.machine() != "aarch64", reason="requires native SME")
@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_native_selection_matches_nonstreaming_bits_for_special_values(dtype, tmp_path):
  import ml_dtypes

  compiled = T.compile(selection_kernel(dtype), compiler=make_compiler(
    jobs=2, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build"))
  bits = np.array([0, 0x80000000, 1, 0x80000001, 0x00800000, 0x80800000,
                   0x7f800000, 0xff800000, 0x7fc01234, 0x7f801234,
                   0x3f808000, 0x3f818000, 0x33800000, 0xb3800000,
                   0x38800000, 0x7f7fffff], dtype=np.uint32)
  native_dtype = ml_dtypes.bfloat16 if dtype == "bfloat16" else np.dtype(dtype)
  for extent in [0, 1, 7, 16]:
    a = bits[:extent].view(np.float32).copy()
    out, expected = np.empty(extent, native_dtype), np.empty(extent, native_dtype)
    compiled.operator.native(a, out, expected, **compiled._core.specialization_values)
    np.testing.assert_array_equal(out.view(np.uint8), expected.view(np.uint8))


@pytest.mark.skipif(platform.machine() != "aarch64", reason="requires native SME")
def test_native_fused_prior_alias_matches_nonstreaming_selection(tmp_path):
  import ml_dtypes

  m, n, k = (T.dynamic(lower=0) for _ in range(3))

  @T.template
  def kernel(A: T.Tensor((m, k), dtype=T.bfloat16), B: T.Tensor((k, n), dtype=T.bfloat16),
             Prior: T.Tensor((1, n), dtype=T.float32), C: T.Tensor((m, n), dtype=T.float32, access="output"),
             Reference: T.Tensor((m, n), dtype=T.float32, access="output")):
    T.store(Reference, T.max(T.broadcast_to(T.load(Prior), C.shape), 0))
    value = T.dot(T.load(A), T.load(B), acc=T.load(Prior), implementation="sme")
    T.store(C, T.max(value, 0))

  compiled = T.compile(kernel, compiler=make_compiler(jobs=2, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build"))
  bits = np.array([0, 0x80000000, 1, 0x80000001, 0x00800000, 0x7f800000,
                   0xff800000, 0x7fc01234, 0x7f801234], dtype=np.uint32)
  for rows, columns in [(32, 32), (19, 23)]:
    a, b = np.empty((rows, 0), ml_dtypes.bfloat16), np.empty((0, columns), ml_dtypes.bfloat16)
    out, expected = np.empty((rows, columns), np.float32), np.empty((rows, columns), np.float32)
    out.view(np.uint32)[0] = np.resize(bits, columns)
    prior = out[:1]
    compiled.operator.native(a, b, prior, out, expected, **compiled._core.specialization_values)
    np.testing.assert_array_equal(out.view(np.uint32), expected.view(np.uint32))


@T.func
def select_scalar_limit(value, limit):
  return T.min(value, T.cast(limit, T.float16))


@pytest.mark.skipif(platform.machine() != "aarch64", reason="requires native SME")
def test_native_selection_scalar_conversion_uses_public_contract(tmp_path):
  @T.template
  def kernel(A: T.Tensor((16,), dtype=T.float32), C: T.Tensor((16,), dtype=T.float32, access="output"),
             Reference: T.Tensor((16,), dtype=T.float32, access="output"), limit: T.float32):
    T.store(Reference, T.min(T.load(A), T.cast(limit, T.float16)))
    with T.sme.region():
      value = T.sme.load(A)
      selected = T.sme.apply(select_scalar_limit, value, limit)
      T.sme.store(selected, C)

  compiled = T.compile(kernel, compiler=make_compiler(jobs=2, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build"))
  a = np.linspace(-2, 2, 16, dtype=np.float32)
  out, expected = np.empty_like(a), np.empty_like(a)
  for limit in [0., -0., 2.**-24, -(2.**-24), 65520., float("inf"), float("nan")]:
    compiled.operator.native(a, out, expected, limit, **compiled._core.specialization_values)
    np.testing.assert_array_equal(out.view(np.uint32), expected.view(np.uint32))


@T.func
def select_uint16(value):
  return T.cast(value, T.uint16)


@pytest.mark.skipif(platform.machine() != "aarch64", reason="requires native SME")
def test_native_chained_selection_retains_narrowed_geometry(tmp_path):
  @T.template
  def kernel(A: T.Tensor((16,), dtype=T.float32), C: T.Tensor((16,), dtype=T.uint16, access="output"),
             Reference: T.Tensor((16,), dtype=T.uint16, access="output")):
    T.store(Reference, T.cast(T.cast(T.max(T.load(A), 0), T.bfloat16), T.uint16))
    with T.sme.region():
      value = T.sme.load(A)
      narrowed = T.sme.apply(select_and_convert, value, "bfloat16")
      selected = T.sme.apply(select_uint16, narrowed)
      T.sme.store(selected, C)

  compiled = T.compile(kernel, compiler=make_compiler(jobs=2, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build"))
  a = np.array([-1., 0., 1., 1.5, 2.5, 3.75, 7., 31.9, 128., 257., 511., 1024., 4095., 65504.,
                float("inf"), float("nan")], dtype=np.float32)
  out, expected = np.empty(16, np.uint16), np.empty(16, np.uint16)
  compiled.operator.native(a, out, expected, **compiled._core.specialization_values)
  np.testing.assert_array_equal(out, expected)


@T.func
def arithmetic_selection(value):
  return value + 1


@T.func
def widening_selection(value):
  return T.cast(value, T.float64)


@pytest.mark.parametrize("helper", [arithmetic_selection, widening_selection])
def test_explicit_sme_apply_rejects_arithmetic_and_widening(helper):
  @T.template
  def kernel(A: T.Tensor((16,), dtype=T.float32),
             C: T.Tensor((16,), dtype=T.float32, access="output")):
    with T.sme.region():
      value = T.sme.load(A)
      result = T.sme.apply(helper, value)
      T.sme.store(result, C)

  with pytest.raises(Exception, match="memory-free conversion, selection and comparison"):
    CPUBackend().lower(kernel.ir, (), target=matrix_test_target("SME"), options={"_vector_state": VectorState(64, 64)})


@pytest.mark.skipif(platform.machine() != "aarch64", reason="requires native SME FA64")
@pytest.mark.parametrize("dtype", ["float64", "float32", "float16", "bfloat16"])
def test_native_fp64_selection_matches_nonstreaming_special_values(dtype, tmp_path):
  import ml_dtypes

  compiled = T.compile(selection_kernel(dtype, basis="float64"), compiler=make_compiler(
    jobs=2, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build"))
  native_dtype = ml_dtypes.bfloat16 if dtype == "bfloat16" else np.dtype(dtype)
  groups = [np.array([0., -0., 2.**-1074, -(2.**-1074), 2.**-149, -(2.**-149),
                      float("inf"), -float("inf")], np.float64),
            np.array([0x7ff0000000000001, 0x7ff8000000001234, 0x3ff0020000000000,
                      0x3ff0060000000000, 0x3800000000000000, 0x3810000000000000,
                      0x47efffffe0000000, 0x7fefffffffffffff], np.uint64).view(np.float64)]
  for data in groups:
    for extent in [0, 1, 7, 8]:
      out, expected = np.empty(extent, native_dtype), np.empty(extent, native_dtype)
      compiled.operator.native(data[:extent].copy(), out, expected, **compiled._core.specialization_values)
      np.testing.assert_array_equal(out.view(np.uint8), expected.view(np.uint8))


@T.func
def select_integer_limit(value, limit):
  return T.min(value, T.cast(limit, T.uint8))


def integer_limit_kernel():
  @T.template
  def kernel(A: T.Tensor((16,), dtype=T.float32), C: T.Tensor((16,), dtype=T.float32, access="output"),
             Reference: T.Tensor((16,), dtype=T.float32, access="output"), limit: T.int64):
    T.store(Reference, T.min(T.load(A), T.cast(limit, T.uint8)))
    with T.sme.region():
      selected = T.sme.apply(select_integer_limit, T.sme.load(A), limit)
      T.sme.store(selected, C)

  return kernel


def test_sme_selection_integer_scalar_cast_uses_saturation():
  artifact = CPUBackend().lower(integer_limit_kernel().ir, (), target=matrix_test_target("SME"),
                                options={"_vector_state": VectorState(64, 64)})
  owner = artifact.source.split(".with_resources(", 1)[1]
  assert "vecops::convert<std::uint8_t>" in owner


@pytest.mark.skipif(platform.machine() != "aarch64", reason="requires native SME")
def test_native_selection_integer_scalar_cast_matches_public_saturation(tmp_path):
  compiled = T.compile(integer_limit_kernel(), compiler=make_compiler(
    jobs=2, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build"))
  a = np.linspace(-2, 400, 16, dtype=np.float32)
  out, expected = np.empty_like(a), np.empty_like(a)
  for limit in [-257, -1, 0, 255, 256, 4096, (1 << 63) - 1]:
    compiled.operator.native(a, out, expected, limit, **compiled._core.specialization_values)
    np.testing.assert_array_equal(out.view(np.uint32), expected.view(np.uint32))
