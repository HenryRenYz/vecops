# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Explicit conversion contracts on scalar, tile, vector and memory paths."""

import numpy as np
import pytest
import vecops.language as T
from dsl_test_utils import make_compiler
from vecops._arm_vector_state import get_vector_state


@T.template
def wrapped_memory(
  source: T.Tensor((35,), dtype=T.int32),
  destination: T.Tensor((35,), dtype=T.uint8, access="output"),
):
  value = T.load(source)
  narrowed = T.load(source, dtype=T.uint8, mask=value < 0, other=7, overflow="wrap")
  T.store(destination, T.cast(narrowed, T.int32) + 258, overflow="wrap")


@T.template
def phase_conversion(
  source: T.Tensor((130,), dtype=T.int32),
  widened: T.Tensor((65,), dtype=T.int64, access="output"),
  narrowed: T.Tensor((520,), dtype=T.int8, access="output"),
):
  value = T.load(source)
  T.store(widened, T.cast(value, T.int64, lane=1))
  T.store(narrowed, T.cast(value, T.int8, lane=0, overflow="wrap"))


@T.template
def preferred_memory(
  source: T.Tensor((257,), dtype=T.float32),
  destination: T.Tensor((257,), dtype=T.float16, access="output"),
):
  value = T.load(source, alignment="aligned", temporality="non_temporal")
  T.store(destination, value, alignment="aligned", packing="split")


@T.template
def checked_conversion(
  source: T.Tensor((19,), dtype=T.float32),
  destination: T.Tensor((19,), dtype=T.uint8, access="output"),
):
  T.store(destination, T.cast(T.load(source), T.uint8, fits_destination=True))


@T.template
def streaming_store(
  source: T.Tensor((257,), dtype=T.int32),
  intermediate: T.Tensor((257,), dtype=T.int32, access="inout"),
  destination: T.Tensor((257,), dtype=T.int32, access="output"),
):
  T.copy(source, intermediate, temporality="non_temporal")
  T.copy(intermediate, destination)


@pytest.mark.parametrize("target", ("AVX512", "SVE"))
def test_explicit_conversion_codegen(target):
  wrapped = T.lower(wrapped_memory, target=target).artifact.source
  assert "vecops::vec::cvt::wrap" in wrapped
  lane = T.lower(phase_conversion, target=target).artifact.source
  assert "vecops::vec::cvt::lane<0>" in lane
  assert "vecops::vec::cvt::lane<1>" in lane
  preferred = T.lower(preferred_memory, target=target).artifact.source
  assert "vecops::vec::mem::aligned" in preferred
  assert "vecops::vec::mem::non_temporal" in preferred
  assert "vecops::vec::mem::split" in preferred
  stream = T.lower(streaming_store, target=target).artifact.source
  assert "vecops::vec::mem::non_temporal" in stream
  assert "std::atomic_thread_fence" in stream
  checked = T.lower(checked_conversion, target=target).artifact.source
  assert "vecops::vec::opt::assume(vecops::vec::cvt::fits_destination)" in checked
  assert "vecops::vec::opt::masked(dsl_c_convert_active_" in checked


def test_wrapping_mask_and_lane_tails(tmp_path):
  compiler = make_compiler(jobs=2, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build")
  wrapped = T.compile(wrapped_memory, compiler=compiler)
  lanes = T.compile(phase_conversion, compiler=compiler)
  source = np.arange(130, dtype=np.int32) * 255 - 2930
  output = np.full(37, 0x5B, dtype=np.uint8)
  wrapped(source[:35], output[1:-1])
  expected = ((np.where(source[:35] < 0, source[:35] & 255, 7) + 258) & 255).astype(np.uint8)
  np.testing.assert_array_equal(output[1:-1], expected)
  np.testing.assert_array_equal(output[[0, -1]], [0x5B, 0x5B])
  wide = np.empty(65, dtype=np.int64)
  narrow = np.full(522, -99, dtype=np.int8)
  lanes(source, wide, narrow[1:-1])
  np.testing.assert_equal(wide, source[1::2])
  np.testing.assert_equal(narrow[1:-1:4], source.astype(np.int8))
  logical = narrow[1:-1].reshape(130, 4)
  np.testing.assert_equal(logical[:, 1:], np.zeros((130, 3), dtype=np.int8))
  np.testing.assert_equal(narrow[[0, -1]], [-99, -99])


def test_aligned_preference_with_unaligned_pointer_and_tail(tmp_path):
  compiler = make_compiler(jobs=2, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build")
  kernel = T.compile(preferred_memory, compiler=compiler)
  raw = np.arange(280, dtype=np.float32) / 8
  start = (-raw.ctypes.data // raw.itemsize) % 16
  for offset in (start, start + 1):
    output = np.full(259, -99, dtype=np.float16)
    source = raw[offset:offset + 257]
    kernel(source, output[1:-1])
    np.testing.assert_equal(output[1:-1], source.astype(np.float16))
    np.testing.assert_equal(output[[0, -1]], [-99, -99])


def test_stream_store_precedes_consumer_load(tmp_path):
  compiler = make_compiler(jobs=2, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build")
  source = np.arange(257, dtype=np.int32)
  intermediate = np.full(321, -99, dtype=np.int32)
  start = (-intermediate.ctypes.data // intermediate.itemsize) % 64
  window = intermediate[start:start + 257]
  output = np.empty_like(source)
  T.compile(streaming_store, compiler=compiler)(source, window, output)
  np.testing.assert_equal(output, source)
  np.testing.assert_equal(window, source)
  assert np.all(intermediate[:start] == -99)
  assert np.all(intermediate[start + 257:] == -99)


def test_indexed_wrap_keeps_bounds_and_ordered_collisions(tmp_path):
  @T.template
  def kernel(
    source: T.Tensor((10,), dtype=T.int32),
    indexes: T.Tensor((5,), dtype=T.int64),
    destination: T.Tensor((5,), dtype=T.uint8, access="inout"),
  ):
    indexes_ = T.load(indexes)
    gathered = T.gather(source, indexes_, dtype=T.uint8, mask=indexes_ >= 0, other=123, overflow="wrap")
    targets = T.cast(T.arange(5) // 2, T.int64)
    T.scatter(destination, targets, T.cast(gathered, T.int32) + 260, overflow="wrap")

  compiler = make_compiler(jobs=2, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build")
  source = np.arange(10, dtype=np.int32) * 413 - 1500
  indexes = np.asarray([0, 4, -7, 9, -1], dtype=np.int64)
  result = np.full(5, 211, dtype=np.uint8)
  T.compile(kernel, compiler=compiler).operator.native(source, indexes, result)
  expected = np.array([(source[4] + 260) & 255, (source[9] + 260) & 255, 127, 211, 211], dtype=np.uint8)
  np.testing.assert_equal(result, expected)


def test_lane_phase_diagnoses_incomplete_static_groups():
  @T.template
  def kernel(
    source: T.Tensor((7,), dtype=T.int32),
    destination: T.Tensor((3,), dtype=T.int64, access="output"),
  ):
    T.store(destination, T.cast(T.load(source), T.int64, lane=1))

  with pytest.raises((TypeError, ValueError), match="complete input groups"):
    T.lower(kernel, target="AVX512")


def test_unordered_conversion_uses_native_fixed_cardinality():
  @T.template
  def kernel(
    source: T.Tensor((3,), dtype=T.int32),
    destination: T.Tensor((3,), dtype=T.uint8, access="output"),
  ):
    value = T.load(source, vector=T.Vector(T.int32, N=3))
    T.store(destination, T.cast(value, T.uint8, order="unordered"))

  with pytest.raises((TypeError, ValueError), match="power-of-two lane count"):
    T.lower(kernel, target="SVE")


def test_explicit_mask_lane_geometry(tmp_path):
  @T.template
  def kernel(
    source: T.Tensor((19,), dtype=T.int32),
    selected: T.Tensor((13,), dtype=T.int8, access="output"),
  ):
    predicate = T.as_mask(T.load(source) > 10, T.Vector(T.float32, N=13))
    T.store(selected, T.where(predicate, 7, -3))

  compiler = make_compiler(jobs=2, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build")
  compiled = T.compile(kernel, compiler=compiler)
  source = np.arange(19, dtype=np.int32)
  result = np.empty(13, dtype=np.int8)
  for execute in (compiled.interpret, compiled):
    execute(source, result)
    np.testing.assert_equal(result, np.where(source[:13] > 10, 7, -3))


def test_reference_and_native_preserve_numeric_conversion_policy(tmp_path):
  @T.template
  def kernel(
    integers: T.Tensor((7,), dtype=T.int32),
    floating: T.Tensor((7,), dtype=T.float64),
    saturated: T.Tensor((7,), dtype=T.int8, access="output"),
    wrapped: T.Tensor((7,), dtype=T.int8, access="output"),
    converted: T.Tensor((7,), dtype=T.uint64, access="output"),
  ):
    value = T.load(integers)
    T.store(saturated, T.cast(value, T.int8))
    T.store(wrapped, T.cast(value, T.int8, overflow="wrap"))
    T.store(converted, T.load(floating, dtype=T.uint64))

  compiler = make_compiler(jobs=2, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build")
  compiled = T.compile(kernel, compiler=compiler)
  ints = np.asarray([-130, -129, -128, -1, 0, 128, 129], dtype=np.int32)
  floats = np.asarray([-np.inf, np.nan, -3.0, -0.5, 2**63, 2**64, np.inf], dtype=np.float64)
  for execute in (compiled.interpret, compiled):
    outputs = np.empty(7, dtype=np.int8), np.empty(7, dtype=np.int8), np.empty(7, dtype=np.uint64)
    execute(ints, floats, *outputs)
    np.testing.assert_equal(outputs[0], ints.clip(-128, 127).astype(np.int8))
    np.testing.assert_equal(outputs[1], ints.astype(np.int8))
    np.testing.assert_equal(outputs[2], np.asarray([0, 0, 0, 0, 2**63, 2**64 - 1, 2**64 - 1], dtype=np.uint64))


@T.template
def masked_fits_conversion(
  source: T.Tensor((37,), dtype=T.float32),
  active: T.Tensor((37,), dtype=T.bool_),
  inactive: T.Tensor((37,), dtype=T.uint8),
  destination: T.Tensor((37,), dtype=T.uint8, access="output"),
  head: T.Tensor((37,), dtype=T.uint8, access="output"),
  scalar: T.Tensor((1,), dtype=T.uint8, access="output"),
):
  value = T.load(source)
  T.store(destination, T.cast(value, T.uint8, fits_destination=True, mask=T.load(active), other=T.load(inactive)))
  T.store(head, T.cast(value, T.uint8, fits_destination=True, first=0, zero=True))
  T.store(scalar[0], T.cast(
    T.load(source[0]), T.uint8, fits_destination=True, mask=T.load(active[0]), other=T.load(inactive[0]),
  ))


@T.template
def lane_with_vector_merge(
  source: T.Tensor((31,), dtype=T.int16),
  inactive: T.Tensor((62,), dtype=T.int8),
  destination: T.Tensor((62,), dtype=T.int8, access="output"),
  sampled: T.Tensor((2,), dtype=T.int8, access="output"),
):
  narrowed = T.cast(T.load(source), T.int8, lane=1, other=T.load(inactive), overflow="wrap")
  T.store(destination, narrowed)
  T.store(sampled[0], T.element_at(narrowed, 60))
  T.store(sampled[1], T.element_at(narrowed, 61))


@T.template
def composed_masked_cast(
  source: T.Tensor((37,), dtype=T.int16),
  active: T.Tensor((37,), dtype=T.bool_),
  destination: T.Tensor((37,), dtype=T.int32, access="output"),
):
  narrowed = T.cast(T.load(source), T.uint8, overflow="wrap", mask=T.load(active), other=19)
  T.store(destination, T.cast(narrowed, T.int32) + 1)


@T.template
def masked_unordered_fixed_conversion(
  source: T.Tensor((8,), dtype=T.int16),
  active: T.Tensor((8,), dtype=T.bool_),
  inactive: T.Tensor((8,), dtype=T.uint8),
  destination: T.Tensor((8,), dtype=T.uint8, access="output"),
):
  value = T.load(source, vector=T.Vector(T.int16, N=8))
  T.store(destination, T.cast(
    value, T.uint8, order="unordered", overflow="wrap", mask=T.load(active), other=T.load(inactive),
  ))


_unordered_size = T.dynamic(lower=0)


@T.template
def unordered_scalable_round_trip(
  source: T.Tensor((_unordered_size,), dtype=T.int16),
  permuted: T.Tensor((_unordered_size,), dtype=T.uint8, access="output"),
  restored: T.Tensor((_unordered_size,), dtype=T.int16, access="output"),
):
  descriptor = T.Vector(T.int16, pow=1)
  lanes = T.lanes(descriptor)
  value = T.load(source, vector=descriptor)
  narrowed = T.cast(value, T.uint8, order="unordered", overflow="wrap")
  widened = T.cast(narrowed, T.int16, order="unordered")
  T.store(permuted[:lanes], narrowed)
  T.store(restored[:lanes], widened)


@T.template
def unordered_scalable_virtual_operands(destination: T.Tensor((256,), dtype=T.uint8, access="output")):
  descriptor = T.Vector(T.int16, pow=1)
  lanes = T.lanes(descriptor)
  logical = T.arange(lanes)
  value = T.as_vector(logical, descriptor)
  converted = T.cast(value, T.uint8, order="unordered", mask=logical < lanes - 1, other=0)
  T.store(destination[:lanes], converted)


@pytest.mark.parametrize("target", ("AVX512", "SVE"))
def test_conversion_population_codegen(target):
  masked = T.lower(masked_fits_conversion, target=target).artifact.source
  assert "vecops::vec::opt::assume(vecops::vec::cvt::fits_destination)" in masked
  assert "vecops::vec::opt::masked(dsl_c_convert_active_" in masked
  phases = T.lower(lane_with_vector_merge, target=target).artifact.source
  assert "vecops::vec::cvt::lane<1>, vecops::vec::cvt::wrap, vecops::vec::opt::merge(dsl_c_convert_inactive_" in phases
  unordered = T.lower(masked_unordered_fixed_conversion, target=target).artifact.source
  assert "vecops::vec::cvt::unordered, vecops::vec::opt::masked(dsl_c_convert_active_" in unordered
  spilled = T.lower(
    masked_unordered_fixed_conversion, target=target, pass_options={"cpu_state_register_budget": 0},
  ).artifact.source
  assert spilled.count("vecops::vec::cvt::unordered, vecops::vec::opt::masked(dsl_c_convert_active_") == 1
  scalable = T.lower(unordered_scalable_round_trip, target=target).artifact.source
  assert scalable.count("vecops::vec::cvt::unordered") == 2
  assert "ScalableTag<std::int16_t, 1>" in scalable
  virtual = T.lower(unordered_scalable_virtual_operands, target=target).artifact.source
  assert virtual.count("vecops::vec::cvt::unordered") == 1
  assert "ScalableTag<std::int64_t, 3>" not in virtual


@pytest.fixture(scope="module")
def conversion_compiler(tmp_path_factory):
  root = tmp_path_factory.mktemp("conversion-options")
  return make_compiler(jobs=2, cache_dir=root / "cache", build_dir=root / "build", cflags=("-UNDEBUG",))


def test_masked_fits_checks_only_selected_lanes(conversion_compiler):
  kernel = T.compile(masked_fits_conversion, compiler=conversion_compiler)
  invalid = np.array([np.nan, -np.inf, np.inf, -300, 256, 1e38], dtype=np.float32)
  source = np.resize(invalid, 37)
  active = np.arange(source.size) % 3 == 2
  source[active] = np.arange(np.count_nonzero(active), dtype=np.float32) + 0.25
  inactive = np.arange(source.size, dtype=np.uint8) + 101
  expected = inactive.copy()
  expected[active] = source[active].astype(np.uint8)
  for execute in (kernel.interpret, kernel):
    output = np.empty(37, dtype=np.uint8)
    head = np.full(37, 255, dtype=np.uint8)
    scalar = np.empty(1, dtype=np.uint8)
    execute(source, active, inactive, output, head, scalar)
    np.testing.assert_equal(output, expected)
    np.testing.assert_equal(head, np.zeros(37, dtype=np.uint8))
    np.testing.assert_equal(scalar, inactive[:1])


def test_lane_merge_uses_output_coordinates(conversion_compiler):
  kernel = T.compile(lane_with_vector_merge, compiler=conversion_compiler)
  source = np.arange(31, dtype=np.int16) * 17 - 215
  inactive = np.arange(62, dtype=np.int8) * 2 - 19
  expected = inactive.copy()
  expected[1::2] = source.astype(np.int8)
  for execute in (kernel.interpret, kernel):
    output = np.empty(62, dtype=np.int8)
    sampled = np.empty(2, dtype=np.int8)
    execute(source, inactive, output, sampled)
    np.testing.assert_equal(output, expected)
    np.testing.assert_equal(sampled, expected[-2:])


def test_masked_cast_rebinds_the_predicate_to_the_destination(conversion_compiler):
  kernel = T.compile(composed_masked_cast, compiler=conversion_compiler)
  source = np.arange(37, dtype=np.int16) * 53 - 131
  active = np.arange(source.size) % 3 == 2
  destination = np.empty(37, dtype=np.int32)
  expected = np.where(active, source.astype(np.uint8), 19).astype(np.int32) + 1
  for execute in (kernel.interpret, kernel):
    execute(source, active, destination)
    np.testing.assert_equal(destination, expected)


@pytest.mark.parametrize("register_budget", (0, 12))
def test_unordered_fixed_conversion_accepts_destination_mask(conversion_compiler, register_budget):
  kernel = T.compile(
    masked_unordered_fixed_conversion, compiler=conversion_compiler,
    pass_options={"cpu_state_register_budget": register_budget},
  )
  source = np.arange(8, dtype=np.int16) * 53 - 131
  active = np.array([False, True, False, False, True, True, False, True])
  inactive = np.arange(8, dtype=np.uint8) + 88
  destination = np.empty(8, dtype=np.uint8)
  for execute in (kernel.interpret, kernel):
    execute(source, active, inactive, destination)
    np.testing.assert_equal(destination, np.where(active, source.astype(np.uint8), inactive))


@pytest.mark.parametrize("register_budget", (0, 12))
def test_unordered_scalable_conversion_round_trip(conversion_compiler, register_budget):
  kernel = T.compile(
    unordered_scalable_round_trip, compiler=conversion_compiler,
    pass_options={"cpu_state_register_budget": register_budget},
  )
  source = np.arange(256, dtype=np.int16) * 17 - 239
  permuted = np.zeros(256, dtype=np.uint8)
  restored = np.full(256, -1, dtype=np.int16)
  kernel(source, permuted, restored)
  lanes = np.count_nonzero(restored >= 0)
  assert 0 < lanes <= source.size
  expected = source[:lanes].astype(np.uint8)
  np.testing.assert_equal(restored[:lanes], expected.astype(np.int16))
  np.testing.assert_equal(restored[lanes:], -1)
  if get_vector_state().sve_bytes is not None and conversion_compiler.target.lower() not in {"scalar", "neon"}:
    # Two complete source words supply the two phases of a destination word.
    np.testing.assert_equal(permuted[:lanes:2], expected[:lanes // 2])
    np.testing.assert_equal(permuted[1:lanes:2], expected[lanes // 2:])
  else:
    np.testing.assert_equal(permuted[:lanes], expected)
  with pytest.raises((RuntimeError, ValueError), match="complete Vector"):
    kernel(source[:1], permuted[:1], restored[:1])


def test_unordered_scalable_accepts_virtual_wide_operands(conversion_compiler):
  kernel = T.compile(unordered_scalable_virtual_operands, compiler=conversion_compiler)
  destination = np.full(256, 255, dtype=np.uint8)
  kernel(destination)
  lanes = np.count_nonzero(destination != 255)
  assert 0 < lanes <= destination.size
  expected = np.arange(lanes, dtype=np.uint8)
  if get_vector_state().sve_bytes is not None and conversion_compiler.target.lower() not in {"scalar", "neon"}:
    expected = np.stack((expected[:lanes // 2], expected[lanes // 2:]), axis=-1).reshape(-1)
  expected[-1] = 0
  np.testing.assert_equal(destination[:lanes], expected)
