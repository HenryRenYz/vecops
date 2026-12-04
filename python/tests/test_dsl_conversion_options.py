# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Explicit conversion contracts on scalar, tile, vector and memory paths."""

import numpy as np
import pytest
import vecops.language as T
from dsl_test_utils import make_compiler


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
