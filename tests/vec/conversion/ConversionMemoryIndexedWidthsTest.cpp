// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <typeinfo>
#include <vector>

#include "ConversionMemoryInputs.h"
#include "vecops/vec/ConversionMemory.h"
#include "vecops/util/ScalarConvert.h"
#include "vec/support/Shapes.h"
#include "vec/support/TestPlatform.h"

namespace vec = vecops::vec;

namespace {

template <vec::Element From, vec::Element To>
void verify_indexed_load_convert_pair() {
  using Tag = vec::ScalableTag<To>;
  using I32Tag = vec::Rebind<int32_t, Tag>;
  using I64Tag = vec::Rebind<int64_t, Tag>;
  constexpr std::size_t capacity = 1024;
  std::array<From, capacity> input{};
  std::array<int32_t, capacity> i32_values{};
  std::array<int64_t, capacity> i64_values{};
  for (std::size_t i = 0; i < capacity; ++i)
    input[i] = vec_test::conversion_memory::memory_conversion_input<From, To>(static_cast<vecops::nint_t>(i));
  for (vecops::nint_t lane = 0; lane < vec::size(Tag{}); ++lane) {
    const auto index = lane * 3 + 1;
    i32_values[static_cast<std::size_t>(lane)] = static_cast<int32_t>(index);
    i64_values[static_cast<std::size_t>(lane)] = static_cast<int64_t>(index);
  }
  const auto i32 = vec::load(I32Tag{}, i32_values.data());
  const auto i64 = vec::load(I64Tag{}, i64_values.data());
  const auto by_i32 = vec::load_convert(Tag{}, input.data(), vec::indexed(i32));
  const auto by_i64 = vec::load_convert(Tag{}, input.data(), vec::indexed(i64));
  for (vecops::nint_t lane = 0; lane < vec::size(Tag{}); ++lane) {
    const auto expected = ::vecops::convert<To>(
        input[static_cast<std::size_t>(i32_values[lane])]);
    EXPECT_TRUE(vec_test::values_identical(
        expected, vec::get(Tag{}, by_i32, lane)));
    EXPECT_TRUE(vec_test::values_identical(
        expected, vec::get(Tag{}, by_i64, lane)));
  }
}

template <vec::Element From, vec::Element To>
void verify_indexed_store_convert_pair() {
  SCOPED_TRACE(::testing::Message()
               << "From=" << typeid(From).name()
               << ", To=" << typeid(To).name());
  using Tag = vec::ScalableTag<From>;
  using I32Tag = vec::Rebind<int32_t, Tag>;
  using I64Tag = vec::Rebind<int64_t, Tag>;
  constexpr std::size_t capacity = 1024;
  std::array<From, capacity> input{};
  std::array<To, capacity> output32{};
  std::array<To, capacity> output64{};
  std::array<int32_t, capacity> i32_values{};
  std::array<int64_t, capacity> i64_values{};
  for (vecops::nint_t lane = 0; lane < vec::size(Tag{}); ++lane) {
    input[static_cast<std::size_t>(lane)] =
        vec_test::conversion_memory::memory_conversion_input<From, To>(lane);
    const auto index = lane * 3 + 1;
    i32_values[static_cast<std::size_t>(lane)] = static_cast<int32_t>(index);
    i64_values[static_cast<std::size_t>(lane)] = static_cast<int64_t>(index);
  }
  const auto value = vec::load(Tag{}, input.data());
  const auto i32 = vec::load(I32Tag{}, i32_values.data());
  const auto i64 = vec::load(I64Tag{}, i64_values.data());
  vec::store_convert(Tag{}, output32.data(), value, vec::indexed(i32));
  vec::store_convert(Tag{}, output64.data(), value, vec::indexed(i64));
  for (vecops::nint_t lane = 0; lane < vec::size(Tag{}); ++lane) {
    const auto expected = ::vecops::convert<To>(
        input[static_cast<std::size_t>(lane)]);
    EXPECT_TRUE(vec_test::values_identical(
        expected, output32[static_cast<std::size_t>(i32_values[lane])]));
    EXPECT_TRUE(vec_test::values_identical(
        expected, output64[static_cast<std::size_t>(i64_values[lane])]))
        << "lane=" << lane;
  }
}

TEST(VecConversionMemoryTest, IndexedSubwordConversionsCoverWidthPairs) {
  verify_indexed_load_convert_pair<int8_t, int16_t>();
  verify_indexed_load_convert_pair<int8_t, uint16_t>();
  verify_indexed_load_convert_pair<int8_t, int32_t>();
  verify_indexed_load_convert_pair<int8_t, uint32_t>();
  verify_indexed_load_convert_pair<int8_t, int64_t>();
  verify_indexed_load_convert_pair<int8_t, uint64_t>();
  verify_indexed_load_convert_pair<uint8_t, int16_t>();
  verify_indexed_load_convert_pair<uint8_t, uint16_t>();
  verify_indexed_load_convert_pair<uint8_t, int32_t>();
  verify_indexed_load_convert_pair<uint8_t, uint32_t>();
  verify_indexed_load_convert_pair<uint8_t, int64_t>();
  verify_indexed_load_convert_pair<uint8_t, uint64_t>();
  verify_indexed_load_convert_pair<int16_t, int32_t>();
  verify_indexed_load_convert_pair<int16_t, uint32_t>();
  verify_indexed_load_convert_pair<int16_t, int64_t>();
  verify_indexed_load_convert_pair<int16_t, uint64_t>();
  verify_indexed_load_convert_pair<uint16_t, int32_t>();
  verify_indexed_load_convert_pair<uint16_t, uint32_t>();
  verify_indexed_load_convert_pair<uint16_t, int64_t>();
  verify_indexed_load_convert_pair<uint16_t, uint64_t>();
  verify_indexed_load_convert_pair<vecops::float16_t, float>();
  verify_indexed_load_convert_pair<vecops::bfloat16_t, float>();

  verify_indexed_store_convert_pair<int16_t, int8_t>();
  verify_indexed_store_convert_pair<int16_t, uint8_t>();
  verify_indexed_store_convert_pair<uint16_t, int8_t>();
  verify_indexed_store_convert_pair<uint16_t, uint8_t>();
  verify_indexed_store_convert_pair<int32_t, int8_t>();
  verify_indexed_store_convert_pair<int32_t, uint8_t>();
  verify_indexed_store_convert_pair<int32_t, int16_t>();
  verify_indexed_store_convert_pair<int32_t, uint16_t>();
  verify_indexed_store_convert_pair<uint32_t, int8_t>();
  verify_indexed_store_convert_pair<uint32_t, uint8_t>();
  verify_indexed_store_convert_pair<uint32_t, int16_t>();
  verify_indexed_store_convert_pair<uint32_t, uint16_t>();
  verify_indexed_store_convert_pair<int64_t, int8_t>();
  verify_indexed_store_convert_pair<int64_t, uint8_t>();
  verify_indexed_store_convert_pair<int64_t, int16_t>();
  verify_indexed_store_convert_pair<int64_t, uint16_t>();
  verify_indexed_store_convert_pair<uint64_t, int8_t>();
  verify_indexed_store_convert_pair<uint64_t, uint8_t>();
  verify_indexed_store_convert_pair<uint64_t, int16_t>();
  verify_indexed_store_convert_pair<uint64_t, uint16_t>();
  verify_indexed_store_convert_pair<float, vecops::float16_t>();
  verify_indexed_store_convert_pair<float, vecops::bfloat16_t>();
}

} // namespace
