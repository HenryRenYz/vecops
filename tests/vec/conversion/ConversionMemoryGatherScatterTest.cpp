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

TEST(VecConversionMemoryTest, IndexedAndStridedAddressingConvertsAndFilters) {
  using Tag = vec::ScalableTag<int32_t, -1>;
  using I32Tag = vec::Rebind<int32_t, Tag>;
  using I64Tag = vec::Rebind<int64_t, Tag>;
  constexpr std::size_t capacity = 4096;
  std::array<int8_t, capacity> input{};
  std::array<int8_t, capacity> output{};
  std::array<int32_t, capacity> index32_values{};
  std::array<int64_t, capacity> index64_values{};
  for (std::size_t i = 0; i < capacity; ++i)
    input[i] = static_cast<int8_t>((static_cast<int>(i) % 101) - 50);
  for (vecops::nint_t lane = 0; lane < vec::size(Tag{}); ++lane) {
    const auto index = lane * 5 + 3;
    index32_values[static_cast<std::size_t>(lane)] =
        static_cast<int32_t>(index);
    index64_values[static_cast<std::size_t>(lane)] =
        static_cast<int64_t>(index);
  }
  const auto indices32 = vec::load(I32Tag{}, index32_values.data());
  const auto indices64 = vec::load(I64Tag{}, index64_values.data());
  auto mask = vec::mfalse(Tag{});
  for (vecops::nint_t lane = 0; lane < vec::size(Tag{}); ++lane)
    mask = vec::set(Tag{}, mask, lane, lane % 2 == 0);

  const auto by_i32 = vec::load_convert(
      Tag{}, input.data(), vec::indexed(indices32));
  const auto by_i32_nt = vec::load_convert(
      Tag{}, input.data(), vec::indexed(indices32),
      vec::mem::non_temporal);
  const auto by_i64 = vec::load_convert(
      Tag{}, input.data(), vec::indexed(indices64));
  const auto by_stride = vec::load_convert(
      Tag{}, input.data(), vec::strided(5));
  const auto filtered = vec::load_convert(
      Tag{}, input.data(), vec::indexed(indices32),
      vec::opt::masked(mask), vec::opt::merge(int32_t{77}));
  for (vecops::nint_t lane = 0; lane < vec::size(Tag{}); ++lane) {
    const auto expected = static_cast<int32_t>(
        input[static_cast<std::size_t>(index32_values[lane])]);
    EXPECT_EQ(expected, vec::get(Tag{}, by_i32, lane));
    EXPECT_EQ(expected, vec::get(Tag{}, by_i32_nt, lane));
    EXPECT_EQ(expected, vec::get(Tag{}, by_i64, lane));
    EXPECT_EQ(static_cast<int32_t>(input[static_cast<std::size_t>(lane * 5)]),
              vec::get(Tag{}, by_stride, lane));
    EXPECT_EQ(lane % 2 == 0 ? expected : 77,
              vec::get(Tag{}, filtered, lane));
  }

  output.fill(int8_t{-99});
  vec::store_convert(
      Tag{}, output.data(), by_i32, vec::indexed(indices32),
      vec::opt::masked(mask));
  for (vecops::nint_t lane = 0; lane < vec::size(Tag{}); ++lane) {
    const auto expected = lane % 2 == 0
        ? static_cast<int8_t>(vec::get(Tag{}, by_i32, lane))
        : int8_t{-99};
    EXPECT_EQ(expected,
              output[static_cast<std::size_t>(index32_values[lane])]);
  }

  output.fill(int8_t{-99});
  vec::store_convert(
      Tag{}, output.data(), by_i32, vec::indexed(indices32),
      vec::mem::non_temporal, vec::opt::masked(mask));
  for (vecops::nint_t lane = 0; lane < vec::size(Tag{}); ++lane) {
    const auto expected = lane % 2 == 0
        ? static_cast<int8_t>(vec::get(Tag{}, by_i32, lane))
        : int8_t{-99};
    EXPECT_EQ(expected,
              output[static_cast<std::size_t>(index32_values[lane])]);
  }

  output.fill(int8_t{-99});
  vec::store_convert(
      Tag{}, output.data(), by_i32, vec::strided(5),
      vec::opt::masked(mask));
  for (vecops::nint_t lane = 0; lane < vec::size(Tag{}); ++lane) {
    const auto expected = lane % 2 == 0
        ? static_cast<int8_t>(vec::get(Tag{}, by_i32, lane))
        : int8_t{-99};
    EXPECT_EQ(expected, output[static_cast<std::size_t>(lane * 5)]);
  }
}

} // namespace
