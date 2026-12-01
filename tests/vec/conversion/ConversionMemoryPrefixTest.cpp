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

#include "vecops/vec/ConversionMemory.h"
#include "vecops/util/ScalarConvert.h"
#include "vec/support/Shapes.h"
#include "vec/support/TestPlatform.h"

namespace vec = vecops::vec;

namespace {

#if !defined(CPU_CAPABILITY_SVE) || defined(HAS_FIXED_SVE_BITS)
TEST(VecConversionMemoryTest, FirstCoversEveryBoundaryCount) {
  using Tag = vec::ScalableTag<int32_t>;
  using Memory = int16_t;
  constexpr std::size_t capacity = 4096;
  std::array<Memory, capacity> input{};
  std::array<Memory, capacity> output{};
  for (std::size_t lane = 0; lane < capacity; ++lane)
    input[lane] = static_cast<Memory>(lane * 3 + 1);
  const std::array<vecops::nint_t, 4> counts{
      0, 1, std::max<vecops::nint_t>(0, vec::size(Tag{}) - 1),
      vec::size(Tag{})};
  for (const auto count : counts) {
    const auto loaded = vec::load_convert(
        Tag{}, input.data(), vec::opt::first(count),
        vec::opt::merge(int32_t{-71}));
    for (vecops::nint_t lane = 0; lane < vec::size(Tag{}); ++lane)
      EXPECT_EQ(lane < count ? input[static_cast<std::size_t>(lane)] : -71,
                vec::get(Tag{}, loaded, lane));
    output.fill(Memory{-99});
    vec::store_convert(Tag{}, output.data(), loaded, vec::opt::first(count));
    for (vecops::nint_t lane = 0; lane < vec::size(Tag{}); ++lane) {
      const Memory expected = lane < count
          ? ::vecops::convert<Memory>(vec::get(Tag{}, loaded, lane))
          : Memory{-99};
      EXPECT_EQ(expected, output[static_cast<std::size_t>(lane)]);
    }
  }
}

TEST(VecConversionMemoryTest, FirstCountsFollowMwhileltSemantics) {
  using Tag = vec::ScalableTag<int32_t>;
  std::array<int16_t, 4096> storage{};
  for (vecops::nint_t lane = 0; lane < vec::size(Tag{}); ++lane)
    storage[static_cast<std::size_t>(lane)] =
        static_cast<int16_t>(lane + 11);
  const auto empty = vec::load_convert(
      Tag{}, storage.data(), vec::opt::first(-1));
  const auto full = vec::load_convert(
      Tag{}, storage.data(), vec::opt::first(vec::size(Tag{}) + 1));
  for (vecops::nint_t lane = 0; lane < vec::size(Tag{}); ++lane) {
    EXPECT_EQ(vec::get(Tag{}, empty, lane), 0);
    EXPECT_EQ(
        vec::get(Tag{}, full, lane),
        static_cast<int32_t>(storage[static_cast<std::size_t>(lane)]));
  }

  std::array<int16_t, 4096> output;
  output.fill(int16_t{-1});
  const auto value = vec::fill(Tag{}, int32_t{37});
  vec::store_convert(Tag{}, output.data(), value, vec::opt::first(-1));
  for (vecops::nint_t lane = 0; lane < vec::size(Tag{}); ++lane)
    EXPECT_EQ(output[static_cast<std::size_t>(lane)], int16_t{-1});
  vec::store_convert(
      Tag{}, output.data(), value,
      vec::opt::first(vec::size(Tag{}) + 1));
  for (vecops::nint_t lane = 0; lane < vec::size(Tag{}); ++lane)
    EXPECT_EQ(output[static_cast<std::size_t>(lane)], int16_t{37});
}

#endif

} // namespace
