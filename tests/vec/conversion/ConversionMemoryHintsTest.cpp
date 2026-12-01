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

TEST(VecConversionMemoryTest, AlignmentAndTemporalityAreSoftHints) {
  using Tag = vec::ScalableTag<int32_t>;
  if (!vec_test::has_power_of_two_memory_alignment(Tag{})) {
    GTEST_SKIP() << "mem::aligned contract is "
                 << vec_test::runtime_alignment(Tag{})
                 << " bytes (not a power of two); no satisfiable aligned "
                    "address for this geometry";
  }
  constexpr std::size_t capacity = 256;
  ASSERT_LT(static_cast<std::size_t>(vec::size(Tag{}) + 1), capacity);
  const std::size_t alignment = vec_test::runtime_alignment(Tag{});
  vec_test::AlignedBuffer<int16_t> input(capacity, alignment);
  vec_test::AlignedBuffer<int16_t> output(capacity, alignment);
  for (std::size_t lane = 0; lane < capacity; ++lane) {
    input[lane] = static_cast<int16_t>(lane * 3 + 1);
    output[lane] = int16_t{-77};
  }

  const auto aligned = vec::load_convert(
      Tag{}, input.data(), vec::mem::aligned, vec::mem::non_temporal);
  const auto unaligned = vec::load_convert(
      Tag{}, input.data() + 1, vec::mem::unaligned,
      vec::mem::non_temporal);
  auto mask = vec::mfalse(Tag{});
  for (vecops::nint_t lane = 0; lane < vec::size(Tag{}); ++lane)
    mask = vec::set(Tag{}, mask, lane, lane % 2 == 0);
  const auto filtered = vec::load_convert(
      Tag{}, input.data(), vec::mem::aligned, vec::mem::non_temporal,
      vec::opt::masked(mask), vec::opt::merge(int32_t{-9}));

  for (vecops::nint_t lane = 0; lane < vec::size(Tag{}); ++lane) {
    EXPECT_EQ(input[static_cast<std::size_t>(lane)],
              vec::get(Tag{}, aligned, lane));
    EXPECT_EQ(input[static_cast<std::size_t>(lane + 1)],
              vec::get(Tag{}, unaligned, lane));
    EXPECT_EQ(lane % 2 == 0 ? input[static_cast<std::size_t>(lane)] : -9,
              vec::get(Tag{}, filtered, lane));
  }

  vec::store_convert(
      Tag{}, output.data(), aligned, vec::mem::aligned,
      vec::mem::non_temporal);
  for (vecops::nint_t lane = 0; lane < vec::size(Tag{}); ++lane)
    EXPECT_EQ(input[static_cast<std::size_t>(lane)],
              output[static_cast<std::size_t>(lane)]);

  std::fill(output.begin(), output.end(), int16_t{-77});
  vec::store_convert(
      Tag{}, output.data(), filtered, vec::mem::aligned,
      vec::mem::non_temporal, vec::opt::masked(mask));
  for (vecops::nint_t lane = 0; lane < vec::size(Tag{}); ++lane) {
    const int16_t expected = lane % 2 == 0
        ? input[static_cast<std::size_t>(lane)]
        : int16_t{-77};
    EXPECT_EQ(expected, output[static_cast<std::size_t>(lane)]);
  }
}

TEST(VecConversionMemoryTest, IdentityForwardsOrdinaryMemoryOptions) {
  using Tag = vec::ScalableTag<int32_t>;
  using IndexTag = vec::Rebind<int32_t, Tag>;
  if (!vec_test::has_power_of_two_memory_alignment(Tag{})) {
    GTEST_SKIP() << "mem::aligned contract is "
                 << vec_test::runtime_alignment(Tag{})
                 << " bytes (not a power of two); no satisfiable aligned "
                    "address for this geometry";
  }
  constexpr std::size_t capacity = 4096;
  const std::size_t alignment = vec_test::runtime_alignment(Tag{});
  vec_test::AlignedBuffer<int32_t> input(capacity, alignment);
  vec_test::AlignedBuffer<int32_t> output(capacity, alignment);
  vec_test::AlignedBuffer<int32_t> index_values(capacity, alignment);
  ASSERT_LE(static_cast<std::size_t>(vec::size(Tag{}) * 3), capacity);
  for (std::size_t i = 0; i < capacity; ++i)
    input[i] = static_cast<int32_t>(i * 7 + 3);
  for (vecops::nint_t lane = 0; lane < vec::size(Tag{}); ++lane)
    index_values[static_cast<std::size_t>(lane)] =
        static_cast<int32_t>(lane * 2 + 1);

  const auto active = std::max<vecops::nint_t>(0, vec::size(Tag{}) - 2);
  const auto tail = vec::load_convert(
      Tag{}, input.data(), vec::cvt::ordered, vec::cvt::saturate,
      vec::mem::aligned, vec::mem::non_temporal,
      vec::opt::first(active), vec::opt::merge(int32_t{-17}));
  for (vecops::nint_t lane = 0; lane < vec::size(Tag{}); ++lane) {
    EXPECT_EQ(
        lane < active ? input[static_cast<std::size_t>(lane)] : -17,
        vec::get(Tag{}, tail, lane));
  }

  std::fill(output.begin(), output.end(), -1);
  vec::store_convert(
      Tag{}, output.data(), tail, vec::cvt::ordered, vec::cvt::saturate,
      vec::mem::split, vec::mem::aligned, vec::mem::non_temporal,
      vec::opt::first(active));
  for (vecops::nint_t lane = 0; lane < vec::size(Tag{}); ++lane) {
    EXPECT_EQ(
        lane < active ? input[static_cast<std::size_t>(lane)] : -1,
        output[static_cast<std::size_t>(lane)]);
  }

  const auto indices = vec::load(IndexTag{}, index_values.data());
  auto mask = vec::mfalse(Tag{});
  for (vecops::nint_t lane = 0; lane < vec::size(Tag{}); ++lane)
    mask = vec::set(Tag{}, mask, lane, lane % 2 == 0);
  const auto gathered = vec::load_convert(
      Tag{}, input.data(), vec::cvt::unordered, vec::cvt::saturate,
      vec::mem::non_temporal, vec::opt::masked(mask),
      vec::indexed(indices));
  for (vecops::nint_t lane = 0; lane < vec::size(Tag{}); ++lane) {
    const auto expected = lane % 2 == 0
        ? input[static_cast<std::size_t>(lane * 2 + 1)] : int32_t{};
    EXPECT_EQ(expected, vec::get(Tag{}, gathered, lane));
  }

  std::fill(output.begin(), output.end(), -1);
  vec::store_convert(
      Tag{}, output.data(), gathered, vec::cvt::unordered,
      vec::cvt::saturate, vec::mem::packed, vec::mem::non_temporal,
      vec::opt::masked(mask), vec::indexed(indices));
  for (vecops::nint_t lane = 0; lane < vec::size(Tag{}); ++lane) {
    const auto index = static_cast<std::size_t>(lane * 2 + 1);
    EXPECT_EQ(lane % 2 == 0 ? input[index] : -1, output[index]);
  }
}

} // namespace
