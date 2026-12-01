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

TEST(VecConversionMemoryTest, WideOrderedF32ToBf16StorePreservesLaneOrder) {
  using FromTag = vec::ScalableTag<float, 2>;
  const auto lanes = vec::size(FromTag{});
  std::vector<float> input(static_cast<std::size_t>(lanes));
  std::vector<vecops::bfloat16_t> output(static_cast<std::size_t>(lanes));
  for (vecops::nint_t lane = 0; lane < lanes; ++lane)
    input[static_cast<std::size_t>(lane)] =
        static_cast<float>(lane) + static_cast<float>(lane % 7) / 8.0F;

  const auto value = vec::load(FromTag{}, input.data());
  vec::store_convert(FromTag{}, output.data(), value);

  for (vecops::nint_t lane = 0; lane < lanes; ++lane) {
    EXPECT_TRUE(vec_test::values_identical(
        vecops::convert<vecops::bfloat16_t>(
            input[static_cast<std::size_t>(lane)]),
        output[static_cast<std::size_t>(lane)]))
        << "lane=" << lane;
  }
}

TEST(VecConversionMemoryTest, WideOrderedIntegerNarrowStorePreservesLaneOrder) {
  using FromTag = vec::ScalableTag<int32_t, 1>;
  const auto lanes = vec::size(FromTag{});
  std::vector<int32_t> input(static_cast<std::size_t>(lanes));
  std::vector<int16_t> output(static_cast<std::size_t>(lanes));
  for (vecops::nint_t lane = 0; lane < lanes; ++lane) {
    input[static_cast<std::size_t>(lane)] =
        lane % 5 == 0 ? 100000 :
        lane % 5 == 1 ? -100000 : static_cast<int32_t>(lane * 37 - 400);
  }

  const auto value = vec::load(FromTag{}, input.data());
  vec::store_convert(FromTag{}, output.data(), value);

  for (vecops::nint_t lane = 0; lane < lanes; ++lane) {
    EXPECT_EQ(
        ::vecops::convert<int16_t>(input[static_cast<std::size_t>(lane)]),
        output[static_cast<std::size_t>(lane)])
        << "lane=" << lane;
  }
}

#if !defined(CPU_CAPABILITY_SVE) || defined(HAS_FIXED_SVE_BITS)
TEST(VecConversionMemoryTest, OrderedSaturatingLoadPopulationAndStoreFilter) {
  using ToTag = vec::FixedTag<int16_t, 8>;
  const std::array<int32_t, 8> input{
      -100000, -31, 0, 17, 32767, 32768, 90000, -32769};
  const auto mask = [] {
    auto result = vec::mfalse(ToTag{});
    for (vecops::nint_t lane = 0; lane < vec::size(ToTag{}); ++lane)
      result = vec::set(ToTag{}, result, lane, lane % 3 != 1);
    return result;
  }();
  auto fallback = vec::fill(ToTag{}, int16_t{73});
  fallback = vec::set(ToTag{}, fallback, 6, int16_t{91});

  const auto zero = vec::load_convert(
      ToTag{}, input.data(), vec::opt::masked(mask), vec::opt::zero);
  const auto scalar = vec::load_convert(
      ToTag{}, input.data(), vec::opt::first(5),
      vec::opt::merge(int16_t{-9}));
#if defined(CPU_CAPABILITY_SVE)
  const auto merged = vec::load_convert(
      ToTag{}, input.data(), vec::opt::merge(fallback),
      vec::opt::masked(mask), vec::mem::non_temporal);
#else
  const auto merged = vec::load_convert(
      ToTag{}, input.data(), vec::opt::merge(fallback),
      vec::opt::masked(mask));
#endif

  for (vecops::nint_t lane = 0; lane < 8; ++lane) {
    const int16_t converted = ::vecops::convert<int16_t>(
        input[static_cast<std::size_t>(lane)]);
    EXPECT_EQ(lane % 3 != 1 ? converted : int16_t{},
              vec::get(ToTag{}, zero, lane));
    EXPECT_EQ(lane < 5 ? converted : int16_t{-9},
              vec::get(ToTag{}, scalar, lane));
    EXPECT_EQ(lane % 3 != 1 ? converted : vec::get(ToTag{}, fallback, lane),
              vec::get(ToTag{}, merged, lane));
  }

  std::array<int32_t, 8> round_trip{};
  round_trip.fill(1234567);
  vec::store_convert(
      ToTag{}, round_trip.data(), merged, vec::opt::masked(mask));
  for (vecops::nint_t lane = 0; lane < 8; ++lane) {
    const int32_t expected = lane % 3 != 1
        ? static_cast<int32_t>(vec::get(ToTag{}, merged, lane)) : 1234567;
    EXPECT_EQ(expected, round_trip[static_cast<std::size_t>(lane)]);
  }
}

TEST(VecConversionMemoryTest, WrapAndSplitStorePreserveLogicalOrder) {
  using FromTag = vec::FixedTag<int32_t, 8>;
  using ToTag = vec::Rebind<int8_t, FromTag>;
  const std::array<int32_t, 8> input{
      0x123, -1, 0x7f, 0x80, -129, 511, -512, 42};
  const auto source = vec::load(FromTag{}, input.data());
  std::array<int8_t, 8> wrapped{};
  std::array<int8_t, 8> split{};
  vec::store_convert(
      FromTag{}, wrapped.data(), source, vec::cvt::wrap);
  vec::store_convert(
      FromTag{}, split.data(), source, vec::mem::split);
  for (vecops::nint_t lane = 0; lane < 8; ++lane) {
    EXPECT_EQ(::vecops::wrap_convert<int8_t>(
                  input[static_cast<std::size_t>(lane)]),
              wrapped[static_cast<std::size_t>(lane)]);
    EXPECT_EQ(::vecops::convert<int8_t>(
                  input[static_cast<std::size_t>(lane)]),
              split[static_cast<std::size_t>(lane)]);
  }

  const auto loaded = vec::load_convert(
      ToTag{}, input.data(), vec::cvt::wrap);
  for (vecops::nint_t lane = 0; lane < 8; ++lane)
    EXPECT_EQ(wrapped[static_cast<std::size_t>(lane)],
              vec::get(ToTag{}, loaded, lane));
}

TEST(VecConversionMemoryTest, UnorderedUsesMemorySideMaskAndRoundTrips) {
  using NarrowTag = vec::FixedTag<vecops::float16_t, 8>;
  using WideTag = vec::Rebind<float, NarrowTag>;
  std::array<vecops::float16_t, 8> input{};
  std::array<vecops::float16_t, 8> output{};
  for (vecops::nint_t lane = 0; lane < 8; ++lane) {
    input[static_cast<std::size_t>(lane)] =
        vecops::float16_t(static_cast<float>(lane) - 3.0F);
    output[static_cast<std::size_t>(lane)] = vecops::float16_t(-91.0F);
  }
  const auto mask = vec::mwhilelt(NarrowTag{}, 0, 5);
  const auto value = vec::load_convert(
      WideTag{}, input.data(), vec::cvt::unordered,
      vec::opt::masked(mask));
  vec::store_convert(
      WideTag{}, output.data(), value, vec::cvt::unordered,
      vec::opt::masked(mask));
  for (vecops::nint_t lane = 0; lane < 8; ++lane) {
    const auto expected = lane < 5
        ? input[static_cast<std::size_t>(lane)] : vecops::float16_t(-91.0F);
    EXPECT_TRUE(vec_test::values_identical(
        expected, output[static_cast<std::size_t>(lane)]));
  }
}

#endif

} // namespace
