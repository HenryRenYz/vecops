// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <typeinfo>
#include <type_traits>
#include <vector>

#include "vecops/vec/Conversion.h"
#include "vecops/vec/ConversionMemory.h"
#include "vecops/vec/Memory.h"
#include "vecops/util/ScalarConvert.h"
#include "vec/support/Shapes.h"

namespace vec = vecops::vec;

namespace {

template <typename Narrow, typename Wide>
void verify_unordered_round_trip() {
#if defined(CPU_CAPABILITY_SVE) && !defined(HAS_FIXED_SVE_BITS)
  using NarrowTag = vec::ScalableTag<
      Narrow, vec_test::details::minimum_scalable_power<Narrow>>;
#else
  using NarrowTag = vec::FixedTag<Narrow, 8>;
#endif
  using WideTag = vec::Rebind<Wide, NarrowTag>;
  auto original = vec::zeros(NarrowTag{});
  for (vecops::nint_t lane = 0; lane < vec::size(NarrowTag{}); ++lane)
    original = vec::set(NarrowTag{}, original, lane,
                        static_cast<Narrow>((lane % 11) - 5));
  const auto wide = vec::convert(
      WideTag{}, NarrowTag{}, original, vec::cvt::unordered);
  const auto restored = vec::convert(
      NarrowTag{}, WideTag{}, wide, vec::cvt::unordered);
  for (vecops::nint_t lane = 0; lane < vec::size(NarrowTag{}); ++lane)
    EXPECT_TRUE(vec_test::values_identical(
        vec::get(NarrowTag{}, original, lane),
        vec::get(NarrowTag{}, restored, lane)));
}

TEST(VecConversionPolicyTest, UnorderedRoundTripCoversWidthRatiosAndFloats) {
  verify_unordered_round_trip<int8_t, int8_t>();
  verify_unordered_round_trip<int16_t, int32_t>();
  verify_unordered_round_trip<int8_t, int64_t>();
  verify_unordered_round_trip<vecops::float16_t, float>();
  verify_unordered_round_trip<vecops::float16_t, double>();
}

#if !defined(CPU_CAPABILITY_SVE) || defined(HAS_FIXED_SVE_BITS)
TEST(VecConversionPolicyTest, OrderedWrapKeepsLowBits) {
  using FromTag = vec::FixedTag<int16_t, 8>;
  using ToTag = vec::Rebind<int8_t, FromTag>;
  const std::array<int16_t, 8> input{
      0x123, -1, 0x7f, 0x80, -129, 511, -512, 42};
  const auto result = vec::convert(
      ToTag{}, FromTag{}, vec::load(FromTag{}, input.data()),
      vec::cvt::ordered, vec::cvt::wrap);
  for (vecops::nint_t lane = 0; lane < 8; ++lane)
    EXPECT_EQ(
        ::vecops::wrap_convert<int8_t>(input[static_cast<std::size_t>(lane)]),
        vec::get(ToTag{}, result, lane));
}

TEST(VecConversionPolicyTest, UnorderedRoundTripPreservesValues) {
  using NarrowTag = vec::FixedTag<int8_t, 8>;
  using WideTag = vec::Rebind<int32_t, NarrowTag>;
  const std::array<int8_t, 8> input{-7, -1, 0, 1, 2, 9, 17, 63};
  const auto original = vec::load(NarrowTag{}, input.data());
  const auto wide = vec::convert(
      WideTag{}, NarrowTag{}, original, vec::cvt::unordered);
  const auto restored = vec::convert(
      NarrowTag{}, WideTag{}, wide, vec::cvt::unordered);
  for (vecops::nint_t lane = 0; lane < 8; ++lane)
    EXPECT_EQ(input[static_cast<std::size_t>(lane)],
              vec::get(NarrowTag{}, restored, lane));
}

TEST(VecConversionPolicyTest, LaneWidenSelectsPhase) {
  using FromTag = vec::FixedTag<int8_t, 8>;
  using ToTag = vec::ViewAs<int16_t, FromTag>;
  const std::array<int8_t, 8> input{-8, 11, -6, 13, -4, 15, -2, 17};
  const auto source = vec::load(FromTag{}, input.data());
  const auto even = vec::convert(
      ToTag{}, FromTag{}, source, vec::cvt::lane<0>);
  const auto odd = vec::convert(
      ToTag{}, FromTag{}, source, vec::cvt::lane<1>);
  for (vecops::nint_t lane = 0; lane < 4; ++lane) {
    EXPECT_EQ(input[static_cast<std::size_t>(2 * lane)],
              vec::get(ToTag{}, even, lane));
    EXPECT_EQ(input[static_cast<std::size_t>(2 * lane + 1)],
              vec::get(ToTag{}, odd, lane));
  }
}

TEST(VecConversionPolicyTest, LaneNarrowHonorsPopulationOptions) {
  using FromTag = vec::FixedTag<int16_t, 4>;
  using ToTag = vec::ViewAs<int8_t, FromTag>;
  const std::array<int16_t, 4> input{-8, 13, -4, 17};
  const std::array<int8_t, 8> fallback{31, 32, 33, 34, 35, 36, 37, 38};
  const auto source = vec::load(FromTag{}, input.data());
  const auto fallback_vec = vec::load(ToTag{}, fallback.data());
  const auto zero = vec::convert(
      ToTag{}, FromTag{}, source, vec::cvt::lane<0>, vec::opt::zero);
  const auto scalar = vec::convert(
      ToTag{}, FromTag{}, source, vec::cvt::lane<1>, vec::opt::merge(int8_t{9}));
  const auto merged = vec::convert(
      ToTag{}, FromTag{}, source, vec::cvt::lane<0>,
      vec::opt::merge(fallback_vec));
  const auto wrapped = vec::convert(
      ToTag{}, FromTag{}, source, vec::cvt::lane<1>, vec::cvt::wrap,
      vec::opt::merge(int8_t{3}));
  for (vecops::nint_t lane = 0; lane < 4; ++lane) {
    EXPECT_EQ(static_cast<int8_t>(input[static_cast<std::size_t>(lane)]),
              vec::get(ToTag{}, zero, 2 * lane));
    EXPECT_EQ(int8_t{}, vec::get(ToTag{}, zero, 2 * lane + 1));
    EXPECT_EQ(int8_t{9}, vec::get(ToTag{}, scalar, 2 * lane));
    EXPECT_EQ(static_cast<int8_t>(input[static_cast<std::size_t>(lane)]),
              vec::get(ToTag{}, scalar, 2 * lane + 1));
    EXPECT_EQ(fallback[static_cast<std::size_t>(2 * lane + 1)],
              vec::get(ToTag{}, merged, 2 * lane + 1));
    EXPECT_EQ(int8_t{3}, vec::get(ToTag{}, wrapped, 2 * lane));
    EXPECT_EQ(
        ::vecops::wrap_convert<int8_t>(
            input[static_cast<std::size_t>(lane)]),
        vec::get(ToTag{}, wrapped, 2 * lane + 1));
  }
}

template <typename ToTag, typename FromTag, typename... Options>
concept ConvertsVector = requires(
    ToTag to, FromTag from, vec::Vec<FromTag> input,
    Options... options) {
  vec::convert(to, from, input, options...);
};

#if defined(CPU_CAPABILITY_SVE) && !defined(HAS_FIXED_SVE_BITS)
using FromTag = vec::ScalableTag<int32_t, -1>;
#else
using FromTag = vec::FixedTag<int32_t, 8>;
#endif
using ToTag = vec::Rebind<int16_t, FromTag>;
static_assert(ConvertsVector<ToTag, FromTag>);
static_assert(ConvertsVector<
              ToTag, FromTag, vec::cvt::Ordered, vec::cvt::Saturate>);
static_assert(ConvertsVector<ToTag, FromTag, vec::cvt::Unordered>);
static_assert(ConvertsVector<ToTag, FromTag, vec::cvt::Wrap>);
static_assert(!ConvertsVector<ToTag, FromTag, vec::cvt::Ordered, vec::opt::Zero>);
static_assert(!ConvertsVector<
              ToTag, FromTag, vec::cvt::Ordered, vec::cvt::Unordered>);
using LaneFromTag = vec::FixedTag<int16_t, 4>;
using LaneToTag = vec::ViewAs<int8_t, LaneFromTag>;
static_assert(ConvertsVector<
              LaneToTag, LaneFromTag, vec::cvt::Lane<0>, vec::cvt::Wrap,
              vec::opt::ScalarMerge<int8_t>>);
static_assert(!ConvertsVector<
              LaneToTag, LaneFromTag, vec::cvt::Lane<2>>);
using WidenFromTag = vec::FixedTag<int8_t, 8>;
using WidenToTag = vec::ViewAs<int16_t, WidenFromTag>;
static_assert(!ConvertsVector<
              WidenToTag, WidenFromTag, vec::cvt::Lane<0>, vec::opt::Zero>);
#endif

#if defined(CPU_CAPABILITY_SVE) && !defined(HAS_FIXED_SVE_BITS)
TEST(VecConversionPolicyTest, ScalablePolicies) {
  using NaturalFrom = vec::ScalableTag<int8_t, -1>;
  using NaturalTo = vec::Rebind<int16_t, NaturalFrom>;
  const auto original = vec::fill(NaturalFrom{}, int8_t{7});
  const auto wide = vec::convert(
      NaturalTo{}, NaturalFrom{}, original, vec::cvt::unordered);
  const auto restored = vec::convert(
      NaturalFrom{}, NaturalTo{}, wide, vec::cvt::unordered);
  for (vecops::nint_t lane = 0; lane < vec::size(NaturalFrom{}); ++lane)
    EXPECT_EQ(int8_t{7}, vec::get(NaturalFrom{}, restored, lane));

  using LaneFrom = vec::ScalableTag<int8_t>;
  using LaneTo = vec::ViewAs<int16_t, LaneFrom>;
  auto source = vec::zeros(LaneFrom{});
  for (vecops::nint_t lane = 0; lane < vec::size(LaneFrom{}); ++lane)
    source = vec::set(LaneFrom{}, source, lane, static_cast<int8_t>(lane + 1));
  const auto odd = vec::convert(
      LaneTo{}, LaneFrom{}, source, vec::cvt::lane<1>);
  for (vecops::nint_t lane = 0; lane < vec::size(LaneTo{}); ++lane)
    EXPECT_EQ(static_cast<int16_t>(2 * lane + 2),
              vec::get(LaneTo{}, odd, lane));
}
#endif

} // namespace
