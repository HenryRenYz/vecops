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
void verify_lane_widening() {
  static_assert(sizeof(Narrow) < sizeof(Wide));
  using FromTag = vec::ScalableTag<Narrow>;
  using ToTag = vec::ViewAs<Wide, FromTag>;
  constexpr vecops::nint_t ratio = sizeof(Wide) / sizeof(Narrow);
  auto source = vec::zeros(FromTag{});
  for (vecops::nint_t lane = 0; lane < vec::size(FromTag{}); ++lane)
    source = vec::set(FromTag{}, source, lane,
                      static_cast<Narrow>((lane % 13) - 6));
  const auto phase0 = vec::convert(
      ToTag{}, FromTag{}, source, vec::cvt::lane<0>);
  for (vecops::nint_t lane = 0; lane < vec::size(ToTag{}); ++lane)
    EXPECT_TRUE(vec_test::values_identical(
        ::vecops::convert<Wide>(vec::get(FromTag{}, source, ratio * lane)),
        vec::get(ToTag{}, phase0, lane)));
  if constexpr (ratio == 2) {
    const auto phase1 = vec::convert(
        ToTag{}, FromTag{}, source, vec::cvt::lane<1>);
    for (vecops::nint_t lane = 0; lane < vec::size(ToTag{}); ++lane)
      EXPECT_TRUE(vec_test::values_identical(
          ::vecops::convert<Wide>(vec::get(FromTag{}, source, 2 * lane + 1)),
          vec::get(ToTag{}, phase1, lane)));
  }
}

template <typename Wide, typename Narrow>
void verify_lane_narrowing() {
  static_assert(sizeof(Wide) > sizeof(Narrow));
  using FromTag = vec::ScalableTag<Wide>;
  using ToTag = vec::ViewAs<Narrow, FromTag>;
  constexpr vecops::nint_t ratio = sizeof(Wide) / sizeof(Narrow);
  const Narrow scalar_fallback = static_cast<Narrow>(41);
  auto source = vec::zeros(FromTag{});
  auto vector_fallback = vec::zeros(ToTag{});
  for (vecops::nint_t lane = 0; lane < vec::size(FromTag{}); ++lane)
    source = vec::set(FromTag{}, source, lane,
                      static_cast<Wide>((lane % 13) - 6));
  for (vecops::nint_t lane = 0; lane < vec::size(ToTag{}); ++lane)
    vector_fallback = vec::set(
        ToTag{}, vector_fallback, lane, static_cast<Narrow>(70 + lane % 11));
  const auto zero = vec::convert(
      ToTag{}, FromTag{}, source, vec::cvt::lane<0>, vec::opt::zero);
  const auto scalar = vec::convert(
      ToTag{}, FromTag{}, source, vec::cvt::lane<0>,
      vec::opt::merge(scalar_fallback));
  const auto merged = vec::convert(
      ToTag{}, FromTag{}, source, vec::cvt::lane<0>,
      vec::opt::merge(vector_fallback));
  for (vecops::nint_t lane = 0; lane < vec::size(ToTag{}); ++lane) {
    const bool active = lane % ratio == 0;
    const auto converted = ::vecops::convert<Narrow>(
        vec::get(FromTag{}, source, lane / ratio));
    if constexpr (std::is_arithmetic_v<Narrow>) {
      EXPECT_TRUE(vec_test::values_identical(
          active ? converted : Narrow{}, vec::get(ToTag{}, zero, lane)))
          << "lane=" << lane
          << ", expected=" << static_cast<long double>(
                 active ? converted : Narrow{})
          << ", actual=" << static_cast<long double>(
                 vec::get(ToTag{}, zero, lane));
    } else {
      EXPECT_TRUE(vec_test::values_identical(
          active ? converted : Narrow{}, vec::get(ToTag{}, zero, lane)));
    }
    EXPECT_TRUE(vec_test::values_identical(
        active ? converted : scalar_fallback,
        vec::get(ToTag{}, scalar, lane)));
    EXPECT_TRUE(vec_test::values_identical(
        active ? converted : vec::get(ToTag{}, vector_fallback, lane),
        vec::get(ToTag{}, merged, lane)));
  }
  if constexpr (ratio == 2) {
    const auto phase1 = vec::convert(
        ToTag{}, FromTag{}, source, vec::cvt::lane<1>,
        vec::opt::merge(scalar_fallback));
    for (vecops::nint_t lane = 0; lane < vec::size(ToTag{}); ++lane) {
      const bool active = lane % 2 == 1;
      const auto converted = ::vecops::convert<Narrow>(
          vec::get(FromTag{}, source, lane / 2));
      EXPECT_TRUE(vec_test::values_identical(
          active ? converted : scalar_fallback,
          vec::get(ToTag{}, phase1, lane)));
    }
  }
}

TEST(VecConversionPolicyTest, LaneCoversEveryWidthRatioAndFloatingTypes) {
  verify_lane_widening<int8_t, int16_t>();
  verify_lane_widening<vecops::float16_t, float>();
  verify_lane_widening<int8_t, int32_t>();
  verify_lane_widening<vecops::float16_t, double>();
  verify_lane_widening<int8_t, int64_t>();
  verify_lane_narrowing<int16_t, int8_t>();
  verify_lane_narrowing<float, vecops::float16_t>();
  verify_lane_narrowing<int32_t, int8_t>();
  verify_lane_narrowing<double, vecops::float16_t>();
  verify_lane_narrowing<int64_t, int8_t>();
}

TEST(VecConversionPolicyTest, LaneCoversEveryAdjacentTypePair) {
  vec_test::for_each_element_type([]<typename From>() {
    vec_test::for_each_element_type([]<typename To>() {
      SCOPED_TRACE(::testing::Message()
                   << "From=" << typeid(From).name()
                   << ", To=" << typeid(To).name());
      if constexpr (sizeof(To) == sizeof(From) * 2)
        verify_lane_widening<From, To>();
      else if constexpr (sizeof(From) == sizeof(To) * 2)
        verify_lane_narrowing<From, To>();
    });
  });
}

#if defined(CPU_CAPABILITY_SVE)
template <typename Narrow, typename Wide>
void verify_unordered_matches_adjacent_lanes() {
  static_assert(sizeof(Wide) == sizeof(Narrow) * 2);
  using NarrowTag = vec::ScalableTag<Narrow>;
  using WideTag = vec::Rebind<Wide, NarrowTag>;
  using LaneWideTag = vec::ViewAs<Wide, NarrowTag>;
  using HalfWideTag = vec::Half<WideTag>;
  static_assert(std::same_as<LaneWideTag, HalfWideTag>);

  auto source = vec::zeros(NarrowTag{});
  for (vecops::nint_t lane = 0; lane < vec::size(NarrowTag{}); ++lane)
    source = vec::set(
        NarrowTag{}, source, lane, static_cast<Narrow>((lane % 17) - 8));

  const auto unordered_wide = vec::convert(
      WideTag{}, NarrowTag{}, source, vec::cvt::unordered);
  const auto phase0 = vec::convert(
      LaneWideTag{}, NarrowTag{}, source, vec::cvt::lane<0>);
  const auto phase1 = vec::convert(
      LaneWideTag{}, NarrowTag{}, source, vec::cvt::lane<1>);
  const auto lane_wide = vec::concat(WideTag{}, phase0, phase1);
  for (vecops::nint_t lane = 0; lane < vec::size(WideTag{}); ++lane)
    EXPECT_TRUE(vec_test::values_identical(
        vec::get(WideTag{}, lane_wide, lane),
        vec::get(WideTag{}, unordered_wide, lane)))
        << "widen lane=" << lane;

  const auto lower = vec::lower(WideTag{}, unordered_wide);
  const auto upper = vec::upper(WideTag{}, unordered_wide);
  const auto bottom = vec::convert(
      NarrowTag{}, HalfWideTag{}, lower, vec::cvt::lane<0>, vec::opt::zero);
  const auto lane_narrow = vec::convert(
      NarrowTag{}, HalfWideTag{}, upper, vec::cvt::lane<1>,
      vec::opt::merge(bottom));
  const auto unordered_narrow = vec::convert(
      NarrowTag{}, WideTag{}, unordered_wide, vec::cvt::unordered);
  for (vecops::nint_t lane = 0; lane < vec::size(NarrowTag{}); ++lane)
    EXPECT_TRUE(vec_test::values_identical(
        vec::get(NarrowTag{}, lane_narrow, lane),
        vec::get(NarrowTag{}, unordered_narrow, lane)))
        << "narrow lane=" << lane;

  if constexpr (std::integral<Narrow> && std::integral<Wide>) {
    const auto wrap_bottom = vec::convert(
        NarrowTag{}, HalfWideTag{}, lower, vec::cvt::lane<0>,
        vec::cvt::wrap, vec::opt::zero);
    const auto wrap_lane_narrow = vec::convert(
        NarrowTag{}, HalfWideTag{}, upper, vec::cvt::lane<1>,
        vec::cvt::wrap, vec::opt::merge(wrap_bottom));
    const auto wrap_unordered_narrow = vec::convert(
        NarrowTag{}, WideTag{}, unordered_wide,
        vec::cvt::unordered, vec::cvt::wrap);
    for (vecops::nint_t lane = 0; lane < vec::size(NarrowTag{}); ++lane)
      EXPECT_EQ(
          vec::get(NarrowTag{}, wrap_lane_narrow, lane),
          vec::get(NarrowTag{}, wrap_unordered_narrow, lane))
          << "wrap narrow lane=" << lane;
  }
}

TEST(VecConversionPolicyTest, UnorderedMatchesPublicLanesForAdjacentPairs) {
  vec_test::for_each_element_type([]<typename Narrow>() {
    vec_test::for_each_element_type([]<typename Wide>() {
      if constexpr (sizeof(Wide) == sizeof(Narrow) * 2)
        verify_unordered_matches_adjacent_lanes<Narrow, Wide>();
    });
  });
}
#endif

} // namespace
