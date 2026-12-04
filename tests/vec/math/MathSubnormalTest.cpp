// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#include <gtest/gtest.h>

#include <cmath>
#include <concepts>
#include <cstdint>
#include <limits>
#include <type_traits>

#include "vecops/vec/Vec.h"
#include "vecops/execution/FloatControl.h"
#include "vecops/util/Bitcast.h"
#include "vec/support/Shapes.h"

namespace v = vecops::vec;

namespace {

using MixedInterval = decltype(v::fp::interval<0, 0.25>);
using FloatInterval = decltype(v::fp::interval<-0.25f, 0.25f>);
using DyadicInterval = decltype(v::fp::interval<0, v::fp::dyadic<1, -2>>);
static_assert(MixedInterval::lower == 0 && MixedInterval::upper == 0.25);
static_assert(FloatInterval::lower == -0.25 && FloatInterval::upper == 0.25);
static_assert(MixedInterval::upper == DyadicInterval::upper);
static_assert(v::fp::Bound{0.1}.value() == static_cast<long double>(0.1));
static_assert(v::fp::Bound{0.1f}.value() == static_cast<long double>(0.1f));
static_assert(v::fp::Bound{std::numeric_limits<double>::denorm_min()}.value() ==
              std::numeric_limits<double>::denorm_min());
static_assert(v::fp::Bound{std::numeric_limits<double>::max()}.value() ==
              std::numeric_limits<double>::max());
static_assert(!v::fp::Bound{std::numeric_limits<double>::quiet_NaN()}.valid());
static_assert(!v::fp::Bound{std::numeric_limits<unsigned long long>::max()}.valid());
static_assert(!std::constructible_from<v::fp::Bound, long double>);

constexpr auto inf = std::numeric_limits<double>::infinity();
constexpr auto closed_nonpositive = v::fp::interval<-inf, 0>;
constexpr auto finite_nonpositive = v::fp::interval<-inf, 0, v::fp::Endpoints::LeftOpen>;
constexpr auto nonpositive = v::opt::assume(closed_nonpositive);
constexpr auto nonpositive_or_nan = v::opt::assume(v::fp::or_nan(closed_nonpositive));
static_assert(decltype(closed_nonpositive)::lower == -inf);
static_assert(decltype(v::fp::interval<0, inf>)::upper == inf);
static_assert(v::details::math_input_range(nonpositive).upper == 0);
static_assert(!v::details::math_input_range(nonpositive).allows_nan);
static_assert(v::details::math_input_range(nonpositive_or_nan).allows_nan);
static_assert(v::details::math_input_range(
    v::opt::assume(v::fp::nonpositive_or_nan, v::fp::finite)).lower_open);
static_assert(v::details::math_input_range(v::opt::assume(
    v::fp::or_nan(v::fp::interval<-4, -1>),
    v::fp::or_nan(v::fp::interval<1, 4>))).allows_nan);
static_assert(v::details::selected_trig_policy<v::TrigUnit::Pi,
    decltype(v::opt::assume(v::fp::or_nan(v::fp::interval<-0.25, 0.25>)))>()
    .trig_range == v::details::TrigRange::General);

} // namespace

template <typename T>
class MathSubnormalTest : public ::testing::Test {};
TYPED_TEST_SUITE(MathSubnormalTest, vec_test::FloatingElementTypes,
                 vec_test::ElementTypeName);

namespace vec_test::math_subnormal_cases {

template <typename T, v::ExpBase Base>
void check_tiers();

} // namespace vec_test::math_subnormal_cases

TYPED_TEST(MathSubnormalTest, EveryExponentialBaseTierAndDomain) {
  using vec_test::math_subnormal_cases::check_tiers;
  check_tiers<TypeParam, v::ExpBase::E>();
  check_tiers<TypeParam, v::ExpBase::Base2>();
  check_tiers<TypeParam, v::ExpBase::Base10>();
}

template <typename T, v::Accuracy A, typename... Options>
void check_reciprocal_storage_contract(Options... options) {
  using Bits = std::conditional_t<sizeof(T) == 8, std::uint64_t,
      std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint16_t>>;
  const v::ScalableTag<T> tag;
  for (bool negative : {false, true}) {
    const T input = negative ? T(-std::numeric_limits<T>::max())
                             : std::numeric_limits<T>::max();
    const bool previous = vecops::execution::current_thread_flush_subnormals();
    for (bool flush : {false, true}) {
      vecops::execution::set_current_thread_flush_subnormals(flush);
      const auto result = v::rcp(
          tag, v::fill(tag, input), v::opt::math::accuracy<A>, options...);
      const Bits bits = vecops::bitcast<Bits>(v::get(tag, result, 0));
      // Inspect the actual stored bits after restoring the mode: DAZ makes
      // floating comparisons alone incapable of detecting this regression.
      vecops::execution::set_current_thread_flush_subnormals(previous);
      if constexpr (A == v::Accuracy::Strict && sizeof...(Options) != 0) {
        if (!flush) EXPECT_NE(bits, Bits(negative) << (sizeof(T) * 8 - 1));
      } else {
        EXPECT_EQ(bits, Bits(negative) << (sizeof(T) * 8 - 1));
      }
    }
  }
}

TYPED_TEST(MathSubnormalTest, ReciprocalFlushPreservesSignWithAndWithoutHardwareFTZ) {
  check_reciprocal_storage_contract<TypeParam, v::Accuracy::Strict>();
  check_reciprocal_storage_contract<TypeParam, v::Accuracy::Fast>();
  check_reciprocal_storage_contract<TypeParam, v::Accuracy::Estimate>();
  check_reciprocal_storage_contract<TypeParam, v::Accuracy::Strict>(
      v::opt::fp::preserve_subnormals);
}

template <typename T, v::Accuracy A>
void check_negative_nan() {
  const v::ScalableTag<T, 1> tag;
  const auto result = v::exp(
      tag, v::fill(tag, std::numeric_limits<T>::quiet_NaN()),
      v::opt::math::accuracy<A>, nonpositive_or_nan,
      v::opt::first(1), v::opt::merge(T(3)));
  EXPECT_TRUE(std::isnan(static_cast<double>(v::get(tag, result, 0))));
  for (vecops::nint_t lane = 1; lane < v::size(tag); ++lane)
    EXPECT_EQ(static_cast<double>(v::get(tag, result, lane)), 3);
}

TYPED_TEST(MathSubnormalTest, NegativeExponentialNaNsAndInactiveLanes) {
  check_negative_nan<TypeParam, v::Accuracy::Strict>();
  check_negative_nan<TypeParam, v::Accuracy::Fast>();
  check_negative_nan<TypeParam, v::Accuracy::Estimate>();
}

TEST(MathInputIntervalTest, InfiniteEndpointsAndNaNs) {
  const v::ScalableTag<float> tag;
  const auto negative_inf = v::fill(tag, -std::numeric_limits<float>::infinity());
  const auto x = v::set(tag, v::fill(tag, 9.0f), 0, -0.0f);
  EXPECT_EQ(v::get(tag, v::exp(tag, negative_inf, nonpositive), 0), 0.0f);
  EXPECT_EQ(v::get(tag, v::exp2(tag, negative_inf, nonpositive), 0), 0.0f);
  EXPECT_EQ(v::get(tag, v::exp10(tag, negative_inf, nonpositive), 0), 0.0f);
  EXPECT_EQ(v::get(tag, v::exp(tag, x, v::opt::assume(finite_nonpositive),
                              v::opt::first(1), v::opt::zero), 0), 1.0f);
  const auto nan = v::fill(tag, std::numeric_limits<float>::quiet_NaN());
  const auto bounded_or_nan = v::opt::assume(v::fp::or_nan(v::fp::interval<-0.25, 0.25>));
  EXPECT_TRUE(std::isnan(v::get(tag, v::sinpi(tag, nan, bounded_or_nan), 0)));
#ifndef NDEBUG
  using Closed = std::remove_cvref_t<decltype(closed_nonpositive)>;
  using Open = std::remove_cvref_t<decltype(finite_nonpositive)>;
  using WithNaN = std::remove_cvref_t<decltype(v::fp::nonpositive_or_nan)>;
  EXPECT_TRUE(v::details::math_fact_holds<Closed>(-inf));
  EXPECT_FALSE(v::details::math_fact_holds<Open>(-inf));
  EXPECT_TRUE(v::details::math_fact_holds<WithNaN>(std::numeric_limits<float>::quiet_NaN()));
  EXPECT_FALSE(v::details::math_fact_holds<WithNaN>(1));
#endif
}

TYPED_TEST(MathSubnormalTest, AssumptionsCoverOnlyActiveInputLanes) {
  using T = TypeParam;
  const v::ScalableTag<T, 1> tag;
  auto input = v::fill(tag, std::numeric_limits<T>::quiet_NaN());
  input = v::set(tag, input, 0, T(0.5));
  const auto mask = v::mwhilelt(tag, 0, 1);
  const auto normal = v::fill(tag, T(0.5));
  const auto exp = v::exp(
      tag, input, v::opt::assume(v::fp::finite, v::fp::no_nan),
      v::opt::masked(mask), v::opt::zero);
  EXPECT_EQ(v::get(tag, exp, 0), v::get(tag, v::exp(tag, normal), 0));
  EXPECT_EQ(v::get(tag, exp, 1), T(0));

  constexpr auto small = v::opt::assume(
      v::fp::interval<-8, 8>,
      v::fp::interval<0.25, 1, v::fp::Endpoints::LeftOpen>);
  auto sine = v::zeros(tag);
  auto cosine = v::zeros(tag);
  auto ref_sine = v::zeros(tag);
  auto ref_cosine = v::zeros(tag);
  v::sincos(tag, input, sine, cosine, small, v::opt::first(1), v::opt::zero);
  v::sincos(tag, normal, ref_sine, ref_cosine);
  EXPECT_EQ(v::get(tag, sine, 0), v::get(tag, ref_sine, 0));
  EXPECT_EQ(v::get(tag, cosine, 0), v::get(tag, ref_cosine, 0));
  EXPECT_EQ(v::get(tag, sine, 1), T(0));
  EXPECT_EQ(v::get(tag, cosine, 1), T(0));
}

TEST(MathBf16StorageTest, TrigonometricCallsCanPreserveSubnormals) {
  const v::ScalableTag<vecops::bfloat16_t> tag;
  const auto x = v::fill(tag, vecops::bfloat16_t::from_bits(1));
  constexpr auto preserve = v::opt::fp::preserve_subnormals;
  auto sine = v::zeros(tag);
  auto cosine = v::zeros(tag);
  v::sincos(tag, x, sine, cosine, preserve);
  EXPECT_EQ(v::get(tag, sine, 0).to_bits(), 1);
  EXPECT_EQ(v::get(tag, cosine, 0).to_bits(), 0x3f80);
  EXPECT_EQ(v::get(tag, v::sin(tag, x, preserve), 0).to_bits(), 1);
}
