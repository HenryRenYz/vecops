// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <vector>

#include "vecops/vec/Vec.h"

namespace vec_test::special_math_cases {

template <typename T, vecops::vec::Accuracy A>
void verify_special_tier();

template <typename U>
void integer_quantile_precisions();

} // namespace vec_test::special_math_cases

namespace {

namespace vec = vecops::vec;

template <typename T, typename Op, typename Reference>
void check_values(Op op, Reference reference,
                  std::initializer_list<double> samples, int ulps) {
  const vec::ScalableTag<T> tag{};
  const auto lanes = static_cast<std::size_t>(vec::size(tag));
  std::vector<T> input(lanes);
  std::vector<T> output(lanes);
  for (std::size_t offset = 0; offset < samples.size(); offset += lanes) {
    for (std::size_t i = 0; i < lanes; ++i) {
      const auto index = std::min(offset + i, samples.size() - 1);
      input[i] = static_cast<T>(samples.begin()[index]);
    }
    vec::store(tag, output.data(), op(tag, vec::load(tag, input.data())));
    for (std::size_t i = 0; i < lanes; ++i) {
      const auto x = static_cast<double>(input[i]);
      const auto y = static_cast<double>(output[i]);
      const auto expected = static_cast<T>(reference(x));
      SCOPED_TRACE(x);
      if (std::isnan(static_cast<double>(expected))) {
        EXPECT_TRUE(std::isnan(y));
      } else if (std::isinf(static_cast<double>(expected)) || expected == T(0)) {
        EXPECT_EQ(y, static_cast<double>(expected));
        EXPECT_EQ(std::signbit(y), std::signbit(static_cast<double>(expected)));
      } else {
        const auto step = std::nextafter(
            std::abs(expected), std::numeric_limits<T>::infinity()) -
            std::abs(expected);
        EXPECT_NEAR(y, static_cast<double>(expected), ulps * step);
      }
    }
  }
}

template <typename T>
void forward_cases() {
  constexpr auto inf = std::numeric_limits<double>::infinity();
  constexpr auto nan = std::numeric_limits<double>::quiet_NaN();
  constexpr auto tiny = static_cast<double>(std::numeric_limits<T>::denorm_min());
  const int ulps = sizeof(T) == 4 ? 2 : 4;
  check_values<T>(vec::log1p_strict, [](double x) { return std::log1p(x); },
      {-2., -1., -0.9999, -0.0625, -tiny, -0., 0., tiny, 0.0625, 1., inf, nan}, ulps);
  check_values<T>(vec::expm1_strict, [](double x) { return std::expm1(x); },
      {-inf, -43., -0.7, -tiny, -0., 0., tiny, 0.48, 1., 70., inf, nan}, ulps);
  check_values<T>(vec::erf_strict, [](double x) { return std::erf(x); },
      {-inf, -1.25, -0.84375, -tiny, -0., 0., tiny, 0.004, 1.25, 6., inf, nan}, ulps);
  check_values<T>(vec::erfc_strict, [](double x) { return std::erfc(x); },
      {-inf, -0.84375, -0., 0., 0.84375, 1.25, 6., 9.5, 26., 27., inf, nan}, ulps);
  check_values<T>(vec::ndtr_strict, [](double x) {
    return static_cast<double>(0.5L * std::erfc(-static_cast<long double>(x) /
                                                std::sqrt(2.L)));
  }, {-inf, -38., -37., -5., -0x1.b4a78591b8ff7p+0, -0.03, -0., 0.,
      0.125, 5., inf, nan}, ulps);
}

TEST(VecSpecialMath, Binary32AndBinary64Forward) {
  forward_cases<float>();
  forward_cases<double>();
}

template <typename T>
void verify_special_tiers() {
  vec_test::special_math_cases::verify_special_tier<T, vec::Accuracy::Strict>();
  vec_test::special_math_cases::verify_special_tier<T, vec::Accuracy::Fast>();
  vec_test::special_math_cases::verify_special_tier<T, vec::Accuracy::Estimate>();
}

TEST(VecSpecialMath, AllAccuracyTiers) {
  verify_special_tiers<vecops::float16_t>();
  verify_special_tiers<vecops::bfloat16_t>();
  verify_special_tiers<float>();
  verify_special_tiers<double>();
}

TEST(VecSpecialMath, QuantileRetainsIndependentTailAndCenter) {
  const vec::ScalableTag<double> tag{};
  const auto center = vec::fill(tag, 0.5);
  const auto tail = vec::fill(tag, 0x1p-65);
  auto quantile = vec::ndtri(tag, center, tail);
  EXPECT_NEAR(vec::get(tag, quantile, 0), 9.155293772686072, 8e-15);
  quantile = vec::ndtri(tag, vec::fill(tag, -0.5), tail);
  EXPECT_NEAR(vec::get(tag, quantile, 0), -9.155293772686072, 8e-15);

  const auto tiny_center = vec::fill(tag, 0x1p-65);
  quantile = vec::ndtri(tag, tiny_center, vec::fill(tag, 0.5));
  EXPECT_NEAR(vec::get(tag, quantile, 0), 0x1p-65 * std::sqrt(2. * std::acos(-1.)),
              1e-34);
}

TEST(VecSpecialMath, IntegerQuantileAllWidthsAndPrecisions) {
  vec_test::special_math_cases::integer_quantile_precisions<vecops::uint8_t>();
  vec_test::special_math_cases::integer_quantile_precisions<vecops::uint16_t>();
  vec_test::special_math_cases::integer_quantile_precisions<vecops::uint32_t>();
  vec_test::special_math_cases::integer_quantile_precisions<vecops::uint64_t>();
}

TEST(VecSpecialMath, InverseEndpointsAndMask) {
  using vecops::float32_t;
  const vec::ScalableTag<float32_t> tag{};
  const auto one = vec::fill(tag, 1.0f);
  const auto half = vec::fill(tag, 0.5f);
  const auto zero = vec::zeros(tag);
  const auto result = vec::erfinv(tag, half, vec::opt::first(1), vec::opt::merge(one));
  EXPECT_NEAR(vec::get(tag, result, 0), 0.47693627620446987, 3e-8);
  if (vec::size(tag) > 1) EXPECT_EQ(vec::get(tag, result, 1), 1.0f);
  EXPECT_TRUE(std::isinf(vec::get(tag, vec::erfcinv(tag, zero), 0)));
  EXPECT_LT(vec::get(tag, vec::ndtri(tag, zero), 0), 0.0f);
  EXPECT_EQ(vec::get(tag, vec::ndtri(tag, half), 0), 0.0f);
  EXPECT_TRUE(std::isnan(vec::get(tag, vec::erfinv(tag, vec::add(tag, one, one)), 0)));
  EXPECT_TRUE(std::signbit(vec::get(tag, vec::erfinv(tag, vec::neg(tag, zero)), 0)));
}

template <typename T>
void narrow_cases() {
  const vec::ScalableTag<T> tag{};
  const auto x = vec::fill(tag, T(0.125f));
  const auto y = vec::erf(tag, x);
  const auto z = vec::ndtri(tag, x);
  EXPECT_EQ(vec::get(tag, y, 0).to_bits(), T(std::erf(0.125f)).to_bits());
  EXPECT_EQ(vec::get(tag, z, 0).to_bits(), T(-1.1503493803760083f).to_bits());

  const auto tiny = std::numeric_limits<T>::denorm_min();
  const auto subnormal = vec::fill(tag, tiny);
  EXPECT_EQ(vec::get(tag, vec::log1p(tag, subnormal), 0).to_bits(), tiny.to_bits());
  EXPECT_EQ(vec::get(tag, vec::expm1(tag, subnormal), 0).to_bits(), tiny.to_bits());
  EXPECT_EQ(vec::get(tag, vec::erfinv(tag, subnormal), 0).to_bits(), tiny.to_bits());
  if constexpr (std::same_as<T, vecops::bfloat16_t>) {
    const auto tail = vec::fill(tag, T(-13.125f));
    const T expected(0.5f * std::erfc(13.125f / std::sqrt(2.0f)));
    ASSERT_GT(expected.to_bits(), 0);
    ASSERT_LT(expected.to_bits(), 0x80);
    EXPECT_EQ(vec::get(tag, vec::ndtr(tag, tail), 0).to_bits(), expected.to_bits());
  }
}

TEST(VecSpecialMath, NarrowFloating) {
  narrow_cases<vecops::float16_t>();
  narrow_cases<vecops::bfloat16_t>();
}

} // namespace
