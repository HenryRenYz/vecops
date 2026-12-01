// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT

#pragma once

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <vector>

#include "vec/support/NumericalAccuracy.h"
#include "vecops/vec/Random.h"
#include "vecops/vec/Vec.h"

namespace vec_test::special_math_cases {
namespace vec = vecops::vec;

using vecops::test::ErrorBound;
using vecops::test::ErrorMetric;

template <typename T, vec::Accuracy A, bool Inverse>
constexpr ErrorBound special_bound() {
  if constexpr (sizeof(T) == 2) {
    return {ErrorMetric::Ulps, A == vec::Accuracy::Strict ? 1.L :
                             A == vec::Accuracy::Fast ? 2.L : 4.L};
  } else if constexpr (A == vec::Accuracy::Strict) {
    return {ErrorMetric::Ulps, sizeof(T) == 4 ? 2.L : 4.L};
  } else if constexpr (Inverse) {
    if constexpr (A == vec::Accuracy::Fast)
      return {ErrorMetric::Ulps, sizeof(T) == 4 ? 8.L : 32.L};
    else
      return {ErrorMetric::ScaledAbsolute, 0x1p-12L};
  } else {
    return {ErrorMetric::Relative, A == vec::Accuracy::Fast ? 0x1p-13L : 0x1p-10L,
            sizeof(T) == 4 ? 2u : 4u};
  }
}

inline long double inverse_erf_magnitude(long double center, long double tail) {
  long double low = 0;
  long double high = 32;
  for (int i = 0; i < std::numeric_limits<long double>::digits + 1100; ++i) {
    const auto middle = (low + high) * 0.5L;
    if (middle == low || middle == high) break;
    const bool too_low = center < 0.5L
        ? std::erf(middle) < center : std::erfc(middle) > tail;
    if (too_low) low = middle;
    else high = middle;
  }
  return (low + high) * 0.5L;
}

template <typename T, vec::Accuracy A, bool Inverse = false,
          typename Op, typename Reference>
void verify_tier(const char* name, Op op, Reference reference,
                 long double begin, long double end,
                 std::initializer_list<long double> edges) {
  constexpr vec::ScalableTag<T> tag{};
  const auto lanes = static_cast<std::size_t>(vec::size(tag));
  std::vector<T> input(lanes), output(lanes);
  std::vector<T> samples;
  for (int i = 0; i <= 512; ++i)
    samples.push_back(vecops::test::round_reference<T>(begin + (end - begin) * i / 512));
  for (const auto v : edges)
    samples.push_back(vecops::test::round_reference<T>(v));
  for (std::size_t offset = 0; offset < samples.size(); offset += lanes) {
    for (std::size_t i = 0; i < lanes; ++i)
      input[i] = samples[std::min(offset + i, samples.size() - 1)];
    const auto value = vec::load(tag, input.data());
    vec::store(tag, output.data(), op(tag, value, vec::opt::math::accuracy<A>));
    for (std::size_t i = 0; i < lanes && offset + i < samples.size(); ++i) {
      const auto x = static_cast<long double>(static_cast<double>(input[i]));
      SCOPED_TRACE(::testing::Message() << name << " tier=" << int(A)
                   << " digits=" << std::numeric_limits<T>::digits << " x=" << x);
      vecops::test::expect_error(output[i], reference(x), special_bound<T, A, Inverse>());
    }
  }
}

template <typename T, vec::Accuracy A>
void verify_special_tier() {
  constexpr auto inf = std::numeric_limits<long double>::infinity();
  constexpr auto nan = std::numeric_limits<long double>::quiet_NaN();
  const auto tiny = static_cast<long double>(static_cast<double>(std::numeric_limits<T>::denorm_min()));
  constexpr long double sqrt_two = 0x1.6a09e667f3bcc908b2fb1366ea95p+0L;
  verify_tier<T, A>("log1p", vec::log1p, [](long double x) { return std::log1p(x); },
      -1, 8, {-2, -1 + 0x1p-53L, -0.0625, -tiny, -0.0L, tiny, 0.0625, inf, nan});
  verify_tier<T, A>("expm1", vec::expm1, [](long double x) { return std::expm1(x); },
      -24, 24, {-inf, -tiny, -0.0L, tiny, 0.5L, 80, 710, inf, nan});
  verify_tier<T, A>("erf", vec::erf, [](long double x) { return std::erf(x); },
      -8, 8, {-inf, -tiny, -0.0L, tiny, 0.84375L, 1.25L, inf, nan});
  verify_tier<T, A>("erfc", vec::erfc, [](long double x) { return std::erfc(x); },
      -4, 28, {-inf, -tiny, -0.0L, tiny, 0.84375L, 1.25L, 9.5L, 26, 27, inf, nan});
  verify_tier<T, A>("ndtr", vec::ndtr, [=](long double x) { return 0.5L * std::erfc(-x / sqrt_two); },
      -40, 8, {-inf, -38.5L, -38, -37, -1.25L * sqrt_two, -0.0L, 0.0L, inf, nan});

  verify_tier<T, A, true>("erfinv", vec::erfinv, [=](long double x) {
    const auto magnitude = std::abs(x);
    if (magnitude > 1 || std::isnan(x)) return nan;
    if (magnitude == 1) return std::copysign(inf, x);
    if (magnitude == 0) return x;
    return std::copysign(inverse_erf_magnitude(magnitude, 1 - magnitude), x);
  }, -1, 1, {-1.01L, -1 + 0x1p-53L, -0.9375L, -0.75L, -tiny, -0.0L,
             0.0L, tiny, 0.75L, 0.9375L, 1 - 0x1p-53L, 1.01L, nan});
  verify_tier<T, A, true>("erfcinv", vec::erfcinv, [=](long double x) {
    if (x < 0 || x > 2 || std::isnan(x)) return nan;
    if (x == 0) return inf;
    if (x == 2) return -inf;
    if (x == 1) return 0.0L;
    return std::copysign(inverse_erf_magnitude(std::abs(1 - x), std::min(x, 2 - x)), 1 - x);
  }, 0, 2, {-1, tiny, 0x1p-65L, 0.0625L, 0.25L, 1 - 0x1p-53L, 1 + 0x1p-52L, 3, nan});
  verify_tier<T, A, true>("ndtri", vec::ndtri, [=](long double x) {
    if (x < 0 || x > 1 || std::isnan(x)) return nan;
    if (x == 0) return -inf;
    if (x == 1) return inf;
    if (x == 0.5L) return 0.0L;
    const auto center = 2 * (x - 0.5L);
    const auto tail = 2 * std::min(x, 1 - x);
    return std::copysign(sqrt_two * inverse_erf_magnitude(std::abs(center), tail), center);
  }, 0, 1, {-1, tiny, 0x1p-65L, 0.03125L, 0.125L, 0.5L - 0x1p-54L, 0.5L + 0x1p-53L,
             1 - 0x1p-53L, 2, nan});
}

template <typename U, typename T>
void integer_quantile() {
  // Two lanes fit in the minimum VLA vector for every element size.
  const vec::FixedTag<U, 2> from{};
  const vec::FixedTag<T, 2> to{};
  constexpr auto maximum = std::numeric_limits<U>::max();
  const std::array<U, 2> bits{U(0), maximum};
  const auto result = vec::gaussian_inverse_cdf(
      to, from, vec::load(from, bits.data()));
  const auto low = static_cast<double>(vec::get(to, result, 0));
  const auto high = static_cast<double>(vec::get(to, result, 1));
  EXPECT_EQ(low, -high);
  if constexpr (sizeof(T) < sizeof(float)) {
    EXPECT_GT(high, 2.8);
    EXPECT_LT(high, 9.3);
  } else {
    constexpr double limits[]{
        2.885634912426757, 4.324919040826045,
        6.337957754553789, 9.155293772686072};
    const int index = sizeof(U) == 8 ? 3 : sizeof(U) == 4 ? 2 : sizeof(U) == 2 ? 1 : 0;
    EXPECT_NEAR(high, limits[index], sizeof(T) == 4 ? 6e-7 : 1e-8);
  }
}

template <typename U>
void integer_quantile_precisions() {
  integer_quantile<U, vecops::float16_t>();
  integer_quantile<U, vecops::bfloat16_t>();
  integer_quantile<U, float>();
  integer_quantile<U, double>();
}

} // namespace vec_test::special_math_cases
