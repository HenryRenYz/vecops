// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#ifndef VECOPS_TEST_NUMERICAL_ACCURACY_H
#define VECOPS_TEST_NUMERICAL_ACCURACY_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>

#include "vecops/vec/VecBase.h"
#include "vecops/util/Bitcast.h"

namespace vecops::test {

enum class ErrorMetric { Ulps, Relative, ScaledAbsolute };

struct ErrorBound {
  ErrorMetric metric;
  long double limit;
  unsigned subnormal_ulps = 0;
};

template <typename T>
T round_reference(long double exact) {
  if constexpr (sizeof(T) >= sizeof(float)) {
    return static_cast<T>(exact);
  } else {
    if (!std::isfinite(exact) || exact == 0) return T(static_cast<float>(exact));
    int exponent;
    const auto magnitude = std::abs(exact);
    std::frexp(magnitude, &exponent);
    const int step = std::max(exponent, std::numeric_limits<T>::min_exponent) -
        std::numeric_limits<T>::digits;
    // Round in the result format first so f32 cannot introduce a second rounding.
    const auto rounded = std::ldexp(std::nearbyint(std::ldexp(magnitude, -step)), step);
    return T(static_cast<float>(std::copysign(rounded, exact)));
  }
}

template <typename T>
uint64_t floating_bits(T value) {
  if constexpr (sizeof(T) == 2) {
    return value.to_bits();
  } else {
    using Bits = std::conditional_t<sizeof(T) == 4, uint32_t, uint64_t>;
    return vecops::bitcast<Bits>(value);
  }
}

template <typename T>
void expect_error(T observed, long double exact, ErrorBound bound) {
  const T rounded = round_reference<T>(exact);
  const auto expected = static_cast<long double>(static_cast<double>(rounded));
  const auto actual = static_cast<long double>(static_cast<double>(observed));
  if (std::isnan(expected)) {
    EXPECT_TRUE(std::isnan(actual));
    return;
  }
  if (std::isinf(expected)) {
    EXPECT_EQ(actual, expected);
    return;
  }
  ASSERT_TRUE(std::isfinite(actual));
  EXPECT_EQ(std::signbit(actual), std::signbit(expected));
  const auto minimum = static_cast<long double>(
      static_cast<double>(std::numeric_limits<T>::min()));
  if (bound.metric == ErrorMetric::Ulps ||
      (bound.metric == ErrorMetric::Relative && std::abs(expected) < minimum)) {
    const auto a = floating_bits(observed);
    const auto b = floating_bits(rounded);
    const auto steps = a < b ? b - a : a - b;
    EXPECT_LE(steps, bound.metric == ErrorMetric::Ulps ? bound.limit : bound.subnormal_ulps)
        << "actual=" << actual << " reference=" << exact;
  } else {
    const auto scale = bound.metric == ErrorMetric::Relative
        ? std::abs(exact) : std::max(1.0L, std::abs(exact));
    EXPECT_LE(std::abs(actual - exact), bound.limit * scale)
        << "actual=" << actual << " reference=" << exact;
  }
}

} // namespace vecops::test

#endif // VECOPS_TEST_NUMERICAL_ACCURACY_H
