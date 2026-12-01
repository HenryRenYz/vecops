// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once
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

namespace vec_test::conversion_default_cases {

template <typename T, typename To>
T conversion_input(vecops::nint_t lane) {
  if constexpr (std::same_as<T, vecops::bfloat16_t> ||
                std::same_as<T, vecops::float16_t>) {
    if constexpr (std::unsigned_integral<To>)
      return T(static_cast<float>(lane % 5) * 1.25F);
    return T(static_cast<float>((lane % 5) - 2) * 1.25F);
  } else if constexpr (std::floating_point<T>) {
    if constexpr (std::unsigned_integral<To>)
      return static_cast<T>(lane % 5) * static_cast<T>(1.25);
    return static_cast<T>((lane % 5) - 2) * static_cast<T>(1.25);
  } else if constexpr (std::signed_integral<T>) {
    if (lane == 0) return std::numeric_limits<T>::lowest();
    if (lane == 1) return std::numeric_limits<T>::max();
    return static_cast<T>((lane % 5) - 2);
  } else {
    if (lane == 0) return std::numeric_limits<T>::max();
    return static_cast<T>(lane * 37 + 1);
  }
}

template <typename From, vec::Element To>
void verify_ordered_conversion(To) {
  SCOPED_TRACE(::testing::Message()
               << "From=" << typeid(From).name()
               << ", To=" << typeid(To).name());
#if defined(CPU_CAPABILITY_SVE) && !defined(HAS_FIXED_SVE_BITS)
  using FromTag = vec::ScalableTag<From, -1>;
#else
  using FromTag = vec::FixedTag<From, 8>;
#endif
  using ToTag = vec::Rebind<To, FromTag>;
  std::vector<From> input(static_cast<std::size_t>(vec::size(FromTag{})));
  for (vecops::nint_t lane = 0; lane < vec::size(FromTag{}); ++lane)
    input[static_cast<std::size_t>(lane)] = conversion_input<From, To>(lane);
  const auto source = vec::load(FromTag{}, input.data());
  const auto output = vec::convert(ToTag{}, FromTag{}, source);
  const auto named = vec::convert(
      ToTag{}, FromTag{}, source, vec::cvt::ordered, vec::cvt::saturate);
  for (vecops::nint_t lane = 0; lane < vec::size(ToTag{}); ++lane) {
    SCOPED_TRACE(::testing::Message() << "lane=" << lane);
    const To expected = ::vecops::convert<To, From>(
        input[static_cast<std::size_t>(lane)]);
    EXPECT_TRUE(vec_test::values_identical(
        expected, vec::get(ToTag{}, output, lane)));
    EXPECT_TRUE(vec_test::values_identical(
        expected, vec::get(ToTag{}, named, lane)));
  }
}

template <typename From>
void verify_all_destinations() {
  vec_test::for_each_element_type([]<typename To>() {
    verify_ordered_conversion<From>(To{});
  });
}

} // namespace vec_test::conversion_default_cases
