// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once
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

namespace vec_test::conversion_memory_default_cases {

template <typename From, vec::Element To>
void verify_default_conversion_memory(To) {
#if defined(CPU_CAPABILITY_SVE) && !defined(HAS_FIXED_SVE_BITS)
  using FromTag = vec::ScalableTag<From, -1>;
#else
  using FromTag = vec::FixedTag<From, 8>;
#endif
  using ToTag = vec::Rebind<To, FromTag>;
  const auto lanes = vec::size(FromTag{});
  std::vector<From> input(static_cast<std::size_t>(lanes));
  std::vector<From> round_trip(static_cast<std::size_t>(lanes));
  std::vector<From> unmasked_round_trip(static_cast<std::size_t>(lanes));
  for (vecops::nint_t lane = 0; lane < lanes; ++lane)
    input[static_cast<std::size_t>(lane)] =
        vec_test::conversion_memory::memory_conversion_input<From, To>(lane);

  const auto converted = vec::load_convert(ToTag{}, input.data());
  const auto unmasked_converted = vec::load_convert(
      ToTag{}, input.data(), vec::opt::unmasked);
  vec::store_convert(ToTag{}, round_trip.data(), converted);
  vec::store_convert(
      ToTag{}, unmasked_round_trip.data(), unmasked_converted,
      vec::opt::unmasked);
  for (vecops::nint_t lane = 0; lane < lanes; ++lane) {
    const To expected = ::vecops::convert<To>(
        input[static_cast<std::size_t>(lane)]);
    EXPECT_TRUE(vec_test::values_identical(
        expected, vec::get(ToTag{}, converted, lane)));
    EXPECT_TRUE(vec_test::values_identical(
        vec::get(ToTag{}, converted, lane),
        vec::get(ToTag{}, unmasked_converted, lane)));
    EXPECT_TRUE(vec_test::values_identical(
        ::vecops::convert<From>(expected),
        round_trip[static_cast<std::size_t>(lane)]));
    EXPECT_TRUE(vec_test::values_identical(
        round_trip[static_cast<std::size_t>(lane)],
        unmasked_round_trip[static_cast<std::size_t>(lane)]));
  }
}

template <typename From>
void verify_all_destinations() {
  vec_test::for_each_element_type([]<typename To>() {
    verify_default_conversion_memory<From>(To{});
  });
}

} // namespace vec_test::conversion_memory_default_cases
