// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <type_traits>

#include "vecops/vec/Arithmetic.h"
#include "vec/support/Shapes.h"

namespace vec_test::sqrt_cases {
namespace vec = vecops::vec;

template <typename T>
void run_floating_unary_test();
template <typename T>
void run_floating_unary_special_values_test();
template <typename T>
void run_fixed_floating_unary_test();

template <typename T>
T floating_unary_operand(vecops::nint_t lane, bool active = true) {
  if (!active) return static_cast<T>(-static_cast<float>(lane + 1));
  constexpr float values[] = {
      0.25F, 0.5F, 1.0F, 2.0F, 3.0F, 4.0F, 9.0F, 16.0F};
  return static_cast<T>(values[lane % 8]);
}

template <typename T>
T expected_floating_unary(T value) {
  const double widened = static_cast<double>(value);
  return static_cast<T>(std::sqrt(widened));
}

template <typename T>
void expect_floating_unary_near(T expected, T actual) {
  const double expected_value = static_cast<double>(expected);
  const double actual_value = static_cast<double>(actual);
  const double tolerance = std::same_as<T, vecops::bfloat16_t>
      ? std::abs(expected_value) * 0.008
      : std::same_as<T, vecops::float16_t>
          ? std::abs(expected_value) * 0.001
          : std::abs(expected_value) * 1.0e-12 + 1.0e-12;
  EXPECT_NEAR(expected_value, actual_value, tolerance);
}

template <vec::FloatingTag Tag, typename... Options>
vec::Vec<Tag> invoke_floating_unary(
    Tag tag, vec::Vec<Tag> value, Options&&... options) {
  return vec::sqrt(value, std::forward<Options>(options)...);
}

template <bool FullOptions = true, vec::FloatingTag Tag>
void verify_floating_unary(Tag tag) {
  using T = vec::ElementOf<Tag>;
  auto value = vec::zeros(tag);
  auto vector_merge = vec::zeros(tag);
  auto mask = vec::mfalse(tag);
  const T scalar_merge = static_cast<T>(13.0F);
  for (vecops::nint_t lane = 0; lane < vec::size(tag); ++lane) {
    const bool active = (lane % 3) != 0;
    value = vec::set(
        tag, value, lane, floating_unary_operand<T>(lane, active));
    vector_merge = vec::set(
        tag, vector_merge, lane, static_cast<T>(lane + 17.0F));
    mask = vec::set(tag, mask, lane, active);
  }

  auto positive = vec::zeros(tag);
  for (vecops::nint_t lane = 0; lane < vec::size(tag); ++lane)
    positive = vec::set(
        tag, positive, lane, floating_unary_operand<T>(lane));
  const auto result = invoke_floating_unary(tag, positive);
  const auto unmasked_result =
      invoke_floating_unary(tag, positive, vec::opt::unmasked);
  for (vecops::nint_t lane = 0; lane < vec::size(tag); ++lane) {
    const T input = floating_unary_operand<T>(lane);
    expect_floating_unary_near(
        expected_floating_unary(input),
        vec::get(tag, result, lane));
    EXPECT_TRUE(vec_test::values_identical(
        vec::get(tag, result, lane),
        vec::get(tag, unmasked_result, lane)))
        << "explicit unmasked lane=" << lane;
  }

  if constexpr (FullOptions) {
    const auto masked_default = invoke_floating_unary(
        tag, value, vec::opt::masked(mask));
    const auto masked_zero = invoke_floating_unary(
        tag, value, vec::opt::masked(mask), vec::opt::zero);
    const auto masked_scalar = invoke_floating_unary(
        tag, value, vec::opt::merge(scalar_merge), vec::opt::masked(mask));
    const auto masked_vector = invoke_floating_unary(
        tag, value, vec::opt::masked(mask), vec::opt::merge(vector_merge));
    for (vecops::nint_t lane = 0; lane < vec::size(tag); ++lane) {
      const bool active = (lane % 3) != 0;
      const T input = floating_unary_operand<T>(lane, active);
      if (active) {
        const T expected = expected_floating_unary(input);
        expect_floating_unary_near(
            expected, vec::get(tag, masked_default, lane));
        expect_floating_unary_near(
            expected, vec::get(tag, masked_zero, lane));
        expect_floating_unary_near(
            expected, vec::get(tag, masked_scalar, lane));
        expect_floating_unary_near(
            expected, vec::get(tag, masked_vector, lane));
      } else {
        EXPECT_TRUE(vec_test::values_identical(
            input, vec::get(tag, masked_default, lane)));
        EXPECT_TRUE(vec_test::values_identical(
            T{}, vec::get(tag, masked_zero, lane)));
        EXPECT_TRUE(vec_test::values_identical(
            scalar_merge, vec::get(tag, masked_scalar, lane)));
        EXPECT_TRUE(vec_test::values_identical(
            static_cast<T>(lane + 17.0F),
            vec::get(tag, masked_vector, lane)));
      }
    }
  }
}

template <typename T>
void run_floating_unary_test() {
  vec_test::for_each_scalable_shape<T>([]<vec::FloatingTag Tag>() {
    constexpr bool options = vec_test::exhaustive_options_shape<Tag>;
    verify_floating_unary<options>(Tag{});
  });
}

template <typename T>
void run_floating_unary_special_values_test() {
  using Tag = vec::ScalableTag<T>;
  const auto nan = static_cast<T>(std::numeric_limits<double>::quiet_NaN());
  const auto infinity = static_cast<T>(std::numeric_limits<double>::infinity());
  const auto neg_infinity =
      static_cast<T>(-std::numeric_limits<double>::infinity());
  const auto neg_zero = static_cast<T>(-0.0);
  const auto sqrt_pos_zero = vec::sqrt(vec::fill(Tag{}, T(0)));
  const auto sqrt_neg_zero = vec::sqrt(vec::fill(Tag{}, neg_zero));
  const auto sqrt_negative = vec::sqrt(vec::fill(Tag{}, static_cast<T>(-1)));
  const auto sqrt_nan = vec::sqrt(vec::fill(Tag{}, nan));
  const auto sqrt_infinity = vec::sqrt(vec::fill(Tag{}, infinity));
  const auto sqrt_neg_infinity = vec::sqrt(vec::fill(Tag{}, neg_infinity));

  // IEEE-754: sqrt(+0) = +0 and sqrt(-0) = -0 (the zero sign is preserved).
  EXPECT_TRUE(vec_test::values_identical(
      T(0), vec::get(Tag{}, sqrt_pos_zero, 0)));
  EXPECT_TRUE(vec_test::values_identical(
      neg_zero, vec::get(Tag{}, sqrt_neg_zero, 0)));
  EXPECT_TRUE(std::signbit(static_cast<double>(vec::get(Tag{}, sqrt_neg_zero, 0))));
  // sqrt(x < 0) = NaN, including -inf; NaN propagates.
  EXPECT_TRUE(std::isnan(static_cast<double>(vec::get(Tag{}, sqrt_negative, 0))));
  EXPECT_TRUE(std::isnan(static_cast<double>(vec::get(Tag{}, sqrt_nan, 0))));
  EXPECT_TRUE(
      std::isnan(static_cast<double>(vec::get(Tag{}, sqrt_neg_infinity, 0))));
  // sqrt(+inf) = +inf with a positive sign.
  const double pos_inf = static_cast<double>(vec::get(Tag{}, sqrt_infinity, 0));
  EXPECT_TRUE(std::isinf(pos_inf));
  EXPECT_FALSE(std::signbit(pos_inf));
}

#if defined(CPU_CAPABILITY_SVE) && defined(HAS_FIXED_SVE_BITS)

template <typename T>
void run_fixed_floating_unary_test() {
  if constexpr (!std::same_as<T, vecops::float32_t>) {
    GTEST_SKIP() << "f32 is the representative >4-word floating type";
  } else {
    constexpr vecops::nint_t word_lanes =
        FIXED_SVE_BITS / 8 / static_cast<vecops::nint_t>(sizeof(T));
    constexpr vecops::nint_t lanes = static_cast<vecops::nint_t>(
        std::bit_ceil(static_cast<std::uint64_t>(word_lanes * 4 + 1)));
    using Tag = vec::FixedTag<T, lanes>;
    EXPECT_GT(vec::num_words(Tag{}), 4);
    verify_floating_unary(Tag{});
  }
}

#endif

} // namespace vec_test::sqrt_cases
