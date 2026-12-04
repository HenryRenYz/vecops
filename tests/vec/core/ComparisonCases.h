// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once

#include <gtest/gtest.h>

#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

#include "vecops/vec/Comparison.h"
#include "vec/support/Shapes.h"
#include "vec/support/VectorCalls.h"

namespace vec_test::comparison_cases {
namespace vec = vecops::vec;

template <typename T>
void run_comparisons_test();
template <typename Op, typename T>
void run_comparison_operation_test();
template <typename T>
void run_comparison_boundaries_test();
template <typename T>
void run_classification_test();
template <typename T>
void run_fixed_comparisons_test();
template <typename T>
void run_fixed_classification_test();

template <typename T>
T comparison_value(vecops::nint_t lane, bool rhs) {
  const int pattern = static_cast<int>(lane % 6);
  if constexpr (::vecops::is_float_v<T>) {
    if (pattern == 5) return std::numeric_limits<T>::quiet_NaN();
    if (pattern == 1) return static_cast<T>(rhs ? -0.0F : 0.0F);
    const float base = static_cast<float>((lane * 7) % 19) - 8.0F;
    if (pattern < 2) return static_cast<T>(base);
    if (pattern < 4) return static_cast<T>(base + (rhs ? 1.0F : 0.0F));
    return static_cast<T>(base + (rhs ? -1.0F : 0.0F));
  } else {
    using U = std::make_unsigned_t<T>;
    const U base = static_cast<U>(lane * 17 + 5);
    const U value = pattern < 2
        ? base
        : pattern < 4
            ? static_cast<U>(base + (rhs ? 1 : 0))
            : static_cast<U>(base - (rhs ? 1 : 0));
    if constexpr (std::is_signed_v<T>) return ::vecops::bitcast<T>(value);
    else return value;
  }
}

template <typename Op, typename T>
bool expected_comparison(T x, T y) {
  if constexpr (std::same_as<Op, vec::CmpEqOp>) return x == y;
  if constexpr (std::same_as<Op, vec::CmpNeOp>) return x != y;
  if constexpr (std::same_as<Op, vec::CmpLtOp>) return x < y;
  if constexpr (std::same_as<Op, vec::CmpGtOp>) return x > y;
  if constexpr (std::same_as<Op, vec::CmpLeOp>) return x <= y;
  if constexpr (std::same_as<Op, vec::CmpGeOp>) return x >= y;
}

template <typename Op, vec::VectorTag Tag>
void verify_comparison_operation(Tag tag) {
  using T = vec::ElementOf<Tag>;
  auto a = vec::zeros(tag);
  auto b = vec::zeros(tag);
  auto input_mask = vec::mfalse(tag);
  for (vecops::nint_t lane = 0; lane < vec::size(tag); ++lane) {
    a = vec::set(tag, a, lane, comparison_value<T>(lane, false));
    b = vec::set(tag, b, lane, comparison_value<T>(lane, true));
    input_mask = vec::set(tag, input_mask, lane, (lane % 3) != 1);
  }
  const auto compared = invoke_vector(Op{}, a, b);
  const auto unmasked = invoke_vector(Op{}, a, b, vec::opt::unmasked);
  const auto masked = [&]() VECOPS_INLINE_LAMBDA {
    if constexpr (std::same_as<Op, vec::CmpNeOp> ||
                  std::same_as<Op, vec::CmpGtOp> ||
                  std::same_as<Op, vec::CmpGeOp>) {
      return invoke_vector(Op{}, a, b, vec::opt::masked(input_mask), vec::opt::zero);
    } else {
      return invoke_vector(Op{}, a, b, vec::opt::masked(input_mask));
    }
  }();
  for (vecops::nint_t lane = 0; lane < vec::size(tag); ++lane) {
    const T x = comparison_value<T>(lane, false);
    const T y = comparison_value<T>(lane, true);
    const bool expected = expected_comparison<Op>(x, y);
    const auto value = invoke_vector(vec::get, tag, compared, lane);
    EXPECT_EQ(expected, value) << "lane=" << lane;
    EXPECT_EQ(value, invoke_vector(vec::get, tag, unmasked, lane));
    EXPECT_EQ(((lane % 3) != 1) && expected, invoke_vector(vec::get, tag, masked, lane));
  }
  if constexpr (std::same_as<Op, vec::CmpEqOp>) {
    auto merge_mask = vec::mfalse(tag);
    for (vecops::nint_t lane = 0; lane < vec::size(tag); ++lane)
      merge_mask = vec::set(tag, merge_mask, lane, (lane % 4) < 2);
    const auto merged = invoke_vector(Op{}, a, b, vec::opt::masked(input_mask), vec::opt::merge(merge_mask));
    for (vecops::nint_t lane = 0; lane < vec::size(tag); ++lane) {
      const bool expected = (lane % 3) != 1
          ? comparison_value<T>(lane, false) == comparison_value<T>(lane, true)
          : (lane % 4) < 2;
      EXPECT_EQ(expected, invoke_vector(vec::get, tag, merged, lane));
    }
  }
}

template <vec::VectorTag Tag>
void verify_comparisons(Tag tag) {
  verify_comparison_operation<vec::CmpEqOp>(tag);
  verify_comparison_operation<vec::CmpNeOp>(tag);
  verify_comparison_operation<vec::CmpLtOp>(tag);
  verify_comparison_operation<vec::CmpGtOp>(tag);
  verify_comparison_operation<vec::CmpLeOp>(tag);
  verify_comparison_operation<vec::CmpGeOp>(tag);
}

/**
 * Small boundary catalog for one element type.
 *
 * Contains the signed extrema, -1/0/1, and (for floats) the IEEE specials,
 * so that a comparison implemented with the wrong signedness or a broken NaN
 * rule is caught. The generic lane harness only reaches negative integers for
 * the narrowest types, so the wide signed and unsigned types were otherwise
 * only ever compared on non-negative operands.
 */
template <typename T>
std::vector<T> comparison_boundary_values() {
  std::vector<T> values;
  if constexpr (::vecops::is_float_v<T>) {
    values = {T(0), T(-0.0), T(1), T(-1),
              std::numeric_limits<T>::infinity(),
              -std::numeric_limits<T>::infinity(),
              std::numeric_limits<T>::quiet_NaN(),
              std::numeric_limits<T>::max(),
              std::numeric_limits<T>::lowest(),
              std::numeric_limits<T>::denorm_min()};
  } else {
    values = {static_cast<T>(std::numeric_limits<T>::lowest()),
              static_cast<T>(std::numeric_limits<T>::lowest() + 1),
              static_cast<T>(-1), T(0), T(1),
              static_cast<T>(std::numeric_limits<T>::max() - 1),
              static_cast<T>(std::numeric_limits<T>::max())};
  }
  return values;
}

/** Ordered-pair comparison check over @ref comparison_boundary_values. */
template <vec::VectorTag Tag>
void verify_comparison_boundaries(Tag tag) {
  using T = vec::ElementOf<Tag>;
  const auto values = comparison_boundary_values<T>();
  for (const T x : values) {
    for (const T y : values) {
      const auto a = vec::fill(tag, x);
      const auto b = vec::fill(tag, y);
      const auto eq = vec::cmpeq(a, b);
      const auto ne = vec::cmpne(a, b);
      const auto lt = vec::cmplt(a, b);
      const auto gt = vec::cmpgt(a, b);
      const auto le = vec::cmple(a, b);
      const auto ge = vec::cmpge(a, b);
      for (vecops::nint_t lane = 0; lane < vec::size(tag); ++lane) {
        EXPECT_EQ(x == y, vec::get(tag, eq, lane));
        EXPECT_EQ(x != y, vec::get(tag, ne, lane));
        EXPECT_EQ(x < y, vec::get(tag, lt, lane));
        EXPECT_EQ(x > y, vec::get(tag, gt, lane));
        EXPECT_EQ(x <= y, vec::get(tag, le, lane));
        EXPECT_EQ(x >= y, vec::get(tag, ge, lane));
      }
    }
  }
}

template <typename T>
void run_comparisons_test() {
  vec_test::for_each_scalable_shape<T>([]<vec::VectorTag Tag>() {
    verify_comparisons(Tag{});
  });
}

template <typename Op, typename T>
void run_comparison_operation_test() {
  vec_test::for_each_scalable_shape<T>([]<vec::VectorTag Tag>() {
    verify_comparison_operation<Op>(Tag{});
  });
}

template <typename T>
void run_comparison_boundaries_test() {
  vec_test::for_each_scalable_shape<T>([]<vec::VectorTag Tag>() {
    verify_comparison_boundaries(Tag{});
  });
}

template <typename T>
T classification_value(vecops::nint_t lane) {
  switch (lane % 11) {
    case 0: return std::numeric_limits<T>::quiet_NaN();
    case 1: return std::numeric_limits<T>::infinity();
    case 2: return -std::numeric_limits<T>::infinity();
    case 3: return std::numeric_limits<T>::max();
    case 4: return static_cast<T>(-17.25);
    case 5: return static_cast<T>(-0.0);
    case 6: return static_cast<T>(0.0);
    case 7: return std::numeric_limits<T>::denorm_min();
    case 8: return static_cast<T>(-std::numeric_limits<T>::denorm_min());
    case 9: return std::numeric_limits<T>::min();
    default: return -std::numeric_limits<T>::quiet_NaN();
  }
}

template <vec::VectorTag Tag>
void verify_classification(Tag tag) {
  using T = vec::ElementOf<Tag>;
  auto value = vec::zeros(tag);
  auto input_mask = vec::mfalse(tag);
  auto merge_mask = vec::mfalse(tag);
  for (vecops::nint_t lane = 0; lane < vec::size(tag); ++lane) {
    value = vec::set(tag, value, lane, classification_value<T>(lane));
    input_mask = vec::set(tag, input_mask, lane, (lane % 2) == 0);
    merge_mask = vec::set(tag, merge_mask, lane, (lane % 3) == 0);
  }

  const auto nan = vec::isnan(value);
  const auto pos = vec::isposinf(value);
  const auto neg = vec::isneginf(value);
  const auto inf = vec::isinf(value);
  const auto finite = vec::isfinite(value);
  const auto normal = vec::isnormal(value);
  const auto sign = vec::signbit(value);
  const auto unmasked_nan = vec::isnan(value, vec::opt::unmasked);
  const auto unmasked_pos = vec::isposinf(value, vec::opt::unmasked);
  const auto unmasked_neg = vec::isneginf(value, vec::opt::unmasked);
  const auto unmasked_inf = vec::isinf(value, vec::opt::unmasked);
  const auto unmasked_finite = vec::isfinite(value, vec::opt::unmasked);
  const auto unmasked_normal = vec::isnormal(value, vec::opt::unmasked);
  const auto unmasked_sign = vec::signbit(value, vec::opt::unmasked);
  const auto masked_nan = vec::isnan(
      value, vec::opt::masked(input_mask));
  const auto masked_pos = vec::isposinf(
      value, vec::opt::masked(input_mask), vec::opt::zero);
  const auto masked_neg = vec::isneginf(
      value, vec::opt::masked(input_mask));
  const auto masked_inf = vec::isinf(
      value, vec::opt::masked(input_mask), vec::opt::zero);
  const auto masked_finite = vec::isfinite(
      value, vec::opt::masked(input_mask));
  const auto masked_normal = vec::isnormal(
      value, vec::opt::masked(input_mask), vec::opt::zero);
  const auto masked_sign = vec::signbit(
      value, vec::opt::masked(input_mask));
  const auto merged_nan = vec::isnan(
      value,
      vec::opt::masked(input_mask),
      vec::opt::merge(merge_mask));

  for (vecops::nint_t lane = 0; lane < vec::size(tag); ++lane) {
    const T x = classification_value<T>(lane);
    const double widened = static_cast<double>(x);
    const bool expected_nan = std::isnan(widened);
    const bool expected_pos = std::isinf(widened) && !std::signbit(widened);
    const bool expected_neg = std::isinf(widened) && std::signbit(widened);
    const bool expected_inf = std::isinf(widened);
    const bool expected_finite = std::isfinite(widened);
    const bool expected_normal = expected_finite && x != static_cast<T>(0) &&
        static_cast<T>(std::abs(static_cast<double>(x))) >=
            std::numeric_limits<T>::min();
    const bool expected_sign = std::signbit(widened);
    const bool active = (lane % 2) == 0;
    EXPECT_EQ(expected_nan, vec::get(tag, nan, lane)) << "lane=" << lane;
    EXPECT_EQ(expected_pos, vec::get(tag, pos, lane)) << "lane=" << lane;
    EXPECT_EQ(expected_neg, vec::get(tag, neg, lane)) << "lane=" << lane;
    EXPECT_EQ(expected_inf, vec::get(tag, inf, lane)) << "lane=" << lane;
    EXPECT_EQ(expected_finite, vec::get(tag, finite, lane)) << "lane=" << lane;
    EXPECT_EQ(expected_normal, vec::get(tag, normal, lane)) << "lane=" << lane;
    EXPECT_EQ(expected_sign, vec::get(tag, sign, lane)) << "lane=" << lane;
    EXPECT_EQ(vec::get(tag, nan, lane), vec::get(tag, unmasked_nan, lane));
    EXPECT_EQ(vec::get(tag, pos, lane), vec::get(tag, unmasked_pos, lane));
    EXPECT_EQ(vec::get(tag, neg, lane), vec::get(tag, unmasked_neg, lane));
    EXPECT_EQ(vec::get(tag, inf, lane), vec::get(tag, unmasked_inf, lane));
    EXPECT_EQ(
        vec::get(tag, finite, lane), vec::get(tag, unmasked_finite, lane));
    EXPECT_EQ(
        vec::get(tag, normal, lane), vec::get(tag, unmasked_normal, lane));
    EXPECT_EQ(vec::get(tag, sign, lane), vec::get(tag, unmasked_sign, lane));
    EXPECT_EQ(active && expected_nan, vec::get(tag, masked_nan, lane));
    EXPECT_EQ(active && expected_pos, vec::get(tag, masked_pos, lane));
    EXPECT_EQ(active && expected_neg, vec::get(tag, masked_neg, lane));
    EXPECT_EQ(active && expected_inf, vec::get(tag, masked_inf, lane));
    EXPECT_EQ(
        active && expected_finite, vec::get(tag, masked_finite, lane));
    EXPECT_EQ(
        active && expected_normal, vec::get(tag, masked_normal, lane));
    EXPECT_EQ(active && expected_sign, vec::get(tag, masked_sign, lane));
    EXPECT_EQ(
        active ? expected_nan : (lane % 3) == 0,
        vec::get(tag, merged_nan, lane));
  }
}

template <typename T>
void run_classification_test() {
  vec_test::for_each_scalable_shape<T>([]<vec::VectorTag Tag>() {
    verify_classification(Tag{});
  });
}

#if defined(CPU_CAPABILITY_SVE) && defined(HAS_FIXED_SVE_BITS)

template <typename T>
void run_fixed_comparisons_test() {
  constexpr vecops::nint_t word_lanes =
      FIXED_SVE_BITS / 8 / static_cast<vecops::nint_t>(sizeof(T));
  constexpr vecops::nint_t lanes = static_cast<vecops::nint_t>(
      std::bit_ceil(static_cast<std::uint64_t>(word_lanes * 4 + 1)));
  using Tag = vec::FixedTag<T, lanes>;
  EXPECT_GT(vec::num_words(Tag{}), 4);
  verify_comparisons(Tag{});
}

template <typename T>
void run_fixed_classification_test() {
  constexpr vecops::nint_t word_lanes =
      FIXED_SVE_BITS / 8 / static_cast<vecops::nint_t>(sizeof(T));
  constexpr vecops::nint_t lanes = static_cast<vecops::nint_t>(
      std::bit_ceil(static_cast<std::uint64_t>(word_lanes * 4 + 1)));
  using Tag = vec::FixedTag<T, lanes>;
  EXPECT_GT(vec::num_words(Tag{}), 4);
  verify_classification(Tag{});
}

#endif

} // namespace vec_test::comparison_cases
