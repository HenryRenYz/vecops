// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once

#include <gtest/gtest.h>

#include <cmath>
#include <concepts>
#include <cstdint>
#include <limits>
#include <type_traits>

#include "vec/support/Shapes.h"
#include "vec/support/VectorCalls.h"
#include "vecops/vec/Reduction.h"

namespace vec_test::reduction_cases {
namespace vec = vecops::vec;

template <typename T>
void run_scalable_reduction_test();
template <typename T>
void run_fixed_reduction_test();
void run_reduction_options_test();
void run_reduction_skeleton_test();

namespace case_details {

template <typename V>
concept HasTaglessReduceAdd = requires(V value) {
  vec::reduce_add(value);
};

template <typename V>
concept HasTaglessReduceMax = requires(V value) {
  vec::reduce_max(value);
};

template <typename V>
concept HasTaglessReduceMin = requires(V value) {
  vec::reduce_min(value);
};

template <typename V, typename Mask>
concept HasMaskedTaglessReduceAdd = requires(V value, Mask mask) {
  vec::reduce_add(value, vec::opt::masked(mask));
};

using CanonicalReductionTag = vec::ScalableTag<float, 0>;
using CanonicalReductionVec = vec::Vec<CanonicalReductionTag>;
using CanonicalReductionMask = vec::Mask<CanonicalReductionTag>;

static_assert(!HasTaglessReduceAdd<CanonicalReductionVec>);
static_assert(!HasTaglessReduceMax<CanonicalReductionVec>);
static_assert(!HasTaglessReduceMin<CanonicalReductionVec>);
static_assert(!HasMaskedTaglessReduceAdd<
              CanonicalReductionVec, CanonicalReductionMask>);

template <typename T>
T reduction_value(vecops::nint_t lane) {
  if constexpr (::vecops::is_float_v<T>) {
    return static_cast<T>(static_cast<float>((lane % 5) - 2));
  } else if constexpr (std::is_signed_v<T>) {
    return static_cast<T>((lane % 5) - 2);
  } else {
    return static_cast<T>((lane % 5) + 1);
  }
}

template <typename T>
T wrapping_add(T a, T b) {
  if constexpr (::vecops::is_float_v<T>) {
    return static_cast<T>(a + b);
  } else {
    using U = std::make_unsigned_t<T>;
    const auto bits = [](T value) -> U {
      if constexpr (std::is_signed_v<T>) return ::vecops::bitcast<U>(value);
      else return static_cast<U>(value);
    };
    const U sum = static_cast<U>(bits(a) + bits(b));
    if constexpr (std::is_signed_v<T>) return ::vecops::bitcast<T>(sum);
    else return static_cast<T>(sum);
  }
}

template <typename T>
T max_identity() {
  if constexpr (::vecops::is_float_v<T>)
    return static_cast<T>(-std::numeric_limits<double>::infinity());
  else
    return std::numeric_limits<T>::lowest();
}

template <typename T>
T min_identity() {
  if constexpr (::vecops::is_float_v<T>)
    return static_cast<T>(std::numeric_limits<double>::infinity());
  else
    return std::numeric_limits<T>::max();
}

/**
 * IEEE special values for the floating reduction family.
 *
 * `reduce_add` propagates NaN and saturates equal-signed infinities; opposing
 * infinities produce NaN. `reduce_max`/`reduce_min` select an infinity lane
 * deterministically, while NaN and signed-zero selection is explicitly
 * backend-defined (docs/Vec.md) and is therefore not asserted.
 */
template <vec::VectorTag Tag>
void verify_floating_reduction_specials(Tag tag) {
  using T = vec::ElementOf<Tag>;
  const T inf = std::numeric_limits<T>::infinity();
  const T neg_inf = -inf;
  const T nan = std::numeric_limits<T>::quiet_NaN();
  const auto widened = [](T value) { return static_cast<double>(value); };
  const vecops::nint_t lanes = vec::size(tag);

  const auto all_pos_inf = vec::fill(tag, inf);
  const auto all_neg_inf = vec::fill(tag, neg_inf);
  EXPECT_TRUE(std::isinf(widened(invoke_vector(vec::reduce_add, tag, all_pos_inf))));
  EXPECT_FALSE(std::signbit(widened(invoke_vector(vec::reduce_add, tag, all_pos_inf))));
  EXPECT_TRUE(std::isinf(widened(invoke_vector(vec::reduce_add, tag, all_neg_inf))));
  EXPECT_TRUE(std::signbit(widened(invoke_vector(vec::reduce_add, tag, all_neg_inf))));

  auto one_nan = vec::fill(tag, T(2));
  one_nan = vec::set(tag, one_nan, 0, nan);
  EXPECT_TRUE(std::isnan(widened(invoke_vector(vec::reduce_add, tag, one_nan))));

  if (lanes > 1) {
    auto finite_plus_inf = vec::fill(tag, T(1));
    finite_plus_inf = vec::set(tag, finite_plus_inf, 0, inf);
    EXPECT_TRUE(std::isinf(widened(invoke_vector(vec::reduce_add, tag, finite_plus_inf))));
    EXPECT_FALSE(std::signbit(widened(invoke_vector(vec::reduce_add, tag, finite_plus_inf))));

    auto opposing = vec::fill(tag, inf);
    opposing = vec::set(tag, opposing, 0, neg_inf);
    EXPECT_TRUE(std::isnan(widened(invoke_vector(vec::reduce_add, tag, opposing))));

    auto mostly_finite = vec::fill(tag, T(-3));
    mostly_finite = vec::set(tag, mostly_finite, lanes - 1, inf);
    EXPECT_TRUE(std::isinf(widened(invoke_vector(vec::reduce_max, tag, mostly_finite))));
    EXPECT_FALSE(std::signbit(widened(invoke_vector(vec::reduce_max, tag, mostly_finite))));
    EXPECT_EQ(-3.0, widened(invoke_vector(vec::reduce_min, tag, mostly_finite)));

    auto mostly_negative = vec::fill(tag, T(3));
    mostly_negative = vec::set(tag, mostly_negative, lanes - 1, neg_inf);
    EXPECT_TRUE(std::isinf(widened(invoke_vector(vec::reduce_min, tag, mostly_negative))));
    EXPECT_TRUE(std::signbit(widened(invoke_vector(vec::reduce_min, tag, mostly_negative))));
    EXPECT_EQ(3.0, widened(invoke_vector(vec::reduce_max, tag, mostly_negative)));
  }
}

template <vec::VectorTag Tag>
void verify_reduction_shape(Tag tag) {
  using T = vec::ElementOf<Tag>;
  const vecops::nint_t lanes = vec::size(tag);

  // fill writes the complete physical representation. Replacing only logical
  // lanes leaves nonzero padding behind and catches subword over-reduction.
  auto add_value = vec::fill(tag, static_cast<T>(7));
  const T high_padding = [] {
    if constexpr (::vecops::is_float_v<T>) return static_cast<T>(100);
    else return std::numeric_limits<T>::max();
  }();
  const T low_padding = [] {
    if constexpr (::vecops::is_float_v<T>) return static_cast<T>(-100);
    else return std::numeric_limits<T>::lowest();
  }();
  auto max_value = vec::fill(tag, high_padding);
  auto min_value = vec::fill(tag, low_padding);
  auto all = vec::mtrue(tag);
  auto none = vec::mfalse(tag);
  auto patterned = vec::mfalse(tag);
  auto high_word = vec::mfalse(tag);
  T expected{};
  T expected_max = max_identity<T>();
  T expected_min = min_identity<T>();
  T expected_pattern{};
  T expected_pattern_max = max_identity<T>();
  T expected_pattern_min = min_identity<T>();
  T expected_high{};
  T expected_high_max = max_identity<T>();
  T expected_high_min = min_identity<T>();
  for (vecops::nint_t lane = 0; lane < lanes; ++lane) {
    const T lane_value = reduction_value<T>(lane);
    add_value = vec::set(tag, add_value, lane, lane_value);
    max_value = vec::set(tag, max_value, lane, lane_value);
    min_value = vec::set(tag, min_value, lane, lane_value);
    expected = wrapping_add(expected, lane_value);
    if (lane_value > expected_max) expected_max = lane_value;
    if (lane_value < expected_min) expected_min = lane_value;
    if ((lane % 3) != 1) {
      patterned = vec::set(tag, patterned, lane, true);
      expected_pattern = wrapping_add(expected_pattern, lane_value);
      if (lane_value > expected_pattern_max) expected_pattern_max = lane_value;
      if (lane_value < expected_pattern_min) expected_pattern_min = lane_value;
    }
    if (lane >= lanes - vec::native_word_size(tag)) {
      high_word = vec::set(tag, high_word, lane, true);
      expected_high = wrapping_add(expected_high, lane_value);
      if (lane_value > expected_high_max) expected_high_max = lane_value;
      if (lane_value < expected_high_min) expected_high_min = lane_value;
    }
  }

  EXPECT_TRUE(vec_test::values_identical(expected, invoke_vector(vec::reduce_add, tag, add_value)))
      << "lanes=" << lanes << ", words=" << vec::num_words(tag);
  EXPECT_TRUE(vec_test::values_identical(
      expected_max, invoke_vector(vec::reduce_max, tag, max_value)));
  EXPECT_TRUE(vec_test::values_identical(
      expected_min, invoke_vector(vec::reduce_min, tag, min_value)));
  EXPECT_TRUE(vec_test::values_identical(
      expected,
      invoke_vector(vec::reduce_add, tag, add_value, vec::opt::unmasked)));
  EXPECT_TRUE(vec_test::values_identical(
      expected_max,
      invoke_vector(vec::reduce_max, tag, max_value, vec::opt::unmasked)));
  EXPECT_TRUE(vec_test::values_identical(
      expected_min,
      invoke_vector(vec::reduce_min, tag, min_value, vec::opt::unmasked)));
  EXPECT_TRUE(vec_test::values_identical(
      expected, invoke_vector(vec::reduce_add, tag, add_value, vec::opt::masked(all))));
  EXPECT_TRUE(vec_test::values_identical(
      expected_max, invoke_vector(vec::reduce_max, tag, max_value, vec::opt::masked(all))));
  EXPECT_TRUE(vec_test::values_identical(
      expected_min, invoke_vector(vec::reduce_min, tag, min_value, vec::opt::masked(all))));
  EXPECT_TRUE(vec_test::values_identical(
      T{}, invoke_vector(vec::reduce_add, tag, add_value, vec::opt::masked(none))));
  EXPECT_TRUE(vec_test::values_identical(
      max_identity<T>(),
      invoke_vector(vec::reduce_max, tag, max_value, vec::opt::masked(none))));
  EXPECT_TRUE(vec_test::values_identical(
      min_identity<T>(),
      invoke_vector(vec::reduce_min, tag, min_value, vec::opt::masked(none))));
  EXPECT_TRUE(vec_test::values_identical(
      expected_pattern,
      invoke_vector(vec::reduce_add, tag, add_value, vec::opt::masked(patterned))));
  EXPECT_TRUE(vec_test::values_identical(
      expected_pattern_max,
      invoke_vector(vec::reduce_max, tag, max_value, vec::opt::masked(patterned))));
  EXPECT_TRUE(vec_test::values_identical(
      expected_pattern_min,
      invoke_vector(vec::reduce_min, tag, min_value, vec::opt::masked(patterned))));
  EXPECT_TRUE(vec_test::values_identical(
      expected_high,
      invoke_vector(vec::reduce_add, tag, add_value, vec::opt::masked(high_word))));
  EXPECT_TRUE(vec_test::values_identical(
      expected_high_max,
      invoke_vector(vec::reduce_max, tag, max_value, vec::opt::masked(high_word))));
  EXPECT_TRUE(vec_test::values_identical(
      expected_high_min,
      invoke_vector(vec::reduce_min, tag, min_value, vec::opt::masked(high_word))));

  // Select each logical lane independently, including every word boundary.
  for (vecops::nint_t selected = 0; selected < lanes; ++selected) {
    auto one = vec::mfalse(tag);
    one = vec::set(tag, one, selected, true);
    EXPECT_TRUE(vec_test::values_identical(
        reduction_value<T>(selected),
        invoke_vector(vec::reduce_add, tag, add_value, vec::opt::masked(one))))
        << "selected=" << selected << ", lanes=" << lanes
        << ", words=" << vec::num_words(tag);
    EXPECT_TRUE(vec_test::values_identical(
        reduction_value<T>(selected),
        invoke_vector(vec::reduce_max, tag, max_value, vec::opt::masked(one))));
    EXPECT_TRUE(vec_test::values_identical(
        reduction_value<T>(selected),
        invoke_vector(vec::reduce_min, tag, min_value, vec::opt::masked(one))));
  }

  if constexpr (::vecops::is_float_v<T>)
    verify_floating_reduction_specials(tag);
}

template <vec::VectorTag Tag>
void verify_integer_overflow(Tag tag) {
  using T = vec::ElementOf<Tag>;
  if constexpr (std::integral<T>) {
    const T large = std::numeric_limits<T>::max();
    auto value = vec::fill(tag, large);
    T expected{};
    for (vecops::nint_t lane = 0; lane < vec::size(tag); ++lane) {
      expected = wrapping_add(expected, large);
    }
    EXPECT_TRUE(vec_test::values_identical(
        expected, vec::reduce_add(tag, value)))
        << "overflow lanes=" << vec::size(tag)
        << ", words=" << vec::num_words(tag);
  }
}

} // namespace case_details

using namespace case_details;

template <typename T>
void run_scalable_reduction_test() {
  vec_test::for_each_scalable_shape<T>([]<vec::VectorTag Tag>() {
    verify_reduction_shape(Tag{});
  });

#if !defined(CPU_CAPABILITY_SVE) || defined(HAS_FIXED_SVE_BITS)
  // Eight words exercises ordinary word arrays beyond four entries. Sizeless
  // SVE deliberately stops at its supported x4 tuple representation.
  using EightWords = vec::ScalableTag<T, 3>;
  static_assert(vec::num_words(EightWords{}) == 8);
  verify_reduction_shape(EightWords{});
  verify_integer_overflow(EightWords{});
#endif
}

#if !defined(CPU_CAPABILITY_SVE) || defined(HAS_FIXED_SVE_BITS)
template <typename T>
void run_fixed_reduction_test() {
  verify_reduction_shape(vec::FixedTag<T, 1>{});
  verify_reduction_shape(vec::FixedTag<T, 2>{});
  verify_reduction_shape(vec::FixedTag<T, 8>{});
  verify_reduction_shape(vec::FixedTag<T, 64>{});
  verify_integer_overflow(vec::FixedTag<T, 64>{});
}
#endif

} // namespace vec_test::reduction_cases
