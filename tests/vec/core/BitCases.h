// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once

#include <gtest/gtest.h>

#include <bit>
#include <cstdint>
#include <limits>
#include <type_traits>

#include "vecops/vec/Bit.h"
#include "vec/support/Shapes.h"
#include "vec/support/VectorCalls.h"

namespace vec_test::bit_cases {
namespace vec = vecops::vec;

template <typename T>
void run_bit_operations_test();

template <typename T>
void run_fixed_bit_operations_test();

template <typename T>
using UnsignedBits = std::make_unsigned_t<T>;

template <typename T>
UnsignedBits<T> bits_of(T value) {
  if constexpr (std::is_signed_v<T>)
    return ::vecops::bitcast<UnsignedBits<T>>(value);
  else
    return value;
}

template <typename T>
T from_bits(UnsignedBits<T> value) {
  if constexpr (std::is_signed_v<T>) return ::vecops::bitcast<T>(value);
  else return value;
}

template <typename T>
T bit_operand(vecops::nint_t lane, bool rhs) {
  using U = UnsignedBits<T>;
  constexpr int width = std::numeric_limits<U>::digits;
  U value = static_cast<U>(
      rhs ? (U{0x5b} + static_cast<U>(lane * 37))
          : (U{0xa6} ^ static_cast<U>(lane * 53)));
  value ^= static_cast<U>(U{1} << (lane % width));
  if (!rhs && lane % 3 == 0)
    value |= static_cast<U>(U{1} << (width - 1));
  return from_bits<T>(value);
}

template <typename T>
T expected_shift_left(T value, int count) {
  using U = UnsignedBits<T>;
  constexpr int width = std::numeric_limits<U>::digits;
  if (count >= width) return T{};
  return from_bits<T>(static_cast<U>(bits_of(value) << count));
}

template <typename T>
T expected_shift_right(T value, int count) {
  using U = UnsignedBits<T>;
  constexpr int width = std::numeric_limits<U>::digits;
  const U bits = bits_of(value);
  if constexpr (std::is_unsigned_v<T>) {
    return count >= width ? T{} : static_cast<T>(bits >> count);
  } else {
    const bool negative = (bits >> (width - 1)) != 0;
    if (count >= width)
      return from_bits<T>(negative ? std::numeric_limits<U>::max() : U{});
    if (count == 0) return value;
    U result = static_cast<U>(bits >> count);
    if (negative)
      result |= static_cast<U>(
          std::numeric_limits<U>::max() << (width - count));
    return from_bits<T>(result);
  }
}

template <typename Op, typename T>
T expected_bit_count(T value) {
  using U = UnsignedBits<T>;
  const U bits = bits_of(value);
  int count;
  if constexpr (std::same_as<Op, vec::PopCountOp>)
    count = std::popcount(bits);
  else if constexpr (std::same_as<Op, vec::CountLeadingZeroOp>)
    count = std::countl_zero(bits);
  else if constexpr (std::same_as<Op, vec::CountLeadingOneOp>)
    count = std::countl_one(bits);
  else if constexpr (std::same_as<Op, vec::CountTrailingZeroOp>)
    count = std::countr_zero(bits);
  else
    count = std::countr_one(bits);
  return from_bits<T>(static_cast<U>(count));
}

template <typename Op, typename T>
T expected_rotate(T value, int count) {
  using U = UnsignedBits<T>;
  if constexpr (std::same_as<Op, vec::RotateLeftOp>)
    return from_bits<T>(std::rotl(bits_of(value), count));
  else
    return from_bits<T>(std::rotr(bits_of(value), count));
}

template <vec::IntegerTag Tag>
void verify_bit_operations(Tag tag) {
  using T = vec::ElementOf<Tag>;
  using U = UnsignedBits<T>;
  auto a = invoke_vector(vec::zeros, tag);
  auto b = invoke_vector(vec::zeros, tag);
  auto defaults = invoke_vector(vec::zeros, tag);
  auto mask = invoke_vector(vec::mfalse, tag);
  for (vecops::nint_t lane = 0; lane < vec::size(tag); ++lane) {
    a = invoke_vector(vec::set, tag, a, lane, bit_operand<T>(lane, false));
    b = invoke_vector(vec::set, tag, b, lane, bit_operand<T>(lane, true));
    defaults = invoke_vector(vec::set, tag, defaults, lane, bit_operand<T>(lane + 11, true));
    mask = invoke_vector(vec::set, tag, mask, lane, lane % 3 != 1);
  }

  const auto and_value = invoke_vector(vec::bit_and, a, b);
  const auto or_value = invoke_vector(vec::bit_or, a, b);
  const auto xor_value = invoke_vector(vec::bit_xor, a, b);
  const auto andnot_value = invoke_vector(vec::bit_andnot, a, b);
  const auto not_value = invoke_vector(vec::bit_not, a);
  const auto unmasked_and =
      invoke_vector(vec::bit_and, a, b, vec::opt::unmasked);
  const auto unmasked_or = invoke_vector(vec::bit_or, a, b, vec::opt::unmasked);
  const auto unmasked_xor = invoke_vector(vec::bit_xor, a, b, vec::opt::unmasked);
  const auto unmasked_andnot =
      invoke_vector(vec::bit_andnot, a, b, vec::opt::unmasked);
  const auto unmasked_not = invoke_vector(vec::bit_not, a, vec::opt::unmasked);
  const T scalar_merge = bit_operand<T>(29, true);
  const auto masked_and = invoke_vector(vec::bit_and, a, b, vec::opt::masked(mask));
  const auto masked_or = invoke_vector(vec::bit_or,
      a, b, vec::opt::masked(mask), vec::opt::zero);
  const auto masked_xor = invoke_vector(vec::bit_xor,
      a, b, vec::opt::masked(mask), vec::opt::merge(scalar_merge));
  const auto masked_andnot = invoke_vector(vec::bit_andnot,
      a, b, vec::opt::masked(mask), vec::opt::merge(defaults));
  const auto masked_not = invoke_vector(vec::bit_not, a, vec::opt::masked(mask));
  const auto zero_not = invoke_vector(vec::bit_not,
      a, vec::opt::masked(mask), vec::opt::zero);
  const auto scalar_not = invoke_vector(vec::bit_not,
      a, vec::opt::masked(mask), vec::opt::merge(scalar_merge));
  const auto vector_not = invoke_vector(vec::bit_not,
      a, vec::opt::masked(mask), vec::opt::merge(defaults));

  for (vecops::nint_t lane = 0; lane < vec::size(tag); ++lane) {
    const T av = bit_operand<T>(lane, false);
    const T bv = bit_operand<T>(lane, true);
    const T dv = bit_operand<T>(lane + 11, true);
    const U ua = bits_of(av);
    const U ub = bits_of(bv);
    const bool active = lane % 3 != 1;
    const T expected_and = from_bits<T>(static_cast<U>(ua & ub));
    const T expected_or = from_bits<T>(static_cast<U>(ua | ub));
    const T expected_xor = from_bits<T>(static_cast<U>(ua ^ ub));
    const T expected_andnot = from_bits<T>(static_cast<U>((~ua) & ub));
    const T expected_not = from_bits<T>(static_cast<U>(~ua));

    EXPECT_EQ(expected_and, invoke_vector(vec::get, tag, and_value, lane)) << "lane=" << lane;
    EXPECT_EQ(expected_or, invoke_vector(vec::get, tag, or_value, lane)) << "lane=" << lane;
    EXPECT_EQ(expected_xor, invoke_vector(vec::get, tag, xor_value, lane)) << "lane=" << lane;
    EXPECT_EQ(expected_andnot, invoke_vector(vec::get, tag, andnot_value, lane)) << "lane=" << lane;
    EXPECT_EQ(expected_not, invoke_vector(vec::get, tag, not_value, lane)) << "lane=" << lane;
    EXPECT_EQ(invoke_vector(vec::get, tag, and_value, lane),
              invoke_vector(vec::get, tag, unmasked_and, lane));
    EXPECT_EQ(invoke_vector(vec::get, tag, or_value, lane),
              invoke_vector(vec::get, tag, unmasked_or, lane));
    EXPECT_EQ(invoke_vector(vec::get, tag, xor_value, lane),
              invoke_vector(vec::get, tag, unmasked_xor, lane));
    EXPECT_EQ(invoke_vector(vec::get, tag, andnot_value, lane),
              invoke_vector(vec::get, tag, unmasked_andnot, lane));
    EXPECT_EQ(invoke_vector(vec::get, tag, not_value, lane),
              invoke_vector(vec::get, tag, unmasked_not, lane));
    EXPECT_EQ(active ? expected_and : av, invoke_vector(vec::get, tag, masked_and, lane));
    EXPECT_EQ(active ? expected_or : T{}, invoke_vector(vec::get, tag, masked_or, lane));
    EXPECT_EQ(active ? expected_xor : scalar_merge,
              invoke_vector(vec::get, tag, masked_xor, lane));
    EXPECT_EQ(active ? expected_andnot : dv,
              invoke_vector(vec::get, tag, masked_andnot, lane));
    EXPECT_EQ(active ? expected_not : av, invoke_vector(vec::get, tag, masked_not, lane));
    EXPECT_EQ(active ? expected_not : T{}, invoke_vector(vec::get, tag, zero_not, lane));
    EXPECT_EQ(active ? expected_not : scalar_merge,
              invoke_vector(vec::get, tag, scalar_not, lane));
    EXPECT_EQ(active ? expected_not : dv, invoke_vector(vec::get, tag, vector_not, lane));
  }

  constexpr int width = std::numeric_limits<U>::digits;
  for (const int count : {0, 1, width - 1, width, width + 5}) {
    const auto left = invoke_vector(vec::shl, a, count);
    const auto right = invoke_vector(vec::shr, a, count);
    const auto unmasked_left =
        invoke_vector(vec::shl, a, count, vec::opt::unmasked);
    const auto unmasked_right =
        invoke_vector(vec::shr, a, count, vec::opt::unmasked);
    const auto masked_left = invoke_vector(vec::shl,
        a, count, vec::opt::masked(mask));
    const auto zero_right = invoke_vector(vec::shr,
        a, count, vec::opt::masked(mask), vec::opt::zero);
    const auto scalar_left = invoke_vector(vec::shl,
        a, count, vec::opt::masked(mask), vec::opt::merge(scalar_merge));
    const auto vector_right = invoke_vector(vec::shr,
        a, count, vec::opt::masked(mask), vec::opt::merge(defaults));
    for (vecops::nint_t lane = 0; lane < vec::size(tag); ++lane) {
      const T av = bit_operand<T>(lane, false);
      const bool active = lane % 3 != 1;
      const T expected_left = expected_shift_left(av, count);
      const T expected_right = expected_shift_right(av, count);
      EXPECT_EQ(expected_left, invoke_vector(vec::get, tag, left, lane))
          << "left lane=" << lane << ", count=" << count;
      EXPECT_EQ(expected_right, invoke_vector(vec::get, tag, right, lane))
          << "right lane=" << lane << ", count=" << count;
      EXPECT_EQ(invoke_vector(vec::get, tag, left, lane),
                invoke_vector(vec::get, tag, unmasked_left, lane));
      EXPECT_EQ(invoke_vector(vec::get, tag, right, lane),
                invoke_vector(vec::get, tag, unmasked_right, lane));
      EXPECT_EQ(active ? expected_left : av,
                invoke_vector(vec::get, tag, masked_left, lane));
      EXPECT_EQ(active ? expected_right : T{},
                invoke_vector(vec::get, tag, zero_right, lane));
      EXPECT_EQ(active ? expected_left : scalar_merge,
                invoke_vector(vec::get, tag, scalar_left, lane));
      EXPECT_EQ(active ? expected_right : bit_operand<T>(lane + 11, true),
                invoke_vector(vec::get, tag, vector_right, lane));
    }
  }

  auto counts = invoke_vector(vec::zeros, tag);
  for (vecops::nint_t lane = 0; lane < vec::size(tag); ++lane)
    counts = invoke_vector(vec::set,
        tag, counts, lane, static_cast<T>(lane % (width + 2)));
  const auto const_left = invoke_vector(vec::shl, a, vecops::meta::cint<3>);
  const auto const_right = invoke_vector(vec::shr,
      a, vecops::meta::cint<3>,
      vec::opt::masked(mask), vec::opt::zero);
  const auto const_zero_left = invoke_vector(vec::shl, a, vecops::meta::cint<0>);
  const auto const_oversized_left =
      invoke_vector(vec::shl, a, vecops::meta::cint<width + 5>);
  const auto const_oversized_right =
      invoke_vector(vec::shr, a, vecops::meta::cint<width + 5>);
  const int runtime_count = 2;
  const auto scalar_runtime_left = invoke_vector(vec::shl, a, runtime_count);
  const auto scalar_runtime_right = invoke_vector(vec::shr,
      a, runtime_count, vec::opt::unmasked);
  const auto lane_left = invoke_vector(vec::shl, a, counts);
  const auto lane_right = invoke_vector(vec::shr, a, counts);
  const auto masked_lane_left = invoke_vector(vec::shl,
      a, counts, vec::opt::masked(mask), vec::opt::merge(defaults));
  const auto masked_lane_right = invoke_vector(vec::shr,
      a, counts, vec::opt::masked(mask), vec::opt::zero);
  for (vecops::nint_t lane = 0; lane < vec::size(tag); ++lane) {
    const T av = bit_operand<T>(lane, false);
    const T dv = bit_operand<T>(lane + 11, true);
    const bool active = lane % 3 != 1;
    const int count = static_cast<int>(lane % (width + 2));
    EXPECT_EQ(expected_shift_left(av, 3), invoke_vector(vec::get, tag, const_left, lane));
    EXPECT_EQ(active ? expected_shift_right(av, 3) : T{},
              invoke_vector(vec::get, tag, const_right, lane));
    EXPECT_EQ(av, invoke_vector(vec::get, tag, const_zero_left, lane));
    EXPECT_EQ(T{}, invoke_vector(vec::get, tag, const_oversized_left, lane));
    EXPECT_EQ(expected_shift_right(av, width + 5),
              invoke_vector(vec::get, tag, const_oversized_right, lane));
    EXPECT_EQ(
        expected_shift_left(av, 2),
        invoke_vector(vec::get, tag, scalar_runtime_left, lane));
    EXPECT_EQ(expected_shift_right(av, 2),
              invoke_vector(vec::get, tag, scalar_runtime_right, lane));
    EXPECT_EQ(expected_shift_left(av, count),
              invoke_vector(vec::get, tag, lane_left, lane));
    EXPECT_EQ(expected_shift_right(av, count),
              invoke_vector(vec::get, tag, lane_right, lane));
    EXPECT_EQ(active ? expected_shift_left(av, count) : dv,
              invoke_vector(vec::get, tag, masked_lane_left, lane));
    EXPECT_EQ(active ? expected_shift_right(av, count) : T{},
              invoke_vector(vec::get, tag, masked_lane_right, lane));
  }

  const auto zero_counts = invoke_vector(vec::countl_zero, invoke_vector(vec::zeros, tag));
  const auto zero_trailing = invoke_vector(vec::countr_zero, invoke_vector(vec::zeros, tag));
  const auto all_ones = invoke_vector(vec::fill, tag, from_bits<T>(std::numeric_limits<U>::max()));
  const auto one_leading = invoke_vector(vec::countl_one, all_ones);
  const auto one_trailing = invoke_vector(vec::countr_one, all_ones);
  for (vecops::nint_t lane = 0; lane < vec::size(tag); ++lane) {
    const T expected_width = from_bits<T>(static_cast<U>(width));
    EXPECT_EQ(expected_width, invoke_vector(vec::get, tag, zero_counts, lane));
    EXPECT_EQ(expected_width, invoke_vector(vec::get, tag, zero_trailing, lane));
    EXPECT_EQ(expected_width, invoke_vector(vec::get, tag, one_leading, lane));
    EXPECT_EQ(expected_width, invoke_vector(vec::get, tag, one_trailing, lane));
  }

  const auto pop = invoke_vector(vec::popcount, a);
  const auto leading_zero = invoke_vector(vec::countl_zero, tag, a);
  const auto leading_one = invoke_vector(vec::countl_one, a);
  const auto trailing_zero = invoke_vector(vec::countr_zero, a);
  const auto trailing_one = invoke_vector(vec::countr_one, a);
  const auto masked_pop = invoke_vector(vec::popcount, a, vec::opt::masked(mask));
  const auto zero_leading = invoke_vector(vec::countl_zero,
      a, vec::opt::masked(mask), vec::opt::zero);
  const auto scalar_trailing = invoke_vector(vec::countr_zero,
      a, vec::opt::masked(mask), vec::opt::merge(scalar_merge));
  const auto vector_leading_one = invoke_vector(vec::countl_one,
      a, vec::opt::masked(mask), vec::opt::merge(defaults));
  const auto unmasked_trailing_one =
      invoke_vector(vec::countr_one, a, vec::opt::unmasked);

  for (vecops::nint_t lane = 0; lane < vec::size(tag); ++lane) {
    const T av = bit_operand<T>(lane, false);
    const T dv = bit_operand<T>(lane + 11, true);
    const bool active = lane % 3 != 1;
    EXPECT_EQ(
        expected_bit_count<vec::PopCountOp>(av),
        invoke_vector(vec::get, tag, pop, lane));
    EXPECT_EQ(
        expected_bit_count<vec::CountLeadingZeroOp>(av),
        invoke_vector(vec::get, tag, leading_zero, lane));
    EXPECT_EQ(
        expected_bit_count<vec::CountLeadingOneOp>(av),
        invoke_vector(vec::get, tag, leading_one, lane));
    EXPECT_EQ(
        expected_bit_count<vec::CountTrailingZeroOp>(av),
        invoke_vector(vec::get, tag, trailing_zero, lane));
    EXPECT_EQ(
        expected_bit_count<vec::CountTrailingOneOp>(av),
        invoke_vector(vec::get, tag, trailing_one, lane));
    EXPECT_EQ(
        active ? expected_bit_count<vec::PopCountOp>(av) : av,
        invoke_vector(vec::get, tag, masked_pop, lane));
    EXPECT_EQ(
        active ? expected_bit_count<vec::CountLeadingZeroOp>(av) : T{},
        invoke_vector(vec::get, tag, zero_leading, lane));
    EXPECT_EQ(
        active ? expected_bit_count<vec::CountTrailingZeroOp>(av)
               : scalar_merge,
        invoke_vector(vec::get, tag, scalar_trailing, lane));
    EXPECT_EQ(
        active ? expected_bit_count<vec::CountLeadingOneOp>(av) : dv,
        invoke_vector(vec::get, tag, vector_leading_one, lane));
    EXPECT_EQ(
        expected_bit_count<vec::CountTrailingOneOp>(av),
        invoke_vector(vec::get, tag, unmasked_trailing_one, lane));
  }

  auto rotate_counts = invoke_vector(vec::zeros, tag);
  for (vecops::nint_t lane = 0; lane < vec::size(tag); ++lane) {
    const int pattern[] = {-width - 1, -1, 0, 1, width - 1,
                           width, width + 1, 2 * width + 3};
    rotate_counts = invoke_vector(vec::set,
        tag, rotate_counts, lane,
        static_cast<T>(pattern[lane % 8]));
  }
  const auto left_negative = invoke_vector(vec::rotl, a, -1);
  const auto right_oversized = invoke_vector(vec::rotr, a, width + 3);
  const auto immediate_left = invoke_vector(vec::rotl, a, vecops::meta::cint<-1>);
  const auto immediate_right =
      invoke_vector(vec::rotr, a, vecops::meta::Const<width + 1>{});
  const auto rotate_lane_left = invoke_vector(vec::rotl, a, rotate_counts);
  const auto rotate_lane_right = invoke_vector(vec::rotr, a, rotate_counts);
  const auto masked_rotate = invoke_vector(vec::rotl,
      a, rotate_counts, vec::opt::masked(mask));
  const auto zero_rotate = invoke_vector(vec::rotr,
      a, -width - 1, vec::opt::masked(mask), vec::opt::zero);
  const auto merged_rotate = invoke_vector(vec::rotl,
      a, width + 1, vec::opt::masked(mask), vec::opt::merge(defaults));

  for (vecops::nint_t lane = 0; lane < vec::size(tag); ++lane) {
    const T av = bit_operand<T>(lane, false);
    const T dv = bit_operand<T>(lane + 11, true);
    const bool active = lane % 3 != 1;
    const int lane_count = static_cast<int>(
        bits_of(invoke_vector(vec::get, tag, rotate_counts, lane)) & (width - 1));
    EXPECT_EQ(
        expected_rotate<vec::RotateLeftOp>(av, -1),
        invoke_vector(vec::get, tag, left_negative, lane));
    EXPECT_EQ(
        expected_rotate<vec::RotateRightOp>(av, width + 3),
        invoke_vector(vec::get, tag, right_oversized, lane));
    EXPECT_EQ(
        expected_rotate<vec::RotateLeftOp>(av, -1),
        invoke_vector(vec::get, tag, immediate_left, lane));
    EXPECT_EQ(
        expected_rotate<vec::RotateRightOp>(av, width + 1),
        invoke_vector(vec::get, tag, immediate_right, lane));
    EXPECT_EQ(
        expected_rotate<vec::RotateLeftOp>(av, lane_count),
        invoke_vector(vec::get, tag, rotate_lane_left, lane));
    EXPECT_EQ(
        expected_rotate<vec::RotateRightOp>(av, lane_count),
        invoke_vector(vec::get, tag, rotate_lane_right, lane));
    EXPECT_EQ(
        active ? expected_rotate<vec::RotateLeftOp>(av, lane_count) : av,
        invoke_vector(vec::get, tag, masked_rotate, lane));
    EXPECT_EQ(
        active ? expected_rotate<vec::RotateRightOp>(av, -width - 1) : T{},
        invoke_vector(vec::get, tag, zero_rotate, lane));
    EXPECT_EQ(
        active ? expected_rotate<vec::RotateLeftOp>(av, width + 1) : dv,
        invoke_vector(vec::get, tag, merged_rotate, lane));
  }
}

template <typename T>
void run_bit_operations_test() {
  vec_test::for_each_scalable_shape<T>([]<vec::IntegerTag Tag>() {
    verify_bit_operations(Tag{});
  });
}

#if defined(CPU_CAPABILITY_SVE) && defined(HAS_FIXED_SVE_BITS)

template <typename T>
void run_fixed_bit_operations_test() {
  constexpr vecops::nint_t word_lanes =
      FIXED_SVE_BITS / 8 / static_cast<vecops::nint_t>(sizeof(T));
  constexpr vecops::nint_t array_lanes = static_cast<vecops::nint_t>(
      std::bit_ceil(static_cast<std::uint64_t>(word_lanes * 4 + 1)));
  using Tag = vec::FixedTag<T, array_lanes>;

  EXPECT_GT(vec::num_words(Tag{}), 4);
  verify_bit_operations(Tag{});
}

#endif

} // namespace vec_test::bit_cases
