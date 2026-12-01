// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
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

namespace {

template <typename T>
void expect_converted_lane(T expected, T actual, vecops::nint_t lane,
                            const char* what) {
  if constexpr (::vecops::is_float_v<T>) {
    const bool expected_nan = std::isnan(static_cast<float>(expected));
    const bool actual_nan = std::isnan(static_cast<float>(actual));
    EXPECT_EQ(expected_nan, actual_nan) << what << " lane=" << lane;
    if (expected_nan) return;  // payload encoding is not part of the contract
  }
  EXPECT_TRUE(vec_test::values_identical(expected, actual))
      << what << " lane=" << lane;
}

template <typename From, typename To>
constexpr vecops::nint_t special_value_lanes =
#if defined(CPU_CAPABILITY_SVE) && !defined(HAS_FIXED_SVE_BITS)
    16 / std::max(sizeof(From), sizeof(To));
#else
    8;
#endif

template <typename From, typename To>
void verify_vector_float_to_integer_specials() {
  constexpr auto lanes = special_value_lanes<From, To>;
  using FromTag = vec::FixedTag<From, lanes>;
  using ToTag = vec::Rebind<To, FromTag>;
  static_assert(vec::size(FromTag{}) == vec::size(ToTag{}));
  const std::array<From, 8> input{
      From(0.0), From(-0.0),
      std::numeric_limits<From>::quiet_NaN(),
      std::numeric_limits<From>::infinity(),
      -std::numeric_limits<From>::infinity(),
      From(-0.75), From(1.5), From(1e30)};
  // VLA FixedTag is limited to 16 bytes on both sides. Run every
  // special input in legal chunks without relying on native vector length.
  for (vecops::nint_t offset = 0; offset < 8; offset += lanes) {
    const auto source = vec::load(FromTag{}, input.data() + offset);
    const auto implicit = vec::convert(ToTag{}, FromTag{}, source);
    const auto named = vec::convert(
        ToTag{}, FromTag{}, source, vec::cvt::ordered, vec::cvt::saturate);
    for (vecops::nint_t lane = 0; lane < lanes; ++lane) {
      const To expected =
          ::vecops::convert<To>(input[offset + lane]);
      expect_converted_lane(
          expected, vec::get(ToTag{}, implicit, lane), offset + lane, "implicit");
      expect_converted_lane(
          expected, vec::get(ToTag{}, named, lane), offset + lane, "named");
    }
  }
}

template <typename From, typename To>
void verify_vector_float_narrowing_specials() {
  constexpr auto lanes = special_value_lanes<From, To>;
  using FromTag = vec::FixedTag<From, lanes>;
  using ToTag = vec::Rebind<To, FromTag>;
  static_assert(vec::size(FromTag{}) == vec::size(ToTag{}));
  const To widest = std::numeric_limits<To>::max();
  const std::array<From, 8> input{
      From(0.0), From(-0.0),
      std::numeric_limits<From>::quiet_NaN(),
      std::numeric_limits<From>::infinity(),
      -std::numeric_limits<From>::infinity(),
      static_cast<From>(std::numeric_limits<To>::denorm_min()),
      static_cast<From>(widest),
      static_cast<From>(widest) * From(4)};
  // VLA FixedTag is limited to 16 bytes on both sides. Run every
  // special input in legal chunks without relying on native vector length.
  for (vecops::nint_t offset = 0; offset < 8; offset += lanes) {
    const auto source = vec::load(FromTag{}, input.data() + offset);
    // The default f32->bf16 value policy is allowed to flush a subnormal bf16
    // output; only opt::fp::subnormals<Preserve> promises gradual RNE. Select it
    // explicitly for that destination so the bit-exact subnormal oracle holds,
    // and leave every other destination on the default policy.
    const auto output = [&] {
      if constexpr (std::same_as<To, vecops::bfloat16_t>) {
        constexpr auto preserve =
            vec::opt::fp::subnormals<vec::fp::Subnormals::Preserve>;
        return vec::convert(ToTag{}, FromTag{}, source, preserve);
      } else {
        return vec::convert(ToTag{}, FromTag{}, source);
      }
    }();
    for (vecops::nint_t lane = 0; lane < lanes; ++lane) {
      const To expected =
          ::vecops::convert<To>(input[offset + lane]);
      expect_converted_lane(
          expected, vec::get(ToTag{}, output, lane), offset + lane, "narrow");
    }
  }
}

TEST(VecConversionSpecialValueTest, VectorFloatToIntegerSaturatesAndSanitizes) {
  verify_vector_float_to_integer_specials<float, int8_t>();
  verify_vector_float_to_integer_specials<float, uint8_t>();
  verify_vector_float_to_integer_specials<float, int16_t>();
  verify_vector_float_to_integer_specials<float, uint16_t>();
  verify_vector_float_to_integer_specials<float, int32_t>();
  verify_vector_float_to_integer_specials<float, uint32_t>();
  verify_vector_float_to_integer_specials<float, int64_t>();
  verify_vector_float_to_integer_specials<float, uint64_t>();
  verify_vector_float_to_integer_specials<double, int8_t>();
  verify_vector_float_to_integer_specials<double, uint8_t>();
  verify_vector_float_to_integer_specials<double, int16_t>();
  verify_vector_float_to_integer_specials<double, uint16_t>();
  verify_vector_float_to_integer_specials<double, int32_t>();
  verify_vector_float_to_integer_specials<double, uint32_t>();
  verify_vector_float_to_integer_specials<double, int64_t>();
  verify_vector_float_to_integer_specials<double, uint64_t>();
}

TEST(VecConversionSpecialValueTest, VectorFloatNarrowingSpecials) {
  verify_vector_float_narrowing_specials<double, float>();
  verify_vector_float_narrowing_specials<float, vecops::float16_t>();
  verify_vector_float_narrowing_specials<float, vecops::bfloat16_t>();
  verify_vector_float_narrowing_specials<vecops::float16_t, float>();
  verify_vector_float_narrowing_specials<vecops::bfloat16_t, float>();
}

template <typename ToTag, typename FromTag, typename... Options>
concept ConvertsFilteredVector = requires(
    ToTag to, FromTag from, vec::Vec<FromTag> input,
    Options... options) {
  vec::convert(to, from, input, options...);
};

using FilterFromTag = vec::ScalableTag<int16_t, -1>;
using FilterToTag = vec::Rebind<int8_t, FilterFromTag>;
using FilterMask = vec::Mask<FilterToTag>;
static_assert(ConvertsFilteredVector<
              FilterToTag, FilterFromTag,
              vec::opt::Masked<FilterMask>, vec::opt::Zero>);
static_assert(ConvertsFilteredVector<
              FilterToTag, FilterFromTag, vec::cvt::Wrap,
              vec::opt::Masked<FilterMask>,
              vec::opt::ScalarMerge<int8_t>>);
static_assert(!ConvertsFilteredVector<
              FilterToTag, FilterFromTag, FilterMask>);
static_assert(!ConvertsFilteredVector<
              FilterToTag, FilterFromTag,
              vec::opt::Unmasked, vec::opt::Zero>);

TEST(VecConversionPolicyTest, MaskedConversionHonorsPopulationAndWrap) {
  using FromTag = vec::ScalableTag<int16_t, -1>;
  using ToTag = vec::Rebind<int8_t, FromTag>;
  auto source = vec::zeros(FromTag{});
  auto mask = vec::mfalse(ToTag{});
  auto fallback = vec::zeros(ToTag{});
  for (vecops::nint_t lane = 0; lane < vec::size(FromTag{}); ++lane) {
    source = vec::set(
        FromTag{}, source, lane, static_cast<int16_t>(0x120 + lane));
    mask = vec::set(ToTag{}, mask, lane, lane % 2 == 0);
    fallback = vec::set(
        ToTag{}, fallback, lane, static_cast<int8_t>(-30 + lane));
  }

  const auto zero = vec::convert(
      ToTag{}, FromTag{}, source, vec::opt::masked(mask), vec::opt::zero);
  const auto scalar = vec::convert(
      ToTag{}, FromTag{}, source, vec::opt::merge(int8_t{-7}),
      vec::opt::masked(mask));
  const auto merged = vec::convert(
      ToTag{}, FromTag{}, source, vec::opt::masked(mask),
      vec::opt::merge(fallback));
  const auto wrapped = vec::convert(
      ToTag{}, FromTag{}, source, vec::cvt::wrap,
      vec::opt::masked(mask), vec::opt::merge(int8_t{11}));
  const auto explicitly_unmasked = vec::convert(
      ToTag{}, FromTag{}, source, vec::opt::unmasked);

  for (vecops::nint_t lane = 0; lane < vec::size(ToTag{}); ++lane) {
    const auto input = vec::get(FromTag{}, source, lane);
    const auto saturated = ::vecops::convert<int8_t>(input);
    const bool active = lane % 2 == 0;
    EXPECT_EQ(active ? saturated : int8_t{}, vec::get(ToTag{}, zero, lane));
    EXPECT_EQ(active ? saturated : int8_t{-7},
              vec::get(ToTag{}, scalar, lane));
    EXPECT_EQ(active ? saturated : vec::get(ToTag{}, fallback, lane),
              vec::get(ToTag{}, merged, lane));
    EXPECT_EQ(active ? ::vecops::wrap_convert<int8_t>(input) : int8_t{11},
              vec::get(ToTag{}, wrapped, lane));
    EXPECT_EQ(saturated, vec::get(ToTag{}, explicitly_unmasked, lane));
  }
}

} // namespace
