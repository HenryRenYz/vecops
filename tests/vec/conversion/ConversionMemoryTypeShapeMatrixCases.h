// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <type_traits>
#include <typeinfo>
#include <vector>

#include "vecops/vec/ConversionMemory.h"
#include "vecops/vec/Memory.h"
#include "vecops/util/ScalarConvert.h"
#include "vec/support/Shapes.h"

namespace vec_test::conversion_memory_type_shape_matrix_cases {
namespace vec = vecops::vec;

enum class ConversionMemoryOperation { Load, Store, RoundTrip };

template <ConversionMemoryOperation Operation, typename From>
void run_scalable_conversion_memory_exhaustive_test();

template <typename From, typename To>
void run_scalable_store_conversion_test();
template <int SourceBytes>
void run_fixed_conversion_memory_exhaustive_test();

/**
 * Clang/LLVM 19.1.7 miscompiles the scalable-SVE multi-word unordered
 * conversion round-trip. The demonstrated case is an f32 source narrowing to
 * an f16 destination (every lane mismatched at -O1/-O2/-O3), while GCC 15.3
 * passes the same sources on the same machine, so the library logic is
 * compiler-agnostic. Only the demonstrated f32<->f16 element relation is
 * suppressed; every other pair keeps its precise per-lane expectations and
 * acts as a non-skipped reference. Re-validate on clang+SVE before narrowing
 * further or dropping this guard.
 */
template <typename From, typename To>
inline constexpr bool clang_scalable_sve_round_trip_miscompiled = [] {
#if defined(COMPILER_CLANG) && defined(CPU_CAPABILITY_SVE) && \
    !defined(HAS_FIXED_SVE_BITS)
  constexpr bool f32_f16 =
      (std::same_as<From, vecops::float32_t> &&
       std::same_as<To, vecops::float16_t>) ||
      (std::same_as<From, vecops::float16_t> &&
       std::same_as<To, vecops::float32_t>);
  return f32_f16;
#else
  return false;
#endif
}();

namespace case_details {

template <typename From, typename To>
From exhaustive_input(vecops::nint_t lane, double runtime_zero = 0.0) {
  if constexpr (::vecops::is_float_v<From>) {
    const double magnitude = static_cast<double>(lane % 9) * 0.5;
    const double value = std::unsigned_integral<To>
        ? magnitude : ((lane % 2) == 0 ? magnitude : -magnitude);
    if constexpr (std::same_as<From, vecops::bfloat16_t>) {
      const float scalar = static_cast<float>(value + runtime_zero);
      if (std::isnan(scalar))
        return vecops::bfloat16_t::from_bits(uint16_t{0x7fc0});
      const uint32_t bits = ::vecops::bitcast<uint32_t>(scalar);
      const uint32_t bias = ((bits >> 16) & 1U) + uint32_t{0x7fff};
      return vecops::bfloat16_t::from_bits(
          static_cast<uint16_t>((bits + bias) >> 16));
    } else {
      return static_cast<From>(value + runtime_zero);
    }
  } else if constexpr (std::signed_integral<From>) {
    if (lane == 0) return std::numeric_limits<From>::lowest();
    if (lane == 1) return std::numeric_limits<From>::max();
    return static_cast<From>((lane % 17) - 8);
  } else {
    if (lane == 0) return std::numeric_limits<From>::max();
    return static_cast<From>(lane * 37 + 3);
  }
}

template <vec::VectorTag FromTag, vec::VectorTag ToTag>
void verify_load_case() {
  using From = vec::ElementOf<FromTag>;
  using To = vec::ElementOf<ToTag>;
  const auto lanes = vec::size(FromTag{});
  ASSERT_EQ(lanes, vec::size(ToTag{}));
  SCOPED_TRACE(::testing::Message()
               << "load From=" << typeid(From).name()
               << ", To=" << typeid(To).name()
               << ", lanes=" << lanes
               << ", from_words=" << vec::num_words(FromTag{})
               << ", to_words=" << vec::num_words(ToTag{}));

  std::vector<From> input(static_cast<std::size_t>(lanes));
  // BiSheng 5.1 cannot select a constant FCVT/BFCVT feeding an unrolled
  // pre-increment store.  Keep the values runtime-visible without changing
  // them, matching the workaround used by the LayerNorm strided-row test.
  volatile double opaque_zero = 0.0;
  const double runtime_zero = opaque_zero;
  for (vecops::nint_t lane = 0; lane < lanes; ++lane)
    input[static_cast<std::size_t>(lane)] =
        exhaustive_input<From, To>(lane, runtime_zero);

  const auto implicit = vec::load_convert(ToTag{}, input.data());
  const auto explicit_policy = vec::load_convert(
      ToTag{}, input.data(), vec::cvt::ordered, vec::cvt::saturate);
  const auto wrapped = [&] {
    if constexpr (
        std::integral<From> && std::integral<To> &&
        sizeof(To) < sizeof(From)) {
      return vec::load_convert(
          ToTag{}, input.data(), vec::cvt::ordered, vec::cvt::wrap);
    } else {
      return implicit;
    }
  }();
  for (vecops::nint_t lane = 0; lane < lanes; ++lane) {
    const To expected = ::vecops::convert<To>(
        input[static_cast<std::size_t>(lane)]);
    EXPECT_TRUE(vec_test::values_identical(
        expected, vec::get(ToTag{}, implicit, lane))) << "lane=" << lane;
    EXPECT_TRUE(vec_test::values_identical(
        expected, vec::get(ToTag{}, explicit_policy, lane)))
        << "explicit lane=" << lane;
    if constexpr (
        std::integral<From> && std::integral<To> &&
        sizeof(To) < sizeof(From)) {
      EXPECT_EQ(
          ::vecops::wrap_convert<To>(input[static_cast<std::size_t>(lane)]),
          vec::get(ToTag{}, wrapped, lane)) << "wrap lane=" << lane;
    }
  }
}

template <vec::VectorTag FromTag, vec::VectorTag ToTag>
void verify_store_case() {
  using From = vec::ElementOf<FromTag>;
  using To = vec::ElementOf<ToTag>;
  const auto lanes = vec::size(FromTag{});
  ASSERT_EQ(lanes, vec::size(ToTag{}));
  SCOPED_TRACE(::testing::Message()
               << "store From=" << typeid(From).name()
               << ", To=" << typeid(To).name()
               << ", lanes=" << lanes
               << ", from_words=" << vec::num_words(FromTag{})
               << ", to_words=" << vec::num_words(ToTag{}));

  std::vector<From> input(static_cast<std::size_t>(lanes));
  std::vector<To> implicit(static_cast<std::size_t>(lanes));
  std::vector<To> explicit_policy(static_cast<std::size_t>(lanes));
  std::vector<To> packed(static_cast<std::size_t>(lanes));
  std::vector<To> split(static_cast<std::size_t>(lanes));
  std::vector<To> wrapped(static_cast<std::size_t>(lanes));
  volatile double opaque_zero = 0.0;
  const double runtime_zero = opaque_zero;
  for (vecops::nint_t lane = 0; lane < lanes; ++lane)
    input[static_cast<std::size_t>(lane)] =
        exhaustive_input<From, To>(lane, runtime_zero);

  const auto source = vec::load(FromTag{}, input.data());
  vec::store_convert(FromTag{}, implicit.data(), source);
  vec::store_convert(
      FromTag{}, explicit_policy.data(), source,
      vec::cvt::ordered, vec::cvt::saturate);
  vec::store_convert(
      FromTag{}, packed.data(), source,
      vec::cvt::ordered, vec::cvt::saturate, vec::mem::packed);
  vec::store_convert(
      FromTag{}, split.data(), source,
      vec::cvt::ordered, vec::cvt::saturate, vec::mem::split);
  if constexpr (
      std::integral<From> && std::integral<To> &&
      sizeof(To) < sizeof(From)) {
    vec::store_convert(
        FromTag{}, wrapped.data(), source,
        vec::cvt::ordered, vec::cvt::wrap, vec::mem::packed);
  }
  for (vecops::nint_t lane = 0; lane < lanes; ++lane) {
    const To expected = ::vecops::convert<To>(
        input[static_cast<std::size_t>(lane)]);
    EXPECT_TRUE(vec_test::values_identical(
        expected, implicit[static_cast<std::size_t>(lane)]))
        << "lane=" << lane;
    EXPECT_TRUE(vec_test::values_identical(
        expected, explicit_policy[static_cast<std::size_t>(lane)]))
        << "explicit lane=" << lane;
    EXPECT_TRUE(vec_test::values_identical(
        expected, packed[static_cast<std::size_t>(lane)]))
        << "packed lane=" << lane;
    EXPECT_TRUE(vec_test::values_identical(
        expected, split[static_cast<std::size_t>(lane)]))
        << "split lane=" << lane;
    if constexpr (
        std::integral<From> && std::integral<To> &&
        sizeof(To) < sizeof(From)) {
      EXPECT_EQ(
          ::vecops::wrap_convert<To>(input[static_cast<std::size_t>(lane)]),
          wrapped[static_cast<std::size_t>(lane)]) << "wrap lane=" << lane;
    }
  }
}

template <vec::VectorTag FromTag, vec::VectorTag ToTag>
void verify_unordered_round_trip() {
  using From = vec::ElementOf<FromTag>;
  using To = vec::ElementOf<ToTag>;
  const auto lanes = vec::size(FromTag{});
  SCOPED_TRACE(::testing::Message()
               << "unordered From=" << typeid(From).name()
               << ", To=" << typeid(To).name()
               << ", lanes=" << lanes
               << ", from_words=" << vec::num_words(FromTag{})
               << ", to_words=" << vec::num_words(ToTag{}));
  std::vector<From> input(static_cast<std::size_t>(lanes));
  std::vector<From> output(static_cast<std::size_t>(lanes));
  volatile int opaque_zero = 0;
  const int runtime_zero = opaque_zero;
  for (vecops::nint_t lane = 0; lane < lanes; ++lane) {
    const int small =
        (std::unsigned_integral<From> || std::unsigned_integral<To>)
        ? static_cast<int>(lane % 7) + runtime_zero
        : static_cast<int>(lane % 7) - 3 + runtime_zero;
    input[static_cast<std::size_t>(lane)] = static_cast<From>(small);
  }
  const auto converted = vec::load_convert(
      ToTag{}, input.data(), vec::cvt::unordered);
  vec::store_convert(
      ToTag{}, output.data(), converted, vec::cvt::unordered);
  for (vecops::nint_t lane = 0; lane < lanes; ++lane) {
    const From expected = ::vecops::convert<From>(
        ::vecops::convert<To>(input[static_cast<std::size_t>(lane)]));
    EXPECT_TRUE(vec_test::values_identical(
        expected, output[static_cast<std::size_t>(lane)]))
        << "unordered lane=" << lane;
  }
}

template <ConversionMemoryOperation Operation, typename From, typename To>
void verify_scalable_pair() {
  vec_test::for_each_scalable_conversion_shape<From, To>(
      []<vec::VectorTag FromTag, vec::VectorTag ToTag>() {
        if constexpr (Operation == ConversionMemoryOperation::Load)
          verify_load_case<FromTag, ToTag>();
        else if constexpr (Operation == ConversionMemoryOperation::Store)
          verify_store_case<FromTag, ToTag>();
        else if constexpr (
            !clang_scalable_sve_round_trip_miscompiled<From, To>)
          verify_unordered_round_trip<FromTag, ToTag>();
      });
}

} // namespace case_details

using namespace case_details;

template <typename From, typename To>
void run_scalable_store_conversion_test() {
  verify_scalable_pair<ConversionMemoryOperation::Store, From, To>();
}

template <typename From, typename To>
void run_scalable_round_trip_conversion_test() {
  verify_scalable_pair<ConversionMemoryOperation::RoundTrip, From, To>();
}

template <ConversionMemoryOperation Operation, typename From>
void run_scalable_conversion_memory_exhaustive_test() {
  vec_test::for_each_element_type([&]<typename To>() {
    verify_scalable_pair<Operation, From, To>();
  });
}

#if !defined(CPU_CAPABILITY_SVE) || defined(HAS_FIXED_SVE_BITS)

template <typename From, typename To>
void verify_fixed_pair() {
  vec_test::for_each_fixed_conversion_shape<From, To>(
      []<vec::VectorTag FromTag, vec::VectorTag ToTag>() {
        verify_load_case<FromTag, ToTag>();
        verify_store_case<FromTag, ToTag>();
        verify_unordered_round_trip<FromTag, ToTag>();
      });
}

template <int SourceBytes>
void run_fixed_conversion_memory_exhaustive_test() {
  if constexpr (SourceBytes == 1)
    verify_fixed_pair<vecops::int8_t, vecops::int64_t>();
  else if constexpr (SourceBytes == 2)
    verify_fixed_pair<vecops::int16_t, vecops::int8_t>();
  else if constexpr (SourceBytes == 4)
    verify_fixed_pair<vecops::int32_t, vecops::int8_t>();
  else if constexpr (SourceBytes == 8)
    verify_fixed_pair<vecops::int64_t, vecops::int8_t>();
}

#endif

} // namespace vec_test::conversion_memory_type_shape_matrix_cases
