// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT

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
void run_scalable_load_conversion_test();
template <typename From, typename To>
void run_scalable_store_conversion_test();
template <typename From, typename To>
void run_scalable_round_trip_conversion_test();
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

} // namespace vec_test::conversion_memory_type_shape_matrix_cases

using namespace vec_test::conversion_memory_type_shape_matrix_cases;

template <typename T>
class VecConversionMemoryExhaustiveTest : public ::testing::Test {};

TYPED_TEST_SUITE(
    VecConversionMemoryExhaustiveTest,
    vec_test::AllElementTypes,
    vec_test::ElementTypeName);

TYPED_TEST(
    VecConversionMemoryExhaustiveTest,
    LoadsEveryDestinationAndScalableWordPair) {
#if defined(VECOPS_TEST_CONVERSION_PER_PAIR)
  vec_test::for_each_element_type([]<typename To>() {
    run_scalable_load_conversion_test<TypeParam, To>();
  });
#else
  run_scalable_conversion_memory_exhaustive_test<
      ConversionMemoryOperation::Load, TypeParam>();
#endif
}

TYPED_TEST(
    VecConversionMemoryExhaustiveTest,
    StoresEveryDestinationAndScalableWordPair) {
  vec_test::for_each_element_type([]<typename To>() {
    run_scalable_store_conversion_test<TypeParam, To>();
  });
}

TYPED_TEST(
    VecConversionMemoryExhaustiveTest,
    RoundTripsEveryDestinationAndScalableWordPair) {
  // The clang-19 scalable-SVE workaround is scoped per pair inside
  // clang_scalable_sve_round_trip_miscompiled(): only the demonstrated
  // f32<->f16 relation is suppressed, and every other pair is asserted.
#if defined(VECOPS_TEST_CONVERSION_PER_PAIR)
  constexpr bool by_pair = true;
#else
  constexpr bool by_pair = std::same_as<TypeParam, vecops::float16_t> ||
                           std::same_as<TypeParam, vecops::bfloat16_t>;
#endif
  if constexpr (by_pair) {
    vec_test::for_each_element_type([]<typename To>() {
      run_scalable_round_trip_conversion_test<TypeParam, To>();
    });
  } else {
    run_scalable_conversion_memory_exhaustive_test<
        ConversionMemoryOperation::RoundTrip, TypeParam>();
  }
}

#if !defined(CPU_CAPABILITY_SVE) || defined(HAS_FIXED_SVE_BITS)
TEST(VecConversionMemoryExhaustiveTest, EveryWordCountForWidthRatio) {
  run_fixed_conversion_memory_exhaustive_test<1>();
  run_fixed_conversion_memory_exhaustive_test<2>();
  run_fixed_conversion_memory_exhaustive_test<4>();
  run_fixed_conversion_memory_exhaustive_test<8>();
}
#endif
