// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

#include "vecops/vec/Memory.h"
#include "vec/support/Shapes.h"
#include "vec/support/TestPlatform.h"

namespace vec_test::memory_cases {
namespace vec = vecops::vec;

template <typename T>
void run_consecutive_memory_test();
enum class IndexedLoadRange { Subword, UpToFourWords, EightAndSixteenWords };
enum class IndexedLoadCase {
  Index32,
  Index32NonTemporal,
  StaticStride,
  DynamicStride,
  MaskedIndex32,
  Index64,
  Index64NonTemporal,
  Scale1,
  Scale2,
  Scale4,
  Scale8,
};

template <typename T, IndexedLoadRange Range>
void run_indexed_loads_test();
template <typename T, IndexedLoadCase Case>
void run_widest_indexed_load_test();
template <typename T>
void run_indexed_stores_test();
template <typename T>
void run_filtered_access_test();
template <typename T>
void run_filtered_indexed_access_test();
template <typename T>
void run_fixed_sve_memory_test();
void run_repeated_addressing_test();
void run_first_counts_test();
void run_initializer_list_test();

} // namespace vec_test::memory_cases

using namespace vec_test::memory_cases;

template <typename T>
class VecMemoryTest : public ::testing::Test {};

TYPED_TEST_SUITE(
    VecMemoryTest,
    vec_test::AllElementTypes,
    vec_test::ElementTypeName);

TYPED_TEST(VecMemoryTest, ConsecutiveOptionsCoverEveryShape) {
  run_consecutive_memory_test<TypeParam>();
}

TYPED_TEST(VecMemoryTest, IndexedAndStridedLoadsCoverEveryShape) {
  run_indexed_loads_test<TypeParam, IndexedLoadRange::Subword>();
  run_indexed_loads_test<TypeParam, IndexedLoadRange::UpToFourWords>();
  if constexpr (vec_test::details::maximum_scalable_power > 2) {
    run_indexed_loads_test<TypeParam, IndexedLoadRange::EightAndSixteenWords>();
    run_widest_indexed_load_test<TypeParam, IndexedLoadCase::Index32>();
    run_widest_indexed_load_test<TypeParam, IndexedLoadCase::Index32NonTemporal>();
    run_widest_indexed_load_test<TypeParam, IndexedLoadCase::StaticStride>();
    run_widest_indexed_load_test<TypeParam, IndexedLoadCase::DynamicStride>();
    run_widest_indexed_load_test<TypeParam, IndexedLoadCase::MaskedIndex32>();
    run_widest_indexed_load_test<TypeParam, IndexedLoadCase::Index64>();
    run_widest_indexed_load_test<TypeParam, IndexedLoadCase::Index64NonTemporal>();
    run_widest_indexed_load_test<TypeParam, IndexedLoadCase::Scale1>();
    run_widest_indexed_load_test<TypeParam, IndexedLoadCase::Scale2>();
    run_widest_indexed_load_test<TypeParam, IndexedLoadCase::Scale4>();
    run_widest_indexed_load_test<TypeParam, IndexedLoadCase::Scale8>();
  }
}

TYPED_TEST(VecMemoryTest, IndexedAndStridedStoresCoverEveryShape) {
  run_indexed_stores_test<TypeParam>();
}

TYPED_TEST(VecMemoryTest, FilteredAccessStopsAtProtectedPage) {
  run_filtered_access_test<TypeParam>();
}

TYPED_TEST(VecMemoryTest, FilteredIndexedAccessSkipsProtectedPage) {
  run_filtered_indexed_access_test<TypeParam>();
}

TEST(VecMemoryEdgeTest, ZeroNegativeAndRepeatedAddressing) {
  run_repeated_addressing_test();
}

TEST(VecMemoryEdgeTest, FirstCountsFollowMwhileltSemantics) {
  run_first_counts_test();
}

TEST(VecMemoryInitializerListTest, LoadsExactlyOneLogicalVector) {
  run_initializer_list_test();
}

#if defined(CPU_CAPABILITY_SVE) && defined(HAS_FIXED_SVE_BITS)
TYPED_TEST(VecMemoryTest, FixedSVEBatchesBeyondTupleLimit) {
  run_fixed_sve_memory_test<TypeParam>();
}
#endif
