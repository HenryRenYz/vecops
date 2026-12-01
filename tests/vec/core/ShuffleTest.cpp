// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <bit>
#include <cstdint>
#include <type_traits>
#include <utility>

#include "vecops/vec/Basic.h"
#include "vec/support/Shapes.h"

namespace vec_test::shuffle_cases {
namespace vec = vecops::vec;

template <typename T>
void run_vector_indices_shuffle_test();
template <typename T>
void run_repeating_patterns_shuffle_test();
template <typename T>
void run_halves_shuffle_test();
template <typename T>
void run_same_width_shuffle_test();
template <typename T>
void run_fixed_shuffle_test();

} // namespace vec_test::shuffle_cases

using namespace vec_test::shuffle_cases;

template <typename T>
class VecShuffleElementTest : public ::testing::Test {};

TYPED_TEST_SUITE(
    VecShuffleElementTest,
    vec_test::AllElementTypes,
    vec_test::ElementTypeName);

TYPED_TEST(VecShuffleElementTest, VectorIndicesUseTheirDocumentedDomains) {
  run_vector_indices_shuffle_test<TypeParam>();
}

TYPED_TEST(VecShuffleElementTest, ScalarAndCompileTimePatternsRepeatPerBlock) {
  run_repeating_patterns_shuffle_test<TypeParam>();
}

TYPED_TEST(VecShuffleElementTest, HalvesConcatSelectionAndInterleaveKeepGlobalOrder) {
  run_halves_shuffle_test<TypeParam>();
}

TYPED_TEST(VecShuffleElementTest, SameWidthRearrangementsKeepDocumentedOrder) {
  run_same_width_shuffle_test<TypeParam>();
}

#if defined(CPU_CAPABILITY_SVE) && defined(HAS_FIXED_SVE_BITS)
TYPED_TEST(VecShuffleElementTest, FixedSVEArrayPathKeepsShuffleLocality) {
  run_fixed_shuffle_test<TypeParam>();
}
#endif
