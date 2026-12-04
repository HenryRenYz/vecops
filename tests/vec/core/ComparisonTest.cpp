// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

#include "vecops/vec/Comparison.h"
#include "vec/support/Shapes.h"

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

} // namespace vec_test::comparison_cases

using namespace vec_test::comparison_cases;

template <typename T>
class VecComparisonElementTest : public ::testing::Test {};

TYPED_TEST_SUITE(
    VecComparisonElementTest,
    vec_test::AllElementTypes,
    vec_test::ElementTypeName);

TYPED_TEST(VecComparisonElementTest, AllComparisonsCoverEveryLaneAndShape) {
  if constexpr (std::same_as<TypeParam, vecops::float16_t> ||
                std::same_as<TypeParam, vecops::bfloat16_t>) {
    run_comparison_operation_test<vec::CmpEqOp, TypeParam>();
    run_comparison_operation_test<vec::CmpNeOp, TypeParam>();
    run_comparison_operation_test<vec::CmpLtOp, TypeParam>();
    run_comparison_operation_test<vec::CmpGtOp, TypeParam>();
    run_comparison_operation_test<vec::CmpLeOp, TypeParam>();
    run_comparison_operation_test<vec::CmpGeOp, TypeParam>();
  } else {
    run_comparisons_test<TypeParam>();
  }
  run_comparison_boundaries_test<TypeParam>();
}

template <typename T>
class VecClassificationTest : public ::testing::Test {};

TYPED_TEST_SUITE(
    VecClassificationTest,
    vec_test::FloatingElementTypes,
    vec_test::ElementTypeName);

TYPED_TEST(VecClassificationTest, SpecialValuesCoverEveryLaneAndShape) {
  run_classification_test<TypeParam>();
}

#if defined(CPU_CAPABILITY_SVE) && defined(HAS_FIXED_SVE_BITS)
TYPED_TEST(VecComparisonElementTest, FixedSVEBatchesBeyondFourWords) {
  run_fixed_comparisons_test<TypeParam>();
}

TYPED_TEST(VecClassificationTest, FixedSVEBatchesBeyondFourWords) {
  run_fixed_classification_test<TypeParam>();
}
#endif
