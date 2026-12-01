// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <cmath>
#include <concepts>
#include <cstdint>
#include <limits>
#include <type_traits>

#include "vec/support/Shapes.h"
#include "vecops/vec/Reduction.h"

namespace vec_test::reduction_cases {
namespace vec = vecops::vec;

template <typename T>
void run_scalable_reduction_test();
template <typename T>
void run_fixed_reduction_test();
void run_reduction_options_test();
void run_reduction_skeleton_test();

} // namespace vec_test::reduction_cases

using namespace vec_test::reduction_cases;

template <typename T>
class VecReductionTest : public ::testing::Test {};

TYPED_TEST_SUITE(
    VecReductionTest,
    vec_test::AllElementTypes,
    vec_test::ElementTypeName);

TYPED_TEST(VecReductionTest, AllScalableShapes) {
  run_scalable_reduction_test<TypeParam>();
}

#if !defined(CPU_CAPABILITY_SVE) || defined(HAS_FIXED_SVE_BITS)
TYPED_TEST(VecReductionTest, FixedShapes) {
  run_fixed_reduction_test<TypeParam>();
}
#endif

TEST(VecReductionOptionsTest, RejectsPositionalMaskAndPopulationOptions) {
  run_reduction_options_test();
}

TEST(VecReductionSkeletonTest, DeclaresAllReductionCpos) {
  run_reduction_skeleton_test();
}
