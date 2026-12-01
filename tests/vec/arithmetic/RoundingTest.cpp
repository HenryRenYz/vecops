// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <cfenv>
#include <cmath>
#include <limits>
#include <type_traits>
#include <vector>

#include "vecops/vec/Memory.h"
#include "vecops/vec/Rounding.h"
#include "vec/support/Shapes.h"

#pragma STDC FENV_ACCESS ON

namespace vec_test::rounding_cases {
namespace vec = vecops::vec;

template <typename T>
void run_rounding_test();
template <typename T>
void run_rounding_special_values_test();
template <typename T>
void run_rounding_environment_test();

} // namespace vec_test::rounding_cases

using namespace vec_test::rounding_cases;

template <typename T>
class VecRoundingTest : public ::testing::Test {};

TYPED_TEST_SUITE(
    VecRoundingTest,
    vec_test::FloatingElementTypes,
    vec_test::ElementTypeName);

TYPED_TEST(VecRoundingTest, CoversEveryOperationLaneShapeAndPopulation) {
  run_rounding_test<TypeParam>();
}

TYPED_TEST(VecRoundingTest, PreservesSpecialValueClassesAndZeroSigns) {
  run_rounding_special_values_test<TypeParam>();
}

TYPED_TEST(VecRoundingTest, NearbyIntAndRintUseCurrentEnvironmentMode) {
  run_rounding_environment_test<TypeParam>();
}
