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

enum class RoundingKind {
  Floor,
  Ceil,
  Trunc,
  Round,
  RoundEven,
  NearbyInt,
  Rint
};

template <RoundingKind Kind, typename T>
void run_rounding_test();
template <typename T>
void run_rounding_neighbors_test();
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
  run_rounding_test<RoundingKind::Floor, TypeParam>();
  run_rounding_test<RoundingKind::Ceil, TypeParam>();
  run_rounding_test<RoundingKind::Trunc, TypeParam>();
  run_rounding_test<RoundingKind::Round, TypeParam>();
  run_rounding_test<RoundingKind::RoundEven, TypeParam>();
  run_rounding_test<RoundingKind::NearbyInt, TypeParam>();
  run_rounding_test<RoundingKind::Rint, TypeParam>();
  run_rounding_neighbors_test<TypeParam>();
}

TYPED_TEST(VecRoundingTest, PreservesSpecialValueClassesAndZeroSigns) {
  run_rounding_special_values_test<TypeParam>();
}

TYPED_TEST(VecRoundingTest, NearbyIntAndRintUseCurrentEnvironmentMode) {
  run_rounding_environment_test<TypeParam>();
}
