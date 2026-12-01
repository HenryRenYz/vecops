// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

#include "vecops/vec/Vec.h"
#include "vec/support/FloatingPointTest.h"
#include "vec/support/Shapes.h"

namespace vec_test::reciprocal_cases {
namespace vec = vecops::vec;

using vec_test::as_double;
using vec_test::bits;
using vec_test::ulps_between;

enum class RecipKind { Rcp, Rsqrt };

template <vec::Accuracy Tier, typename T>
void run_reciprocal_accuracy_test();
template <typename T>
void run_reciprocal_special_values_test();
template <typename T>
void run_reciprocal_fixed_cpo_test();
#if defined(CPU_CAPABILITY_SVE) && defined(HAS_FIXED_SVE_BITS)
template <typename T>
void run_fixed_reciprocal_test();
#endif

template <RecipKind Kind, vec::Accuracy Tier, typename T>
void run_reciprocal_shape_test();

} // namespace vec_test::reciprocal_cases

using namespace vec_test::reciprocal_cases;

template <typename T>
class VecReciprocalTest : public ::testing::Test {};

TYPED_TEST_SUITE(
    VecReciprocalTest,
    vec_test::FloatingElementTypes,
    vec_test::ElementTypeName);

TYPED_TEST(VecReciprocalTest, CoversEveryLaneShapeAndPopulation) {
  run_reciprocal_shape_test<RecipKind::Rcp, vec::Accuracy::Strict, TypeParam>();
  run_reciprocal_shape_test<RecipKind::Rcp, vec::Accuracy::Fast, TypeParam>();
  run_reciprocal_shape_test<RecipKind::Rcp, vec::Accuracy::Estimate, TypeParam>();
  run_reciprocal_shape_test<RecipKind::Rsqrt, vec::Accuracy::Strict, TypeParam>();
  run_reciprocal_shape_test<RecipKind::Rsqrt, vec::Accuracy::Fast, TypeParam>();
  run_reciprocal_shape_test<RecipKind::Rsqrt, vec::Accuracy::Estimate, TypeParam>();
}

TYPED_TEST(VecReciprocalTest, StrictAccuracyHoldsOnMixedMagnitudes) {
  run_reciprocal_accuracy_test<vec::Accuracy::Strict, TypeParam>();
}

TYPED_TEST(VecReciprocalTest, FastAccuracyHoldsOnMixedMagnitudes) {
  run_reciprocal_accuracy_test<vec::Accuracy::Fast, TypeParam>();
}

TYPED_TEST(VecReciprocalTest, EstimateAccuracyHoldsOnMixedMagnitudes) {
  run_reciprocal_accuracy_test<vec::Accuracy::Estimate, TypeParam>();
}

TYPED_TEST(VecReciprocalTest, PreservesIEEESpecialValueClasses) {
  run_reciprocal_special_values_test<TypeParam>();
}

TYPED_TEST(VecReciprocalTest, FixedAccuracyCposMatchCanonicalForms) {
  run_reciprocal_fixed_cpo_test<TypeParam>();
}

#if defined(CPU_CAPABILITY_SVE) && defined(HAS_FIXED_SVE_BITS)
TYPED_TEST(VecReciprocalTest, FixedSVEBatchesBeyondTupleLimit) {
  run_fixed_reciprocal_test<TypeParam>();
}
#endif
