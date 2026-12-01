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

namespace vec_test::log_cases {
namespace vec = vecops::vec;

using vec_test::as_double;
using vec_test::bits;
using vec_test::ulps_between;

template <vec::Accuracy Tier, typename T>
void run_log_accuracy_test();
template <typename T>
void run_log_special_values_test();
template <typename T>
void run_log_fixed_cpo_test();
#if defined(CPU_CAPABILITY_SVE) && defined(HAS_FIXED_SVE_BITS)
template <typename T>
void run_fixed_log_test();
#endif


template <vec::LogBase Base, vec::Accuracy Tier, typename T>
void run_log_shape_test();
template <vec::LogBase Base, vec::Accuracy Tier, typename T>
void run_log_smaller_shapes_test();
template <vec::LogBase Base, vec::Accuracy Tier, typename T>
void run_log_largest_options_test();
template <vec::LogBase Base, vec::Accuracy Tier, typename T>
void run_log_largest_prefix_test();

template <vec::LogBase Base, typename T>
void run_strict_log_shape_test() {
  if constexpr (sizeof(T) == 2) {
    run_log_smaller_shapes_test<Base, vec::Accuracy::Strict, T>();
    run_log_largest_options_test<Base, vec::Accuracy::Strict, T>();
    run_log_largest_prefix_test<Base, vec::Accuracy::Strict, T>();
  } else {
    run_log_shape_test<Base, vec::Accuracy::Strict, T>();
  }
}

} // namespace vec_test::log_cases

using namespace vec_test::log_cases;

template <typename T>
class VecLogTest : public ::testing::Test {};

TYPED_TEST_SUITE(
    VecLogTest,
    vec_test::FloatingElementTypes,
    vec_test::ElementTypeName);

TYPED_TEST(VecLogTest, CoversEveryLaneShapeAndPopulation) {
  run_strict_log_shape_test<vec::LogBase::E, TypeParam>();
  run_log_shape_test<vec::LogBase::E, vec::Accuracy::Fast, TypeParam>();
  run_log_shape_test<vec::LogBase::E, vec::Accuracy::Estimate, TypeParam>();
  run_strict_log_shape_test<vec::LogBase::Base2, TypeParam>();
  run_log_shape_test<vec::LogBase::Base2, vec::Accuracy::Fast, TypeParam>();
  run_log_shape_test<vec::LogBase::Base2, vec::Accuracy::Estimate, TypeParam>();
  run_strict_log_shape_test<vec::LogBase::Base10, TypeParam>();
  run_log_shape_test<vec::LogBase::Base10, vec::Accuracy::Fast, TypeParam>();
  run_log_shape_test<vec::LogBase::Base10, vec::Accuracy::Estimate, TypeParam>();
}

TYPED_TEST(VecLogTest, StrictAccuracyHoldsOnMixedMagnitudes) {
  run_log_accuracy_test<vec::Accuracy::Strict, TypeParam>();
}

TYPED_TEST(VecLogTest, FastAccuracyHoldsOnMixedMagnitudes) {
  run_log_accuracy_test<vec::Accuracy::Fast, TypeParam>();
}

TYPED_TEST(VecLogTest, EstimateAccuracyHoldsOnMixedMagnitudes) {
  run_log_accuracy_test<vec::Accuracy::Estimate, TypeParam>();
}

TYPED_TEST(VecLogTest, PreservesIEEESpecialValueClasses) {
  run_log_special_values_test<TypeParam>();
}

TYPED_TEST(VecLogTest, FixedAccuracyCposMatchCanonicalForms) {
  run_log_fixed_cpo_test<TypeParam>();
}

#if defined(CPU_CAPABILITY_SVE) && defined(HAS_FIXED_SVE_BITS)
TYPED_TEST(VecLogTest, FixedSVEBatchesBeyondTupleLimit) {
  run_fixed_log_test<TypeParam>();
}
#endif
