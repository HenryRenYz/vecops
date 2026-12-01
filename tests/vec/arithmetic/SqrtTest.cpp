// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <type_traits>

#include "vecops/vec/Arithmetic.h"
#include "vec/support/Shapes.h"

namespace vec_test::sqrt_cases {
namespace vec = vecops::vec;

template <typename T>
void run_floating_unary_test();
template <typename T>
void run_floating_unary_special_values_test();
template <typename T>
void run_fixed_floating_unary_test();

} // namespace vec_test::sqrt_cases

using namespace vec_test::sqrt_cases;

template <typename T>
class VecFloatingUnaryTest : public ::testing::Test {};

TYPED_TEST_SUITE(
    VecFloatingUnaryTest,
    vec_test::FloatingElementTypes,
    vec_test::ElementTypeName);

TYPED_TEST(VecFloatingUnaryTest, CoversEveryLaneShapeAndPopulation) {
  run_floating_unary_test<TypeParam>();
}

TYPED_TEST(VecFloatingUnaryTest, PreservesIEEESpecialValueClasses) {
  run_floating_unary_special_values_test<TypeParam>();
}

#if defined(CPU_CAPABILITY_SVE) && defined(HAS_FIXED_SVE_BITS)
TYPED_TEST(VecFloatingUnaryTest, FixedSVEBatchesBeyondTupleLimit) {
  run_fixed_floating_unary_test<TypeParam>();
}
#endif
