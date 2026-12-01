// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <bit>
#include <cstdint>
#include <limits>
#include <type_traits>

#include "vecops/vec/Arithmetic.h"
#include "vec/support/Shapes.h"

namespace vec_test::neg_abs_cases {
namespace vec = vecops::vec;

template <typename T>
void run_unary_arithmetic_test();
template <typename T>
void run_fixed_unary_arithmetic_test();

} // namespace vec_test::neg_abs_cases

using namespace vec_test::neg_abs_cases;

template <typename T>
class VecUnaryArithmeticTest : public ::testing::Test {};

TYPED_TEST_SUITE(
    VecUnaryArithmeticTest,
    vec_test::AllElementTypes,
    vec_test::ElementTypeName);

TYPED_TEST(VecUnaryArithmeticTest, CoversEveryLaneShapeAndPopulation) {
  run_unary_arithmetic_test<TypeParam>();
}

#if defined(CPU_CAPABILITY_SVE) && defined(HAS_FIXED_SVE_BITS)
TYPED_TEST(VecUnaryArithmeticTest, FixedSVEBatchesBeyondTupleLimit) {
  run_fixed_unary_arithmetic_test<TypeParam>();
}
#endif
