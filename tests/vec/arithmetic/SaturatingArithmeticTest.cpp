// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <array>
#include <limits>
#include <type_traits>
#include <utility>

#include "vec/support/Shapes.h"
#include "vecops/vec/Arithmetic.h"

namespace vec_test::saturating_arithmetic_cases {
namespace vec = vecops::vec;

template <typename T>
void run_saturating_arithmetic_test();

} // namespace vec_test::saturating_arithmetic_cases

using namespace vec_test::saturating_arithmetic_cases;

template <typename T>
class VecSaturatingArithmeticTest : public ::testing::Test {};

TYPED_TEST_SUITE(
    VecSaturatingArithmeticTest,
    vec_test::IntegerElementTypes,
    vec_test::ElementTypeName);

TYPED_TEST(VecSaturatingArithmeticTest, BoundariesMasksAndEveryShape) {
  run_saturating_arithmetic_test<TypeParam>();
}
