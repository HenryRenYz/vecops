// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <bit>
#include <cstdint>
#include <limits>
#include <type_traits>

#include "vecops/vec/Bit.h"
#include "vec/support/Shapes.h"

namespace vec_test::bit_cases {
namespace vec = vecops::vec;

template <typename T>
void run_bit_operations_test();

template <typename T>
void run_fixed_bit_operations_test();

} // namespace vec_test::bit_cases

using namespace vec_test::bit_cases;

template <typename T>
class VecBitTest : public ::testing::Test {};

TYPED_TEST_SUITE(
    VecBitTest,
    vec_test::IntegerElementTypes,
    vec_test::ElementTypeName);

TYPED_TEST(VecBitTest, CoversEveryLaneSubwordAndMultiwordShape) {
  run_bit_operations_test<TypeParam>();
}

#if defined(CPU_CAPABILITY_SVE) && defined(HAS_FIXED_SVE_BITS)
TYPED_TEST(VecBitTest, FixedSVEBatchesBeyondFourWords) {
  run_fixed_bit_operations_test<TypeParam>();
}
#endif
