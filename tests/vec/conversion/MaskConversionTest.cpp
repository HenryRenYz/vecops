// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <type_traits>

#include "vecops/vec/Conversion.h"
#include "vec/support/Shapes.h"

namespace vec_test::mask_conversion_cases {
namespace vec = vecops::vec;

template <typename T>
void run_mask_conversion_test();
void run_fixed_mask_conversion_test();

} // namespace vec_test::mask_conversion_cases

using namespace vec_test::mask_conversion_cases;

template <typename T>
class VecMaskConversionTest : public ::testing::Test {};

TYPED_TEST_SUITE(
    VecMaskConversionTest,
    vec_test::AllElementTypes,
    vec_test::ElementTypeName);

TYPED_TEST(VecMaskConversionTest, EveryDestinationAndScalableShape) {
  run_mask_conversion_test<TypeParam>();
}

#if !defined(CPU_CAPABILITY_SVE) || defined(HAS_FIXED_SVE_BITS)
TEST(VecMaskConversionFixedTest, MultiwordAllLanes) {
  run_fixed_mask_conversion_test();
}
#endif
