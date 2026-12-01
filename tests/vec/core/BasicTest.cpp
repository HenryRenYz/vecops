// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

#include "vecops/vec/Basic.h"
#include "vecops/vec/Memory.h"
#include "vec/support/Shapes.h"

namespace vec_test::basic_cases {
namespace vec = vecops::vec;

template <typename T>
void run_fill_and_lane_access_test();
template <typename T>
void run_masks_and_logic_test();
template <typename T>
void run_blend_and_conditional_fill_test();
template <typename T>
void run_bitcast_shapes_test();
template <typename T>
void run_extreme_values_test();
template <typename T>
void run_fixed_sve_basic_test();
void run_resizing_bitcast_test();

} // namespace vec_test::basic_cases

using namespace vec_test::basic_cases;

template <typename T>
class VecBasicTest : public ::testing::Test {};

TYPED_TEST_SUITE(
    VecBasicTest,
    vec_test::AllElementTypes,
    vec_test::ElementTypeName);

TYPED_TEST(VecBasicTest, FillZerosAndLaneAccessCoverEveryShape) {
  run_fill_and_lane_access_test<TypeParam>();
}

TYPED_TEST(VecBasicTest, MasksAndLogicCoverEveryShape) {
  run_masks_and_logic_test<TypeParam>();
}

TYPED_TEST(VecBasicTest, BlendAndConditionalFillCoverEveryShape) {
  run_blend_and_conditional_fill_test<TypeParam>();
}

TYPED_TEST(VecBasicTest, BitcastCoversEveryShape) {
  run_bitcast_shapes_test<TypeParam>();
}

TEST(VecBasicTest, BitcastCanResizeLowBytes) {
  run_resizing_bitcast_test();
}

TYPED_TEST(VecBasicTest, ExtremeValuesPreserveBitsAndSignedZero) {
  run_extreme_values_test<TypeParam>();
}

#if defined(CPU_CAPABILITY_SVE) && defined(HAS_FIXED_SVE_BITS)
TYPED_TEST(VecBasicTest, FixedSVEArrayPathCrossesTupleLimit) {
  run_fixed_sve_basic_test<TypeParam>();
}
#endif
