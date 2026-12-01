// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include "vec/support/Shapes.h"
#include "vecops/vec/Basic.h"

namespace vec_test::mask_query_cases {
namespace vec = vecops::vec;

template <typename T>
void run_mask_query_test();

} // namespace vec_test::mask_query_cases

using namespace vec_test::mask_query_cases;

template <typename T>
class VecMaskQueryTest : public ::testing::Test {};

TYPED_TEST_SUITE(
    VecMaskQueryTest,
    vec_test::AllElementTypes,
    vec_test::ElementTypeName);

TYPED_TEST(VecMaskQueryTest, EveryLegalElementAndScalableShape) {
  run_mask_query_test<TypeParam>();
}
