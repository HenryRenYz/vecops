// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <cstdint>
#include <type_traits>

#include "vec/support/Shapes.h"
#include "vecops/vec/Arithmetic.h"

namespace vec_test::copy_sign_cases {
namespace vec = vecops::vec;

template <typename T>
void run_copysign_test();

} // namespace vec_test::copy_sign_cases

using namespace vec_test::copy_sign_cases;

template <typename T>
class VecCopySignTest : public ::testing::Test {};

TYPED_TEST_SUITE(
    VecCopySignTest,
    vec_test::FloatingElementTypes,
    vec_test::ElementTypeName);

TYPED_TEST(VecCopySignTest, PreservesMagnitudePayloadAndCopiesOnlySign) {
  run_copysign_test<TypeParam>();
}
