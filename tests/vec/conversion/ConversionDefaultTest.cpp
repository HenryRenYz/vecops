// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT

#include "vec/support/TestTypes.h"

namespace vec_test::conversion_default_cases {
template <typename From>
void verify_all_destinations();
} // namespace vec_test::conversion_default_cases

namespace {

template <typename T>
class VecConversionTest : public ::testing::Test {};

TYPED_TEST_SUITE(VecConversionTest, vec_test::AllElementTypes);

TYPED_TEST(VecConversionTest, OrderedSaturateAllDestinations) {
  vec_test::conversion_default_cases::verify_all_destinations<TypeParam>();
}

} // namespace
