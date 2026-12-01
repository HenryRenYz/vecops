// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT

#include "vec/support/TestTypes.h"

namespace vec_test::conversion_memory_default_cases {
template <typename From>
void verify_all_destinations();
} // namespace vec_test::conversion_memory_default_cases

namespace {

template <typename T>
class VecConversionMemoryTypedTest : public ::testing::Test {};

TYPED_TEST_SUITE(VecConversionMemoryTypedTest, vec_test::AllElementTypes);

TYPED_TEST(VecConversionMemoryTypedTest, DefaultLoadAndStoreAllDestinations) {
  vec_test::conversion_memory_default_cases::verify_all_destinations<TypeParam>();
}

} // namespace
