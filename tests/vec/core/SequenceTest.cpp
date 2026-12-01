// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <limits>
#include <type_traits>

#include "vec/support/Shapes.h"
#include "vecops/vec/Sequence.h"

namespace vec_test::sequence_cases {
namespace vec = vecops::vec;

template <typename T>
void run_sequence_test();

} // namespace vec_test::sequence_cases

using namespace vec_test::sequence_cases;

template <typename T>
class VecSequenceTest : public ::testing::Test {};

TYPED_TEST_SUITE(
    VecSequenceTest,
    vec_test::AllElementTypes,
    vec_test::ElementTypeName);

TYPED_TEST(VecSequenceTest, EveryLegalElementAndScalableShape) {
  run_sequence_test<TypeParam>();
}
