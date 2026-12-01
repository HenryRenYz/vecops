// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <limits>
#include <type_traits>
#include <typeinfo>

#include "vecops/vec/Conversion.h"
#include "vecops/util/ScalarConvert.h"
#include "vec/support/Shapes.h"

namespace vec_test::conversion_type_shape_matrix_cases {
namespace vec = vecops::vec;

template <typename From>
void run_scalable_conversion_exhaustive_test();
template <int SourceBytes>
void run_fixed_conversion_exhaustive_test();

} // namespace vec_test::conversion_type_shape_matrix_cases

using namespace vec_test::conversion_type_shape_matrix_cases;

template <typename T>
class VecConversionExhaustiveTest : public ::testing::Test {};

TYPED_TEST_SUITE(
    VecConversionExhaustiveTest,
    vec_test::AllElementTypes,
    vec_test::ElementTypeName);

TYPED_TEST(
    VecConversionExhaustiveTest,
    EveryDestinationAndScalableWordPair) {
  run_scalable_conversion_exhaustive_test<TypeParam>();
}

#if !defined(CPU_CAPABILITY_SVE) || defined(HAS_FIXED_SVE_BITS)
TEST(VecConversionExhaustiveTest, EveryWordCountForWidthRatio) {
  run_fixed_conversion_exhaustive_test<1>();
  run_fixed_conversion_exhaustive_test<2>();
  run_fixed_conversion_exhaustive_test<4>();
  run_fixed_conversion_exhaustive_test<8>();
}
#endif
