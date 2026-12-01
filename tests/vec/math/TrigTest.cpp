// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include "vec/support/TestTypes.h"

namespace vec_test::trig_cases {
template <typename T>
void run_trig_sin_test();
template <typename T>
void run_trig_sin_shapes_test();
template <typename T>
void run_trig_cos_test();
template <typename T>
void run_trig_tan_test();
template <typename T>
void run_trig_sinpi_test();
template <typename T>
void run_trig_cospi_test();
template <typename T>
void run_trig_tanpi_test();
template <typename T>
void run_trig_sincos_test();
template <typename T>
void run_trig_sincospi_test();
template <typename T>
void run_trig_special_test();
void run_trig_f16_exhaustive_test();

} // namespace vec_test::trig_cases

using namespace vec_test::trig_cases;

template <typename T>
class VecTrigTest : public ::testing::Test {};

TYPED_TEST_SUITE(
    VecTrigTest, vec_test::FloatingElementTypes,
    vec_test::ElementTypeName);

TYPED_TEST(VecTrigTest, SinCoversEveryTierShapeAndPopulation) {
  run_trig_sin_test<TypeParam>();
  run_trig_sin_shapes_test<TypeParam>();
}

TYPED_TEST(VecTrigTest, CosCoversEveryTierAndPopulation) {
  run_trig_cos_test<TypeParam>();
}

TYPED_TEST(VecTrigTest, TanCoversEveryTierAndPopulation) {
  run_trig_tan_test<TypeParam>();
}

TYPED_TEST(VecTrigTest, SinPiCoversEveryTierAndPopulation) {
  run_trig_sinpi_test<TypeParam>();
}

TYPED_TEST(VecTrigTest, CosPiCoversEveryTierAndPopulation) {
  run_trig_cospi_test<TypeParam>();
}

TYPED_TEST(VecTrigTest, TanPiCoversEveryTierAndPopulation) {
  run_trig_tanpi_test<TypeParam>();
}

TYPED_TEST(VecTrigTest, SinCosCoversEveryTierAndPopulation) {
  run_trig_sincos_test<TypeParam>();
}

TYPED_TEST(VecTrigTest, SinCosPiCoversEveryTierAndMultiwordBatching) {
  run_trig_sincospi_test<TypeParam>();
}

TYPED_TEST(VecTrigTest, PreservesSpecialValuesAndPiLattice) {
  run_trig_special_test<TypeParam>();
}

TEST(VecTrigFloat16ExhaustiveTest, FastAndEstimateMeetContracts) {
  run_trig_f16_exhaustive_test();
}
