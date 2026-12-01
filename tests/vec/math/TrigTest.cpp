// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
//
// Single trig test implementation with ten compile shards, one per operation
// (sin, cos, tan, sinpi, cospi, tanpi, sincos, sincospi, the C23/IEEE special
// lattice, and the f16 exhaustive sweep). The original translation unit is the
// registry: it declares the per-operation entry points and registers every
// TYPED_TEST/TEST exactly once. Each generated shard defines one entry point
// and explicitly instantiates it for the four floating element types, so the
// heavy template bodies are spread across ten translation units instead of the
// ten four-line wrapper sources this file used to be included from.
#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

#include "vecops/vec/Vec.h"
#include "vec/support/Shapes.h"

namespace vec_test::trig_cases {
namespace vec = vecops::vec;

// Entry points, one per compile shard. Declared here so the registry TU can
// register the cases without seeing a definition; the selected shard provides
// the definition and the explicit instantiations the linker needs.
template <typename T>
void run_trig_sin_test();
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
