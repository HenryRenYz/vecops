// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

#include "vecops/vec/Arithmetic.h"
#include "vecops/vec/Memory.h"
#include "vec/support/Shapes.h"

namespace vec_test::arithmetic_cases {
namespace vec = vecops::vec;

template <typename T>
void run_basic_arithmetic_test();
template <typename T>
void run_extrema_test();
template <typename T>
void run_fma_test();
template <typename Op, typename T>
void run_fma_operation_test();
template <typename T>
void run_floating_division_edge_test();
template <typename T>
void run_floating_extrema_edge_test();
template <typename T>
void run_fixed_sve_arithmetic_test();

} // namespace vec_test::arithmetic_cases

using namespace vec_test::arithmetic_cases;

namespace {

// Focused i16/u16 extrema regression for `mul` and representative FMA. The
// bit patterns deliberately produce modular products above INT_MAX
// (0xffff * 0xffff) so the narrow multiplication path is exercised under
// UBSan; the expected values are computed independently in uint32_t.
template <typename T>
void run_narrow_arithmetic_extrema_test() {
  using U = std::make_unsigned_t<T>;
  constexpr vecops::nint_t lanes = 8;
  using Tag = vec::FixedTag<T, lanes>;
  const Tag tag{};
  constexpr U a_bits[lanes] = {
      0xffffu, 0xffffu, 0x8000u, 0x4635u,
      0x7fffu, 0x0000u, 0x0001u, 0xaaaau};
  constexpr U b_bits[lanes] = {
      0xffffu, 0x8000u, 0x8000u, 0x4635u,
      0x4001u, 0xffffu, 0xfffeu, 0x5555u};
  T a_lanes[lanes];
  T b_lanes[lanes];
  for (vecops::nint_t lane = 0; lane < lanes; ++lane) {
    a_lanes[lane] = ::vecops::bitcast<T>(a_bits[lane]);
    b_lanes[lane] = ::vecops::bitcast<T>(b_bits[lane]);
  }
  const auto a = vec::load(tag, &a_lanes[0]);
  const auto b = vec::load(tag, &b_lanes[0]);

  const auto product = vec::mul(a, b);
  const auto fmadd = vec::fmadd(a, b, a);
  const auto fnmsub = vec::fnmsub(a, b, b);

  for (vecops::nint_t lane = 0; lane < lanes; ++lane) {
    const std::uint32_t wide_product =
        static_cast<std::uint32_t>(a_bits[lane]) *
        static_cast<std::uint32_t>(b_bits[lane]);
    const U expected_mul = static_cast<U>(wide_product);
    const U expected_fmadd = static_cast<U>(wide_product + a_bits[lane]);
    const U expected_fnmsub =
        static_cast<U>(std::uint32_t{0} - wide_product - b_bits[lane]);
    EXPECT_TRUE(vec_test::values_identical(
        ::vecops::bitcast<T>(expected_mul), vec::get(tag, product, lane)))
        << "mul lane=" << lane;
    EXPECT_TRUE(vec_test::values_identical(
        ::vecops::bitcast<T>(expected_fmadd), vec::get(tag, fmadd, lane)))
        << "fmadd lane=" << lane;
    EXPECT_TRUE(vec_test::values_identical(
        ::vecops::bitcast<T>(expected_fnmsub), vec::get(tag, fnmsub, lane)))
        << "fnmsub lane=" << lane;
  }
}

} // namespace

TEST(VecNarrowArithmeticTest, NarrowIntegerMulAndFmaExtremaAreModular) {
  run_narrow_arithmetic_extrema_test<std::int16_t>();
  run_narrow_arithmetic_extrema_test<std::uint16_t>();
}

template <typename T>
class VecArithmeticTest : public ::testing::Test {};

TYPED_TEST_SUITE(
    VecArithmeticTest,
    vec_test::AllElementTypes,
    vec_test::ElementTypeName);

TYPED_TEST(VecArithmeticTest, BasicOperationsCoverEveryLaneAndScalableShape) {
  run_basic_arithmetic_test<TypeParam>();
}

TYPED_TEST(VecArithmeticTest, ExtremaCoverEveryLaneAndScalableShape) {
  run_extrema_test<TypeParam>();
}

TYPED_TEST(VecArithmeticTest, FmaOperationsCoverEveryLaneAndScalableShape) {
  using T = TypeParam;
  if constexpr (std::same_as<T, vecops::float16_t> || std::same_as<T, vecops::bfloat16_t>) {
    run_fma_operation_test<vec::FmaddOp, T>();
    run_fma_operation_test<vec::FmsubOp, T>();
    run_fma_operation_test<vec::FnmaddOp, T>();
    run_fma_operation_test<vec::FnmsubOp, T>();
  } else {
    run_fma_test<T>();
  }
}

TYPED_TEST(VecArithmeticTest, FloatingDivisionByZeroAndNaN) {
  run_floating_division_edge_test<TypeParam>();
}

TYPED_TEST(VecArithmeticTest, ExtremaRetainBackendFloatingSpecialValues) {
  run_floating_extrema_edge_test<TypeParam>();
}

#if defined(CPU_CAPABILITY_SVE) && defined(HAS_FIXED_SVE_BITS)
TYPED_TEST(VecArithmeticTest, FixedSVEBatchesBeyondTupleLimit) {
  run_fixed_sve_arithmetic_test<TypeParam>();
}
#endif
