// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

#include "vecops/vec/Math.h"
#include "vec/support/FloatingPointTest.h"
#include "vec/support/Shapes.h"

namespace vec_test::exp_cases {
namespace vec = vecops::vec;

using vec_test::as_double;
using vec_test::bits;

constexpr int kMathOperationCount = 18;
constexpr long double kLog2Base10Long = 3.321928094887362347870319429489L;

enum class MathOperation {
  ExpStrict,
  ExpFast,
  ExpEstimate,
  ExpNegStrict,
  ExpNegFast,
  ExpNegEstimate,
  Exp2Strict,
  Exp2Fast,
  Exp2Estimate,
  Exp2NegStrict,
  Exp2NegFast,
  Exp2NegEstimate,
  Exp10Strict,
  Exp10Fast,
  Exp10Estimate,
  Exp10NegStrict,
  Exp10NegFast,
  Exp10NegEstimate,
};

constexpr vec::ExpBase operation_base(MathOperation op) {
  return static_cast<vec::ExpBase>(static_cast<int>(op) / 6);
}

constexpr vec::Accuracy operation_tier(MathOperation op) {
  constexpr vec::Accuracy tiers[] = {
      vec::Accuracy::Strict, vec::Accuracy::Fast, vec::Accuracy::Estimate};
  return tiers[static_cast<int>(op) % 3];
}

constexpr bool operation_negative(MathOperation op) {
  return static_cast<int>(op) % 6 >= 3;
}

template <MathOperation Operation, typename T, bool IncludeWidest = true>
void run_math_shapes_test();
template <MathOperation Operation, typename T>
void run_math_widest_shape_test();
template <MathOperation Operation, typename T>
void run_math_dense_test();
template <typename T>
void run_math_ieee_edges_test();
template <MathOperation Operation, typename T>
void run_fixed_sve_math_test();

} // namespace vec_test::exp_cases

using namespace vec_test::exp_cases;

template <typename T>
class VecExpTest : public ::testing::Test {};

TYPED_TEST_SUITE(
    VecExpTest,
    vec_test::FloatingElementTypes,
    vec_test::ElementTypeName);

template <MathOperation Operation, typename T>
void run_strict_exp_shapes() {
  if constexpr (sizeof(T) == 2) {
    run_math_shapes_test<Operation, T, false>();
    run_math_widest_shape_test<Operation, T>();
  } else {
    run_math_shapes_test<Operation, T>();
  }
}

template <typename T>
void run_all_math_shapes() {
  run_strict_exp_shapes<MathOperation::ExpStrict, T>();
  run_math_shapes_test<MathOperation::ExpFast, T>();
  run_math_shapes_test<MathOperation::ExpEstimate, T>();
  run_math_shapes_test<MathOperation::ExpNegStrict, T>();
  run_math_shapes_test<MathOperation::ExpNegFast, T>();
  run_math_shapes_test<MathOperation::ExpNegEstimate, T>();
  run_strict_exp_shapes<MathOperation::Exp2Strict, T>();
  run_math_shapes_test<MathOperation::Exp2Fast, T>();
  run_math_shapes_test<MathOperation::Exp2Estimate, T>();
  run_math_shapes_test<MathOperation::Exp2NegStrict, T>();
  run_math_shapes_test<MathOperation::Exp2NegFast, T>();
  run_math_shapes_test<MathOperation::Exp2NegEstimate, T>();
  run_strict_exp_shapes<MathOperation::Exp10Strict, T>();
  run_math_shapes_test<MathOperation::Exp10Fast, T>();
  run_math_shapes_test<MathOperation::Exp10Estimate, T>();
  run_math_shapes_test<MathOperation::Exp10NegStrict, T>();
  run_math_shapes_test<MathOperation::Exp10NegFast, T>();
  run_math_shapes_test<MathOperation::Exp10NegEstimate, T>();
}

template <typename T>
void run_all_math_dense_cases() {
  run_math_dense_test<MathOperation::ExpStrict, T>();
  run_math_dense_test<MathOperation::ExpFast, T>();
  run_math_dense_test<MathOperation::ExpEstimate, T>();
  run_math_dense_test<MathOperation::ExpNegStrict, T>();
  run_math_dense_test<MathOperation::ExpNegFast, T>();
  run_math_dense_test<MathOperation::ExpNegEstimate, T>();
  run_math_dense_test<MathOperation::Exp2Strict, T>();
  run_math_dense_test<MathOperation::Exp2Fast, T>();
  run_math_dense_test<MathOperation::Exp2Estimate, T>();
  run_math_dense_test<MathOperation::Exp2NegStrict, T>();
  run_math_dense_test<MathOperation::Exp2NegFast, T>();
  run_math_dense_test<MathOperation::Exp2NegEstimate, T>();
  run_math_dense_test<MathOperation::Exp10Strict, T>();
  run_math_dense_test<MathOperation::Exp10Fast, T>();
  run_math_dense_test<MathOperation::Exp10Estimate, T>();
  run_math_dense_test<MathOperation::Exp10NegStrict, T>();
  run_math_dense_test<MathOperation::Exp10NegFast, T>();
  run_math_dense_test<MathOperation::Exp10NegEstimate, T>();
}

TYPED_TEST(VecExpTest, EveryOperationShapeAndOptions) {
  run_all_math_shapes<TypeParam>();
}

TYPED_TEST(VecExpTest, DenseAccuracyAndNegativeDomain) {
  run_all_math_dense_cases<TypeParam>();
}

TYPED_TEST(VecExpTest, IeeeEdges) {
  run_math_ieee_edges_test<TypeParam>();
}

TEST(VecExpEstimateBoundaryTest, FiniteResultRemainsFiniteAtUpperBoundary) {
  const vec::ScalableTag<double, 0> f64{};
  const double exp_upper = 0x1.62e42fefa39efp+9;
  const auto exp_input = vec::fill(f64, exp_upper);
  EXPECT_TRUE(std::isfinite(vec::get(f64, vec::exp_est(f64, exp_input), 0)));
  const auto first_lane = vec::opt::first(1);
  EXPECT_TRUE(std::isfinite(vec::get(f64, vec::exp_est(f64, exp_input, first_lane), 0)));

  const vec::ScalableTag<float, 0> f32{};
  const float exp10_upper = 0x1.344134p+5f;
  const auto exp10_input = vec::fill(f32, exp10_upper);
  EXPECT_TRUE(std::isfinite(vec::get(f32, vec::exp10_est(f32, exp10_input), 0)));
  EXPECT_TRUE(std::isfinite(vec::get(f32, vec::exp10_est(f32, exp10_input, first_lane), 0)));
}

#if defined(CPU_CAPABILITY_SVE) && defined(HAS_FIXED_SVE_BITS)
TYPED_TEST(VecExpTest, FixedSVEBatchesBeyondTupleLimit) {
  if constexpr (!std::same_as<TypeParam, vecops::float32_t>) {
    GTEST_SKIP() << "f32 is the representative >4-word floating type";
  } else {
    run_fixed_sve_math_test<MathOperation::ExpStrict, TypeParam>();
    run_fixed_sve_math_test<MathOperation::ExpFast, TypeParam>();
    run_fixed_sve_math_test<MathOperation::ExpEstimate, TypeParam>();
    run_fixed_sve_math_test<MathOperation::ExpNegStrict, TypeParam>();
    run_fixed_sve_math_test<MathOperation::ExpNegFast, TypeParam>();
    run_fixed_sve_math_test<MathOperation::ExpNegEstimate, TypeParam>();
    run_fixed_sve_math_test<MathOperation::Exp2Strict, TypeParam>();
    run_fixed_sve_math_test<MathOperation::Exp2Fast, TypeParam>();
    run_fixed_sve_math_test<MathOperation::Exp2Estimate, TypeParam>();
    run_fixed_sve_math_test<MathOperation::Exp2NegStrict, TypeParam>();
    run_fixed_sve_math_test<MathOperation::Exp2NegFast, TypeParam>();
    run_fixed_sve_math_test<MathOperation::Exp2NegEstimate, TypeParam>();
    run_fixed_sve_math_test<MathOperation::Exp10Strict, TypeParam>();
    run_fixed_sve_math_test<MathOperation::Exp10Fast, TypeParam>();
    run_fixed_sve_math_test<MathOperation::Exp10Estimate, TypeParam>();
    run_fixed_sve_math_test<MathOperation::Exp10NegStrict, TypeParam>();
    run_fixed_sve_math_test<MathOperation::Exp10NegFast, TypeParam>();
    run_fixed_sve_math_test<MathOperation::Exp10NegEstimate, TypeParam>();
  }
}
#endif

namespace {

template <typename T, typename Op>
void check_estimate_finite_boundary(T x, long double reference, Op op) {
  constexpr vecops::vec::ScalableTag<T> tag{};
  const auto input = vecops::vec::fill(tag, x);
  const auto result = op(tag, input, vecops::vec::opt::math::estimate);
  const auto partial = op(tag, input, vecops::vec::opt::math::estimate,
      vecops::vec::opt::first(1), vecops::vec::opt::merge(T(3)));
  for (const T actual : {vecops::vec::get(tag, result, 0),
                         vecops::vec::get(tag, partial, 0)}) {
    ASSERT_TRUE(std::isfinite(actual));
    EXPECT_LE(std::abs(static_cast<long double>(actual) / reference - 1), 0.006L);
  }
  if (vecops::vec::size(tag) > 1)
    EXPECT_EQ(vecops::vec::get(tag, partial, 1), T(3));
}

} // namespace

TEST(VecExpOverflow, EstimateKeepsFiniteBoundary) {
  constexpr double exp_input = 709.782712893384;
  constexpr float exp10_input = 38.5313644f;
  check_estimate_finite_boundary(
      exp_input, std::exp(static_cast<long double>(exp_input)), vecops::vec::exp);
  check_estimate_finite_boundary(exp10_input,
      std::pow(10.0L, static_cast<long double>(exp10_input)), vecops::vec::exp10);
}
