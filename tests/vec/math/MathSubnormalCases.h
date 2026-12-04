// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once

#include <gtest/gtest.h>

#include <limits>
#include <type_traits>

#include "vecops/vec/Vec.h"

namespace vec_test::math_subnormal_cases {
namespace v = vecops::vec;

template <typename T, v::ExpBase Base, v::Accuracy A, bool NegativeOnly,
          typename... Options>
void check_exp_storage_contract(Options... options) {
  // Well inside each storage format's subnormal-output interval. All
  // inputs are finite normal numbers, independently of Inf/NaN behavior.
  constexpr bool half = std::same_as<T, vecops::float16_t>;
  constexpr bool wide = std::same_as<T, double>;
  const T input = Base == v::ExpBase::E ? T(half ? -12 : wide ? -710 : -90)
      : Base == v::ExpBase::Base2 ? T(half ? -20 : wide ? -1030 : -130)
      : T(half ? -6 : wide ? -310 : -40);
  const v::ScalableTag<T, 1> tag;
  const auto evaluate = [&](auto... population) {
    if constexpr (NegativeOnly)
      return v::ExpCpo<Base>{}(tag, v::fill(tag, input), v::opt::math::accuracy<A>,
          v::opt::assume(v::fp::nonpositive_or_nan), options..., population...);
    else
      return v::ExpCpo<Base>{}(tag, v::fill(tag, input), v::opt::math::accuracy<A>,
          options..., population...);
  };
  const auto result = evaluate();
  constexpr bool gradual = A == v::Accuracy::Strict && sizeof...(Options) != 0;
  for (vecops::nint_t lane = 0; lane < v::size(tag); ++lane) {
    const double value = static_cast<double>(v::get(tag, result, lane));
    if constexpr (gradual) {
      EXPECT_GT(value, 0);
      EXPECT_LT(value, static_cast<double>(std::numeric_limits<T>::min()));
    } else {
      EXPECT_EQ(value, 0) << "Fast/Estimate and default Strict must flush";
    }
  }
  // Inactive values are caller-owned and must survive even when they are
  // subnormal. The flush contract applies only to computed active lanes.
  const auto inactive = v::fill(tag, std::numeric_limits<T>::denorm_min());
  const auto mask = v::mwhilelt(tag, vecops::nint_t{0}, vecops::nint_t{1});
  const auto merged = evaluate(v::opt::masked(mask), v::opt::merge(inactive));
  for (vecops::nint_t lane = 1; lane < v::size(tag); ++lane)
    EXPECT_EQ(static_cast<double>(v::get(tag, merged, lane)),
              static_cast<double>(std::numeric_limits<T>::denorm_min()));
}

template <typename T, v::ExpBase Base, v::Accuracy A>
void check_domains() {
  check_exp_storage_contract<T, Base, A, false>();
  check_exp_storage_contract<T, Base, A, true>();
}
template <typename T, v::ExpBase Base>
void check_tiers() {
  check_domains<T, Base, v::Accuracy::Strict>();
  check_domains<T, Base, v::Accuracy::Fast>();
  check_domains<T, Base, v::Accuracy::Estimate>();
  check_exp_storage_contract<T, Base, v::Accuracy::Strict, false>(
      v::opt::fp::preserve_subnormals);
  check_exp_storage_contract<T, Base, v::Accuracy::Strict, true>(
      v::opt::fp::preserve_subnormals);
}

} // namespace vec_test::math_subnormal_cases
