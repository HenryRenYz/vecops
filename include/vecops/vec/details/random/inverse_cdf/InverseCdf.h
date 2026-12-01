// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#ifndef VECOPS_VEC_DETAILS_RANDOM_INVERSE_CDF_INVERSECDF_H
#define VECOPS_VEC_DETAILS_RANDOM_INVERSE_CDF_INVERSECDF_H

#include <concepts>

#include "vecops/vec/details/random/IntegerGrid.h"
#include "vecops/vec/Math.h"

namespace vecops::vec::details::random {

template <vec::Accuracy A, typename ToTag, typename FromTag>
  requires UniformTags<ToTag, FromTag>
VECOPS_ALWAYS_INLINE vec::Vec<ToTag> gaussian_inverse_cdf(
    ToTag to, FromTag from, vec::Vec<FromTag> bits) {
  if constexpr (split_uniform_work_v<ToTag>) {
    constexpr vec::Half<ToTag> half_to{};
    constexpr vec::Half<FromTag> half_from{};
    return vec::concat(to,
        gaussian_inverse_cdf<A>(half_to, half_from, vec::lower(from, bits)),
        gaussian_inverse_cdf<A>(half_to, half_from, vec::upper(from, bits)));
  } else {
    using WorkTag = UniformWorkTag<ToTag>;
    constexpr WorkTag work{};
    vec::Vec<WorkTag> centered;
    vec::Vec<WorkTag> tail;
    midpoint_terms(work, from, bits, centered, tail);
    constexpr auto work_accuracy = A == vec::Accuracy::Strict &&
        !std::same_as<ToTag, WorkTag> ? vec::Accuracy::Fast : A;
    const auto result = vec::ndtri(
        work, centered, tail, vec::opt::math::accuracy<work_accuracy>);
    return vec::convert(to, work, result);
  }
}

} // namespace vecops::vec::details::random

#endif // VECOPS_VEC_DETAILS_RANDOM_INVERSE_CDF_INVERSECDF_H
