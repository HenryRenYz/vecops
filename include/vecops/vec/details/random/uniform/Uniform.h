// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#ifndef VECOPS_VEC_DETAILS_RANDOM_UNIFORM_UNIFORM_H
#define VECOPS_VEC_DETAILS_RANDOM_UNIFORM_UNIFORM_H

#include <limits>
#include <algorithm>

#include "vecops/vec/details/random/IntegerGrid.h"

namespace vecops::vec::details::random {

template <bool Open, typename ToTag, typename FromTag>
  requires UniformTags<ToTag, FromTag>
VECOPS_ALWAYS_INLINE vec::Vec<ToTag> exact_uniform(
    ToTag to, FromTag from, vec::Vec<FromTag> bits) {
  if constexpr (split_uniform_work_v<ToTag>) {
    using HalfTo = vec::Half<ToTag>;
    using HalfFrom = vec::Half<FromTag>;
    return vec::concat(to,
        exact_uniform<Open>(HalfTo{}, HalfFrom{}, vec::lower(from, bits)),
        exact_uniform<Open>(HalfTo{}, HalfFrom{}, vec::upper(from, bits)));
  } else {
    using WorkTag = UniformWorkTag<ToTag>;
    using Work = vec::ElementOf<WorkTag>;
    constexpr int source_bits = std::numeric_limits<vec::ElementOf<FromTag>>::digits;
    constexpr int result_bits = std::numeric_limits<vec::ElementOf<ToTag>>::digits;
    constexpr int grid_bits = std::min(source_bits, result_bits - int(Open));
    const auto k = vec::shr(from, bits, meta::cint<source_bits - grid_bits>);
    auto numerator = exact_integer_to_float<grid_bits>(WorkTag{}, from, k);
    if constexpr (Open)
      numerator = vec::add(WorkTag{}, numerator, vec::fill(WorkTag{}, Work(0.5)));
    const auto result = vec::mul(WorkTag{}, numerator,
        vec::fill(WorkTag{}, Work(uniform_pow2<-grid_bits>())));
    return vec::convert(to, WorkTag{}, result);
  }
}

} // namespace vecops::vec::details::random

#endif // VECOPS_VEC_DETAILS_RANDOM_UNIFORM_UNIFORM_H
