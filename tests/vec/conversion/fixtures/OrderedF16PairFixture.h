// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>
#include "vecops/vec/VecBase.h"

namespace vec_test {

template <vecops::vec::VectorTag Tag>
constexpr bool can_materialize_i64_indices() {
#if defined(CPU_CAPABILITY_SVE) && !defined(HAS_FIXED_SVE_BITS)
  using IndexTag = vecops::vec::Rebind<std::int64_t, Tag>;
  if constexpr (vecops::vec::is_scalable_tag_v<IndexTag>)
    return vecops::vec::scale_power_v<IndexTag> <= VEC_MAX_POW;
  else
    return vecops::vec::fixed_lanes_v<IndexTag> * sizeof(std::int64_t) <= 16;
#else
  return true;
#endif
}

} // namespace vec_test
