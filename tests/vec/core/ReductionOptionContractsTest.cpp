// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT

#include "ReductionCases.h"

namespace vec_test::reduction_cases {

template <typename Tag, typename... Options>
concept CanReduceAddWith = requires(
    Tag tag, vec::Vec<Tag> value, Options&&... options) {
  vec::reduce_add(tag, value, std::forward<Options>(options)...);
};

void run_reduction_options_test() {
#if defined(CPU_CAPABILITY_SVE) && !defined(HAS_FIXED_SVE_BITS)
  using Tag = vec::ScalableTag<vecops::float32_t, 0>;
#else
  using Tag = vec::FixedTag<vecops::float32_t, 4>;
#endif
  using Mask = vec::Mask<Tag>;
  static_assert(CanReduceAddWith<Tag, vec::opt::Masked<Mask>>);
  static_assert(!CanReduceAddWith<Tag, Mask>);
  static_assert(!CanReduceAddWith<Tag, vec::opt::Zero>);
  static_assert(!CanReduceAddWith<Tag, vec::opt::ScalarMerge<vecops::float32_t>>);
  static_assert(!CanReduceAddWith<
      Tag, vec::opt::Masked<Mask>, vec::opt::Masked<Mask>>);
}

void run_reduction_skeleton_test() {
  static_assert(std::same_as<decltype(vec::reduce_add), const vec::ReduceAddOp>);
  static_assert(std::same_as<decltype(vec::reduce_max), const vec::ReduceMaxOp>);
  static_assert(std::same_as<decltype(vec::reduce_min), const vec::ReduceMinOp>);
}

} // namespace vec_test::reduction_cases
