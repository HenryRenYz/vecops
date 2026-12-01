// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT

#include "MaskConversionCases.h"

namespace vec_test::mask_conversion_cases {

#if !defined(CPU_CAPABILITY_SVE) || defined(HAS_FIXED_SVE_BITS)
void run_fixed_mask_conversion_test() {
  using FromTag = vec::FixedTag<int8_t, 64>;
  verify_mask_conversion(FromTag{}, vec::Rebind<vecops::float64_t, FromTag>{});
  using ReverseTag = vec::FixedTag<vecops::float64_t, 64>;
  verify_mask_conversion(ReverseTag{}, vec::Rebind<vecops::uint8_t, ReverseTag>{});
}
#endif

template <typename ToTag, typename FromTag>
concept ConvertsMask = requires(
    ToTag to, FromTag from, vec::Mask<FromTag> mask) {
  vec::convert(to, from, mask);
};

#if defined(CPU_CAPABILITY_SVE) && !defined(HAS_FIXED_SVE_BITS)
static_assert(ConvertsMask<
              vec::ScalableTag<int32_t, 2>, vec::ScalableTag<int8_t>>);
static_assert(!ConvertsMask<
              vec::ScalableTag<int32_t>, vec::ScalableTag<int8_t>>);
#else
static_assert(ConvertsMask<
              vec::ScalableTag<int64_t, 3>, vec::ScalableTag<int8_t>>);
static_assert(!ConvertsMask<
              vec::ScalableTag<int64_t>, vec::ScalableTag<int8_t>>);
static_assert(!ConvertsMask<
              vec::FixedTag<int64_t, 2>, vec::FixedTag<int8_t, 4>>);
#endif

} // namespace vec_test::mask_conversion_cases
