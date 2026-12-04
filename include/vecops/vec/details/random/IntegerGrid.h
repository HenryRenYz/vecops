// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#ifndef VECOPS_VEC_DETAILS_RANDOM_INTEGERGRID_H
#define VECOPS_VEC_DETAILS_RANDOM_INTEGERGRID_H

#include <limits>
#include <type_traits>

#include "vecops/vec/Bit.h"
#include "vecops/vec/Comparison.h"
#include "vecops/vec/Conversion.h"
#include "vecops/vec/details/random/Tags.h"

namespace vecops::vec::details::random {

template <vec::FloatingTag ToTag>
using UniformWorkTag = vec::Rebind<
    std::conditional_t<(sizeof(vec::ElementOf<ToTag>) < sizeof(float32_t)),
                       float32_t, vec::ElementOf<ToTag>>, ToTag>;

/**
 * Whether a random transform must split its inputs before widening.
 *
 * Rebinding f16 or bf16 to f32 preserves the logical lane count and doubles
 * the number of native words for a full-width Tag. On variable-length SVE,
 * the sizeless vector and mask representations support at most four words.
 * A four-word f16 or bf16 result would therefore require an unavailable
 * eight-word f32 working Tag. The caller evaluates matching halves and
 * concatenates their results instead.
 *
 * Fixed-width SVE stores words in sized arrays and has no such tuple limit.
 * This predicate enforces representability before any working Vec or Mask
 * is instantiated.
 *
 * TODO should be a common issue in SVE backend, maybe a uniform API for vector test & split?
 */
template <vec::FloatingTag ToTag>
inline constexpr bool split_uniform_work_v = [] {
#if defined(CPU_CAPABILITY_SVE) && !defined(HAS_FIXED_SVE_BITS)
  if constexpr (vec::is_scalable_tag_v<ToTag>)
    return vec::scale_power_v<UniformWorkTag<ToTag>> > VEC_MAX_POW;
#endif
  return false;
}();

template <int Exponent>
consteval double uniform_pow2() {
  static_assert(Exponent > -128 && Exponent < 128);
  double value = 1.0;
  for (int i = 0; i < (Exponent < 0 ? -Exponent : Exponent); ++i)
    value *= Exponent < 0 ? 0.5 : 2.0;
  return value;
}

template <int Bits, typename ToTag, typename FromTag>
  requires UniformTags<ToTag, FromTag>
VECOPS_ALWAYS_INLINE vec::Vec<ToTag> exact_integer_to_float(
    ToTag to, FromTag from, vec::Vec<FromTag> unsigned_value) {
  using Integer = std::conditional_t<Bits <= 31, int32_t, int64_t>;
  using IntegerTag = vec::Rebind<Integer, ToTag>;
  using Source = vec::ElementOf<FromTag>;
  vec::Vec<IntegerTag> integer;
  if constexpr (sizeof(Integer) < sizeof(Source))
    integer = vec::convert(IntegerTag{}, from, unsigned_value, vec::cvt::wrap);
  else if constexpr (sizeof(Integer) == sizeof(Source))
    integer = vec::bitcast(IntegerTag{}, from, unsigned_value);
  else
    integer = vec::convert(IntegerTag{}, from, unsigned_value);
  return vec::convert(to, IntegerTag{}, integer);
}

/** Convert an odd integer times 2^Exponent, rounding once in the output format. */
template <int Exponent, typename ToTag, typename FromTag>
  requires UniformTags<ToTag, FromTag>
VECOPS_ALWAYS_INLINE vec::Vec<ToTag> scaled_odd_integer(
    ToTag to, FromTag from, vec::Vec<FromTag> odd) {
  using F = vec::ElementOf<ToTag>;
  using U = vec::ElementOf<FromTag>;
  constexpr int width = std::numeric_limits<U>::digits;
  constexpr auto scale = uniform_pow2<Exponent>();
  if constexpr (std::same_as<F, float32_t> && width == 64) {
    // For values exceeding 53 bits, discard 16 low bits and retain a sticky
    // one. The reduced integer is exact in f64 and has more than 24+2 bits.
    // Restoring the power of two then narrowing implements round-to-odd
    // followed by RNE and avoids double rounding at f32 midpoints.
    using WideTag = vec::Rebind<float64_t, FromTag>;
    const auto large = vec::cmpge(from, odd, vec::fill(from, U{1} << 53));
    const auto reduced = vec::bit_or(
        from, vec::shr(from, odd, meta::cint<16>), vec::fill(from, U{1}));
    const auto exact = vec::blend(from, odd, large, reduced);
    const auto wide = vec::convert(WideTag{}, from, exact);
    const auto scale_wide = vec::blend(
        WideTag{}, vec::fill(WideTag{}, scale),
        vec::convert(WideTag{}, from, large),
        vec::fill(WideTag{}, uniform_pow2<Exponent + 16>()));
    return vec::convert(to, WideTag{}, vec::mul(WideTag{}, wide, scale_wide));
  } else if constexpr (std::same_as<F, float32_t> && width == 32) {
    // Signed conversion suffices for the lower half. For the upper half,
    // shift by one with sticky bit and restore the power of two after RNE.
    using SignedTag = vec::Rebind<int32_t, FromTag>;
    const auto signed_bits = vec::bitcast(SignedTag{}, from, odd);
    const auto large = vec::cmplt(SignedTag{}, signed_bits, vec::zeros(SignedTag{}));
    const auto reduced = vec::bit_or(
        from, vec::shr(from, odd, meta::cint<1>), vec::fill(from, U{1}));
    const auto selected = vec::blend(
        SignedTag{}, signed_bits, large, vec::bitcast(SignedTag{}, from, reduced));
    const auto scale_float = vec::blend(
        to, vec::fill(to, F(scale)), vec::convert(to, SignedTag{}, large),
        vec::fill(to, F(2 * scale)));
    return vec::mul(to, vec::convert(to, SignedTag{}, selected), scale_float);
  } else if constexpr (width <= 32) {
    return vec::mul(to, exact_integer_to_float<width>(to, from, odd),
                    vec::fill(to, F(scale)));
  } else {
    return vec::mul(to, vec::convert(to, from, odd), vec::fill(to, F(scale)));
  }
}

/** Represent both distances from the full-width uniform midpoint grid. */
template <typename ToTag, typename FromTag>
  requires UniformTags<ToTag, FromTag> &&
           (sizeof(vec::ElementOf<ToTag>) >= sizeof(float32_t))
VECOPS_ALWAYS_INLINE void midpoint_terms(
    ToTag to, FromTag from, vec::Vec<FromTag> bits,
    vec::Vec<ToTag>& center, vec::Vec<ToTag>& tail) {
  using U = vec::ElementOf<FromTag>;
  constexpr int width = std::numeric_limits<U>::digits;
  const auto inverted = vec::bit_not(from, bits);
  const auto folded = vec::min(from, bits, inverted);
  const auto twice = vec::shl(from, folded, meta::cint<1>);
  tail = scaled_odd_integer<-width - 1>(
      to, from, vec::bit_or(from, twice, vec::fill(from, U{1})));
  const auto distance = scaled_odd_integer<-width - 1>(
      to, from, vec::bit_not(from, twice));
  const auto positive = vec::convert(to, from, vec::cmpgt(from, bits, inverted));
  center = vec::blend(to, vec::neg(to, distance), positive, distance);
}

} // namespace vecops::vec::details::random

#endif // VECOPS_VEC_DETAILS_RANDOM_INTEGERGRID_H
