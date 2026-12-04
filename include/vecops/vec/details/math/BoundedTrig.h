// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#ifndef VECOPS_VEC_DETAILS_MATH_BOUNDEDTRIG_H
#define VECOPS_VEC_DETAILS_MATH_BOUNDEDTRIG_H

#include <type_traits>

#include "vecops/vec/Arithmetic.h"
#include "vecops/vec/Basic.h"
#include "vecops/vec/Comparison.h"
#include "vecops/vec/Math.h"

namespace vecops::vec::details {

template <typename T>
inline constexpr T trig_pio2_hi = [] {
  if constexpr (std::same_as<T, float16_t>) return T::from_bits(0x3e48);
  else return static_cast<T>(0x1.921fb54442d18p+0);
}();

template <typename T>
inline constexpr T trig_pio2_lo = [] {
  if constexpr (std::same_as<T, float16_t>)
    return T::from_bits(0x0fec);
  else if constexpr (std::same_as<T, float32_t>)
    return T(-4.37113900018624283e-8f);
  else
    return T(0x1.1a62633145c07p-54);
}();

template <TrigUnit Unit, FloatingTag Tag>
VECOPS_ALWAYS_INLINE NativeWordVec<Tag> bounded_trig_radians(
    Tag tag, NativeWordVec<Tag> x) {
  if constexpr (Unit == TrigUnit::Pi)
    return mul(tag, x, fill_word(tag, ElementOf<Tag>(0x1.921fb54442d18p+1)));
  else
    return x;
}

template <TrigUnit Unit, FloatingTag Tag>
VECOPS_ALWAYS_INLINE NativeWordVec<Tag> bounded_trig_complement(
    Tag tag, NativeWordVec<Tag> magnitude) {
  using T = ElementOf<Tag>;
  if constexpr (Unit == TrigUnit::Pi) {
    return sub(tag, fill_word(tag, T(0.5)), magnitude);
  } else {
    // The first subtraction is exact on the folded interval by Sterbenz's lemma.
    return add(tag, sub(tag, fill_word(tag, trig_pio2_hi<T>), magnitude),
               fill_word(tag, trig_pio2_lo<T>));
  }
}

template <TrigUnit Unit, FloatingTag Tag>
VECOPS_ALWAYS_INLINE NativeWordVec<Tag> bounded_trig_fold(
    Tag tag, NativeWordVec<Tag> x, NativeWordMask<Tag>& swap) {
  using T = ElementOf<Tag>;
  const auto a = abs(tag, x);
  swap = cmpgt(tag, a, fill_word(tag, T(static_cast<double>(trig_quarter<Unit>))));
  return bounded_trig_radians<Unit>(
      tag, blend(tag, a, swap, bounded_trig_complement<Unit>(tag, a)));
}

/** Reuse the same evaluator before and after the one possible quadrant fold. */
template <TrigUnit Unit, TrigRange Range, bool NeedSin, bool NeedCos,
          FloatingTag Tag, typename Evaluate>
VECOPS_ALWAYS_INLINE void bounded_trig_components(
    Tag tag, NativeWordVec<Tag> x, NativeWordVec<Tag>& sine,
    NativeWordVec<Tag>& cosine, Evaluate evaluate) {
  if constexpr (Range == TrigRange::Principal) {
    evaluate.template operator()<NeedSin, NeedCos>(
        bounded_trig_radians<Unit>(tag, x), sine, cosine);
  } else {
    NativeWordMask<Tag> swap;
    const auto r = bounded_trig_fold<Unit>(tag, x, swap);
    NativeWordVec<Tag> sin_r, cos_r;
    evaluate.template operator()<true, true>(r, sin_r, cos_r);
    if constexpr (NeedSin) sine = copysign(tag, blend(tag, sin_r, swap, cos_r), x);
    if constexpr (NeedCos) cosine = blend(tag, cos_r, swap, sin_r);
  }
}

} // namespace vecops::vec::details

#endif // VECOPS_VEC_DETAILS_MATH_BOUNDEDTRIG_H
