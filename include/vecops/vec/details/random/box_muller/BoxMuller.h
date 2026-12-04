// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#ifndef VECOPS_VEC_DETAILS_RANDOM_BOX_MULLER_BOXMULLER_H
#define VECOPS_VEC_DETAILS_RANDOM_BOX_MULLER_BOXMULLER_H

#include <limits>

#include "vecops/vec/details/random/IntegerGrid.h"
#include "vecops/vec/Math.h"

namespace vecops::vec::details::random {

template <vec::Accuracy A, typename ToTag, typename FromTag>
  requires UniformTags<ToTag, FromTag>
VECOPS_ALWAYS_INLINE void box_phase(
    ToTag to, FromTag from, vec::Vec<FromTag> bits,
    vec::Vec<ToTag>& sine, vec::Vec<ToTag>& cosine) {
  using U = vec::ElementOf<FromTag>;
  constexpr int width = std::numeric_limits<U>::digits;
  constexpr U low_mask = (U{1} << (width - 2)) - 1;
  const auto residue = vec::bit_and(from, bits, vec::fill(from, low_mask));
  const auto reflected = vec::bit_xor(from, residue, vec::fill(from, low_mask));
  const auto distance = vec::min(from, residue, reflected);
  // u = (bits + 1/2) * 2^-width, so the distance in units of pi is
  // (2*distance + 1) * 2^-width. Keep the midpoint numerator in integers.
  const auto numerator = vec::bit_or(
      from, vec::shl(from, distance, meta::cint<1>), vec::fill(from, U{1}));
  const auto reduced = scaled_odd_integer<-width>(to, from, numerator);
  // The integer fold bounds the rounded phase in pi units by 1/4.
  constexpr auto principal = vec::opt::assume(vec::fp::interval<0, 0.25>);
  vec::sincospi(to, reduced, sine, cosine, vec::opt::math::accuracy<A>, principal);
  // With octant bits abc, the sign of sine is a, the sign of cosine
  // is a XOR b, and sine/cosine magnitudes are swapped when b XOR c.
  const auto adjacent = vec::bit_xor(from, bits, vec::shl(from, bits, meta::cint<1>));
  const auto swap_bits = vec::bit_and(from, adjacent, vec::fill(from, U{1} << (width - 2)));
  const auto swap = vec::convert(to, from, vec::cmpne(from, vec::zeros(from), swap_bits));
  const auto sine_magnitude = vec::blend(to, sine, swap, cosine);
  const auto cosine_magnitude = vec::blend(to, cosine, swap, sine);
  if constexpr (sizeof(vec::ElementOf<ToTag>) == sizeof(U)) {
    sine = vec::copysign(to, sine_magnitude, vec::bitcast(to, from, bits));
    cosine = vec::copysign(to, cosine_magnitude, vec::bitcast(to, from, adjacent));
  } else {
    const auto sign_bit = vec::fill(from, U{1} << (width - 1));
    const auto none = vec::zeros(from);
    const auto sine_sign = vec::convert(to, from,
        vec::cmpne(from, none, vec::bit_and(from, bits, sign_bit)));
    const auto cosine_sign = vec::convert(to, from,
        vec::cmpne(from, none, vec::bit_and(from, adjacent, sign_bit)));
    sine = vec::blend(to, sine_magnitude, sine_sign, vec::neg(to, sine_magnitude));
    cosine = vec::blend(to, cosine_magnitude, cosine_sign, vec::neg(to, cosine_magnitude));
  }
}

template <vec::Accuracy A, typename ToTag, typename FromTag>
  requires UniformTags<ToTag, FromTag>
VECOPS_ALWAYS_INLINE void box_muller(
    ToTag to, FromTag from, vec::Vec<FromTag> radial_bits,
    vec::Vec<FromTag> angular_bits, vec::Vec<ToTag>& x, vec::Vec<ToTag>& y) {
  if constexpr (split_uniform_work_v<ToTag>) {
    using HalfTo = vec::Half<ToTag>;
    using HalfFrom = vec::Half<FromTag>;
    vec::Vec<HalfTo> x_low, y_low, x_high, y_high;
    box_muller<A>(HalfTo{}, HalfFrom{}, vec::lower(from, radial_bits),
        vec::lower(from, angular_bits), x_low, y_low);
    box_muller<A>(HalfTo{}, HalfFrom{}, vec::upper(from, radial_bits),
        vec::upper(from, angular_bits), x_high, y_high);
    x = vec::concat(to, x_low, x_high);
    y = vec::concat(to, y_low, y_high);
  } else {
    using WorkTag = UniformWorkTag<ToTag>;
    using F = vec::ElementOf<WorkTag>;
    using U = vec::ElementOf<FromTag>;
    constexpr int width = std::numeric_limits<U>::digits;
    constexpr WorkTag work{};
    constexpr auto accuracy = vec::opt::math::accuracy<A>;
    const auto inverse = vec::bit_not(from, radial_bits);
    const auto folded = vec::min(from, radial_bits, inverse);
    const auto numerator = vec::bit_or(from,
        vec::shl(from, folded, meta::cint<1>), vec::fill(from, U{1}));
    const auto tail = scaled_odd_integer<-width - 1>(work, from, numerator);
    const auto upper = vec::convert(work, from, vec::cmpgt(from, radial_bits, inverse));
    const auto one = vec::fill(work, F(1));
    const auto probability = vec::blend(work, tail, upper, vec::sub(work, one, tail));
    // For the upper half, e=(1-probability)-tail is the exact subtraction
    // residual. Since probability >= 1/2, replacing e/probability by e
    // contributes at most one relative epsilon to log(probability+e):
    // |e| <= epsilon/4 and (1-probability) <= 2*tail when probability < 1.
    // At probability == 1 the correction is exact to first order in tail.
    const auto residual = vec::blend(work, vec::zeros(work), upper,
        vec::sub(work, vec::sub(work, one, probability), tail));
    const auto minus_two = vec::fill(work, F(-2));
    const auto radius = vec::sqrt(work, vec::fmadd(
        work, vec::log(work, probability, accuracy), minus_two,
        vec::mul(work, residual, minus_two)));
    vec::Vec<WorkTag> sine, cosine;
    box_phase<A>(work, from, angular_bits, sine, cosine);
    const auto first = vec::mul(work, radius, cosine);
    const auto second = vec::mul(work, radius, sine);
    x = vec::convert(to, work, first);
    y = vec::convert(to, work, second);
  }
}

} // namespace vecops::vec::details::random

#endif // VECOPS_VEC_DETAILS_RANDOM_BOX_MULLER_BOXMULLER_H
