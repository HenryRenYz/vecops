// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#ifndef VECOPS_VEC_DETAILS_SPECIAL_MATH_H
#define VECOPS_VEC_DETAILS_SPECIAL_MATH_H

// Shared register-only kernels built from vec word operations. The physical
// word tag lets each backend inline its own arithmetic, masks and conversions.
#include <cmath>
#include <limits>
#include <numbers>
#include <utility>

#include "vecops/vec/Conversion.h"
#include "vecops/vec/Rounding.h"
#include "vecops/vec/details/SpecialMathCoefficients.h"

namespace vecops::vec::details {

template <SpecialMathKind Kind, Accuracy A>
struct EnableElementwiseWordBatching<SpecialMathOp<Kind, A>> : std::true_type {};

template <typename Backend, SpecialMathKind Kind, Accuracy A, VectorTag Tag>
struct GenericImpl<Backend, SpecialMathOp<Kind, A>, Tag>
    : UnaryArithmeticGenericImpl<Backend, SpecialMathOp<Kind, A>, Tag> {
  using Op = SpecialMathOp<Kind, A>;
  using UnaryArithmeticGenericImpl<Backend, Op, Tag>::call;

  static VECOPS_ALWAYS_INLINE Vec<Tag> call(
      Op op, Tag tag, Vec<Tag> center, Vec<Tag> tail)
    requires (Kind == SpecialMathKind::Ndtri)
  {
    return construct_words<Backend>(
        tag, [&]<nint_t Index>(Tag) VECOPS_INLINE_LAMBDA {
          return execute_word<Index, Backend>(
              op, tag, ::vecops::vec::get_word<Index>(tag, center),
              ::vecops::vec::get_word<Index>(tag, tail));
        });
  }
};

namespace special_math {

template <FloatingTag Tag>
VECOPS_ALWAYS_INLINE Vec<Tag> constant(Tag tag, double x) {
  return fill(tag, static_cast<ElementOf<Tag>>(x));
}

template <FloatingTag Tag, std::size_t N>
VECOPS_ALWAYS_INLINE Vec<Tag> polynomial(
    Tag tag, Vec<Tag> x, const double (&c)[N]) {
  auto y = constant(tag, c[N - 1]);
  [&]<std::size_t... I>(std::index_sequence<I...>) VECOPS_INLINE_LAMBDA {
    ((y = fmadd(tag, y, x, constant(tag, c[N - 2 - I]))), ...);
  }(std::make_index_sequence<N - 1>{});
  return y;
}

template <FloatingTag Tag, std::size_t N, std::size_t M>
VECOPS_ALWAYS_INLINE Vec<Tag> rational(
    Tag tag, Vec<Tag> x, const double (&p)[N], const double (&q)[M]) {
  return div(tag, polynomial(tag, x, p), polynomial(tag, x, q));
}

template <Accuracy A, FloatingTag Tag>
VECOPS_ALWAYS_INLINE Vec<Tag> log1p_word(Tag tag, Vec<Tag> x) {
  using T = ElementOf<Tag>;
  const auto one = constant(tag, 1);
  const auto magnitude = abs(tag, x);
  const auto small = cmplt(tag, magnitude, constant(tag, 0.0625));
  const auto zero = zeros(tag);
  auto result = x;
  if (mask_any(tag, small)) {
    const auto s = blend(tag, zero, small, x);
    constexpr std::size_t terms =
        A == Accuracy::Strict ? (sizeof(T) == 8 ? 13 : 6) : 4;
    auto p = constant(tag, (terms % 2 ? -1.0 : 1.0) / (terms + 1));
    [&]<std::size_t... I>(std::index_sequence<I...>) VECOPS_INLINE_LAMBDA {
      ((p = fmadd(tag, p, s, constant(tag,
          ((terms - I) % 2 ? 1.0 : -1.0) / (terms - I)))), ...);
    }(std::make_index_sequence<terms - 1>{});
    const auto y = fmadd(tag, mul(tag, s, s), p, s);
    result = blend(tag, result, small, y);
  }
  const auto other = mask_not(tag, small);
  if (mask_any(tag, other)) {
    const auto v = blend(tag, zero, other, x);
    const auto u = add(tag, one, v);
    const auto delta_low = sub(tag, v, sub(tag, u, one));
    const auto delta_high = sub(tag, one, sub(tag, u, v));
    const auto delta = blend(tag, delta_low, cmpgt(tag, v, one), delta_high);
    const auto finite_positive = mask_and(tag, cmpgt(tag, u, zero),
        cmplt(tag, u, constant(tag, std::numeric_limits<T>::infinity())));
    const auto corrected = div(tag,
        blend(tag, zero, finite_positive, delta),
        blend(tag, one, finite_positive, u));
    constexpr Accuracy log_accuracy =
        A == Accuracy::Estimate ? Accuracy::Fast : Accuracy::Strict;
    const auto y = add(tag, log<LogBase::E, log_accuracy>(tag, u), corrected);
    result = blend(tag, result, other, y);
  }
  return blend(tag, result, cmpeq(tag, x, zero), x);
}

template <Accuracy A, FloatingTag Tag>
VECOPS_ALWAYS_INLINE Vec<Tag> expm1_word(Tag tag, Vec<Tag> x) {
  using T = ElementOf<Tag>;
  using I = ElementOf<IndexTag<Tag>>;
  constexpr int digits = std::numeric_limits<T>::digits;
  constexpr int bias = std::numeric_limits<T>::max_exponent - 1;
  constexpr auto ln2_hi = sizeof(T) == 8 ? 0x1.62e42fee00000p-1 : 0x1.62e4p-1;
  constexpr auto ln2_lo = sizeof(T) == 8 ? 0x1.a39ef35793c76p-33 : 0x1.7f7d1cf79abcap-20;
  const auto one = constant(tag, 1);
  const auto upper = constant(tag, (bias + 1) * std::numbers::ln2);
  const auto lower = constant(tag, -digits * std::numbers::ln2 - 1);
  const auto safe = min(tag, max(tag, x, lower), upper);
  const auto n = round_even(tag, mul(tag, safe, constant(tag, std::numbers::log2e)));
  auto r = fnmadd(tag, n, constant(tag, ln2_hi), safe);
  r = fnmadd(tag, n, constant(tag, ln2_lo), r);

  // expm1(r) = r + r^2 P(r), with |r| <= ln(2)/2.
  constexpr double c[] = {
      0.5, 1.0 / 6, 1.0 / 24, 1.0 / 120, 1.0 / 720, 1.0 / 5040,
      1.0 / 40320, 1.0 / 362880, 1.0 / 3628800, 1.0 / 39916800,
      1.0 / 479001600, 1.0 / 6227020800.0, 1.0 / 87178291200.0};
  Vec<Tag> p;
  if constexpr (A == Accuracy::Estimate) {
    constexpr double short_c[]{c[0], c[1], c[2], c[3]};
    p = polynomial(tag, r, short_c);
  } else if constexpr (A == Accuracy::Fast || sizeof(T) == 4) {
    constexpr double short_c[]{c[0], c[1], c[2], c[3], c[4], c[5], c[6]};
    p = polynomial(tag, r, short_c);
  } else {
    p = polynomial(tag, r, c);
  }
  const auto reduced = fmadd(tag, mul(tag, r, r), p, r);
  constexpr IndexTag<Tag> itag{};
  const auto capped_n = min(tag, n, constant(tag, bias));
  // The positive magic bias encodes these small integral exponents in the
  // mantissa on every backend, avoiding an f64->i64 conversion requirement.
  constexpr auto magic = static_cast<T>(std::uint64_t{3} << (digits - 2));
  constexpr I magic_bits = static_cast<I>(
      sizeof(T) == 8 ? 0x4338000000000000 : 0x4b400000);
  const auto i = sub(itag, bitcast(itag, tag, add(tag, capped_n, fill(tag, magic))),
                     fill(itag, magic_bits - static_cast<I>(bias)));
  const auto scale = bitcast(tag, itag, shl(itag, i, digits - 1));
  auto result = fmadd(tag, scale, reduced, sub(tag, scale, one));
  const auto overflow_binade = cmpgt(tag, n, capped_n);
  result = blend(tag, result, overflow_binade,
      mul(tag, scale, add(tag, add(tag, reduced, reduced), constant(tag, 2))));
  result = blend(tag, result, cmplt(tag, x, lower), constant(tag, -1));
  result = blend(tag, result, cmpgt(tag, x, upper),
                 constant(tag, std::numeric_limits<T>::infinity()));
  result = blend(tag, result, cmpeq(tag, x, zeros(tag)), x);
  return blend(tag, result, cmpne(tag, x, x), x);
}

template <FloatingTag Tag, std::size_t N, std::size_t M>
VECOPS_ALWAYS_INLINE Vec<Tag> inverse_tail_piece(
    Tag tag, Vec<Tag> t, double offset, double y,
    const double (&p)[N], const double (&q)[M]) {
  const auto x = sub(tag, t, constant(tag, offset));
  return fmadd(tag, t, rational(tag, x, p, q), mul(tag, t, constant(tag, y)));
}

template <FloatingTag Tag, std::size_t N, std::size_t M>
VECOPS_ALWAYS_INLINE void apply_inverse_tail_piece(
    Tag tag, Vec<Tag> t, Mask<Tag>& remaining, Vec<Tag>& result,
    double limit, double offset, double y,
    const double (&numerator)[N], const double (&denominator)[M]) {
  const auto active = mask_and(tag, remaining, cmplt(tag, t, constant(tag, limit)));
  if (mask_any(tag, active)) {
    const auto safe = blend(tag, constant(tag, offset), active, t);
    result = blend(tag, result, active,
        inverse_tail_piece(tag, safe, offset, y, numerator, denominator));
  }
  remaining = mask_andnot(tag, active, remaining);
}

/** p is a center distance, q is the directly represented complementary tail. */
template <Accuracy A, FloatingTag Tag>
VECOPS_ALWAYS_INLINE Vec<Tag> inverse_magnitude(Tag tag, Vec<Tag> p, Vec<Tag> q) {
  using T = ElementOf<Tag>;
  const auto one = constant(tag, 1);
  const auto zero = zeros(tag);
  if constexpr (sizeof(T) == 4) {
    const auto shoulder = cmpgt(tag, p, constant(tag, 0.75));
    const auto tail = cmpgt(tag, p, constant(tag, 0.9375));
    auto x = fmadd(tag, p, p, constant(tag, -0.5625));
    auto y = mul(tag, p, rational(tag, x, ArmInvCentralP, ArmInvCentralQ));
    if (mask_any(tag, shoulder)) {
      x = fmadd(tag, p, p, constant(tag, -0.87890625));
      y = blend(tag, y, shoulder,
          mul(tag, p, rational(tag, x, ArmInvShoulderP, ArmInvShoulderQ)));
    }
    if (mask_any(tag, tail)) {
      const auto t = div(tag, one, sqrt(tag, neg(tag,
          log<LogBase::E, Accuracy::Strict>(tag, blend(tag, one, tail, q)))));
      const auto z = div(tag, polynomial(tag, t, ArmInvTailP),
                         mul(tag, t, polynomial(tag, t, ArmInvTailQ)));
      y = blend(tag, y, tail, z);
    }
    return y;
  } else {
    const auto center = cmple(tag, p, constant(tag, 0.5));
    auto result = zero;
    if (mask_any(tag, center)) {
      const auto g = mul(tag, p, add(tag, p, constant(tag, 10)));
      result = fmadd(tag, g, rational(tag, p, InvCentralP, InvCentralQ),
                     mul(tag, g, constant(tag, InvCentralY)));
    }
    const auto noncenter = mask_not(tag, center);
    if (!mask_any(tag, noncenter)) return result;

    const auto t = sqrt(tag, neg(tag, log<LogBase::E, Accuracy::Strict>(
        tag, blend(tag, one, noncenter, q))));
    const auto shoulder = mask_and(tag, noncenter,
        cmpge(tag, q, constant(tag, 0.25)));
    if (mask_any(tag, shoulder)) {
      const auto r = rational(tag, sub(tag, q, constant(tag, 0.25)),
                              InvShoulderP, InvShoulderQ);
      result = blend(tag, result, shoulder,
          div(tag, mul(tag, t, constant(tag, std::numbers::sqrt2)),
              add(tag, constant(tag, InvShoulderY), r)));
    }

    auto remaining = mask_andnot(tag, shoulder, noncenter);
    apply_inverse_tail_piece(tag, t, remaining, result, 3, 1.125,
        InvTailNearY, InvTailNearP, InvTailNearQ);
    apply_inverse_tail_piece(tag, t, remaining, result, 6, 3,
        InvTailMidY, InvTailMidP, InvTailMidQ);
    apply_inverse_tail_piece(tag, t, remaining, result, 18, 6,
        InvTailFarY, InvTailFarP, InvTailFarQ);
    apply_inverse_tail_piece(tag, t, remaining, result, 28, 18,
        InvTailExtremeY, InvTailExtremeP, InvTailExtremeQ);
    return result;
  }
}

template <SpecialMathKind Kind, Accuracy A, FloatingTag Tag>
VECOPS_ALWAYS_INLINE Vec<Tag> inverse_word(Tag tag, Vec<Tag> x) {
  using T = ElementOf<Tag>;
  const auto zero = zeros(tag);
  const auto one = constant(tag, 1);
  const auto two = constant(tag, 2);
  const auto inf = constant(tag, std::numeric_limits<T>::infinity());
  const auto nan = constant(tag, std::numeric_limits<T>::quiet_NaN());
  auto p = abs(tag, x);
  auto q = sub(tag, one, p);
  auto sign = x;
  if constexpr (Kind == SpecialMathKind::ErfcInv) {
    sign = sub(tag, one, x);
    q = min(tag, x, sub(tag, two, x));
    p = abs(tag, sign);
  }
  if constexpr (Kind == SpecialMathKind::Ndtri) {
    sign = sub(tag, x, constant(tag, 0.5));
    p = mul(tag, two, abs(tag, sign));
    q = mul(tag, two, min(tag, x, sub(tag, one, x)));
  }
  const auto good = mask_and(tag, cmpgt(tag, q, zero), cmple(tag, q, one));
  const auto safe_p = blend(tag, zero, good, p);
  const auto safe_q = blend(tag, one, good, q);
  auto magnitude = inverse_magnitude<A>(tag, safe_p, safe_q);
  if constexpr (Kind == SpecialMathKind::Ndtri)
    magnitude = mul(tag, magnitude, constant(tag, std::numbers::sqrt2));
  auto result = blend(tag, nan, good, copysign(tag, magnitude, sign));
  result = blend(tag, result, cmpeq(tag, q, zero), copysign(tag, inf, sign));
  return blend(tag, result, cmpne(tag, x, x), x);
}

/** Positive erfc tail or one half of that tail for Gaussian survival. */
template <bool Gaussian, FloatingTag Tag>
VECOPS_ALWAYS_INLINE Vec<Tag> erfc_tail(Tag tag, Vec<Tag> a, Vec<Tag> original) {
  constexpr IndexTag<Tag> itag{};
  const auto one = constant(tag, 1);
  const auto s = div(tag, one, mul(tag, a, a));
  const auto use_near = cmplt(tag, a, constant(tag, 1.0 / 0.35));
  const auto use_far = mask_not(tag, use_near);
  auto r = zeros(tag);
  if (mask_any(tag, use_near))
    r = rational(tag, s, ErfcTailNearP, ErfcTailNearQ);
  if (mask_any(tag, use_far))
    r = blend(tag, r, use_far, rational(tag, s, ErfcTailFarP, ErfcTailFarQ));

  // Clear low significand bits so the leading square is exact even
  // without FMA. Retain the square's remainder in the small exponential.
  const auto h = bitcast(tag, itag, bit_and(
      itag, bitcast(itag, tag, original), fill(itag, ~std::int64_t{0xffffffff})));
  const auto f = constant(tag, Gaussian ? 0.5 : 1.0);
  const auto hh = mul(tag, mul(tag, h, h), f);
  const auto d = mul(tag, sub(tag, h, original), add(tag, h, original));
  const auto low = fmadd(tag, d, f, r);
  const auto scaled = cmpgt(tag, a, constant(tag, 26));
  const auto offset = blend(tag, constant(tag, -0.5625), scaled,
                           constant(tag, 127.4375));
  const auto hi = sub(tag, offset, hh);
  const auto ehi = exp<ExpBase::E, Accuracy::Strict, true>(tag, hi);
  const auto elo = exp<ExpBase::E, Accuracy::Strict, false>(tag, low);
  return mul(tag, div(tag, mul(tag, ehi, elo), a),
      blend(tag, f, scaled, mul(tag, f, constant(tag, 0x1.42eb9f39afb0bp-185))));
}

// Error of the rounded x/sqrt(2) argument, used only below 1.25.
template <FloatingTag Tag>
VECOPS_ALWAYS_INLINE Vec<Tag> gaussian_argument_error(
    Tag tag, Vec<Tag> x, Vec<Tag> rounded) {
  constexpr double scale = 0x1.6a09e667f3bcdp-1;
  constexpr double low = -0x1.bdd3413b26456p-55;
#if defined(HAS_FMA) || defined(CPU_CAPABILITY_SVE) || defined(CPU_CAPABILITY_GENERIC)
  const auto error = fmsub(tag, x, constant(tag, scale), rounded);
#else
  // Split into <=26-bit products for the non-fused AVX path.
  constexpr IndexTag<Tag> itag{};
  const auto high_x = bitcast(tag, itag, bit_and(itag,
      bitcast(itag, tag, x), fill(itag, ~std::int64_t{0x7ffffff})));
  const auto low_x = sub(tag, x, high_x);
  constexpr double high_scale = 0x1.6a09e60000000p-1;
  constexpr double low_scale = scale - high_scale;
  auto error = sub(tag, mul(tag, high_x, constant(tag, high_scale)), rounded);
  error = add(tag, error, mul(tag, high_x, constant(tag, low_scale)));
  error = add(tag, error, mul(tag, low_x, constant(tag, high_scale)));
  error = add(tag, error, mul(tag, low_x, constant(tag, low_scale)));
#endif
  return fmadd(tag, x, constant(tag, low), error);
}

template <SpecialMathKind Kind, FloatingTag Tag>
VECOPS_ALWAYS_INLINE Vec<Tag> forward_erf_word(Tag tag, Vec<Tag> x) {
  constexpr bool gaussian = Kind == SpecialMathKind::Ndtr;
  const auto zero = zeros(tag);
  const auto one = constant(tag, 1);
  const auto two = constant(tag, 2);
  const auto original = abs(tag, x);
  const auto a = gaussian ? mul(tag, original, constant(tag, std::numbers::sqrt2 / 2))
                         : original;
  const auto center = cmplt(tag, a, constant(tag, 0.84375));
  const auto shoulder = mask_and(tag, mask_not(tag, center),
                                 cmplt(tag, a, constant(tag, 1.25)));
  constexpr double limit = Kind == SpecialMathKind::Erf ? 6 : 28;
  const auto tail = mask_and(tag, cmpge(tag, a, constant(tag, 1.25)),
                            cmplt(tag, a, constant(tag, limit)));
  auto result = Kind == SpecialMathKind::Erf ? one : zero;
  if (mask_any(tag, center)) {
    const auto s = blend(tag, zero, center, a);
    const auto r = rational(tag, mul(tag, s, s), ErfCentralP, ErfCentralQ);
    if constexpr (Kind == SpecialMathKind::Erf) {
      const auto normal = fmadd(tag, s, r, s);
      const auto tiny = cmplt(tag, s, constant(tag, 0x1p-500));
      result = blend(tag, result, center,
          blend(tag, normal, tiny, mul(tag, s, constant(tag, 0x1.20dd750429b6dp+0))));
    } else {
      const auto complement = sub(tag, sub(tag, constant(tag, 0.5), s),
                                  mul(tag, s, r));
      const auto y = gaussian ? fmadd(tag, complement, constant(tag, 0.5),
                                     constant(tag, 0.25))
                              : add(tag, constant(tag, 0.5), complement);
      result = blend(tag, result, center, y);
    }
  }
  if (mask_any(tag, shoulder)) {
    const auto s = sub(tag, blend(tag, one, shoulder, a), one);
    const auto r = rational(tag, s, ErfShoulderP, ErfShoulderQ);
    constexpr double anchor = 0.845062911510467529297;
    auto y = Kind == SpecialMathKind::Erf
        ? add(tag, constant(tag, anchor), r)
        : sub(tag, constant(tag, 1 - anchor), r);
    if constexpr (gaussian) y = mul(tag, y, constant(tag, 0.5));
    result = blend(tag, result, shoulder, y);
  }
  if constexpr (gaussian) {
    const auto interior = mask_or(tag, center, shoulder);
    if (mask_any(tag, interior)) {
      const auto s = blend(tag, zero, interior, a);
      constexpr double coefficients[]{
          1., 1., 1. / 2, 1. / 6, 1. / 24, 1. / 120, 1. / 720,
          1. / 5040, 1. / 40320};
      const auto derivative = mul(tag, constant(tag, -0x1.20dd750429b6dp-1),
          polynomial(tag, neg(tag, mul(tag, s, s)), coefficients));
      const auto delta = gaussian_argument_error(
          tag, blend(tag, zero, interior, original), s);
      result = fmadd(tag, derivative, delta, result);
    }
  }
  if (mask_any(tag, tail)) {
    const auto safe_a = blend(tag, constant(tag, 1.25), tail, a);
    const auto safe_original = blend(tag,
        constant(tag, gaussian ? 1.25 * std::numbers::sqrt2 : 1.25),
        tail, original);
    const auto y = erfc_tail<gaussian>(tag, safe_a, safe_original);
    result = blend(tag, result, tail,
        Kind == SpecialMathKind::Erf ? sub(tag, one, y) : y);
  }
  if constexpr (Kind == SpecialMathKind::Erf) result = copysign(tag, result, x);
  if constexpr (Kind == SpecialMathKind::Erfc)
    result = blend(tag, result, cmplt(tag, x, zero), sub(tag, two, result));
  if constexpr (gaussian)
    result = blend(tag, result, cmpgt(tag, x, zero), sub(tag, one, result));
  return blend(tag, result, cmpne(tag, x, x), x);
}

// Native BF16 conversion instructions can flush binary32 denormals.
// Use register integer operations for the special functions' gradual contract.
template <FloatingTag BfTag, FloatingTag FloatTag>
VECOPS_ALWAYS_INLINE Vec<FloatTag> widen_bfloat(
    FloatTag to, BfTag from, Vec<BfTag> value) {
  constexpr Rebind<std::uint16_t, BfTag> bbits{};
  constexpr Rebind<std::uint32_t, FloatTag> fbits{};
  const auto bits = convert(fbits, bbits, bitcast(bbits, from, value));
  return bitcast(to, fbits, shl(fbits, bits, meta::cint<16>));
}

template <FloatingTag BfTag, FloatingTag FloatTag>
VECOPS_ALWAYS_INLINE Vec<BfTag> narrow_bfloat(
    BfTag to, FloatTag from, Vec<FloatTag> value) {
  constexpr Rebind<std::uint16_t, BfTag> bbits{};
  constexpr Rebind<std::uint32_t, FloatTag> fbits{};
  const auto bits = bitcast(fbits, from, value);
  const auto high = shr(fbits, bits, meta::cint<16>);
  const auto bias = add(fbits, fill(fbits, std::uint32_t(0x7fff)),
                       bit_and(fbits, high, fill(fbits, std::uint32_t(1))));
  const auto rounded = shr(fbits, add(fbits, bits, bias), meta::cint<16>);
  const auto magnitude = bit_and(fbits, bits, fill(fbits, std::uint32_t(0x7fffffff)));
  const auto nan = cmpgt(fbits, magnitude, fill(fbits, std::uint32_t(0x7f800000)));
  return bitcast(to, bbits, convert(bbits, fbits,
      blend(fbits, rounded, nan, fill(fbits, std::uint32_t(0x7fc0))),
      cvt::wrap));
}

template <SpecialMathKind Kind, Accuracy A, FloatingTag Tag>
VECOPS_ALWAYS_INLINE Vec<Tag> word(Tag tag, Vec<Tag> x) {
  using T = ElementOf<Tag>;
  if constexpr (Kind == SpecialMathKind::Log1p) {
    return log1p_word<A>(tag, x);
  } else if constexpr (Kind == SpecialMathKind::Expm1) {
    return expm1_word<A>(tag, x);
  } else if constexpr (sizeof(T) == 4 &&
                       (A == Accuracy::Strict || Kind == SpecialMathKind::Erf ||
                        Kind == SpecialMathKind::Erfc || Kind == SpecialMathKind::Ndtr)) {
    // Rebind keeps the lane order and batches the two widened words on SVE
    // and wide x86. The only narrowing occurs after the wide kernel.
    constexpr Rebind<double, Tag> wide{};
    const auto y = execute(SpecialMathOp<Kind, A>{}, wide, convert(wide, tag, x));
    return convert(tag, wide, y);
  } else if constexpr (Kind == SpecialMathKind::Erf ||
                       Kind == SpecialMathKind::Erfc || Kind == SpecialMathKind::Ndtr) {
    return forward_erf_word<Kind>(tag, x);
  } else {
    return inverse_word<Kind, A>(tag, x);
  }
}

} // namespace special_math

template <SpecialMathKind Kind, Accuracy A>
struct SpecialMathWordImpl {
  template <nint_t, FloatingTag Tag>
  static VECOPS_ALWAYS_INLINE NativeWordVec<Tag> call(
      SpecialMathOp<Kind, A>, Tag, NativeWordVec<Tag> value) {
    using WordTag = VecToTag<NativeWordVec<Tag>>;
    using T = ElementOf<Tag>;
    constexpr WordTag word_tag{};
    if constexpr (sizeof(T) >= 4) {
      return special_math::word<Kind, A>(word_tag, value);
    } else {
      constexpr Rebind<float, WordTag> wide{};
      constexpr bool inverse = Kind == SpecialMathKind::ErfInv ||
          Kind == SpecialMathKind::ErfcInv || Kind == SpecialMathKind::Ndtri;
      // The native binary32 inverse's error is far below one narrow ULP.
      // Avoid a second widening to binary64 before the final pack.
      constexpr Accuracy work_accuracy =
          A == Accuracy::Strict && inverse ? Accuracy::Fast : A;
      if constexpr (std::same_as<T, bfloat16_t>) {
        const auto y = execute(SpecialMathOp<Kind, work_accuracy>{}, wide,
                               special_math::widen_bfloat(wide, word_tag, value));
        return special_math::narrow_bfloat(word_tag, wide, y);
      } else {
        const auto y = execute(SpecialMathOp<Kind, work_accuracy>{}, wide,
                               convert(wide, word_tag, value));
        return convert(word_tag, wide, y);
      }
    }
  }

  template <nint_t, FloatingTag Tag>
  static VECOPS_ALWAYS_INLINE NativeWordVec<Tag> call(
      SpecialMathOp<Kind, A> op, Tag, NativeWordVec<Tag> centered,
      NativeWordVec<Tag> tail)
    requires (Kind == SpecialMathKind::Ndtri)
  {
    using WordTag = VecToTag<NativeWordVec<Tag>>;
    constexpr WordTag word_tag{};
    using T = ElementOf<Tag>;
    if constexpr (std::same_as<T, float> && A == Accuracy::Strict) {
      constexpr Rebind<double, WordTag> wide{};
      const auto y = execute(op, wide, convert(wide, word_tag, centered),
                             convert(wide, word_tag, tail));
      return convert(word_tag, wide, y);
    } else {
      using special_math::constant;
      const auto a = mul(word_tag, constant(word_tag, 2), abs(word_tag, centered));
      const auto q = mul(word_tag, constant(word_tag, 2), tail);
      const auto valid = cmpgt(word_tag, q, zeros(word_tag));
      const auto magnitude = special_math::inverse_magnitude<A>(
          word_tag, a, blend(word_tag, constant(word_tag, 1), valid, q));
      const auto y = mul(word_tag, constant(word_tag, std::numbers::sqrt2),
                         magnitude);
      return copysign(word_tag, blend(word_tag,
          constant(word_tag, std::numeric_limits<T>::infinity()), valid, y),
          centered);
    }
  }

  template <nint_t Index, FloatingTag Tag, typename Policy>
  static VECOPS_ALWAYS_INLINE NativeWordVec<Tag> call(
      SpecialMathOp<Kind, A> op, Tag tag, NativeWordVec<Tag> value,
      NativeWordMask<Tag> mask, NativeWordVec<Tag> inactive, Policy) {
    return masked_unary_word(tag, mask, inactive, value,
        [&](auto safe) VECOPS_INLINE_LAMBDA {
          return call<Index>(op, tag, safe);
        });
  }
};

template <SpecialMathKind Kind, Accuracy A>
struct NativeWordImpl<ScalarBackend, SpecialMathOp<Kind, A>>
    : SpecialMathWordImpl<Kind, A> {};
template <SpecialMathKind Kind, Accuracy A>
struct NativeWordImpl<X86Backend, SpecialMathOp<Kind, A>>
    : SpecialMathWordImpl<Kind, A> {};
template <SpecialMathKind Kind, Accuracy A>
struct NativeWordImpl<SVEBackend, SpecialMathOp<Kind, A>>
    : SpecialMathWordImpl<Kind, A> {};

} // namespace vecops::vec::details

#endif // VECOPS_VEC_DETAILS_SPECIAL_MATH_H
