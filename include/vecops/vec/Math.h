// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#ifndef VECOPS_VEC_MATH_H
#define VECOPS_VEC_MATH_H

/**
 * @file Math.h
 * @brief The math module: exponential, reciprocal, logarithm, and
 * trigonometric operations with compile-time accuracy options.
 *
 * `exp`, `exp2`, and `exp10` (plus their `*_neg` counterparts) are the
 * canonical exponential entry points.  With no math option they use `Accuracy::Strict`;
 * callers can select another implementation with `opt::math::strict`,
 * `opt::math::fast`, `opt::math::estimate`, or the generic
 * `opt::math::accuracy<A>` option.
 *
 * | Accuracy | Normal-input error contract |
 * |----------|-----------------------------|
 * | Strict   | ULP error <= 1              |
 * | Fast     | ULP error <= 4              |
 * | Estimate | ULP error <= 4 or relative error <= 0.006 |
 *
 * Finite normal reference results must remain finite, including the top
 * binade around the overflow boundary.
 *
 * `exp_strict`, `exp_fast`, and `exp_est` (and the `exp2_*` / `exp10_*`
 * spellings) are convenience forwarding CPOs. Accuracy options are rejected by these
 * fixed-accuracy CPOs; use the canonical CPO when forwarding an accuracy
 * selected by a template parameter.
 *
 * An `opt::assume(fp::interval<...>)` with upper endpoint at most zero
 * selects the nonpositive path, which skips positive overflow handling.
 * Wrap the interval in `fp::or_nan` to allow NaN and retain its propagation.
 * `opt::assume(fp::no_nan)` permits omitting NaN checks and allows infinities.
 *
 * By default every tier flushes subnormal outputs to zero.
 * `opt::fp::preserve_subnormals` selects gradual output with
 * Strict. Fast and Estimate always flush subnormal outputs to zero.
 * The output storage format determines this policy, including widened narrow
 * implementations. Flushing is independent of FPCR/MXCSR; a caller enabling
 * hardware flush can still suppress Strict's gradual results.
 *
 * Accuracy is orthogonal to the unary masking options. Calls may combine one
 * accuracy option with exactly one `opt::masked(mask)`, `opt::first(count)`, or
 * `opt::unmasked` and the usual `opt::zero`/`opt::merge` inactive-lane policy,
 * in any order. `opt::first` is lowered to a backend mask. A call containing
 * only an accuracy option is an ordinary unmasked call.
 *
 * ***
 *
 * `rcp` and `rsqrt` are the reciprocal entry points of the same option
 * system: `rsqrt_strict` / `rsqrt_fast` / `rsqrt_est` and the `rcp_*`
 * spellings are the fixed-accuracy forwarding CPOs. Their per-tier
 * normal-input contracts, keyed to the estimate-plus-Newton ladder the
 * hardware offers (SVE FRSQRTE/FRECPE and FRSQRTS/FRECPS, x86
 * RCP14/RSQRT14 and RCPPS/RSQRTPS):
 *
 * | Accuracy | rcp / rsqrt contract (f32, f64)   | f16, bf16        |
 * |----------|-----------------------------------|------------------|
 * | Strict   | ULP error <= 1                    | ULP error <= 1   |
 * | Fast     | relative error <= 2^-15           | ULP error <= 2   |
 * | Estimate | relative error <= 2^-7            | relative error <= 2^-7 |
 *
 * The ladder mirrors common industry tiers: Estimate is the raw hardware
 * estimate (architecturally 2^-8 on SVE, tighter on x86), Fast adds one
 * Newton step (the classic NEON/SSE estimate-plus-refinement tier used for
 * game math and ML normalization kernels), and Strict refines to at most
 * 1 ULP — the SLEEF u10 class, tighter than CUDA's 2-ULP `rsqrtf`.
 *
 * Special inputs are tier-independent: rcp(+-0) = +-inf, rcp(+-inf) = +-0,
 * rsqrt(+-0) = +inf, rsqrt(x < 0) = NaN, and NaN propagates. When
 * the Preserve option is selected, Strict produces gradual subnormal
 * results (rcp of huge inputs); Fast and Estimate always flush subnormal
 * outputs to signed zero (as does default Strict). The storage-format and
 * hardware-mode rules above apply here too. Accuracy options apply as for
 * the exponential family, including combination with masking options.
 *
 * ***
 *
 * `log`, `log2`, and `log10` are the logarithm entry points of the same
 * option system, with the fixed-accuracy spellings `log_strict` / `log_fast`
 * / `log_est` (and the `log2_*` / `log10_*` forms). Logarithms have no
 * hardware estimate instruction to refine against, so the tiers ladder along
 * the two remaining cost axes — table lookups and polynomial degree — and
 * the top tier targets the accuracy class of Arm's own production SVE
 * libm routines (the optimized-routines implementations that ship in glibc
 * and ArmPL), not the 1-ULP reciprocal class:
 *
 * | Accuracy | f32 (log/log2/log10) | f64              | f16, bf16        |
 * |----------|----------------------|------------------|------------------|
 * | Strict   | ULP error <= 1       | ULP error <= 4   | ULP error <= 1   |
 * | Fast     | relative error <= 2^-13                | ULP error <= 2   |
 * | Estimate | relative error <= 2^-7                 | relative error <= 2^-7 |
 *
 * f64 Strict is the optimized-routines vector-libm class (their measured
 * maxima are 2.64/2.58/2.46 ULP for log/log2/log10; SLEEF's relaxed u35
 * tier is the same class), and pushing it to 1 ULP would need double-double
 * accumulation of the table terms. f32 Strict stays native: a degree-13
 * minimax on the [1/sqrt2, sqrt2) reduction window assembled Cody-Waite
 * style, with the k*log_b(2) term split so the product stays exact inside
 * the final FMA and every other rounding lands at or below the result
 * binade (measured 1 ULP on the SVE backend; the x86 backend evaluates
 * the same kernel natively). Fast is the table-free reduced-degree kernel
 * used by ML and statistics pipelines that only need ~1e-4 relative
 * accuracy; Estimate keeps three polynomial terms for the same 2^-7
 * budget as the reciprocal Estimate tier. On SVE, f16 Fast/Estimate run
 * native half-precision kernels while f16 Strict and bf16 widen through
 * the f32 pipeline, which rounds once into the narrow format; on x86
 * every f16 tier and bf16 widen through the f32 pipeline the same way.
 * The vector backends share the kernel constants (tables and polynomial
 * coefficients) from vec/details/Math.h, so all three bases run identical
 * instruction sequences with matching throughput; the scalar backend
 * alone evaluates the libm logarithm per lane.
 *
 * Special inputs are tier-independent: log(+-0) = -inf, log(+inf) = +inf,
 * log(x < 0) = NaN (including -inf), NaN propagates, and log(1) = +0
 * exactly. Logarithm handles subnormal inputs in every tier and its outputs
 * are never subnormal. Accuracy options apply
 * exactly as for the exponential family, including combination with masking
 * options.
 *
 * ***
 *
 * `sin`, `cos`, `tan`, and their half-revolution counterparts `sinpi`,
 * `cospi`, and `tanpi` use the same three accuracy tiers. `sincos` and
 * `sincospi` share argument reduction and write both results through output
 * references (a pair containing scalable SVE vectors is not a legal C++
 * object). Each component obeys the corresponding unary contract.
 *
 * | Accuracy | f32 / f64 | f16 / bf16 |
 * |----------|-----------|-------------|
 * | Strict   | ULP error <= 4 | ULP error <= 1 |
 * | Fast     | mixed error <= 2^-12 / 2^-26 | 2^-5 / 2^-4 |
 * | Estimate | mixed error <= 2^-7 / 2^-13 | 2^-4 / 2^-3 |
 *
 * Here mixed error means `abs(result-reference) <= eps *
 * max(1, abs(reference))`; this remains meaningful at trigonometric roots
 * and tangent poles, where a purely relative or purely ULP contract does
 * not. Strict is the production vector-libm class used by Arm optimized
 * routines and SLEEF u35 (the full-range Arm kernels measure below 3.5 ULP).
 * Fast retains about half of the target significand and Estimate is the
 * lower-cost graphics/ML tier. Every tier covers the complete finite input
 * domain; large radian arguments take a cold high-precision reduction path.
 *
 * For all eight operations, `opt::assume(fp::interval<...>)` can prove that
 * active inputs are already in the principal interval (|x| <= pi/4 in
 * radians, |x| <= 1/4 in pi units) or need at most one quadrant fold
 * (|x| <= pi/2 in radians, |x| <= 1/2 in pi units). The same accuracy and
 * special-value contracts apply. For radians, `fp::radians_pi_over_4` and
 * `fp::radians_pi_over_2` provide inward-rounded symmetric bounds.
 *
 * Special results are tier-independent and follow C23 Annex F. In
 * particular, radian functions preserve the required signed zero and map
 * infinities to NaN. The pi-scaled family reduces in pi units before
 * converting the small phase to radians. Integer and half-integer values
 * preserve the prescribed signs of zero and infinity. The fused calls accept the usual unary masking
 * options; inactive lanes use the input for both outputs by default, or the
 * same zero/merge value for both outputs when requested.
 *
 * Narrow execution is target- and operation-dependent. On SVE, f16 Fast and
 * Estimate use the native f16 FTMAD/FTSMUL/FTSSEL forms on their hot domain,
 * with a paired-f32 fallback for large arguments and sensitive tangent poles.
 * On AVX512-FP16, every f16 Fast and Estimate operation likewise uses a
 * native-half hot path. Large arguments and sensitive tangent poles retain a
 * paired-f32 fallback. f16 Strict and every bf16 tier widen to f32 on both
 * backends.
 */

#include <cstdint>

#include "vecops/vec/Arithmetic.h"
#include "vecops/vec/Bit.h"
#include "vecops/vec/Comparison.h"
#include "vecops/vec/Rounding.h"

namespace vecops::vec {

/** Exponential base distinguishing exp, exp2, and exp10 op tokens. */
enum class ExpBase : std::uint8_t {
  E,      //< e^x
  Base2,  //< 2^x
  Base10, //< 10^x
};

/** Logarithm base distinguishing log, log2, and log10 op tokens. */
enum class LogBase : std::uint8_t {
  E,      //< log_e
  Base2,  //< log_2
  Base10, //< log_10
};

/** Trigonometric function selected by a related implementation token. */
enum class TrigKind : std::uint8_t { Sin, Cos, Tan };

/** Input unit selected by a trigonometric implementation token. */
enum class TrigUnit : std::uint8_t { Radians, Pi };

namespace details {

template <TrigUnit Unit>
inline constexpr long double trig_quarter = Unit == TrigUnit::Pi
    ? 0.25L : 0xc.90fdaa22168c235p-4L;

/**
 * One related implementation token for every base/accuracy/domain
 * combination. The operator() entries below are the token-level call
 * surface used inside the details layer.
 */
template <ExpBase Base, Accuracy A, bool NegativeOnly, MathPolicy P = {}>
struct ExpOp {
  template <FloatingTag Tag>
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(Tag tag, Vec<Tag> value) const {
    return details::execute(*this, tag, value);
  }

  /** Low-layer masked entry used by option dispatchers and backends. */
  template <FloatingTag Tag, typename Policy>
    requires (details::arithmetic_inactive_policy<Policy>)
  inline Vec<Tag> operator()(
      Tag tag, Vec<Tag> value, Mask<Tag> mask,
      Vec<Tag> inactive, Policy policy) const {
    return details::execute(*this, tag, value, mask, inactive, policy);
  }

  /**
   * Word-level entry for multi-word Tags; single-word Tags resolve to the
   * whole-Tag overload above via execute()'s word_count == 1 branch.
   */
  template <FloatingTag Tag>
    requires (details::multi_word_tag_v<Tag>)
  inline NativeWordVec<Tag> operator()(
      Tag tag, NativeWordVec<Tag> value) const {
    return details::execute_word<0, details::CurrentBackend>(*this, tag, value);
  }
};

/**
 * Token-level exp entry for internal use: every base/accuracy/domain
 * combination is spelled explicitly (exp<Base, A, NegativeOnly>(tag, value)).
 * Shadows the public vec::exp inside details, forcing internal callers to
 * name their accuracy tier instead of silently using the strict default.
 */
template <ExpBase Base, Accuracy A, bool NegativeOnly, MathPolicy P = {}>
inline constexpr ExpOp<Base, A, NegativeOnly, P> exp{};

template <FloatingTag Tag, typename... Options>
consteval bool valid_exp_options_for() {
  if constexpr (has_broadcast_options_v<Options...>)
    return valid_exp_options_for<Tag, BroadcastOptionType<Tag, false, Options>...>();
  constexpr std::size_t accuracy_count =
      option_count_v<IsMathAccuracyOption, Options...>;
  constexpr auto assumptions = option_count_v<IsAssumeOption, Options...>;
  constexpr auto subnormals = option_count_v<IsPreserveSubnormalsOption, Options...>;
  if constexpr (accuracy_count > 1 || assumptions > 1 || subnormals > 1) return false;
  if constexpr (!((is_math_accuracy_option_v<Options> ||
                    IsMathAssumption<std::remove_cvref_t<Options>>::value ||
                    IsPreserveSubnormalsOption<std::remove_cvref_t<Options>>::value ||
                    is_arithmetic_option_for_v<Tag, Options> ||
                    is_first_option_v<Options>) && ...))
    return false;

  constexpr std::size_t arithmetic_count =
      sizeof...(Options) - accuracy_count - assumptions - subnormals;
  if constexpr (arithmetic_count == 0) return true;

  constexpr std::size_t masked_count =
      option_count_v<IsMaskedOption, Options...>;
  constexpr std::size_t unmasked_count =
      option_count_v<IsUnmaskedOption, Options...>;
  constexpr std::size_t first_count =
      option_count_v<IsFirstOption, Options...>;
  constexpr std::size_t zero_count = option_count_v<IsZeroOption, Options...>;
  constexpr std::size_t vector_merge_count =
      option_count_v<IsVectorMergeOption, Options...>;
  constexpr std::size_t scalar_merge_count =
      option_count_v<IsScalarMergeOption, Options...>;
  return masked_count + unmasked_count + first_count == 1 &&
      masked_count * unmasked_count == 0 &&
      masked_count * first_count == 0 &&
      unmasked_count * first_count == 0 && zero_count <= 1 &&
      vector_merge_count + scalar_merge_count <= 1 &&
      zero_count + vector_merge_count + scalar_merge_count <= 1;
}

template <typename... Options>
consteval Accuracy selected_math_accuracy() {
  Accuracy result = Accuracy::Strict;
  ([&]() VECOPS_INLINE_LAMBDA {
    using Option = std::remove_cvref_t<Options>;
    if constexpr (is_math_accuracy_option_v<Option>)
      result = IsMathAccuracyOption<Option>::accuracy;
  }(), ...);
  return result;
}

template <typename... Options>
inline constexpr bool has_math_accuracy_option_v =
    option_count_v<IsMathAccuracyOption, Options...> != 0;

} // namespace details

/** Canonical exponential CPO, parameterized by base. */
template <ExpBase Base>
struct ExpCpo {
  VECOPS_VEC_BROADCAST_UNARY(FloatingTag)

  template <FloatingTag Tag>
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(Tag tag, Vec<Tag> value) const;

  template <Accuracy A, FloatingTag Tag, typename... ArithmeticOptions>
    requires ((!details::is_math_accuracy_option_v<ArithmeticOptions>) && ... &&
              details::valid_exp_options_for<
                  Tag,
                  opt::math::AccuracyOption<A>,
                  ArithmeticOptions...>())
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(
      Tag tag,
      Vec<Tag> value,
      opt::math::AccuracyOption<A>,
      ArithmeticOptions&&... arithmetic_options) const;

  template <FloatingTag Tag, typename... Options>
    requires (sizeof...(Options) > 0 &&
              details::valid_exp_options_for<Tag, Options...>())
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(
      Tag tag, Vec<Tag> value, Options&&... options) const;

  template <FloatingVectorValue V, typename... Options>
    requires (details::valid_exp_options_for<VecToTag<V>, Options...>())
  VECOPS_ALWAYS_INLINE V operator()(V value, Options&&... options) const {
    return (*this)(
        VecToTag<V>{}, value, std::forward<Options>(options)...);
  }
};

/** Fixed-accuracy forwarding CPO used by exp_fast/exp_est/etc. */
template <ExpBase Base, Accuracy A>
struct FixedAccuracyExpCpo {
  VECOPS_VEC_BROADCAST_UNARY(FloatingTag)

  template <FloatingTag Tag, typename... Options>
    requires (!details::has_math_accuracy_option_v<Options...> &&
              details::valid_exp_options_for<
                  Tag, Options..., decltype(opt::math::accuracy<A>)>())
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(
      Tag tag, Vec<Tag> value, Options&&... options) const {
    return ExpCpo<Base>{}(
        tag, value, opt::math::accuracy<A>,
        std::forward<Options>(options)...);
  }

  template <FloatingVectorValue V, typename... Options>
    requires (!details::has_math_accuracy_option_v<Options...> &&
              details::valid_exp_options_for<
                  VecToTag<V>, Options...,
                  decltype(opt::math::accuracy<A>)>())
  VECOPS_ALWAYS_INLINE V operator()(V value, Options&&... options) const {
    return (*this)(
        VecToTag<V>{}, value, std::forward<Options>(options)...);
  }
};

/* **************************************************************************** */
//    Reciprocal operations: rcp, rsqrt                                        //
/* **************************************************************************** */

namespace details {

/** One related implementation token for every reciprocal accuracy tier. */
template <Accuracy A, MathPolicy P = {}>
struct RsqrtOp {
  template <FloatingTag Tag>
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(Tag tag, Vec<Tag> value) const {
    return details::execute(*this, tag, value);
  }

  /** Low-layer masked entry used by option dispatchers and backends. */
  template <FloatingTag Tag, typename Policy>
    requires (details::arithmetic_inactive_policy<Policy>)
  inline Vec<Tag> operator()(
      Tag tag, Vec<Tag> value, Mask<Tag> mask,
      Vec<Tag> inactive, Policy policy) const {
    return details::execute(*this, tag, value, mask, inactive, policy);
  }

  /**
   * Word-level entry for multi-word Tags; single-word Tags resolve to the
   * whole-Tag overload above via execute()'s word_count == 1 branch.
   */
  template <FloatingTag Tag>
    requires (details::multi_word_tag_v<Tag>)
  inline NativeWordVec<Tag> operator()(
      Tag tag, NativeWordVec<Tag> value) const {
    return details::execute_word<0, details::CurrentBackend>(*this, tag, value);
  }
};

template <Accuracy A, MathPolicy P = {}>
struct RcpOp {
  template <FloatingTag Tag>
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(Tag tag, Vec<Tag> value) const {
    return details::execute(*this, tag, value);
  }

  /** Low-layer masked entry used by option dispatchers and backends. */
  template <FloatingTag Tag, typename Policy>
    requires (details::arithmetic_inactive_policy<Policy>)
  inline Vec<Tag> operator()(
      Tag tag, Vec<Tag> value, Mask<Tag> mask,
      Vec<Tag> inactive, Policy policy) const {
    return details::execute(*this, tag, value, mask, inactive, policy);
  }

  /**
   * Word-level entry for multi-word Tags; single-word Tags resolve to the
   * whole-Tag overload above via execute()'s word_count == 1 branch.
   */
  template <FloatingTag Tag>
    requires (details::multi_word_tag_v<Tag>)
  inline NativeWordVec<Tag> operator()(
      Tag tag, NativeWordVec<Tag> value) const {
    return details::execute_word<0, details::CurrentBackend>(*this, tag, value);
  }
};

/** Token-level entries for internal use; see details::exp above. */
template <Accuracy A, MathPolicy P = {}>
inline constexpr RsqrtOp<A, P> rsqrt{};
template <Accuracy A, MathPolicy P = {}>
inline constexpr RcpOp<A, P> rcp{};

/**
 * Option rules for rcp/rsqrt mirror the exp family: at most one accuracy
 * option, exactly one of masked/unmasked/first when masking at all, and at
 * most one zero/merge population option.
 */
template <FloatingTag Tag, typename... Options>
consteval bool valid_reciprocal_options_for() {
  return option_count_v<IsAssumeOption, Options...> == 0 &&
      valid_exp_options_for<Tag, Options...>();
}

template <typename Token, FloatingTag Tag, typename... Options>
consteval bool valid_unary_math_options_for() {
  return (std::same_as<Token, RcpOp<Accuracy::Strict>> ||
          std::same_as<Token, RsqrtOp<Accuracy::Strict>> ||
          !preserves_subnormals_v<Options...>) &&
      valid_reciprocal_options_for<Tag, Options...>();
}

} // namespace details

/** Canonical unary-math CPO shared by rcp and rsqrt. */
template <template <Accuracy, details::MathPolicy> class OpToken>
struct UnaryMathCpo {
  VECOPS_VEC_BROADCAST_UNARY(FloatingTag)

  template <FloatingTag Tag>
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(Tag tag, Vec<Tag> value) const;

  template <Accuracy A, FloatingTag Tag, typename... ArithmeticOptions>
    requires ((!details::is_math_accuracy_option_v<ArithmeticOptions>) && ... &&
              details::valid_unary_math_options_for<OpToken<Accuracy::Strict, details::MathPolicy{}>,
                  Tag,
                  opt::math::AccuracyOption<A>,
                  ArithmeticOptions...>())
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(
      Tag tag,
      Vec<Tag> value,
      opt::math::AccuracyOption<A> accuracy,
      ArithmeticOptions&&... arithmetic_options) const;

  template <FloatingTag Tag, typename... Options>
    requires (sizeof...(Options) > 0 &&
              details::valid_unary_math_options_for<OpToken<Accuracy::Strict, details::MathPolicy{}>, Tag, Options...>())
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(
      Tag tag, Vec<Tag> value, Options&&... options) const;

  template <FloatingVectorValue V, typename... Options>
    requires (details::valid_unary_math_options_for<OpToken<Accuracy::Strict, details::MathPolicy{}>, VecToTag<V>, Options...>())
  VECOPS_ALWAYS_INLINE V operator()(V value, Options&&... options) const {
    return (*this)(
        VecToTag<V>{}, value, std::forward<Options>(options)...);
  }
};

/** Fixed-accuracy forwarding CPO used by rsqrt_fast/rcp_est/etc. */
template <template <Accuracy, details::MathPolicy> class OpToken, Accuracy A>
struct FixedAccuracyUnaryMathCpo {
  VECOPS_VEC_BROADCAST_UNARY(FloatingTag)

  template <FloatingTag Tag, typename... Options>
    requires (!details::has_math_accuracy_option_v<Options...> &&
              details::valid_unary_math_options_for<OpToken<Accuracy::Strict, details::MathPolicy{}>,
                  Tag, Options..., decltype(opt::math::accuracy<A>)>())
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(
      Tag tag, Vec<Tag> value, Options&&... options) const {
    return UnaryMathCpo<OpToken>{}(
        tag, value, opt::math::accuracy<A>,
        std::forward<Options>(options)...);
  }

  template <FloatingVectorValue V, typename... Options>
    requires (!details::has_math_accuracy_option_v<Options...> &&
              details::valid_unary_math_options_for<OpToken<Accuracy::Strict, details::MathPolicy{}>,
                  VecToTag<V>, Options...,
                  decltype(opt::math::accuracy<A>)>())
  VECOPS_ALWAYS_INLINE V operator()(V value, Options&&... options) const {
    return (*this)(
        VecToTag<V>{}, value, std::forward<Options>(options)...);
  }
};

/* **************************************************************************** */
//    Logarithm operations: log, log2, log10                                  //
/* **************************************************************************** */

namespace details {

/** One related implementation token for every log base/accuracy tier. */
template <LogBase Base, Accuracy A>
struct LogOp {
  template <FloatingTag Tag>
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(Tag tag, Vec<Tag> value) const {
    return details::execute(*this, tag, value);
  }

  /** Low-layer masked entry used by option dispatchers and backends. */
  template <FloatingTag Tag, typename Policy>
    requires (details::arithmetic_inactive_policy<Policy>)
  inline Vec<Tag> operator()(
      Tag tag, Vec<Tag> value, Mask<Tag> mask,
      Vec<Tag> inactive, Policy policy) const {
    return details::execute(*this, tag, value, mask, inactive, policy);
  }

  /**
   * Word-level entry for multi-word Tags; single-word Tags resolve to the
   * whole-Tag overload above via execute()'s word_count == 1 branch.
   */
  template <FloatingTag Tag>
    requires (details::multi_word_tag_v<Tag>)
  inline NativeWordVec<Tag> operator()(
      Tag tag, NativeWordVec<Tag> value) const {
    return details::execute_word<0, details::CurrentBackend>(*this, tag, value);
  }
};

/**
 * Token-level log entry for internal use:
 * log<Base, A>(tag, value). Shadows the public vec::log inside details; see
 * details::exp for the rationale.
 */
template <LogBase Base, Accuracy A>
inline constexpr LogOp<Base, A> log{};

/**
 * Option rules match the exp and reciprocal families: at most one accuracy
 * option, exactly one of masked/unmasked/first when masking at all, and at
 * most one zero/merge population option.
 */
template <FloatingTag Tag, typename... Options>
consteval bool valid_log_options_for() {
  return option_count_v<IsAssumeOption, Options...> == 0 &&
      !preserves_subnormals_v<Options...> &&
      valid_exp_options_for<Tag, Options...>();
}

} // namespace details

/** Canonical logarithm CPO, parameterized by base. */
template <LogBase Base>
struct LogCpo {
  VECOPS_VEC_BROADCAST_UNARY(FloatingTag)

  template <FloatingTag Tag>
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(Tag tag, Vec<Tag> value) const;

  template <Accuracy A, FloatingTag Tag, typename... ArithmeticOptions>
    requires ((!details::is_math_accuracy_option_v<ArithmeticOptions>) && ... &&
              details::valid_log_options_for<
                  Tag,
                  opt::math::AccuracyOption<A>,
                  ArithmeticOptions...>())
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(
      Tag tag,
      Vec<Tag> value,
      opt::math::AccuracyOption<A> accuracy,
      ArithmeticOptions&&... arithmetic_options) const;

  template <FloatingTag Tag, typename... Options>
    requires (sizeof...(Options) > 0 &&
              details::valid_log_options_for<Tag, Options...>())
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(
      Tag tag, Vec<Tag> value, Options&&... options) const;

  template <FloatingVectorValue V, typename... Options>
    requires (details::valid_log_options_for<VecToTag<V>, Options...>())
  VECOPS_ALWAYS_INLINE V operator()(V value, Options&&... options) const {
    return (*this)(
        VecToTag<V>{}, value, std::forward<Options>(options)...);
  }
};

/** Fixed-accuracy forwarding CPO used by log_fast/log10_est/etc. */
template <LogBase Base, Accuracy A>
struct FixedAccuracyLogCpo {
  VECOPS_VEC_BROADCAST_UNARY(FloatingTag)

  template <FloatingTag Tag, typename... Options>
    requires (!details::has_math_accuracy_option_v<Options...> &&
              details::valid_log_options_for<
                  Tag, Options..., decltype(opt::math::accuracy<A>)>())
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(
      Tag tag, Vec<Tag> value, Options&&... options) const {
    return LogCpo<Base>{}(
        tag, value, opt::math::accuracy<A>,
        std::forward<Options>(options)...);
  }

  template <FloatingVectorValue V, typename... Options>
    requires (!details::has_math_accuracy_option_v<Options...> &&
              details::valid_log_options_for<
                  VecToTag<V>, Options...,
                  decltype(opt::math::accuracy<A>)>())
  VECOPS_ALWAYS_INLINE V operator()(V value, Options&&... options) const {
    return (*this)(
        VecToTag<V>{}, value, std::forward<Options>(options)...);
  }
};

/* **************************************************************************** */
//    Trigonometric operations                                                  //
/* **************************************************************************** */

namespace details {

/** One unary implementation token for every function/unit/accuracy tuple. */
template <TrigKind Kind, TrigUnit Unit, Accuracy A, MathPolicy P = {}>
struct TrigOp {
  template <FloatingTag Tag>
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(Tag tag, Vec<Tag> value) const {
    return details::execute(*this, tag, value);
  }

  template <FloatingTag Tag, typename Policy>
    requires (details::arithmetic_inactive_policy<Policy>)
  inline Vec<Tag> operator()(
      Tag tag, Vec<Tag> value, Mask<Tag> mask,
      Vec<Tag> inactive, Policy policy) const {
    return details::execute(
        *this, tag, value, mask, inactive, policy);
  }

  template <FloatingTag Tag>
    requires (details::multi_word_tag_v<Tag>)
  inline NativeWordVec<Tag> operator()(
      Tag tag, NativeWordVec<Tag> value) const {
    return details::execute_word<0, details::CurrentBackend>(
        *this, tag, value);
  }
};

/** Fused sin/cos token; output references also support sizeless SVE values. */
template <TrigUnit Unit, Accuracy A, MathPolicy P = {}>
struct SinCosOp {
  template <FloatingTag Tag>
  VECOPS_ALWAYS_INLINE void operator()(
      Tag tag, Vec<Tag> value, Vec<Tag>& sin_out,
      Vec<Tag>& cos_out) const {
    details::execute(*this, tag, value, sin_out, cos_out);
  }
};

template <TrigKind Kind, TrigUnit Unit, Accuracy A, MathPolicy P = {}>
inline constexpr TrigOp<Kind, Unit, A, P> trig{};

template <TrigUnit Unit, Accuracy A, MathPolicy P = {}>
inline constexpr SinCosOp<Unit, A, P> sincos{};

template <FloatingTag Tag, typename... Options>
consteval bool valid_trig_options_for() {
  return (!preserves_subnormals_v<Options...> ||
          std::same_as<ElementOf<Tag>, bfloat16_t>) &&
      valid_exp_options_for<Tag, Options...>();
}

} // namespace details

/** Canonical unary trigonometric CPO. */
template <TrigKind Kind, TrigUnit Unit>
struct TrigCpo {
  VECOPS_VEC_BROADCAST_UNARY(FloatingTag)

  template <FloatingTag Tag>
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(
      Tag tag, Vec<Tag> value) const;

  template <Accuracy A, FloatingTag Tag, typename... ArithmeticOptions>
    requires ((!details::is_math_accuracy_option_v<ArithmeticOptions>) && ... &&
              details::valid_trig_options_for<
                  Tag, opt::math::AccuracyOption<A>,
                  ArithmeticOptions...>())
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(
      Tag tag, Vec<Tag> value, opt::math::AccuracyOption<A>,
      ArithmeticOptions&&... arithmetic_options) const;

  template <FloatingTag Tag, typename... Options>
    requires (sizeof...(Options) > 0 &&
              details::valid_trig_options_for<Tag, Options...>())
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(
      Tag tag, Vec<Tag> value, Options&&... options) const;

  template <FloatingVectorValue V, typename... Options>
    requires (details::valid_trig_options_for<VecToTag<V>, Options...>())
  VECOPS_ALWAYS_INLINE V operator()(
      V value, Options&&... options) const {
    return (*this)(
        VecToTag<V>{}, value, std::forward<Options>(options)...);
  }
};

/** Fixed-accuracy unary trigonometric forwarding CPO. */
template <TrigKind Kind, TrigUnit Unit, Accuracy A>
struct FixedAccuracyTrigCpo {
  VECOPS_VEC_BROADCAST_UNARY(FloatingTag)

  template <FloatingTag Tag, typename... Options>
    requires (!details::has_math_accuracy_option_v<Options...> &&
              details::valid_trig_options_for<
                  Tag, Options..., decltype(opt::math::accuracy<A>)>())
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(
      Tag tag, Vec<Tag> value, Options&&... options) const {
    return TrigCpo<Kind, Unit>{}(
        tag, value, opt::math::accuracy<A>,
        std::forward<Options>(options)...);
  }

  template <FloatingVectorValue V, typename... Options>
    requires (!details::has_math_accuracy_option_v<Options...> &&
              details::valid_trig_options_for<
                  VecToTag<V>, Options...,
                  decltype(opt::math::accuracy<A>)>())
  VECOPS_ALWAYS_INLINE V operator()(
      V value, Options&&... options) const {
    return (*this)(
        VecToTag<V>{}, value, std::forward<Options>(options)...);
  }
};

/** Canonical fused sin/cos CPO using two output references. */
template <TrigUnit Unit>
struct SinCosCpo {
  template <FloatingTag Tag, details::BroadcastOperand B, typename... Options>
    requires details::VectorOperand<Tag, B>
  VECOPS_ALWAYS_INLINE void operator()(
      Tag tag, B value, Vec<Tag>& sine, Vec<Tag>& cosine, Options&&... options) const {
    (*this)(tag, details::bind_vec(tag, value), sine, cosine,
            std::forward<Options>(options)...);
  }

  template <details::BroadcastOperand B, FloatingVectorValue V, typename... Options>
    requires details::VectorOperand<VecToTag<V>, B>
  VECOPS_ALWAYS_INLINE void operator()(
      B value, V& sine, V& cosine, Options&&... options) const {
    (*this)(VecToTag<V>{}, value, sine, cosine, std::forward<Options>(options)...);
  }

  template <FloatingTag Tag, typename... Options>
    requires (details::valid_trig_options_for<Tag, Options...>())
  VECOPS_ALWAYS_INLINE void operator()(
      Tag tag, Vec<Tag> value, Vec<Tag>& sin_out,
      Vec<Tag>& cos_out, Options&&... options) const;

  template <FloatingVectorValue V, typename... Options>
    requires (details::valid_trig_options_for<VecToTag<V>, Options...>())
  VECOPS_ALWAYS_INLINE void operator()(
      V value, V& sin_out, V& cos_out, Options&&... options) const {
    (*this)(VecToTag<V>{}, value, sin_out, cos_out,
            std::forward<Options>(options)...);
  }
};

/** Fixed-accuracy fused sin/cos forwarding CPO. */
template <TrigUnit Unit, Accuracy A>
struct FixedAccuracySinCosCpo {
  template <FloatingTag Tag, details::BroadcastOperand B, typename... Options>
    requires details::VectorOperand<Tag, B>
  VECOPS_ALWAYS_INLINE void operator()(
      Tag tag, B value, Vec<Tag>& sine, Vec<Tag>& cosine, Options&&... options) const {
    (*this)(tag, details::bind_vec(tag, value), sine, cosine,
            std::forward<Options>(options)...);
  }

  template <details::BroadcastOperand B, FloatingVectorValue V, typename... Options>
    requires details::VectorOperand<VecToTag<V>, B>
  VECOPS_ALWAYS_INLINE void operator()(
      B value, V& sine, V& cosine, Options&&... options) const {
    (*this)(VecToTag<V>{}, value, sine, cosine, std::forward<Options>(options)...);
  }

  template <FloatingTag Tag, typename... Options>
    requires (!details::has_math_accuracy_option_v<Options...> &&
              details::valid_trig_options_for<
                  Tag, Options..., decltype(opt::math::accuracy<A>)>())
  VECOPS_ALWAYS_INLINE void operator()(
      Tag tag, Vec<Tag> value, Vec<Tag>& sin_out,
      Vec<Tag>& cos_out, Options&&... options) const {
    SinCosCpo<Unit>{}(
        tag, value, sin_out, cos_out, opt::math::accuracy<A>,
        std::forward<Options>(options)...);
  }

  template <FloatingVectorValue V, typename... Options>
    requires (!details::has_math_accuracy_option_v<Options...> &&
              details::valid_trig_options_for<
                  VecToTag<V>, Options...,
                  decltype(opt::math::accuracy<A>)>())
  VECOPS_ALWAYS_INLINE void operator()(
      V value, V& sin_out, V& cos_out, Options&&... options) const {
    (*this)(VecToTag<V>{}, value, sin_out, cos_out,
            std::forward<Options>(options)...);
  }
};

/**
 * Public entry-point variables, declared before the backend includes so
 * that details-layer implementations can call them by short names (same
 * layout as Basic.h and Arithmetic.h). The CPO operator() definitions
 * stay after the backend includes.
 */
/** Full-domain exponential; defaults to opt::math::strict. */
inline constexpr ExpCpo<ExpBase::E> exp{};
/** Fixed Strict forwarding entry point for exp. */
inline constexpr FixedAccuracyExpCpo<ExpBase::E, Accuracy::Strict>
    exp_strict{};
/** Fixed Fast forwarding entry point for exp. */
inline constexpr FixedAccuracyExpCpo<ExpBase::E, Accuracy::Fast>
    exp_fast{};
/** Fixed Estimate forwarding entry point for exp. */
inline constexpr FixedAccuracyExpCpo<ExpBase::E, Accuracy::Estimate>
    exp_est{};
/** Full-domain base-2 exponential; defaults to opt::math::strict. */
inline constexpr ExpCpo<ExpBase::Base2> exp2{};
/** Fixed Strict forwarding entry point for exp2. */
inline constexpr FixedAccuracyExpCpo<ExpBase::Base2, Accuracy::Strict>
    exp2_strict{};
/** Fixed Fast forwarding entry point for exp2. */
inline constexpr FixedAccuracyExpCpo<ExpBase::Base2, Accuracy::Fast>
    exp2_fast{};
/** Fixed Estimate forwarding entry point for exp2. */
inline constexpr FixedAccuracyExpCpo<ExpBase::Base2, Accuracy::Estimate>
    exp2_est{};
/** Full-domain base-10 exponential; defaults to opt::math::strict. */
inline constexpr ExpCpo<ExpBase::Base10> exp10{};
/** Fixed Strict forwarding entry point for exp10. */
inline constexpr FixedAccuracyExpCpo<ExpBase::Base10, Accuracy::Strict>
    exp10_strict{};
/** Fixed Fast forwarding entry point for exp10. */
inline constexpr FixedAccuracyExpCpo<ExpBase::Base10, Accuracy::Fast>
    exp10_fast{};
/** Fixed Estimate forwarding entry point for exp10. */
inline constexpr FixedAccuracyExpCpo<ExpBase::Base10, Accuracy::Estimate>
    exp10_est{};
/**
 * Computes the reciprocal square root 1/sqrt(x). With no math option the
 * call uses Accuracy::Strict; see the file header for the per-tier error
 * contracts. rsqrt(+-0) = +inf, rsqrt(x < 0) = NaN, rsqrt(+inf) = +0, NaN
 * propagates. Special inputs produce identical results in every tier.
 *
 * @see rcp for the plain reciprocal.
 * @see sqrt for the correctly-rounded square root.
 */
inline constexpr UnaryMathCpo<details::RsqrtOp> rsqrt{};
/** Fixed Strict forwarding entry point for rsqrt. */
inline constexpr FixedAccuracyUnaryMathCpo<details::RsqrtOp, Accuracy::Strict>
    rsqrt_strict{};
/** Fixed Fast forwarding entry point for rsqrt. */
inline constexpr FixedAccuracyUnaryMathCpo<details::RsqrtOp, Accuracy::Fast>
    rsqrt_fast{};
/** Fixed Estimate forwarding entry point for rsqrt. */
inline constexpr FixedAccuracyUnaryMathCpo<details::RsqrtOp, Accuracy::Estimate>
    rsqrt_est{};
/**
 * Computes the reciprocal 1/x. With no math option the call uses
 * Accuracy::Strict; see the file header for the per-tier error contracts.
 * rcp(+-0) = +-inf, rcp(+-inf) = +-0 with the sign of the input, NaN
 * propagates. Special inputs produce identical results in every tier.
 *
 * @see rsqrt for the reciprocal square root.
 * @see div for full-precision division.
 */
inline constexpr UnaryMathCpo<details::RcpOp> rcp{};
/** Fixed Strict forwarding entry point for rcp. */
inline constexpr FixedAccuracyUnaryMathCpo<details::RcpOp, Accuracy::Strict>
    rcp_strict{};
/** Fixed Fast forwarding entry point for rcp. */
inline constexpr FixedAccuracyUnaryMathCpo<details::RcpOp, Accuracy::Fast>
    rcp_fast{};
/** Fixed Estimate forwarding entry point for rcp. */
inline constexpr FixedAccuracyUnaryMathCpo<details::RcpOp, Accuracy::Estimate>
    rcp_est{};
/**
 * Computes the natural logarithm log_e(x). With no math option the call uses
 * Accuracy::Strict; see the file header for the per-tier error contracts.
 * log(+-0) = -inf, log(+inf) = +inf, log(x < 0) = NaN, log(1) = +0, and NaN
 * propagates. Special inputs produce identical results in every tier.
 *
 * @see log2, log10 for other bases.
 * @see exp for the inverse operation.
 */
inline constexpr LogCpo<LogBase::E> log{};
/** Fixed Strict forwarding entry point for log. */
inline constexpr FixedAccuracyLogCpo<LogBase::E, Accuracy::Strict>
    log_strict{};
/** Fixed Fast forwarding entry point for log. */
inline constexpr FixedAccuracyLogCpo<LogBase::E, Accuracy::Fast> log_fast{};
/** Fixed Estimate forwarding entry point for log. */
inline constexpr FixedAccuracyLogCpo<LogBase::E, Accuracy::Estimate>
    log_est{};
/**
 * Computes the base-2 logarithm log_2(x). With no math option the call uses
 * Accuracy::Strict; see the file header for the per-tier error contracts.
 * Special inputs match the log contract, with log2(2^k) exactly k.
 *
 * @see log, log10 for other bases.
 * @see exp2 for the inverse operation.
 */
inline constexpr LogCpo<LogBase::Base2> log2{};
/** Fixed Strict forwarding entry point for log2. */
inline constexpr FixedAccuracyLogCpo<LogBase::Base2, Accuracy::Strict>
    log2_strict{};
/** Fixed Fast forwarding entry point for log2. */
inline constexpr FixedAccuracyLogCpo<LogBase::Base2, Accuracy::Fast>
    log2_fast{};
/** Fixed Estimate forwarding entry point for log2. */
inline constexpr FixedAccuracyLogCpo<LogBase::Base2, Accuracy::Estimate>
    log2_est{};
/**
 * Computes the base-10 logarithm log_10(x). With no math option the call
 * uses Accuracy::Strict; see the file header for the per-tier error
 * contracts. Special inputs match the log contract.
 *
 * @see log, log2 for other bases.
 * @see exp10 for the inverse operation.
 */
inline constexpr LogCpo<LogBase::Base10> log10{};
/** Fixed Strict forwarding entry point for log10. */
inline constexpr FixedAccuracyLogCpo<LogBase::Base10, Accuracy::Strict>
    log10_strict{};
/** Fixed Fast forwarding entry point for log10. */
inline constexpr FixedAccuracyLogCpo<LogBase::Base10, Accuracy::Fast>
    log10_fast{};
/** Fixed Estimate forwarding entry point for log10. */
inline constexpr FixedAccuracyLogCpo<LogBase::Base10, Accuracy::Estimate>
    log10_est{};

#define VECOPS_VEC_DECLARE_TRIG_CPOS(Name, Kind, Unit)                         \
  /** Canonical Name; defaults to Accuracy::Strict. */                         \
  inline constexpr TrigCpo<TrigKind::Kind, TrigUnit::Unit> Name{};             \
  /** Fixed Strict forwarding entry point for Name. */                        \
  inline constexpr FixedAccuracyTrigCpo<                                      \
      TrigKind::Kind, TrigUnit::Unit, Accuracy::Strict> Name##_strict{};       \
  /** Fixed Fast forwarding entry point for Name. */                          \
  inline constexpr FixedAccuracyTrigCpo<                                      \
      TrigKind::Kind, TrigUnit::Unit, Accuracy::Fast> Name##_fast{};           \
  /** Fixed Estimate forwarding entry point for Name. */                      \
  inline constexpr FixedAccuracyTrigCpo<                                      \
      TrigKind::Kind, TrigUnit::Unit, Accuracy::Estimate> Name##_est{}

VECOPS_VEC_DECLARE_TRIG_CPOS(sin, Sin, Radians);
VECOPS_VEC_DECLARE_TRIG_CPOS(cos, Cos, Radians);
VECOPS_VEC_DECLARE_TRIG_CPOS(tan, Tan, Radians);
VECOPS_VEC_DECLARE_TRIG_CPOS(sinpi, Sin, Pi);
VECOPS_VEC_DECLARE_TRIG_CPOS(cospi, Cos, Pi);
VECOPS_VEC_DECLARE_TRIG_CPOS(tanpi, Tan, Pi);

#undef VECOPS_VEC_DECLARE_TRIG_CPOS

#define VECOPS_VEC_DECLARE_SINCOS_CPOS(Name, Unit)                            \
  /** Canonical fused Name; defaults to Accuracy::Strict. */                  \
  inline constexpr SinCosCpo<TrigUnit::Unit> Name{};                          \
  /** Fixed Strict forwarding entry point for Name. */                       \
  inline constexpr FixedAccuracySinCosCpo<                                   \
      TrigUnit::Unit, Accuracy::Strict> Name##_strict{};                      \
  /** Fixed Fast forwarding entry point for Name. */                         \
  inline constexpr FixedAccuracySinCosCpo<                                   \
      TrigUnit::Unit, Accuracy::Fast> Name##_fast{};                          \
  /** Fixed Estimate forwarding entry point for Name. */                     \
  inline constexpr FixedAccuracySinCosCpo<                                   \
      TrigUnit::Unit, Accuracy::Estimate> Name##_est{}

VECOPS_VEC_DECLARE_SINCOS_CPOS(sincos, Radians);
VECOPS_VEC_DECLARE_SINCOS_CPOS(sincospi, Pi);

#undef VECOPS_VEC_DECLARE_SINCOS_CPOS

namespace details {

enum class SpecialMathKind {
  Log1p, Expm1, Erf, Erfc, ErfInv, ErfcInv, Ndtr, Ndtri
};

template <SpecialMathKind Kind, Accuracy A>
struct SpecialMathOp {
  template <FloatingTag Tag>
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(Tag tag, Vec<Tag> value) const {
    return execute(*this, tag, value);
  }

  template <FloatingTag Tag, typename Policy>
    requires arithmetic_inactive_policy<Policy>
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(
      Tag tag, Vec<Tag> value, Mask<Tag> mask, Vec<Tag> inactive,
      Policy policy) const {
    return execute(*this, tag, value, mask, inactive, policy);
  }
};

template <SpecialMathKind Kind>
struct SpecialMathFamily {
  template <Accuracy A, MathPolicy = {}>
  using Op = SpecialMathOp<Kind, A>;
};

} // namespace details

#define VECOPS_VEC_DECLARE_SPECIAL_MATH(Name, Kind)                          \
  inline constexpr UnaryMathCpo<                                           \
      details::SpecialMathFamily<details::SpecialMathKind::Kind>::template  \
          Op> Name{};                                                      \
  inline constexpr FixedAccuracyUnaryMathCpo<                              \
      details::SpecialMathFamily<details::SpecialMathKind::Kind>::template  \
          Op, Accuracy::Strict> Name##_strict{};                           \
  inline constexpr FixedAccuracyUnaryMathCpo<                              \
      details::SpecialMathFamily<details::SpecialMathKind::Kind>::template  \
          Op, Accuracy::Fast> Name##_fast{};                               \
  inline constexpr FixedAccuracyUnaryMathCpo<                              \
      details::SpecialMathFamily<details::SpecialMathKind::Kind>::template  \
          Op, Accuracy::Estimate> Name##_est{}

/**
 * @name Compensated and Gaussian functions
 * Accept one opt::math::accuracy<A> option, defaulting to Strict. The unary
 * overloads also accept the ordinary unary masking and population options.
 *
 * | Functions (f32 / f64) | Strict | Fast | Estimate |
 * |---|---|---|---|
 * | log1p, expm1, erf, erfc, ndtr | 2 / 4 ULP | relative error <= 2^-13 | relative error <= 2^-10 |
 * | erfinv, erfcinv, ndtri | 2 / 4 ULP | 8 / 32 ULP | abs(error) <= 2^-12 * max(1, abs(exact)) |
 *
 * For f16 and bf16, the bounds are 1, 2 and 4 destination ULPs respectively.
 * ULP distance counts representable steps from the correctly rounded
 * reference. Relative bounds apply to normal nonzero outputs and use the
 * exact function value as reference. Subnormal forward results use the Strict
 * ULP bound in all tiers. These contracts assume round-to-nearest with gradual
 * underflow. Tiers may share an implementation that satisfies each bound.
 * @{
 */
/** Natural logarithm of one plus x. Returns -inf at -1 and NaN below -1.
 * Preserves signed zero and small arguments.
 */
VECOPS_VEC_DECLARE_SPECIAL_MATH(log1p, Log1p);
/** Natural exponential minus one. Maps -inf to -1 and preserves signed zero. */
VECOPS_VEC_DECLARE_SPECIAL_MATH(expm1, Expm1);
/** Error function. Maps infinities to +/-1 and preserves signed zero. */
VECOPS_VEC_DECLARE_SPECIAL_MATH(erf, Erf);
/** Complementary error function. Maps -inf to 2 and +inf to +0. */
VECOPS_VEC_DECLARE_SPECIAL_MATH(erfc, Erfc);
/** Inverse error function on [-1, 1]. Preserves signed zero and returns
 * signed infinities at the endpoints and NaN outside the interval.
 */
VECOPS_VEC_DECLARE_SPECIAL_MATH(erfinv, ErfInv);
/** Inverse complementary error function on [0, 2]. Returns +inf at 0,
 * -inf at 2, +0 at 1, and NaN outside the interval.
 */
VECOPS_VEC_DECLARE_SPECIAL_MATH(erfcinv, ErfcInv);
/** Standard normal CDF. Maps -inf to +0 and +inf to 1. */
VECOPS_VEC_DECLARE_SPECIAL_MATH(ndtr, Ndtr);
#undef VECOPS_VEC_DECLARE_SPECIAL_MATH

/** Standard normal quantile. Returns -inf at 0, +inf at 1 and NaN outside [0, 1]. */
struct NormalQuantileCpo
    : UnaryMathCpo<details::SpecialMathFamily<details::SpecialMathKind::Ndtri>::Op> {
  using UnaryMathCpo::operator();

  VECOPS_VEC_BROADCAST_BINARY(FloatingTag)

  /**
   * Computes the quantile from an independently rounded centered probability
   * (p - 0.5) and small tail probability (min(p, 1 - p)). This form lets
   * fixed-point input retain the center and tails even when p rounds to
   * 0, 0.5, or 1. The two terms must be independent roundings of the
   * distances for a single p in [0, 1]. A zero tail denotes an endpoint,
   * with the infinity's sign taken from centered. Bounds are given in the
   * compensated and Gaussian accuracy table. This overload evaluates all lanes.
   */
  template <FloatingTag Tag, Accuracy A = Accuracy::Strict>
    requires (sizeof(ElementOf<Tag>) >= 4)
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(
      Tag tag, Vec<Tag> centered, Vec<Tag> tail,
      opt::math::AccuracyOption<A> = {}) const;
};

inline constexpr NormalQuantileCpo ndtri{};
inline constexpr FixedAccuracyUnaryMathCpo<
    details::SpecialMathFamily<details::SpecialMathKind::Ndtri>::Op,
    Accuracy::Strict> ndtri_strict{};
inline constexpr FixedAccuracyUnaryMathCpo<
    details::SpecialMathFamily<details::SpecialMathKind::Ndtri>::Op,
    Accuracy::Fast> ndtri_fast{};
inline constexpr FixedAccuracyUnaryMathCpo<
    details::SpecialMathFamily<details::SpecialMathKind::Ndtri>::Op,
    Accuracy::Estimate> ndtri_est{};
/** @} */

} // namespace vecops::vec

#include "vecops/vec/details/Dispatch.h"
#include "vecops/vec/details/Math.h"
#include "vecops/vec/details/scalar/Math.h"

#if defined(ARCH_X86_FAMILY) && !defined(CPU_CAPABILITY_GENERIC)
#include "vecops/vec/details/x86/Math.h"
#elif defined(CPU_CAPABILITY_SVE)
#include "vecops/vec/details/sve/Math.h"
#endif

#include "vecops/vec/details/SpecialMath.h"

namespace vecops::vec {

template <FloatingTag Tag, Accuracy A>
  requires (sizeof(ElementOf<Tag>) >= 4)
VECOPS_ALWAYS_INLINE Vec<Tag> NormalQuantileCpo::operator()(
    Tag tag, Vec<Tag> centered, Vec<Tag> tail,
    opt::math::AccuracyOption<A>) const {
  return details::execute(
      details::SpecialMathOp<details::SpecialMathKind::Ndtri, A>{},
      tag, centered, tail);
}

template <ExpBase Base>
template <FloatingTag Tag>
VECOPS_ALWAYS_INLINE Vec<Tag> ExpCpo<Base>::operator()(
    Tag tag, Vec<Tag> value) const {
  return details::execute(
      details::ExpOp<Base, Accuracy::Strict, false>{}, tag, value);
}

template <ExpBase Base>
template <Accuracy A, FloatingTag Tag, typename... ArithmeticOptions>
  requires ((!details::is_math_accuracy_option_v<ArithmeticOptions>) && ... &&
            details::valid_exp_options_for<
                Tag,
                opt::math::AccuracyOption<A>,
                ArithmeticOptions...>())
VECOPS_ALWAYS_INLINE Vec<Tag> ExpCpo<Base>::operator()(
    Tag tag,
    Vec<Tag> value,
    opt::math::AccuracyOption<A> accuracy,
    ArithmeticOptions&&... arithmetic_options) const {
  if constexpr (details::has_broadcast_options_v<ArithmeticOptions...>) {
    return details::with_broadcast_options<false>(tag, [&](auto&&... bound) {
      return (*this)(tag, value, accuracy, std::forward<decltype(bound)>(bound)...);
    }, std::forward<ArithmeticOptions>(arithmetic_options)...);
  } else {
    return details::execute_exp_options<Base>(
        tag, value, accuracy, std::forward<ArithmeticOptions>(arithmetic_options)...);
  }
}

template <ExpBase Base>
template <FloatingTag Tag, typename... Options>
  requires (sizeof...(Options) > 0 &&
            details::valid_exp_options_for<Tag, Options...>())
VECOPS_ALWAYS_INLINE Vec<Tag> ExpCpo<Base>::operator()(
    Tag tag, Vec<Tag> value, Options&&... options) const {
  VECOPS_VEC_BIND_BROADCAST_OPTIONS(false, tag, value)
  return details::execute_exp_options<Base>(
      tag, value, std::forward<Options>(options)...);
}

























/* **************************************************************************** */
//    rcp / rsqrt definitions                                                  //
/* **************************************************************************** */

template <template <Accuracy, details::MathPolicy> class OpToken>
template <FloatingTag Tag>
VECOPS_ALWAYS_INLINE Vec<Tag> UnaryMathCpo<OpToken>::operator()(
    Tag tag, Vec<Tag> value) const {
  return details::execute(OpToken<Accuracy::Strict, details::MathPolicy{}>{}, tag, value);
}

template <template <Accuracy, details::MathPolicy> class OpToken>
template <Accuracy A, FloatingTag Tag, typename... ArithmeticOptions>
  requires ((!details::is_math_accuracy_option_v<ArithmeticOptions>) && ... &&
            details::valid_unary_math_options_for<OpToken<Accuracy::Strict, details::MathPolicy{}>,
                Tag,
                opt::math::AccuracyOption<A>,
                ArithmeticOptions...>())
VECOPS_ALWAYS_INLINE Vec<Tag> UnaryMathCpo<OpToken>::operator()(
    Tag tag,
    Vec<Tag> value,
    opt::math::AccuracyOption<A> accuracy,
    ArithmeticOptions&&... arithmetic_options) const {
  if constexpr (details::has_broadcast_options_v<ArithmeticOptions...>) {
    return details::with_broadcast_options<false>(tag, [&](auto&&... bound) {
      return (*this)(tag, value, accuracy, std::forward<decltype(bound)>(bound)...);
    }, std::forward<ArithmeticOptions>(arithmetic_options)...);
  } else {
    return details::execute_unary_math_options<OpToken>(
        tag, value, accuracy, std::forward<ArithmeticOptions>(arithmetic_options)...);
  }
}

template <template <Accuracy, details::MathPolicy> class OpToken>
template <FloatingTag Tag, typename... Options>
  requires (sizeof...(Options) > 0 &&
            details::valid_unary_math_options_for<OpToken<Accuracy::Strict, details::MathPolicy{}>, Tag, Options...>())
VECOPS_ALWAYS_INLINE Vec<Tag> UnaryMathCpo<OpToken>::operator()(
    Tag tag, Vec<Tag> value, Options&&... options) const {
  VECOPS_VEC_BIND_BROADCAST_OPTIONS(false, tag, value)
  return details::execute_unary_math_options<OpToken>(
      tag, value, std::forward<Options>(options)...);
}









/* **************************************************************************** */
//    log / log2 / log10 definitions                                           //
/* **************************************************************************** */

template <LogBase Base>
template <FloatingTag Tag>
VECOPS_ALWAYS_INLINE Vec<Tag> LogCpo<Base>::operator()(
    Tag tag, Vec<Tag> value) const {
  return details::execute(details::LogOp<Base, Accuracy::Strict>{}, tag,
                          value);
}

template <LogBase Base>
template <Accuracy A, FloatingTag Tag, typename... ArithmeticOptions>
  requires ((!details::is_math_accuracy_option_v<ArithmeticOptions>) && ... &&
            details::valid_log_options_for<
                Tag,
                opt::math::AccuracyOption<A>,
                ArithmeticOptions...>())
VECOPS_ALWAYS_INLINE Vec<Tag> LogCpo<Base>::operator()(
    Tag tag,
    Vec<Tag> value,
    opt::math::AccuracyOption<A> accuracy,
    ArithmeticOptions&&... arithmetic_options) const {
  if constexpr (details::has_broadcast_options_v<ArithmeticOptions...>) {
    return details::with_broadcast_options<false>(tag, [&](auto&&... bound) {
      return (*this)(tag, value, accuracy, std::forward<decltype(bound)>(bound)...);
    }, std::forward<ArithmeticOptions>(arithmetic_options)...);
  } else {
    // Re-read the tier from the option type instead of relying on the deduced
    // A through deep inline chains (same hardening as the reciprocal CPO).
    constexpr Accuracy tier =
        details::IsMathAccuracyOption<opt::math::AccuracyOption<A>>::accuracy;
    if constexpr (sizeof...(ArithmeticOptions) == 0) {
      return details::execute(details::LogOp<Base, tier>{}, tag, value);
    } else if constexpr (
        details::option_count_v<
            details::IsFirstOption, ArithmeticOptions...> == 1) {
      // opt::first is the only masking option in a valid pack; lower it
      // explicitly (details::execute_log_options has the spelled-out
      // population branches).
      return details::execute_log_options<Base>(
          tag, value, opt::math::accuracy<tier>,
          std::forward<ArithmeticOptions>(arithmetic_options)...);
    } else {
      return details::execute_unary_arithmetic_options(
          details::LogOp<Base, tier>{}, tag, value,
          std::forward<ArithmeticOptions>(arithmetic_options)...);
    }
  }
}

template <LogBase Base>
template <FloatingTag Tag, typename... Options>
  requires (sizeof...(Options) > 0 &&
            details::valid_log_options_for<Tag, Options...>())
VECOPS_ALWAYS_INLINE Vec<Tag> LogCpo<Base>::operator()(
    Tag tag, Vec<Tag> value, Options&&... options) const {
  VECOPS_VEC_BIND_BROADCAST_OPTIONS(false, tag, value)
  return details::execute_log_options<Base>(
      tag, value, std::forward<Options>(options)...);
}

/* **************************************************************************** */
//    Trigonometric definitions                                                 //
/* **************************************************************************** */

template <TrigKind Kind, TrigUnit Unit>
template <FloatingTag Tag>
VECOPS_ALWAYS_INLINE Vec<Tag> TrigCpo<Kind, Unit>::operator()(
    Tag tag, Vec<Tag> value) const {
  return details::execute(
      details::TrigOp<Kind, Unit, Accuracy::Strict>{}, tag, value);
}

template <TrigKind Kind, TrigUnit Unit>
template <Accuracy A, FloatingTag Tag, typename... ArithmeticOptions>
  requires ((!details::is_math_accuracy_option_v<ArithmeticOptions>) && ... &&
            details::valid_trig_options_for<
                Tag, opt::math::AccuracyOption<A>,
                ArithmeticOptions...>())
VECOPS_ALWAYS_INLINE Vec<Tag> TrigCpo<Kind, Unit>::operator()(
    Tag tag, Vec<Tag> value, opt::math::AccuracyOption<A> accuracy,
    ArithmeticOptions&&... arithmetic_options) const {
  if constexpr (details::has_broadcast_options_v<ArithmeticOptions...>) {
    return details::with_broadcast_options<false>(tag, [&](auto&&... bound) {
      return (*this)(tag, value, accuracy, std::forward<decltype(bound)>(bound)...);
    }, std::forward<ArithmeticOptions>(arithmetic_options)...);
  } else {
    if constexpr (sizeof...(ArithmeticOptions) == 0) {
      return details::execute(
          details::TrigOp<Kind, Unit, A>{}, tag, value);
    } else {
      return details::execute_trig_options<Kind, Unit>(
          tag, value, opt::math::accuracy<A>,
          std::forward<ArithmeticOptions>(arithmetic_options)...);
    }
  }
}

template <TrigKind Kind, TrigUnit Unit>
template <FloatingTag Tag, typename... Options>
  requires (sizeof...(Options) > 0 &&
            details::valid_trig_options_for<Tag, Options...>())
VECOPS_ALWAYS_INLINE Vec<Tag> TrigCpo<Kind, Unit>::operator()(
    Tag tag, Vec<Tag> value, Options&&... options) const {
  VECOPS_VEC_BIND_BROADCAST_OPTIONS(false, tag, value)
  return details::execute_trig_options<Kind, Unit>(
      tag, value, std::forward<Options>(options)...);
}

template <TrigUnit Unit>
template <FloatingTag Tag, typename... Options>
  requires (details::valid_trig_options_for<Tag, Options...>())
VECOPS_ALWAYS_INLINE void SinCosCpo<Unit>::operator()(
    Tag tag, Vec<Tag> value, Vec<Tag>& sin_out,
    Vec<Tag>& cos_out, Options&&... options) const {
  VECOPS_VEC_BIND_BROADCAST_OPTIONS(false, tag, value, sin_out, cos_out)
  details::execute_sincos_options<Unit>(
      tag, value, sin_out, cos_out,
      std::forward<Options>(options)...);
}




} // namespace vecops::vec

#endif // VECOPS_VEC_MATH_H
