// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#ifndef VECOPS_VEC_OPTIONS_H
#define VECOPS_VEC_OPTIONS_H

#include <array>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <type_traits>
#include <utility>

#include "vecops/Meta.h"
#include "vecops/util/Bitcast.h"
#include "vecops/vec/VecBase.h"

/**
 * @file Options.h
 * @brief Tag types that control operation behavior: masking, population,
 * conversion policy, and memory addressing.
 *
 * Options are organized in three namespaces:
 *
 * - **opt**: computation-level options for masking (masked/unmasked),
 *   inactive-lane population (zero/merge), integer overflow behavior
 *   (wrap/saturate), math accuracy (opt::math), lane selection (first), lane
 *   ordering (LaneOrder), scale (Scale), and memory addressing (indexed,
 *   strided).
 *
 * - **cvt**: conversion-policy options controlling lane order
 *   (ordered/unordered/lane), value behavior (saturate/wrap), and narrowing
 *   phase.
 *
 * - **mem**: memory-access qualifiers for alignment (aligned/unaligned),
 *   temporality (temporal/non_temporal), narrow-store layout (packed/split),
 *   and prefetch hints.
 *
 * Options are validated at compile time by the detection traits in the
 * vec::details section at the end of this header. Each operation header
 * (Arithmetic.h, Bit.h, Memory.h, etc.) declares its own valid-option set
 * via constexpr predicates built from those traits.
 */

namespace vecops::vec {

/**
 * Compile-time accuracy policy shared by vector math operations and operators
 * which expose their math-accuracy choice.
 *
 * The meaning of each level, including its error metric and accuracy bound, is
 * defined by the operation that accepts the policy.  The levels select an
 * implementation contract; they do not impose a cross-operation or
 * cross-target ordering on measured accuracy or performance.  In particular,
 * a more relaxed implementation may be as accurate as a stricter one and is
 * not guaranteed to be faster on every target or input.
 */
enum class Accuracy { Strict, Fast, Estimate };

/** Overflow behavior selected by integer arithmetic options. */
enum class OverflowMode { Wrap, Saturate };

} // namespace vecops::vec

namespace vecops::vec::fp {

struct NoNaN {};
struct Finite {};
/** Active input lanes may be finite or infinite. */
inline constexpr NoNaN no_nan{};
/** Every active input lane is finite, including signed zero and subnormals. */
inline constexpr Finite finite{};

enum class Endpoints { Closed, Open, LeftOpen, RightOpen };

/** An infinite endpoint or an exact finite binary endpoint.
 * Finite endpoints are represented as significand * 2^exponent.
 * Significands use at most 53 bits and exponents are in [-1074, 971], so the
 * endpoint is exact even when long double has binary64 precision.
 */
struct Bound {
private:
  static constexpr long long significand_limit = 1LL << 53;
  static constexpr int min_exponent = -1074;
  static constexpr int max_exponent = 971;

public:
  enum class Kind { Finite, NegativeInfinity, PositiveInfinity, Invalid };

  long long significand;
  int exponent;
  Kind kind = Kind::Finite;

  template <std::integral Integer>
  constexpr Bound(Integer value, int power = 0)
      : significand(0), exponent(power) {
    if constexpr (std::signed_integral<Integer>) {
      if (value <= -significand_limit) {
        significand = -significand_limit;
        return;
      }
    }
    significand = value >= significand_limit
        ? significand_limit : static_cast<long long>(value);
  }

  /** Use the exact binary value or signed infinity of a float or double. */
  template <typename Float>
    requires (std::same_as<Float, float> || std::same_as<Float, double>)
  constexpr Bound(Float value) : significand(0), exponent(0) {
    constexpr std::uint64_t implicit_bit = std::uint64_t{1} << 52;
    const auto bits = vecops::bitcast<std::uint64_t>(static_cast<double>(value));
    const int biased_exponent = static_cast<int>((bits >> 52) & 0x7ff);
    const auto fraction = bits & (implicit_bit - 1);
    if (biased_exponent == 0x7ff) {
      if (fraction != 0) kind = Kind::Invalid;
      else kind = bits >> 63 ? Kind::NegativeInfinity : Kind::PositiveInfinity;
      return;
    }
    if (biased_exponent == 0 && fraction == 0) return;

    const auto magnitude = static_cast<long long>(
        biased_exponent == 0 ? fraction : implicit_bit | fraction);
    significand = (bits >> 63) ? -magnitude : magnitude;
    exponent = biased_exponent == 0 ? min_exponent : biased_exponent - 1075;
  }

  constexpr bool valid() const {
    if (kind == Kind::NegativeInfinity || kind == Kind::PositiveInfinity)
      return true;
    return kind == Kind::Finite && exponent >= min_exponent &&
           exponent <= max_exponent && significand > -significand_limit &&
           significand < significand_limit;
  }

  constexpr long double value() const {
    constexpr auto inf = std::numeric_limits<long double>::infinity();
    if (kind == Kind::NegativeInfinity) return -inf;
    if (kind == Kind::PositiveInfinity) return inf;
    if (!valid()) return 0;
    long double result = significand;
    for (int i = 0; i < exponent; ++i) result *= 2;
    for (int i = 0; i > exponent; --i) result *= 0.5L;
    return result;
  }
};

template <long long Significand, int Exponent>
inline constexpr Bound dyadic{Significand, Exponent};

template <Bound Lo, Bound Hi, Endpoints Ends>
struct Interval {
  static_assert(Lo.valid() && Hi.valid(), "vec interval has an invalid endpoint");
  static constexpr auto lower = Lo.value();
  static constexpr auto upper = Hi.value();
  static constexpr bool lower_open =
      Ends == Endpoints::Open || Ends == Endpoints::LeftOpen;
  static constexpr bool upper_open =
      Ends == Endpoints::Open || Ends == Endpoints::RightOpen;
  static_assert(lower < upper || (lower == upper && !lower_open && !upper_open),
                "vec input interval is empty");
};

/** A compile-time input interval in the receiving operation's units.
 * Endpoints can be integers, float or double constants, or exact dyadics.
 * Infinities follow the same open/closed endpoint rules as finite values.
 * NaN is invalid as an endpoint and is excluded from every interval.
 */
template <Bound Lo, Bound Hi, Endpoints Ends = Endpoints::Closed>
inline constexpr Interval<Lo, Hi, Ends> interval{};

template <Bound Lo, Bound Hi, Endpoints Ends>
struct IntervalOrNaN : Interval<Lo, Hi, Ends> {};

/** Allow NaN input in addition to the values in the supplied interval. */
template <Bound Lo, Bound Hi, Endpoints Ends>
constexpr auto or_nan(Interval<Lo, Hi, Ends>) {
  return IntervalOrNaN<Lo, Hi, Ends>{};
}

/** The domain of max-centered exponentials, including NaN and negative infinity. */
inline constexpr auto nonpositive_or_nan =
    or_nan(interval<-std::numeric_limits<double>::infinity(), 0>);

/** Symmetric radian intervals with endpoints rounded inward to binary64. */
inline constexpr auto radians_pi_over_4 =
    interval<dyadic<-0x1921fb54442d18LL, -53>, dyadic<0x1921fb54442d18LL, -53>>;
inline constexpr auto radians_pi_over_2 =
    interval<dyadic<-0x1921fb54442d18LL, -52>, dyadic<0x1921fb54442d18LL, -52>>;

template <Bound Lo, Bound Hi>
inline constexpr auto closed_interval = interval<Lo, Hi>;

} // namespace vecops::vec::fp

namespace vecops::vec::opt {

/** A scalar value to be broadcast in the receiving operand's logical domain. */
template <typename T>
struct BroadcastValue {
  using Element = T;
  T value;

  constexpr T scalar() const { return value; }
};

/**
 * A borrowed coefficient table. The selected element must be readable at
 * consumption time. Arithmetic may also read its complete 16-byte block
 * when the whole block is within the table. The caller must allow concurrent
 * reads of those elements, including when the table has a const-qualified view.
 */
template <std::size_t K, typename T, std::size_t Extent>
struct BroadcastElement {
  using Element = T;
  static constexpr std::size_t index = K;
  static constexpr std::size_t extent = Extent;
  static_assert(Extent == std::dynamic_extent || K < Extent,
                "bcst index exceeds the coefficient table");

  std::span<const T, Extent> table;

  constexpr T scalar() const {
    assert(K < table.size());
    return table[K];
  }
};

/** Broadcast a numeric element or bool. The receiving slot supplies the Tag. */
template <typename T>
  requires (Element<T> || std::same_as<T, bool>)
constexpr auto bcst(T value) {
  return BroadcastValue<T>{value};
}

/** Broadcast element K of a live, bounded coefficient table. */
template <std::size_t K, typename T, std::size_t N>
  requires (!std::is_volatile_v<T> &&
            (Element<std::remove_const_t<T>> ||
             std::same_as<std::remove_const_t<T>, bool>))
constexpr auto bcst(std::span<T, N> table) {
  return BroadcastElement<K, std::remove_const_t<T>, N>{table};
}

template <std::size_t K, typename T, std::size_t N>
  requires (Element<T> || std::same_as<T, bool>)
constexpr auto bcst(const T (&table)[N]) {
  return bcst<K>(std::span<const T, N>{table});
}

template <std::size_t K, typename T, std::size_t N>
void bcst(const T (&&)[N]) = delete;

template <std::size_t K, typename T, std::size_t N>
  requires (Element<T> || std::same_as<T, bool>)
constexpr auto bcst(const std::array<T, N>& table) {
  return bcst<K>(std::span<const T, N>{table});
}

template <std::size_t K, typename T, std::size_t N>
void bcst(const std::array<T, N>&&) = delete;

/** Compile-time facts supplied by the caller for the active logical lanes.
 * Violating a fact has unspecified results. Debug assertions can diagnose a
 * violated fact. Each operation defines which facts it accepts.
 */
template <typename... Facts>
struct Assume {};

template <typename... Facts>
  requires (sizeof...(Facts) != 0)
VECOPS_ALWAYS_INLINE constexpr auto assume(Facts...) { return Assume<Facts...>{}; }

namespace fp {
struct PreserveSubnormals {};

/** Select gradual handling of subnormals where the operation supports it. */
inline constexpr PreserveSubnormals preserve_subnormals{};
} // namespace fp


/** Selects one compile-time integer overflow behavior. */
template <OverflowMode Mode>
struct OverflowPolicy {
  static constexpr OverflowMode mode = Mode;
};

/** Explicitly selects the default modulo-2^N integer arithmetic behavior. */
inline constexpr OverflowPolicy<OverflowMode::Wrap> wrap{};

/** Clamps an integer arithmetic result to the element type's range. */
inline constexpr OverflowPolicy<OverflowMode::Saturate> saturate{};

/** Compile-time proof of the execution resources active at a memory access. */
template <typename Set>
struct Resources {
  using type = Set;
};

template <typename Set>
inline constexpr Resources<Set> resources{};

/** Compile-time options which select an operation-defined math accuracy. */
namespace math {

/** Associates a math option with one value of vec::Accuracy. */
template <Accuracy A>
struct AccuracyOption {
  static constexpr Accuracy value = A;
};

/** Generic accuracy option for forwarding a compile-time Accuracy value. */
template <Accuracy A>
inline constexpr AccuracyOption<A> accuracy{};

/** Requests the operation's strict accuracy contract. */
inline constexpr auto strict = accuracy<Accuracy::Strict>;

/** Requests the operation's fast accuracy contract, when distinguished. */
inline constexpr auto fast = accuracy<Accuracy::Fast>;

/** Requests the operation's estimate accuracy contract, when distinguished. */
inline constexpr auto estimate = accuracy<Accuracy::Estimate>;

} // namespace math

namespace random {

/** Selects the size of the pre-expanded AES schedule (10, 12 or 14 rounds). */
template <std::size_t N>
struct Rounds {};

template <std::size_t N>
inline constexpr Rounds<N> rounds{};

} // namespace random

/**
 * Selects zero for every inactive output lane of a masked vector operation.
 * Mutually exclusive with any opt::merge option.
 */
struct Zero {};

inline constexpr Zero zero{};

/**
 * Explicitly selects every logical lane without applying a mask.
 * The counterpart of opt::masked; unmasked and masked in the same call is
 * a compile-time error.
 */
struct Unmasked {};

inline constexpr Unmasked unmasked{};

/**
 * Selects lanes in the logical element space of the receiving abstraction.
 * A higher-level accessor may translate the predicate before issuing the
 * eventual physical memory instruction.
 */
template <MaskValue M>
struct Masked {
  const M& value;
};

/**
 * Selects the lanes whose corresponding mask bit is true.
 *
 * The mask must be a named lvalue. Keeping only a reference is required for
 * sizeless SVE predicates, which cannot be stored as ordinary data members.
 */
template <MaskValue M>
VECOPS_ALWAYS_INLINE Masked<M> masked(const M& value) {
  return {value};
}

template <typename M>
  requires MaskValue<M> && (!std::is_lvalue_reference_v<M>)
Masked<std::remove_cvref_t<M>> masked(M&&) = delete;

/** A broadcast predicate, materialized in the consuming operation. */
template <typename B>
struct BroadcastMasked {
  B value;
};

constexpr auto masked(BroadcastValue<bool> value) {
  return BroadcastMasked{value};
}

template <std::size_t K, std::size_t N>
constexpr auto masked(BroadcastElement<K, bool, N> value) {
  return BroadcastMasked{value};
}

/**
 * Selects the first count logical elements. count is clamped to [0, size(tag)]
 * at the call site: negative values act as 0, excess as size(tag).
 * @see mwhilelt
 */
struct First {
  nint_t count;
};

VECOPS_ALWAYS_INLINE constexpr First first(nint_t count) {
  return {count};
}

/** Supplies a vector value for inactive lanes. */
template <VectorValue V>
struct VectorMerge {
  const V& value;
};

/**
 * Preserves lanes from a named vector lvalue where an operation is inactive.
 * A reference wrapper also keeps this option usable with sizeless SVE values.
 */
template <VectorValue V>
VECOPS_ALWAYS_INLINE VectorMerge<V> merge(const V& value) {
  return {value};
}

template <typename V>
  requires VectorValue<V> && (!std::is_lvalue_reference_v<V>)
VectorMerge<std::remove_cvref_t<V>> merge(V&&) = delete;

/** Supplies a mask value for inactive lanes of a mask-producing operation. */
template <MaskValue M>
struct MaskMerge {
  const M& value;
};

template <MaskValue M>
VECOPS_ALWAYS_INLINE MaskMerge<M> merge(const M& value) {
  return {value};
}

template <typename M>
  requires MaskValue<M> && (!std::is_lvalue_reference_v<M>)
MaskMerge<std::remove_cvref_t<M>> merge(M&&) = delete;

/**
 * Supplies one scalar value broadcast to every inactive lane.
 * Valid only in operations that produce vector output (arithmetic, bit, fill,
 * load, etc.), not in mask-producing or reduction operations.
 */
template <Element T>
struct ScalarMerge {
  T value;
};

template <Element T>
VECOPS_ALWAYS_INLINE constexpr ScalarMerge<T> merge(T value) {
  return {value};
}

/** Supplies a broadcast value for inactive lanes in the result domain. */
template <typename B>
struct BroadcastMerge {
  B value;
};

template <typename T>
constexpr auto merge(BroadcastValue<T> value) {
  return BroadcastMerge{value};
}

template <std::size_t K, typename T, std::size_t N>
constexpr auto merge(BroadcastElement<K, T, N> value) {
  return BroadcastMerge{value};
}

/**
 * Compile-time lane order for local_shuf operations.
 * All indices must be in [0, 16/sizeof(T)); the pattern repeats across every
 * 16-byte block of the input.
 * @see LocalShuffleOp
 */
template <int... Indices>
struct LaneOrder {};

template <int... Indices>
inline constexpr LaneOrder<Indices...> lanes{};

/** Compile-time byte scale for indexed memory addressing. */
template <int S>
struct Scale {
  static_assert(
      S == 1 || S == 2 || S == 4 || S == 8,
      "indexed scale must be 1, 2, 4, or 8");
  static constexpr int value = S;
};

template <int S>
inline constexpr Scale<S> scale{};

/**
 * Selects indexed element addressing with one signed i32/i64 index per lane.
 *
 * At the raw vec layer a scale of zero means `sizeof(memory element)` and an
 * explicit scale is a byte multiplier. A tensor accessor may instead lower
 * scale-zero logical offsets through its layout, so this option alone does
 * not guarantee a physical gather/scatter instruction. The named index vector
 * is retained by reference so this also works with sizeless SVE types.
 */
template <VectorValue V, int S = 0>
struct Indexed {
  static_assert(
      S == 0 || S == 1 || S == 2 || S == 4 || S == 8,
      "indexed scale must be 0 (auto), 1, 2, 4, or 8");
  static constexpr int scale = S;
  const V& indices;
};

template <VectorValue V>
VECOPS_ALWAYS_INLINE Indexed<V> indexed(const V& indices) {
  return {indices};
}

template <VectorValue V, int S>
VECOPS_ALWAYS_INLINE Indexed<V, S> indexed(
    const V& indices, Scale<S>) {
  return {indices};
}

template <typename V>
  requires VectorValue<std::remove_cvref_t<V>> &&
           (!std::is_lvalue_reference_v<V>)
Indexed<std::remove_cvref_t<V>> indexed(V&&) = delete;

template <typename V, int S>
  requires VectorValue<std::remove_cvref_t<V>> &&
           (!std::is_lvalue_reference_v<V>)
Indexed<std::remove_cvref_t<V>, S> indexed(V&&, Scale<S>) =
    delete;

/** One signed index broadcast to the selected memory-access lane domain. */
template <typename B, int S>
struct BroadcastIndexed {
  static constexpr int scale = S;
  B value;
};

template <typename T, int S>
  requires (std::same_as<T, int32_t> || std::same_as<T, int64_t>)
constexpr auto indexed(BroadcastValue<T> value, Scale<S>) {
  return BroadcastIndexed<BroadcastValue<T>, S>{value};
}

template <typename T>
  requires (std::same_as<T, int32_t> || std::same_as<T, int64_t>)
constexpr auto indexed(BroadcastValue<T> value) {
  return BroadcastIndexed<BroadcastValue<T>, 0>{value};
}

template <std::size_t K, typename T, std::size_t N, int S>
  requires (std::same_as<T, int32_t> || std::same_as<T, int64_t>)
constexpr auto indexed(BroadcastElement<K, T, N> value, Scale<S>) {
  return BroadcastIndexed<BroadcastElement<K, T, N>, S>{value};
}

template <std::size_t K, typename T, std::size_t N>
  requires (std::same_as<T, int32_t> || std::same_as<T, int64_t>)
constexpr auto indexed(BroadcastElement<K, T, N> value) {
  return BroadcastIndexed<BroadcastElement<K, T, N>, 0>{value};
}

namespace details {

template <typename>
struct IsStrideMetadata : std::false_type {};

template <nint_t N>
struct IsStrideMetadata<meta::Const<N>> : std::true_type {};

template <nint_t Alignment, nint_t Lo, nint_t Hi>
struct IsStrideMetadata<meta::Dynamic<Alignment, Lo, Hi>> : std::true_type {};

} // namespace details

/**
 * Selects a constant or runtime stride in the logical element space of the
 * receiving abstraction. Raw vec memory operations apply it to pointer
 * elements; a tensor accessor composes it with the selected tensor-axis
 * stride. The option alone does not determine load versus gather lowering.
 * Accepts meta::Const<N> for compile-time strides, meta::Dynamic for
 * bounded runtime strides, or a plain nint_t (via meta::Any). Strided and
 * indexed addressing are mutually exclusive and cannot be combined with
 * alignment options.
 */
template <typename Stride, int S = 0>
  requires details::IsStrideMetadata<std::remove_cvref_t<Stride>>::value
struct Strided {
  static_assert(
      S == 0 || S == 1 || S == 2 || S == 4 || S == 8,
      "strided scale must be 0 (pointer elements), 1, 2, 4, or 8 bytes");
  using StrideType = std::remove_cvref_t<Stride>;
  static constexpr int scale = S;
  StrideType stride;
};

template <nint_t N>
VECOPS_ALWAYS_INLINE constexpr Strided<meta::Const<N>> strided(
    meta::Const<N> stride) {
  return {stride};
}

template <nint_t Alignment, nint_t Lo, nint_t Hi>
VECOPS_ALWAYS_INLINE constexpr Strided<meta::Dynamic<Alignment, Lo, Hi>>
strided(meta::Dynamic<Alignment, Lo, Hi> stride) {
  return {stride};
}

VECOPS_ALWAYS_INLINE constexpr Strided<meta::Any> strided(nint_t stride) {
  return {meta::Any{stride}};
}

template <int S>
VECOPS_ALWAYS_INLINE constexpr Strided<meta::Any, S> strided(
    nint_t stride, Scale<S>) {
  return {meta::Any{stride}};
}

template <typename Stride, int S>
  requires details::IsStrideMetadata<std::remove_cvref_t<Stride>>::value
VECOPS_ALWAYS_INLINE constexpr Strided<std::remove_cvref_t<Stride>, S>
strided(Stride stride, Scale<S>) {
  return {stride};
}

} // namespace vecops::vec::opt

namespace vecops::vec {

// Addressing factories are also available unqualified alongside load/store.
using opt::indexed;
using opt::resources;
using opt::scale;
using opt::strided;

} // namespace vecops::vec

namespace vecops::vec::cvt {

/**
 * Preserves the natural logical lane order during conversion.
 * output[i] is derived from input[i] for equal-lane-shape Tags.
 * This is the default layout.
 */
struct Ordered {};

/**
 * Allows a stable backend-native lane permutation.
 *
 * Equal-width element conversion has ordered lane provenance. For any three
 * compatible element types A, B, and C, converting A->B->C has the same lane
 * provenance as converting A->C directly. Consequently A->B->A restores the
 * original lane positions. This contract concerns ordering only; value loss,
 * rounding, saturation, and wrapping follow the selected value policy.
 */
struct Unordered {};

/**
 * Selects or inserts one lane phase of a widening or narrowing conversion.
 *
 * For equal-byte Tags: widening selects input lane ratio*i+Phase, while
 * narrowing writes converted input lane i to output lane ratio*i+Phase.
 * Phase 0 is always supported; Phase 1 requires a 2x element-width ratio.
 */
template <int Phase>
struct Lane {
  static constexpr int phase = Phase;
};

/**
 * Clamps values that are outside a narrowing destination range.
 * For float→int: clamps to [min, max] of the integer destination type.
 * For int→narrower-int: clamps to the narrower range.
 * This is the default value policy.
 */
struct Saturate {};

/** The unsaturated rounded integer fits the destination. */
struct FitsDestination {};
inline constexpr FitsDestination fits_destination{};

/**
 * Keeps only the low destination-width bits of a narrowing integer
 * conversion. Valid only for integer-source, narrower-integer-destination
 * conversions. Equivalent to a C-style truncating cast.
 */
struct Wrap {};

inline constexpr Ordered ordered{};
inline constexpr Unordered unordered{};
template <int Phase>
inline constexpr Lane<Phase> lane{};
inline constexpr Saturate saturate{};
inline constexpr Wrap wrap{};
inline constexpr Wrap truncate{};

} // namespace vecops::vec::cvt

namespace vecops::vec::mem {

/** Makes no stronger alignment promise than alignof(element). This is the default. */
struct Unaligned {};

/**
 * Requires the base address to satisfy memory_alignment(tag) byte alignment.
 * An assertion validates alignment at runtime in debug builds.
 */
struct Aligned {};

/** Uses ordinary cacheable memory access semantics. This is the default. */
struct Temporal {};

/**
 * Requests a non-temporal (streaming) access when the selected backend
 * supports one. Silently degrades to a temporal access on unsupported
 * hardware.
 */
struct NonTemporal {};

/**
 *  store_convert narrowing layout: merge all source words into one destination
 *  word before writing.
 *
 *  When a narrowing store_convert spans multiple source words (e.g. two
 *  512-bit f32 words → one 512-bit bf16 word), packed converts every source
 *  half first, concatenates the resulting narrow vectors, and emits a single
 *  wide store.  This avoids multiple partial cache-line writes that would
 *  degrade write throughput on some hardware.
 *
 *  This is the default layout for store_convert.
 */
struct Packed {};

/**
 *  store_convert narrowing layout: write each source word's narrowed result
 *  independently, without merging.
 *
 *  Each source word is converted to its destination representation and stored
 *  immediately at the corresponding offset in the output buffer.  This gives
 *  the backend freedom to select the most natural word-level layout but may
 *  result in multiple narrower stores where packed would have issued one wide
 *  store.
 */
struct Split {};

inline constexpr Unaligned unaligned{};
inline constexpr Aligned aligned{};
inline constexpr Temporal temporal{};
inline constexpr NonTemporal non_temporal{};
inline constexpr Packed packed{};
inline constexpr Split split{};

/**
 * Requests that a prefetched cache line be placed in L1.
 * This is the default cache level for prefetch.
 */
struct PrefetchL1 {};

/** Requests that a prefetched cache line be placed in L2. */
struct PrefetchL2 {};

/**
 * Requests temporal prefetch behavior that keeps the cache line.
 * This is the default temporality for prefetch.
 */
struct PrefetchKeep {};

/**
 * Requests streaming (non-temporal) prefetch behavior.
 * The cache line is evicted after use, avoiding cache pollution.
 */
struct PrefetchStream {};

/**
 * Declares that a prefetch is intended for a subsequent read.
 * This is the default intent for prefetch.
 */
struct PrefetchRead {};

/** Declares that a prefetch is intended for a subsequent write. */
struct PrefetchWrite {};

inline constexpr PrefetchL1 prefetch_l1{};
inline constexpr PrefetchL2 prefetch_l2{};
inline constexpr PrefetchKeep prefetch_keep{};
inline constexpr PrefetchStream prefetch_stream{};
inline constexpr PrefetchRead prefetch_read{};
inline constexpr PrefetchWrite prefetch_write{};

} // namespace vecops::vec::mem

namespace vecops::vec::details {

/* **************************************************************************** */
//    Detection traits for operation-level options: masking, population         //
/* **************************************************************************** */

/** Widen both narrow formats via f32, preserving their exact values. */
template <typename T>
constexpr long double widen_fp_for_contract(T x) {
  if constexpr (sizeof(T) < sizeof(float))
    return static_cast<float>(x);
  else
    return static_cast<long double>(x);
}

enum class TrigRange { General, Principal, SingleFold };

struct MathPolicy {
  bool no_nan = false;
  bool bounded_trig = false;
  bool preserve_subnormals = false;
  TrigRange trig_range = TrigRange::General;
};

template <typename T> struct IsAssumeOption : std::false_type {};
template <typename... Facts>
struct IsAssumeOption<opt::Assume<Facts...>> : std::true_type {};

template <typename T>
using IsPreserveSubnormalsOption = std::is_same<T, opt::fp::PreserveSubnormals>;

template <typename... Options>
inline constexpr bool preserves_subnormals_v =
    (IsPreserveSubnormalsOption<std::remove_cvref_t<Options>>::value || ...);

template <typename Fact> struct IsFPInterval : std::false_type {};
template <fp::Bound L, fp::Bound H, fp::Endpoints E>
struct IsFPInterval<fp::Interval<L, H, E>> : std::true_type {};
template <fp::Bound L, fp::Bound H, fp::Endpoints E>
struct IsFPInterval<fp::IntervalOrNaN<L, H, E>> : std::true_type {};

template <typename Fact> inline constexpr bool math_fact_allows_nan_v = false;
template <fp::Bound L, fp::Bound H, fp::Endpoints E>
inline constexpr bool math_fact_allows_nan_v<fp::IntervalOrNaN<L, H, E>> = true;

template <typename Fact>
inline constexpr bool is_math_fact_v = IsFPInterval<Fact>::value ||
    std::same_as<Fact, fp::NoNaN> || std::same_as<Fact, fp::Finite>;

template <typename T> struct IsMathAssumption : std::false_type {};
template <typename... Facts>
struct IsMathAssumption<opt::Assume<Facts...>>
    : std::bool_constant<(sizeof...(Facts) > 0 && (is_math_fact_v<Facts> && ...))> {};

struct MathInputRange {
  long double lower = -std::numeric_limits<long double>::infinity();
  long double upper = std::numeric_limits<long double>::infinity();
  bool lower_open = false;
  bool upper_open = false;
  bool allows_nan = true;
};

template <typename... Facts>
consteval MathInputRange math_input_range(opt::Assume<Facts...>) {
  constexpr auto range = [] {
    MathInputRange x;
    x.allows_nan = (math_fact_allows_nan_v<Facts> && ...);
    ([&] {
      if constexpr (IsFPInterval<Facts>::value) {
        if (Facts::lower > x.lower) {
          x.lower = Facts::lower;
          x.lower_open = Facts::lower_open;
        } else if (Facts::lower == x.lower) x.lower_open |= Facts::lower_open;
        if (Facts::upper < x.upper) {
          x.upper = Facts::upper;
          x.upper_open = Facts::upper_open;
        } else if (Facts::upper == x.upper) x.upper_open |= Facts::upper_open;
      } else if constexpr (std::same_as<Facts, fp::Finite>) {
        x.lower_open |= x.lower == -std::numeric_limits<long double>::infinity();
        x.upper_open |= x.upper == std::numeric_limits<long double>::infinity();
      }
    }(), ...);
    return x;
  }();
  static_assert(range.allows_nan || range.lower < range.upper ||
                (range.lower == range.upper && !range.lower_open && !range.upper_open),
                "vec input intervals have an empty intersection");
  return range;
}

template <typename... Options>
consteval MathInputRange selected_math_input_range() {
  MathInputRange result{};
  ([&] {
    using Option = std::remove_cvref_t<Options>;
    if constexpr (IsMathAssumption<Option>::value)
      result = math_input_range(Option{});
  }(), ...);
  return result;
}

template <typename... Options>
inline constexpr bool conversion_fits_destination_v =
    (std::same_as<std::remove_cvref_t<Options>,
                  opt::Assume<cvt::FitsDestination>> || ...);

/** Detects opt::math::AccuracyOption<A> and exposes A as accuracy. */
template <typename>
struct IsMathAccuracyOption : std::false_type {};

template <Accuracy A>
struct IsMathAccuracyOption<opt::math::AccuracyOption<A>>
    : std::true_type {
  static constexpr Accuracy accuracy = A;
};

template <typename T>
inline constexpr bool is_math_accuracy_option_v =
    IsMathAccuracyOption<std::remove_cvref_t<T>>::value;

/** Detects opt::OverflowPolicy<Mode> and exposes its overflow mode. */
template <typename>
struct IsArithmeticOverflowOption : std::false_type {};

template <OverflowMode Mode>
struct IsArithmeticOverflowOption<opt::OverflowPolicy<Mode>>
    : std::true_type {
  static constexpr OverflowMode mode = Mode;
};

template <typename T>
inline constexpr bool is_arithmetic_overflow_option_v =
    IsArithmeticOverflowOption<std::remove_cvref_t<T>>::value;

/** Detects opt::Masked<M> wrappers; the Value alias extracts the mask type. */
template <typename>
struct IsMaskedOption : std::false_type {};

template <MaskValue M>
struct IsMaskedOption<opt::Masked<M>> : std::true_type {
  using Value = M;
};

template <typename T>
inline constexpr bool is_masked_option_v =
    IsMaskedOption<std::remove_cvref_t<T>>::value;

template <typename T>
struct IsUnmaskedOption : std::bool_constant<
    std::same_as<std::remove_cvref_t<T>, opt::Unmasked>> {};

template <typename T>
inline constexpr bool is_unmasked_option_v =
    IsUnmaskedOption<std::remove_cvref_t<T>>::value;

template <typename T>
struct IsFirstOption : std::bool_constant<
    std::same_as<std::remove_cvref_t<T>, opt::First>> {};

template <typename T>
inline constexpr bool is_first_option_v = IsFirstOption<T>::value;

template <typename T>
struct IsZeroOption : std::bool_constant<
    std::same_as<std::remove_cvref_t<T>, opt::Zero>> {};

template <typename T>
inline constexpr bool is_zero_option_v = IsZeroOption<T>::value;

template <typename>
struct IsVectorMergeOption : std::false_type {};

template <VectorValue V>
struct IsVectorMergeOption<opt::VectorMerge<V>> : std::true_type {
  using Value = V;
};

template <typename T>
inline constexpr bool is_vector_merge_option_v =
    IsVectorMergeOption<std::remove_cvref_t<T>>::value;

template <typename>
struct IsMaskMergeOption : std::false_type {};

template <MaskValue M>
struct IsMaskMergeOption<opt::MaskMerge<M>> : std::true_type {
  using Value = M;
};

template <typename T>
inline constexpr bool is_mask_merge_option_v =
    IsMaskMergeOption<std::remove_cvref_t<T>>::value;

template <typename>
struct IsScalarMergeOption : std::false_type {};

template <Element T>
struct IsScalarMergeOption<opt::ScalarMerge<T>> : std::true_type {
  using Value = T;
};

template <typename T>
inline constexpr bool is_scalar_merge_option_v =
    IsScalarMergeOption<std::remove_cvref_t<T>>::value;

/* **************************************************************************** */
//    Tag-checked predicates                                                    //
/* **************************************************************************** */

/** True when the Option's mask type matches Mask<Tag>. */
template <VectorTag Tag, typename Option>
inline constexpr bool is_masked_option_for_v = [] {
  using Clean = std::remove_cvref_t<Option>;
  if constexpr (is_masked_option_v<Clean>) {
    return std::same_as<typename IsMaskedOption<Clean>::Value, Mask<Tag>>;
  } else {
    return false;
  }
}();

/** True when an option is a valid inactive-lane population policy for Tag.
 *  Accepts opt::zero, opt::VectorMerge<Tag>, or opt::ScalarMerge<ElementOf<Tag>>. */
template <VectorTag Tag, typename Option>
inline constexpr bool is_vector_population_option_for_v = [] {
  using Clean = std::remove_cvref_t<Option>;
  if constexpr (is_zero_option_v<Clean>) {
    return true;
  } else if constexpr (is_vector_merge_option_v<Clean>) {
    return std::same_as<typename IsVectorMergeOption<Clean>::Value, Vec<Tag>>;
  } else if constexpr (is_scalar_merge_option_v<Clean>) {
    return std::same_as<typename IsScalarMergeOption<Clean>::Value,
                        ElementOf<Tag>>;
  } else {
    return false;
  }
}();

/** True when an option is a valid mask-population policy: opt::zero or opt::MaskMerge<Tag>. */
template <VectorTag Tag, typename Option>
inline constexpr bool is_mask_population_option_for_v = [] {
  using Clean = std::remove_cvref_t<Option>;
  if constexpr (is_zero_option_v<Clean>) {
    return true;
  } else if constexpr (is_mask_merge_option_v<Clean>) {
    return std::same_as<typename IsMaskMergeOption<Clean>::Value, Mask<Tag>>;
  } else {
    return false;
  }
}();

/* **************************************************************************** */
//    Conversion option detection traits                                        //
/* **************************************************************************** */

template <typename T>
struct IsOrderedOption : std::bool_constant<
    std::same_as<std::remove_cvref_t<T>, cvt::Ordered>> {};

template <typename T>
inline constexpr bool is_ordered_option_v =
    IsOrderedOption<std::remove_cvref_t<T>>::value;

template <typename T>
struct IsUnorderedOption : std::bool_constant<
    std::same_as<std::remove_cvref_t<T>, cvt::Unordered>> {};

template <typename T>
inline constexpr bool is_unordered_option_v =
    IsUnorderedOption<std::remove_cvref_t<T>>::value;

template <typename>
struct IsLaneOption : std::false_type {};

template <typename T>
inline constexpr bool is_lane_option_v =
    IsLaneOption<std::remove_cvref_t<T>>::value;

template <int Phase>
struct IsLaneOption<cvt::Lane<Phase>> : std::true_type {
  static constexpr int phase = Phase;
};

template <typename T>
struct IsSaturateOption : std::bool_constant<
    std::same_as<std::remove_cvref_t<T>, cvt::Saturate>> {};

template <typename T>
inline constexpr bool is_saturate_option_v =
    IsSaturateOption<std::remove_cvref_t<T>>::value;

template <typename T>
struct IsWrapOption : std::bool_constant<
    std::same_as<std::remove_cvref_t<T>, cvt::Wrap>> {};

template <typename T>
inline constexpr bool is_wrap_option_v =
    IsWrapOption<std::remove_cvref_t<T>>::value;

/* **************************************************************************** */
//    Memory option detection traits                                            //
/* **************************************************************************** */

template <typename>
struct IsIndexedOption : std::false_type {};

template <VectorValue V, int Scale>
struct IsIndexedOption<opt::Indexed<V, Scale>> : std::true_type {
  using Value = V;
  static constexpr int scale = Scale;
};

template <typename>
struct IsStridedOption : std::false_type {};

template <typename Stride, int Scale>
struct IsStridedOption<opt::Strided<Stride, Scale>> : std::true_type {
  using Value = Stride;
  static constexpr int scale = Scale;
};

template <typename>
struct IsResourcesOption : std::false_type {};

template <typename Resources>
struct IsResourcesOption<opt::Resources<Resources>> : std::true_type {
  using type = Resources;
};

template <typename T>
struct IsUnalignedOption : std::bool_constant<
    std::same_as<std::remove_cvref_t<T>, mem::Unaligned>> {};

template <typename T>
struct IsAlignedOption : std::bool_constant<
    std::same_as<std::remove_cvref_t<T>, mem::Aligned>> {};

template <typename T>
struct IsTemporalOption : std::bool_constant<
    std::same_as<std::remove_cvref_t<T>, mem::Temporal>> {};

template <typename T>
struct IsNonTemporalOption : std::bool_constant<
    std::same_as<std::remove_cvref_t<T>, mem::NonTemporal>> {};

template <typename T>
struct IsPackedOption : std::bool_constant<
    std::same_as<std::remove_cvref_t<T>, mem::Packed>> {};

template <typename T>
struct IsSplitOption : std::bool_constant<
    std::same_as<std::remove_cvref_t<T>, mem::Split>> {};

/* **************************************************************************** */
//    Prefetch option detection traits                                          //
/* **************************************************************************** */

template <typename T>
struct IsPrefetchLocalityOption : std::bool_constant<
    std::same_as<std::remove_cvref_t<T>, mem::PrefetchL1> ||
    std::same_as<std::remove_cvref_t<T>, mem::PrefetchL2>> {};

template <typename T>
struct IsPrefetchTemporalityOption : std::bool_constant<
    std::same_as<std::remove_cvref_t<T>, mem::PrefetchKeep> ||
    std::same_as<std::remove_cvref_t<T>, mem::PrefetchStream>> {};

template <typename T>
struct IsPrefetchIntentOption : std::bool_constant<
    std::same_as<std::remove_cvref_t<T>, mem::PrefetchRead> ||
    std::same_as<std::remove_cvref_t<T>, mem::PrefetchWrite>> {};

template <typename T>
struct IsPrefetchOption : std::bool_constant<
    IsPrefetchLocalityOption<T>::value ||
    IsPrefetchTemporalityOption<T>::value ||
    IsPrefetchIntentOption<T>::value> {};

/* **************************************************************************** */
//    Memory option group predicates                                           //
/* **************************************************************************** */

template <typename T>
struct IsMemoryAlignmentOption : std::bool_constant<
    IsUnalignedOption<T>::value || IsAlignedOption<T>::value> {};

template <typename T>
struct IsMemoryTemporalityOption : std::bool_constant<
    IsTemporalOption<T>::value || IsNonTemporalOption<T>::value> {};

template <typename T>
struct IsMemoryActiveOption : std::bool_constant<
    IsMaskedOption<T>::value || IsUnmaskedOption<T>::value ||
    IsFirstOption<T>::value> {};

template <typename T>
struct IsMemoryPopulationOption : std::bool_constant<
    IsZeroOption<T>::value || IsVectorMergeOption<T>::value ||
    IsScalarMergeOption<T>::value> {};

template <typename T>
struct IsMemoryAddressingOption : std::bool_constant<
    IsIndexedOption<T>::value || IsStridedOption<T>::value> {};

/** store_convert narrowing layout: mem::Packed or mem::Split. */
template <typename T>
struct IsConversionMemoryPackingOption : std::bool_constant<
    IsPackedOption<T>::value || IsSplitOption<T>::value> {};

/* **************************************************************************** */
//    Option count and search utilities                                         //
/* **************************************************************************** */

/**
 * Compile-time count of Options matching a unary Predicate.
 * Each option's type is cleaned via std::remove_cvref_t before testing.
 */
template <template <typename> typename Predicate, typename... Options>
inline constexpr std::size_t option_count_v =
    (std::size_t{0} + ... +
     std::size_t{Predicate<std::remove_cvref_t<Options>>::value});

/**
 * Validates that a prefetch call selects at most one option from each
 * independent dimension: locality (L1/L2), temporality (keep/stream),
 * and intent (read/write).
 */
template <typename... Options>
consteval bool valid_prefetch_options() {
  return (IsPrefetchOption<std::remove_cvref_t<Options>>::value && ...) &&
      option_count_v<IsPrefetchLocalityOption, Options...> <= 1 &&
      option_count_v<IsPrefetchTemporalityOption, Options...> <= 1 &&
      option_count_v<IsPrefetchIntentOption, Options...> <= 1;
}

/**
 * Compile-time linear search returning a reference to the first option
 * that satisfies Predicate.  References are preserved for sizeless SVE
 * types which cannot be moved or copied.
 */
template <template <typename> typename Predicate,
          typename First, typename... Rest>
VECOPS_ALWAYS_INLINE constexpr decltype(auto) find_option(
    First&& first, Rest&&... rest) {
  if constexpr (Predicate<std::remove_cvref_t<First>>::value) {
    return std::forward<First>(first);
  } else {
    static_assert(sizeof...(Rest) > 0, "requested option is absent");
    return find_option<Predicate>(std::forward<Rest>(rest)...);
  }
}

/**
 * Type-level counterpart of `find_option`: names the cleaned type of the
 * first option satisfying Predicate, or `void` when absent. Used by the
 * Request resolver to fold an option pack once into resolved kind types.
 */
template <template <typename> typename Predicate, typename... Options>
struct FindOptionType {
  using type = void;
};

template <template <typename> typename Predicate,
          typename First, typename... Rest>
struct FindOptionType<Predicate, First, Rest...> {
  using type = std::conditional_t<
      Predicate<std::remove_cvref_t<First>>::value,
      std::remove_cvref_t<First>,
      typename FindOptionType<Predicate, Rest...>::type>;
};

template <template <typename> typename Predicate, typename... Options>
using find_option_type_t = typename FindOptionType<Predicate, Options...>::type;

} // namespace vecops::vec::details
#endif // VECOPS_VEC_OPTIONS_H
