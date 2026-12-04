// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#ifndef VECOPS_VEC_DETAILS_SVE_BROADCAST_ARITHMETIC_H
#define VECOPS_VEC_DETAILS_SVE_BROADCAST_ARITHMETIC_H

namespace vecops::vec::details {

// This header is assembled by Arithmetic.h after the SVE arithmetic leaves.
// All indexed paths operate on full physical words with no predicate.
template <Element T>
inline constexpr bool sve_indexed_arithmetic_element_v =
    std::same_as<T, float16_t> || std::same_as<T, float32_t> ||
    std::same_as<T, float64_t>
#if defined(HAS_SVE2)
    || (std::integral<T> && sizeof(T) > 1)
#endif
    ;

template <typename Tag, std::size_t K, typename T, std::size_t N>
concept SVEIndexedCoefficient =
    VectorTag<Tag> && Element<T> &&
    std::same_as<ElementOf<Tag>, T> && sve_indexed_arithmetic_element_v<T> &&
    (!is_subword_v<Tag>) &&
    (!is_fixed_tag_v<Tag> ||
     size(Tag{}) % native_word_size(Tag{}) == 0) &&
    (N != std::dynamic_extent && K / (16 / sizeof(T)) < N / (16 / sizeof(T)));

template <VectorTag Tag, typename Operand>
inline constexpr bool sve_indexed_coefficient_v = false;
template <VectorTag Tag, std::size_t K, typename T, std::size_t N>
inline constexpr bool sve_indexed_coefficient_v<Tag, opt::BroadcastElement<K, T, N>> =
    SVEIndexedCoefficient<Tag, K, T, N>;

template <std::size_t K, Element T, std::size_t N>
VECOPS_ALWAYS_INLINE auto sve_coefficient_block(
    opt::BroadcastElement<K, T, N> coeff) {
  constexpr auto lanes = 16 / sizeof(T);
  const auto* base = coeff.table.data() + (K / lanes) * lanes;
  if constexpr (std::same_as<T, float16_t>) {
    using Bits = uint16_t __attribute__((__may_alias__));
    return svreinterpret_f16_u16(svld1rq_u16(
        svptrue_b16(), reinterpret_cast<const Bits*>(base)));
  } else if constexpr (std::same_as<T, float32_t>) {
    return svld1rq_f32(svptrue_b32(), base);
  } else if constexpr (std::same_as<T, float64_t>) {
    return svld1rq_f64(svptrue_b64(), base);
  } else if constexpr (sizeof(T) == 2) {
    return svld1rq(svptrue_b16(), base);
  } else if constexpr (sizeof(T) == 4) {
    return svld1rq(svptrue_b32(), base);
  } else {
    return svld1rq(svptrue_b64(), base);
  }
}

template <>
struct NativeBroadcast<SVEBackend, MulOp> {
  template <VectorTag Tag, typename X, std::size_t K, typename T, std::size_t N>
    requires (VectorOperand<Tag, X> && SVEIndexedCoefficient<Tag, K, T, N>)
  static VECOPS_ALWAYS_INLINE Vec<Tag> call(
      MulOp, Tag tag, X x, opt::BroadcastElement<K, T, N> coeff) {
    constexpr auto lane = K % (16 / sizeof(T));
    const auto block = sve_coefficient_block(coeff);
    const auto values = bind_vec(tag, x);
    return construct_words<SVEBackend>(tag, [&]<nint_t Index>(Tag) VECOPS_INLINE_LAMBDA {
      return sve_basic_wrap_word<Tag>(svmul_lane(
          sve_basic_raw_word(::vecops::vec::get_word<Index>(tag, values)), block, lane));
    });
  }

  // Integer multiplication is commutative even at the representation level.
  // Keep the floating-point operand order used by the existing multiply.
  template <VectorTag Tag, std::size_t K, typename T, std::size_t N, typename X>
    requires (std::integral<T> && SVEIndexedCoefficient<Tag, K, T, N> &&
              VectorOperand<Tag, X> && !sve_indexed_coefficient_v<Tag, X>)
  static VECOPS_ALWAYS_INLINE Vec<Tag> call(
      MulOp op, Tag tag, opt::BroadcastElement<K, T, N> coeff, X x) {
    return call(op, tag, x, coeff);
  }
};

template <typename Op>
  requires (std::same_as<Op, FmaddOp> || std::same_as<Op, FmsubOp> ||
            std::same_as<Op, FnmaddOp> || std::same_as<Op, FnmsubOp>)
struct NativeBroadcast<SVEBackend, Op> {
  template <VectorTag Tag, typename X, std::size_t K, typename T, std::size_t N,
            typename C>
    requires (VectorOperand<Tag, X> && SVEIndexedCoefficient<Tag, K, T, N> &&
              VectorOperand<Tag, C>)
  static VECOPS_ALWAYS_INLINE Vec<Tag> call(
      Op, Tag tag, X x, opt::BroadcastElement<K, T, N> coeff, C addend) {
    constexpr auto lane = K % (16 / sizeof(T));
    const auto block = sve_coefficient_block(coeff);
    const auto values = bind_vec(tag, x);
    const auto c = bind_vec(tag, addend);
    const auto acc = [&]() VECOPS_INLINE_LAMBDA {
      if constexpr (std::same_as<Op, FmsubOp> || std::same_as<Op, FnmsubOp>)
        return neg(tag, c);
      else
        return c;
    }();
    return construct_words<SVEBackend>(tag, [&]<nint_t Index>(Tag) VECOPS_INLINE_LAMBDA {
      const auto a = sve_basic_raw_word(::vecops::vec::get_word<Index>(tag, values));
      const auto z = sve_basic_raw_word(::vecops::vec::get_word<Index>(tag, acc));
      if constexpr (std::same_as<Op, FmaddOp> || std::same_as<Op, FmsubOp>)
        return sve_basic_wrap_word<Tag>(svmla_lane(z, a, block, lane));
      else
        return sve_basic_wrap_word<Tag>(svmls_lane(z, a, block, lane));
    });
  }

  template <VectorTag Tag, std::size_t K, typename T, std::size_t N, typename X,
            typename C>
    requires (std::integral<T> && SVEIndexedCoefficient<Tag, K, T, N> &&
              VectorOperand<Tag, X> && !sve_indexed_coefficient_v<Tag, X> &&
              VectorOperand<Tag, C>)
  static VECOPS_ALWAYS_INLINE Vec<Tag> call(
      Op op, Tag tag, opt::BroadcastElement<K, T, N> coeff, X x, C addend) {
    return call(op, tag, x, coeff, addend);
  }
};

} // namespace vecops::vec::details

#endif // VECOPS_VEC_DETAILS_SVE_BROADCAST_ARITHMETIC_H
