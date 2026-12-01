// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#ifndef VECOPS_VEC_DETAILS_X86_MULTIPLY_H
#define VECOPS_VEC_DETAILS_X86_MULTIPLY_H

#include <concepts>
#include <type_traits>

#include "vecops/vec/details/Dispatch.h"
#include "vecops/vec/details/x86/Basic.h"

namespace vecops::vec::details {

#define VECOPS_X86_MULTIPLY_WIDTHS(Intrinsic, ...)  \
  if constexpr (sizeof(Raw) == 16)                \
    return _mm_##Intrinsic(__VA_ARGS__);           \
  else if constexpr (sizeof(Raw) == 32)           \
    return _mm256_##Intrinsic(__VA_ARGS__);        \
  else return _mm512_##Intrinsic(__VA_ARGS__)

#define VECOPS_X86_MULTIPLY_BINARY(Intrinsic)                          \
  template <typename Raw>                                             \
  VECOPS_ALWAYS_INLINE Raw x86_multiply_##Intrinsic(Raw a, Raw b) {     \
    VECOPS_X86_MULTIPLY_WIDTHS(Intrinsic, a, b);                         \
  }

VECOPS_X86_MULTIPLY_BINARY(mullo_epi16)
VECOPS_X86_MULTIPLY_BINARY(mulhi_epi16)
VECOPS_X86_MULTIPLY_BINARY(mulhi_epu16)
VECOPS_X86_MULTIPLY_BINARY(mullo_epi32)
VECOPS_X86_MULTIPLY_BINARY(mul_epi32)
VECOPS_X86_MULTIPLY_BINARY(mul_epu32)
VECOPS_X86_MULTIPLY_BINARY(add_epi64)
VECOPS_X86_MULTIPLY_BINARY(sub_epi64)
#undef VECOPS_X86_MULTIPLY_BINARY

#define VECOPS_X86_MULTIPLY_SHIFT(Intrinsic, Count)                    \
  template <typename Raw>                                             \
  VECOPS_ALWAYS_INLINE Raw x86_multiply_##Intrinsic(Raw a) {            \
    VECOPS_X86_MULTIPLY_WIDTHS(Intrinsic, a, Count);                     \
  }

VECOPS_X86_MULTIPLY_SHIFT(slli_epi16, 8)
VECOPS_X86_MULTIPLY_SHIFT(srli_epi16, 8)
VECOPS_X86_MULTIPLY_SHIFT(srai_epi16, 8)
VECOPS_X86_MULTIPLY_SHIFT(slli_epi64, 32)
VECOPS_X86_MULTIPLY_SHIFT(srli_epi64, 32)
#undef VECOPS_X86_MULTIPLY_SHIFT

template <typename Raw>
VECOPS_ALWAYS_INLINE Raw x86_multiply_splat16(short value) {
  VECOPS_X86_MULTIPLY_WIDTHS(set1_epi16, value);
}
#undef VECOPS_X86_MULTIPLY_WIDTHS

template <typename Raw>
VECOPS_ALWAYS_INLINE Raw x86_multiply_splat64(long long value) {
  if constexpr (sizeof(Raw) == 16) return _mm_set1_epi64x(value);
  else if constexpr (sizeof(Raw) == 32) return _mm256_set1_epi64x(value);
  else return _mm512_set1_epi64(value);
}

template <typename Raw>
VECOPS_ALWAYS_INLINE Raw x86_multiply_sign64(Raw value) {
  if constexpr (sizeof(Raw) == 16)
    return _mm_cmpgt_epi64(_mm_setzero_si128(), value);
  else if constexpr (sizeof(Raw) == 32)
    return _mm256_cmpgt_epi64(_mm256_setzero_si256(), value);
  else return _mm512_srai_epi64(value, 63);
}

/** Widen even/odd bytes separately and share the products between both halves. */
template <bool NeedLow, bool Signed, typename Raw>
VECOPS_ALWAYS_INLINE Raw x86_mul_high_epi8(Raw a, Raw b, Raw& lo) {
  const auto low_byte = x86_multiply_splat16<Raw>(0xff);
  const auto high_byte = x86_multiply_splat16<Raw>(-256);
  const auto even_byte = [&](Raw value) VECOPS_INLINE_LAMBDA {
    if constexpr (Signed)
      return x86_multiply_srai_epi16(x86_multiply_slli_epi16(value));
    else return x86_bit_and_raw(value, low_byte);
  };
  const auto odd_byte = [](Raw value) VECOPS_INLINE_LAMBDA {
    if constexpr (Signed) return x86_multiply_srai_epi16(value);
    else return x86_multiply_srli_epi16(value);
  };
  const auto even = x86_multiply_mullo_epi16(even_byte(a), even_byte(b));
  const auto odd = x86_multiply_mullo_epi16(odd_byte(a), odd_byte(b));
  if constexpr (NeedLow) {
    lo = x86_bit_or_raw(
        x86_bit_and_raw(even, low_byte), x86_multiply_slli_epi16(odd));
  }
  return x86_bit_or_raw(
      x86_multiply_srli_epi16(even), x86_bit_and_raw(odd, high_byte));
}

/** Use even and odd widening multiplies for the high halves and one VPMULLD. */
template <bool NeedLow, bool Signed, typename Raw>
VECOPS_ALWAYS_INLINE Raw x86_mul_high_epi32(Raw a, Raw b, Raw& lo) {
  const auto wide_mul = [](Raw left, Raw right) VECOPS_INLINE_LAMBDA {
    if constexpr (Signed) return x86_multiply_mul_epi32(left, right);
    else return x86_multiply_mul_epu32(left, right);
  };
  const auto even = wide_mul(a, b);
  const auto odd = wide_mul(
      x86_multiply_srli_epi64(a), x86_multiply_srli_epi64(b));
  if constexpr (NeedLow) lo = x86_multiply_mullo_epi32(a, b);
  if constexpr (sizeof(Raw) == 16) {
    return _mm_blend_epi16(x86_multiply_srli_epi64(even), odd, 0xcc);
  } else if constexpr (sizeof(Raw) == 32) {
    return _mm256_blend_epi32(x86_multiply_srli_epi64(even), odd, 0xaa);
  } else {
    const auto high_lanes = _mm512_setr_epi32(
        1, 17, 3, 19, 5, 21, 7, 23, 9, 25, 11, 27, 13, 29, 15, 31);
    return _mm512_permutex2var_epi32(even, high_lanes, odd);
  }
}

/**
 * Form the unsigned product from four 32x32 partial products. Each carried
 * cross sum fits in 64 bits. Signed multiplication subtracts the shifted
 * unsigned operand for each negative input, affecting only the high half.
 */
template <bool NeedLow, bool Signed, typename Raw>
VECOPS_ALWAYS_INLINE Raw x86_mul_high_epi64(Raw a, Raw b, Raw& lo) {
  const auto low_dword = x86_multiply_splat64<Raw>(0xffffffffll);
  const auto a_hi = x86_multiply_srli_epi64(a);
  const auto b_hi = x86_multiply_srli_epi64(b);
  const auto low_product = x86_multiply_mul_epu32(a, b);
  const auto cross_a = x86_multiply_mul_epu32(a_hi, b);
  const auto cross_b = x86_multiply_mul_epu32(a, b_hi);
  const auto carry_a = x86_multiply_add_epi64(
      cross_a, x86_multiply_srli_epi64(low_product));
  const auto carry_b = x86_multiply_add_epi64(
      cross_b, x86_bit_and_raw(carry_a, low_dword));
  const auto high_product = x86_multiply_mul_epu32(a_hi, b_hi);
  auto high = x86_multiply_add_epi64(high_product, x86_multiply_add_epi64(
      x86_multiply_srli_epi64(carry_a), x86_multiply_srli_epi64(carry_b)));
  if constexpr (NeedLow) {
    lo = x86_multiply_add_epi64(low_product, x86_multiply_slli_epi64(
        x86_multiply_add_epi64(cross_a, cross_b)));
  }
  if constexpr (Signed) {
    high = x86_multiply_sub_epi64(high, x86_bit_and_raw(x86_multiply_sign64(a), b));
    high = x86_multiply_sub_epi64(high, x86_bit_and_raw(a, x86_multiply_sign64(b)));
  }
  return high;
}

template <bool NeedLow, std::integral T, typename Raw>
VECOPS_ALWAYS_INLINE Raw x86_mul_high_raw(Raw a, Raw b, Raw& lo) {
  constexpr bool signed_element = std::is_signed_v<T>;
  if constexpr (sizeof(T) == 1) {
    return x86_mul_high_epi8<NeedLow, signed_element>(a, b, lo);
  } else if constexpr (sizeof(T) == 2) {
    if constexpr (NeedLow) lo = x86_multiply_mullo_epi16(a, b);
    if constexpr (signed_element) return x86_multiply_mulhi_epi16(a, b);
    else return x86_multiply_mulhi_epu16(a, b);
  } else if constexpr (sizeof(T) == 4) {
    return x86_mul_high_epi32<NeedLow, signed_element>(a, b, lo);
  } else {
    return x86_mul_high_epi64<NeedLow, signed_element>(a, b, lo);
  }
}

template <>
struct NativeWordImpl<X86Backend, MulHiOp> {
  template <nint_t Index, VectorTag Tag>
  static VECOPS_ALWAYS_INLINE NativeWordVec<Tag> call(
      MulHiOp, Tag, NativeWordVec<Tag> a, NativeWordVec<Tag> b) {
    decltype(a.value) unused_low;
    return NativeWordVec<Tag>{
        x86_mul_high_raw<false, ElementOf<Tag>>(a.value, b.value, unused_low)};
  }

  template <nint_t Index, VectorTag Tag, typename Policy>
  static VECOPS_ALWAYS_INLINE NativeWordVec<Tag> call(
      MulHiOp op, Tag tag, NativeWordVec<Tag> a, NativeWordVec<Tag> b,
      NativeWordMask<Tag> mask, NativeWordVec<Tag> inactive, Policy) {
    return blend(tag, inactive, mask, call<Index>(op, tag, a, b));
  }
};

template <>
struct NativeWordImpl<X86Backend, MulLoHiOp> {
  template <nint_t Index, VectorTag Tag>
  static VECOPS_ALWAYS_INLINE void call(
      MulLoHiOp, Tag, NativeWordVec<Tag> a, NativeWordVec<Tag> b,
      NativeWordVec<Tag>& lo, NativeWordVec<Tag>& hi) {
    hi = NativeWordVec<Tag>{
        x86_mul_high_raw<true, ElementOf<Tag>>(a.value, b.value, lo.value)};
  }
};

} // namespace vecops::vec::details

#endif // VECOPS_VEC_DETAILS_X86_MULTIPLY_H
