// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#ifndef VECOPS_VEC_DETAILS_X86_AES_H
#define VECOPS_VEC_DETAILS_X86_AES_H

/** @file AES.h
 * @brief AES-NI/VAES and vector-only software AES for x86.
 * Round fallback uses GFNI or register shuffles of fixed-address S-box tables.
 */

#include <bit>

#include "vecops/util/Bitcast.h"
#include "vecops/vec/Bit.h"

namespace vecops::vec::details {

template <typename Raw>
VECOPS_ALWAYS_INLINE Raw x86_aes_shuffle(Raw bytes, Raw indices) {
  if constexpr (sizeof(Raw) == 16) return _mm_shuffle_epi8(bytes, indices);
#if VEC_WIDTH >= 256
  else if constexpr (sizeof(Raw) == 32) return _mm256_shuffle_epi8(bytes, indices);
#endif
#if VEC_WIDTH >= 512
  else return _mm512_shuffle_epi8(bytes, indices);
#endif
}

template <typename Raw>
VECOPS_ALWAYS_INLINE Raw x86_aes_broadcast_block(const uint8_t* bytes) {
  const auto block = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bytes));
  if constexpr (sizeof(Raw) == 16) return block;
#if VEC_WIDTH >= 256
  else if constexpr (sizeof(Raw) == 32) return _mm256_broadcastsi128_si256(block);
#endif
#if VEC_WIDTH >= 512
  else return _mm512_broadcast_i32x4(block);
#endif
}

template <typename Raw>
VECOPS_ALWAYS_INLINE Raw x86_aes_select_high_bit(Raw select, Raw yes, Raw no) {
  if constexpr (sizeof(Raw) == 16) return _mm_blendv_epi8(no, yes, select);
#if VEC_WIDTH >= 256
  else if constexpr (sizeof(Raw) == 32)
    return _mm256_blendv_epi8(no, yes, select);
#endif
#if VEC_WIDTH >= 512
  else return _mm512_mask_blend_epi8(_mm512_movepi8_mask(select), no, yes);
#endif
}

template <bool Inverse, unsigned Count, unsigned Row, typename Raw>
VECOPS_ALWAYS_INLINE Raw x86_aes_substitute_nibbles(Raw state) {
  if constexpr (Count == 1) {
    const auto table = x86_aes_broadcast_block<Raw>(
        aes_sboxes[Inverse].data() + 16 * Row);
    // PSHUFB already ignores bits 4..6; clear bit 7 to avoid zeroing.
    return x86_aes_shuffle(table, x86_bit_and_raw(
        state, x86_bit_set1_lane<uint8_t, Raw>(0x7f)));
  } else {
    const auto lower = x86_aes_substitute_nibbles<Inverse, Count / 2, Row>(state);
    const auto upper =
        x86_aes_substitute_nibbles<Inverse, Count / 2, Row + Count / 2>(state);
    constexpr int shift = 3 - (std::bit_width(Count) - 2);
    if constexpr (shift == 0) return x86_aes_select_high_bit(state, upper, lower);
    else return x86_aes_select_high_bit(
        x86_bit_shift_left_immediate_raw<shift, uint16_t>(state), upper, lower);
  }
}

#if defined(HAS_GFNI)
// GFNI reads matrix row 0 from the highest byte of each 64-bit lane.
template <uint8_t FirstRow>
consteval int64_t x86_aes_affine_matrix() {
  uint64_t matrix = 0;
  for (unsigned row = 0; row < 8; ++row)
    matrix = (matrix << 8) | std::rotl(FirstRow, static_cast<int>(row));
  return vecops::bitcast<int64_t>(matrix);
}

template <int Constant, bool Invert, uint8_t FirstRow, typename Raw>
VECOPS_ALWAYS_INLINE Raw x86_aes_affine(Raw state) {
  constexpr int64_t matrix = x86_aes_affine_matrix<FirstRow>();
  if constexpr (sizeof(Raw) == 16) {
    if constexpr (Invert)
      return _mm_gf2p8affineinv_epi64_epi8(state, _mm_set1_epi64x(matrix), Constant);
    else return _mm_gf2p8affine_epi64_epi8(state, _mm_set1_epi64x(matrix), Constant);
  }
#if VEC_WIDTH >= 256
  else if constexpr (sizeof(Raw) == 32) {
    if constexpr (Invert)
      return _mm256_gf2p8affineinv_epi64_epi8(
          state, _mm256_set1_epi64x(matrix), Constant);
    else return _mm256_gf2p8affine_epi64_epi8(
        state, _mm256_set1_epi64x(matrix), Constant);
  }
#endif
#if VEC_WIDTH >= 512
  else {
    if constexpr (Invert)
      return _mm512_gf2p8affineinv_epi64_epi8(
          state, _mm512_set1_epi64(matrix), Constant);
    else return _mm512_gf2p8affine_epi64_epi8(
        state, _mm512_set1_epi64(matrix), Constant);
  }
#endif
}
#endif

template <bool Inverse, typename Raw>
VECOPS_ALWAYS_INLINE Raw x86_aes_substitute(Raw state) {
#if defined(HAS_GFNI)
  if constexpr (Inverse) {
    // Invert the FIPS 197 affine map, then invert in GF(2^8).
    return x86_aes_affine<0, true, 0x01>(
        x86_aes_affine<0x05, false, 0xa4>(state));
  } else {
    return x86_aes_affine<0x63, true, 0xf1>(state);
  }
#else
#if VEC_WIDTH >= 512 && defined(HAS_AVX512VBMI)
  if constexpr (sizeof(Raw) == 64) {
    const auto table = aes_sboxes[Inverse].data();
    const auto lower = _mm512_permutex2var_epi8(
        _mm512_load_si512(table), state, _mm512_load_si512(table + 64));
    const auto upper = _mm512_permutex2var_epi8(
        _mm512_load_si512(table + 128), state, _mm512_load_si512(table + 192));
    return x86_aes_select_high_bit(state, upper, lower);
  } else
#endif
  return x86_aes_substitute_nibbles<Inverse, 16, 0>(state);
#endif
}

template <typename Raw>
VECOPS_ALWAYS_INLINE Raw x86_aes_xtime(Raw bytes) {
#if defined(HAS_GFNI)
  const auto two = x86_bit_set1_lane<uint8_t, Raw>(2);
  if constexpr (sizeof(Raw) == 16) return _mm_gf2p8mul_epi8(bytes, two);
#if VEC_WIDTH >= 256
  else if constexpr (sizeof(Raw) == 32) return _mm256_gf2p8mul_epi8(bytes, two);
#endif
#if VEC_WIDTH >= 512
  else return _mm512_gf2p8mul_epi8(bytes, two);
#endif
#else
  const auto reduction = x86_bit_set1_lane<uint8_t, Raw>(0x1b);
  const auto reduce = x86_aes_select_high_bit(bytes, reduction, x86_bit_zero_raw<Raw>());
  if constexpr (sizeof(Raw) == 16)
    return _mm_xor_si128(_mm_add_epi8(bytes, bytes), reduce);
#if VEC_WIDTH >= 256
  else if constexpr (sizeof(Raw) == 32)
    return _mm256_xor_si256(_mm256_add_epi8(bytes, bytes), reduce);
#endif
#if VEC_WIDTH >= 512
  else return _mm512_xor_si512(_mm512_add_epi8(bytes, bytes), reduce);
#endif
#endif
}

template <unsigned Offset>
alignas(16) inline constexpr auto x86_aes_column_rotate_indices = [] {
  std::array<uint8_t, 16> indices{};
  for (unsigned byte = 0; byte < indices.size(); ++byte)
    indices[byte] = static_cast<uint8_t>((byte & ~3u) | ((byte + Offset) & 3u));
  return indices;
}();

template <unsigned Offset, typename Raw>
VECOPS_ALWAYS_INLINE Raw x86_aes_rotate_column(Raw state) {
  return x86_aes_shuffle(state, x86_aes_broadcast_block<Raw>(
      x86_aes_column_rotate_indices<Offset>.data()));
}

template <bool Inverse, typename Raw>
VECOPS_ALWAYS_INLINE Raw x86_aes_columns_software(Raw state) {
  if constexpr (Inverse) {
    const auto diff = x86_bit_xor_raw(state, x86_aes_rotate_column<2>(state));
    state = x86_bit_xor_raw(state, x86_aes_xtime(x86_aes_xtime(diff)));
  }
  const auto next = x86_aes_rotate_column<1>(state);
  const auto diff = x86_bit_xor_raw(state, next);
  return x86_bit_xor_raw(next, x86_bit_xor_raw(
      x86_aes_rotate_column<2>(diff), x86_aes_xtime(diff)));
}

template <bool Inverse, bool Last, typename Raw>
VECOPS_ALWAYS_INLINE Raw x86_aes_round_software(Raw state, Raw key) {
  const auto indices = x86_aes_broadcast_block<Raw>(aes_rows<Inverse>.data());
  auto result = x86_aes_substitute<Inverse>(x86_aes_shuffle(state, indices));
  if constexpr (!Last) result = x86_aes_columns_software<Inverse>(result);
  return x86_bit_xor_raw(result, key);
}

#if defined(HAS_AES_NI)
template <>
struct AesKeyAssist<X86Backend> {
  template <bool Rotate>
  static VECOPS_ALWAYS_INLINE uint32_t subword(uint32_t word) {
    const auto repeated = _mm_set1_epi32(vecops::bitcast<int32_t>(word));
    const auto assist = _mm_aeskeygenassist_si128(repeated, 0);
    return static_cast<uint32_t>(_mm_extract_epi32(assist, Rotate ? 1 : 0));
  }
};

template <bool Inverse, bool Last>
VECOPS_ALWAYS_INLINE __m128i x86_aes_round_128(__m128i state, __m128i key) {
  if constexpr (Inverse && Last) return _mm_aesdeclast_si128(state, key);
  else if constexpr (Inverse) return _mm_aesdec_si128(state, key);
  else if constexpr (Last) return _mm_aesenclast_si128(state, key);
  else return _mm_aesenc_si128(state, key);
}
#endif

#if defined(HAS_VAES)
template <bool Inverse, bool Last>
VECOPS_ALWAYS_INLINE __m256i x86_vaes_round_256(__m256i state, __m256i key) {
  if constexpr (Inverse && Last) return _mm256_aesdeclast_epi128(state, key);
  else if constexpr (Inverse) return _mm256_aesdec_epi128(state, key);
  else if constexpr (Last) return _mm256_aesenclast_epi128(state, key);
  else return _mm256_aesenc_epi128(state, key);
}
#endif

template <bool Inverse, bool Last, typename Raw>
VECOPS_ALWAYS_INLINE Raw x86_aes_round(Raw state, Raw key) {
#if defined(HAS_VAES) && VEC_WIDTH >= 512
  if constexpr (sizeof(Raw) == 64) {
    if constexpr (Inverse && Last) return _mm512_aesdeclast_epi128(state, key);
    else if constexpr (Inverse) return _mm512_aesdec_epi128(state, key);
    else if constexpr (Last) return _mm512_aesenclast_epi128(state, key);
    else return _mm512_aesenc_epi128(state, key);
  } else
#endif
#if defined(HAS_VAES) && VEC_WIDTH >= 256
  if constexpr (sizeof(Raw) == 32) {
    return x86_vaes_round_256<Inverse, Last>(state, key);
  } else
#endif
#if defined(HAS_AES_NI)
  if constexpr (sizeof(Raw) == 16) {
    return x86_aes_round_128<Inverse, Last>(state, key);
  }
#if VEC_WIDTH >= 256
  else if constexpr (sizeof(Raw) == 32) {
    const auto low = x86_aes_round_128<Inverse, Last>(
        _mm256_castsi256_si128(state), _mm256_castsi256_si128(key));
    const auto high = x86_aes_round_128<Inverse, Last>(
        _mm256_extracti128_si256(state, 1), _mm256_extracti128_si256(key, 1));
    return _mm256_inserti128_si256(_mm256_castsi128_si256(low), high, 1);
  }
#endif
#if VEC_WIDTH >= 512
  else {
    const auto low = x86_aes_round<Inverse, Last>(
        _mm512_castsi512_si256(state), _mm512_castsi512_si256(key));
    const auto high = x86_aes_round<Inverse, Last>(
        _mm512_extracti64x4_epi64(state, 1), _mm512_extracti64x4_epi64(key, 1));
    return _mm512_inserti64x4(_mm512_castsi256_si512(low), high, 1);
  }
#endif
#elif defined(HAS_VAES)
  // VAES without AES-NI has a VEX.256 form. Its upper block is independent
  // and discarded, so this also handles a single block without a shuffle.
  {
    static_assert(sizeof(Raw) == 16);
    return _mm256_castsi256_si128(x86_vaes_round_256<Inverse, Last>(
        _mm256_castsi128_si256(state), _mm256_castsi128_si256(key)));
  }
#else
  return x86_aes_round_software<Inverse, Last>(state, key);
#endif
}

#if !defined(HAS_AES_NI) && (defined(HAS_VAES) || defined(HAS_GFNI))
template <>
struct AesKeyAssist<X86Backend> {
  template <bool Rotate>
  static VECOPS_ALWAYS_INLINE uint32_t subword(uint32_t word) {
    const auto repeated = _mm_set1_epi32(vecops::bitcast<int32_t>(word));
#if defined(HAS_VAES)
    const auto substituted = x86_aes_round<false, true>(repeated, _mm_setzero_si128());
#else
    const auto substituted = x86_aes_affine<0x63, true, 0xf1>(repeated);
#endif
    const auto result = static_cast<uint32_t>(_mm_cvtsi128_si32(substituted));
    if constexpr (Rotate) return std::rotr(result, 8);
    else return result;
  }
};
#endif

template <bool Inverse, typename Raw>
VECOPS_ALWAYS_INLINE Raw x86_aes_columns(Raw state) {
#if defined(HAS_AES_NI)
  if constexpr (sizeof(Raw) == 16 && Inverse) return _mm_aesimc_si128(state);
  else if constexpr (sizeof(Raw) == 16) {
    const auto zero = _mm_setzero_si128();
    return _mm_aesenc_si128(_mm_aesdeclast_si128(state, zero), zero);
  } else
#if !defined(HAS_VAES) && VEC_WIDTH >= 256
  if constexpr (sizeof(Raw) == 32 && Inverse) {
    const auto lo = _mm_aesimc_si128(_mm256_castsi256_si128(state));
    const auto hi = _mm_aesimc_si128(_mm256_extracti128_si256(state, 1));
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
  } else
#endif
#endif
#if defined(HAS_VAES)
  {
    const auto zero = x86_bit_zero_raw<Raw>();
    return x86_aes_round<Inverse, false>(
        x86_aes_round<!Inverse, true>(state, zero), zero);
  }
#else
  return x86_aes_columns_software<Inverse>(state);
#endif
}

template <bool Inverse, bool Last, bool BeforeKey, bool Shared>
struct NativeWordImpl<X86Backend, aes::RoundOp<Inverse, Last, BeforeKey, Shared>> {
  template <nint_t Index, aes::BlockTag Tag>
  static VECOPS_ALWAYS_INLINE NativeWordVec<Tag> call(
      aes::RoundOp<Inverse, Last, BeforeKey, Shared>, Tag, NativeWordVec<Tag> state,
      NativeWordVec<Tag> key) {
    if constexpr (BeforeKey) {
      return {x86_aes_round<Inverse, Last>(x86_bit_xor_raw(state.value, key.value),
          x86_bit_zero_raw<decltype(state.value)>())};
    } else return {x86_aes_round<Inverse, Last>(state.value, key.value)};
  }
};

template <bool Inverse>
struct NativeWordImpl<X86Backend, aes::ColumnsOp<Inverse>> {
  template <nint_t Index, aes::BlockTag Tag>
  static VECOPS_ALWAYS_INLINE NativeWordVec<Tag> call(
      aes::ColumnsOp<Inverse>, Tag, NativeWordVec<Tag> state) {
    return {x86_aes_columns<Inverse>(state.value)};
  }
};

} // namespace vecops::vec::details

#endif // VECOPS_VEC_DETAILS_X86_AES_H
