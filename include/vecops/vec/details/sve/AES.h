// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#ifndef VECOPS_VEC_DETAILS_SVE_AES_H
#define VECOPS_VEC_DETAILS_SVE_AES_H

/** @file AES.h
 * @brief SVE2 AES hardware rounds and base-SVE register-table fallback.
 */

#include "vecops/vec/Basic.h"

#if defined(HAS_AES)
#include <arm_neon.h>
#endif

#if defined(HAS_AES) && defined(__ARM_NEON_SVE_BRIDGE) && !defined(HAS_SVE2_AES)
#include <arm_neon_sve_bridge.h>
#endif

namespace vecops::vec::details {

#if defined(HAS_AES)
template <>
struct AesKeyAssist<SVEBackend> {
  template <bool Rotate>
  static VECOPS_ALWAYS_INLINE uint32_t subword(uint32_t word) {
    // Identical columns make the ShiftRows in AESE an identity.
    const auto repeated = vreinterpretq_u8_u32(vdupq_n_u32(word));
    const auto substituted = vaeseq_u8(repeated, vdupq_n_u8(0));
    const auto result = vgetq_lane_u32(vreinterpretq_u32_u8(substituted), 0);
    if constexpr (Rotate) return std::rotr(result, 8);
    else return result;
  }
};
#endif

#if defined(HAS_SVE_AES2)
template <bool Inverse, bool Last, aes::BlockTag Tag>
  requires (num_words(Tag{}) == 2 || num_words(Tag{}) == 4)
struct NativeImpl<SVEBackend, aes::RoundOp<Inverse, Last, true, true>, Tag> {
  static VECOPS_ALWAYS_INLINE Vec<Tag> call(
      aes::RoundOp<Inverse, Last, true, true>, Tag tag, Vec<Tag> state, Vec<Tag> key) {
    // The caller supplies the same key in every 16-byte block. Every
    // 512-bit group therefore selects lane 0 of the first key vector.
    const auto block = [&]<nint_t Index>(std::integral_constant<nint_t, Index>) VECOPS_INLINE_LAMBDA {
      return sve_basic_raw_word(::vecops::vec::get_word<Index>(tag, state));
    };
    const auto round_key = sve_basic_raw_word(::vecops::vec::get_word<0>(tag, key));
    if constexpr (num_words(Tag{}) == 2) {
      const auto pair = svcreate2_u8(block(std::integral_constant<nint_t, 0>{}), block(std::integral_constant<nint_t, 1>{}));
      const auto result = [&]() VECOPS_INLINE_LAMBDA {
        if constexpr (Inverse && Last) return svaesd_lane_u8_x2(pair, round_key, 0);
        else if constexpr (Inverse) return svaesdimc_lane_u8_x2(pair, round_key, 0);
        else if constexpr (Last) return svaese_lane_u8_x2(pair, round_key, 0);
        else return svaesemc_lane_u8_x2(pair, round_key, 0);
      }();
      return ::vecops::vec::from_words(tag,
          sve_basic_wrap_word<Tag>(svget2_u8(result, 0)),
          sve_basic_wrap_word<Tag>(svget2_u8(result, 1)));
    } else {
      const auto group = svcreate4_u8(
          block(std::integral_constant<nint_t, 0>{}), block(std::integral_constant<nint_t, 1>{}), block(std::integral_constant<nint_t, 2>{}), block(std::integral_constant<nint_t, 3>{}));
      const auto result = [&]() VECOPS_INLINE_LAMBDA {
        if constexpr (Inverse && Last) return svaesd_lane_u8_x4(group, round_key, 0);
        else if constexpr (Inverse) return svaesdimc_lane_u8_x4(group, round_key, 0);
        else if constexpr (Last) return svaese_lane_u8_x4(group, round_key, 0);
        else return svaesemc_lane_u8_x4(group, round_key, 0);
      }();
      return ::vecops::vec::from_words(tag,
          sve_basic_wrap_word<Tag>(svget4_u8(result, 0)),
          sve_basic_wrap_word<Tag>(svget4_u8(result, 1)),
          sve_basic_wrap_word<Tag>(svget4_u8(result, 2)),
          sve_basic_wrap_word<Tag>(svget4_u8(result, 3)));
    }
  }
};
#endif

#if defined(HAS_AES) && defined(__ARM_NEON_SVE_BRIDGE) && !defined(HAS_SVE2_AES)
template <class Tag>
inline constexpr bool sve_aes_single_block = [] {
  if constexpr (!is_runtime_size_v<Tag>) return size(Tag{}) == 16;
  else return false;
}();

template <bool Inverse>
VECOPS_ALWAYS_INLINE uint8x16_t sve_neon_aes_columns(uint8x16_t state) {
  if constexpr (Inverse) return vaesimcq_u8(state);
  else return vaesmcq_u8(state);
}

template <bool Inverse, bool Last, bool BeforeKey>
VECOPS_ALWAYS_INLINE svuint8_t sve_neon_aes_round(
    svuint8_t state, svuint8_t key) {
  const auto block = svget_neonq_u8(state);
  const auto key_block = svget_neonq_u8(key);
  const auto input_key = BeforeKey ? key_block : vdupq_n_u8(0);
  auto result = Inverse ? vaesdq_u8(block, input_key) : vaeseq_u8(block, input_key);
  if constexpr (!Last) result = sve_neon_aes_columns<Inverse>(result);
  if constexpr (!BeforeKey) result = veorq_u8(result, key_block);
  // The tag makes all bytes above the low block inactive.
  return svset_neonq_u8(state, result);
}
#endif

#if !defined(HAS_SVE2_AES)

template <std::size_t Offset, std::size_t Bytes>
VECOPS_ALWAYS_INLINE svuint8_t sve_aes_substitute_fixed(
    const uint8_t* table, svuint8_t state) {
  const auto pg = svptrue_b8();
  const auto active = Offset + Bytes <= 256
      ? pg : svwhilelt_b8(uint64_t{Offset}, uint64_t{256});
  auto index = svsub_n_u8_x(pg, state, static_cast<uint8_t>(Offset));
  auto lookup = svtbl_u8(svld1_u8(active, table + Offset), index);
  if constexpr (Offset + Bytes < 256) {
    lookup = svorr_u8_x(pg, lookup,
        sve_aes_substitute_fixed<Offset + Bytes, Bytes>(table, state));
  }
  return lookup;
}

template <bool Inverse>
VECOPS_ALWAYS_INLINE svuint8_t sve_aes_substitute(svuint8_t state) {
  const auto table = aes_sboxes[Inverse].data();
#if defined(HAS_FIXED_SVE_BITS)
  return sve_aes_substitute_fixed<0, FIXED_SVE_BITS / 8>(table, state);
#else
  const auto bytes = svcntb();
  const auto pg = svptrue_b8();
  auto result = svtbl_u8(svld1_u8(pg, table), state);
  // TBL returns zero when an index is outside a register. Each chunk
  // contributes only the bytes it contains. Predication zeroes the unused
  // positions of the last chunk, including indices wrapped by subtraction.
  for (uint64_t offset = bytes; offset < 256; offset += bytes) {
    const auto active = svwhilelt_b8(offset, uint64_t{256});
    const auto indices = svsub_n_u8_x(pg, state, static_cast<uint8_t>(offset));
    const auto chunk = svld1_u8(active, table + offset);
    result = svorr_u8_x(pg, result, svtbl_u8(chunk, indices));
  }
  return result;
#endif
}

template <bool Inverse>
VECOPS_ALWAYS_INLINE svuint8_t sve_aes_shift_rows(svuint8_t state) {
  const auto pg = svptrue_b8();
  const auto block_start = svand_n_u8_x(pg, svindex_u8(0, 1), 0xf0);
  const auto local = svld1rq_u8(pg, aes_rows<Inverse>.data());
  return svtbl_u8(state, svorr_u8_x(pg, block_start, local));
}

VECOPS_ALWAYS_INLINE svuint8_t sve_aes_xtime(svuint8_t state) {
  const auto pg = svptrue_b8();
  const auto high_bit = svcmplt_n_s8(pg, svreinterpret_s8_u8(state), 0);
  return sveor_n_u8_m(high_bit, svlsl_n_u8_x(pg, state, 1), 0x1b);
}

template <unsigned Offset>
VECOPS_ALWAYS_INLINE svuint8_t sve_aes_rotate_column(svuint8_t state) {
  const auto pg = svptrue_b32();
  const auto columns = svreinterpret_u32_u8(state);
  return svreinterpret_u8_u32(svorr_u32_x(pg,
      svlsr_n_u32_x(pg, columns, 8 * Offset),
      svlsl_n_u32_x(pg, columns, 32 - 8 * Offset)));
}

#endif

template <bool Inverse>
VECOPS_ALWAYS_INLINE svuint8_t sve_aes_columns(svuint8_t state) {
#if defined(HAS_SVE2_AES)
  if constexpr (Inverse) return svaesimc_u8(state);
  else return svaesmc_u8(state);
#else
  const auto pg = svptrue_b8();
  if constexpr (Inverse) {
    const auto diff = sveor_u8_x(pg, state, sve_aes_rotate_column<2>(state));
    state = sveor_u8_x(pg, state, sve_aes_xtime(sve_aes_xtime(diff)));
  }
  const auto next = sve_aes_rotate_column<1>(state);
  const auto diff = sveor_u8_x(pg, state, next);
  return sveor_u8_x(pg, next, sveor_u8_x(
      pg, sve_aes_rotate_column<2>(diff), sve_aes_xtime(diff)));
#endif
}

template <bool Inverse, bool Last, bool BeforeKey>
VECOPS_ALWAYS_INLINE svuint8_t sve_aes_round(svuint8_t state, svuint8_t key) {
#if defined(HAS_SVE2_AES)
  // Arm AESE/AESD add the key before the byte and row transforms. Use a
  // zero key there when the caller requests post-round key addition.
  const auto input_key = BeforeKey ? key : svdup_n_u8(0);
  auto result = Inverse ? svaesd_u8(state, input_key) : svaese_u8(state, input_key);
#else
  if constexpr (BeforeKey) state = sveor_u8_x(svptrue_b8(), state, key);
  auto result = sve_aes_substitute<Inverse>(sve_aes_shift_rows<Inverse>(state));
#endif
  if constexpr (!Last) result = sve_aes_columns<Inverse>(result);
  if constexpr (!BeforeKey) result = sveor_u8_x(svptrue_b8(), result, key);
  return result;
}

template <bool Inverse, bool Last, bool BeforeKey, bool Shared>
struct NativeWordImpl<SVEBackend, aes::RoundOp<Inverse, Last, BeforeKey, Shared>> {
  template <nint_t Index, typename Tag>
  static VECOPS_ALWAYS_INLINE NativeWordVec<Tag> call(
      aes::RoundOp<Inverse, Last, BeforeKey, Shared>, Tag, NativeWordVec<Tag> state,
      NativeWordVec<Tag> key) {
#if defined(HAS_AES) && defined(__ARM_NEON_SVE_BRIDGE) && !defined(HAS_SVE2_AES)
    if constexpr (sve_aes_single_block<Tag>)
      return sve_basic_wrap_word<Tag>(sve_neon_aes_round<Inverse, Last, BeforeKey>(
          sve_basic_raw_word(state), sve_basic_raw_word(key)));
    else
#endif
    return sve_basic_wrap_word<Tag>(sve_aes_round<Inverse, Last, BeforeKey>(
        sve_basic_raw_word(state), sve_basic_raw_word(key)));
  }
};

template <bool Inverse>
struct NativeWordImpl<SVEBackend, aes::ColumnsOp<Inverse>> {
  template <nint_t Index, typename Tag>
  static VECOPS_ALWAYS_INLINE NativeWordVec<Tag> call(
      aes::ColumnsOp<Inverse>, Tag, NativeWordVec<Tag> state) {
#if defined(HAS_AES) && defined(__ARM_NEON_SVE_BRIDGE) && !defined(HAS_SVE2_AES)
    if constexpr (sve_aes_single_block<Tag>) {
      const auto raw = sve_basic_raw_word(state);
      return sve_basic_wrap_word<Tag>(svset_neonq_u8(
          raw, sve_neon_aes_columns<Inverse>(svget_neonq_u8(raw))));
    } else
#endif
    return sve_basic_wrap_word<Tag>(
        sve_aes_columns<Inverse>(sve_basic_raw_word(state)));
  }
};

} // namespace vecops::vec::details

#endif // VECOPS_VEC_DETAILS_SVE_AES_H
