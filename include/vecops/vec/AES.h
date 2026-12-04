// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#ifndef VECOPS_VEC_AES_H
#define VECOPS_VEC_AES_H

/** @file AES.h
 * @brief AES round and column transforms on independent 128-bit blocks.
 */

#include <array>
#include <concepts>
#include <type_traits>

#include "vecops/vec/VecBase.h"
#include "vecops/vec/details/Broadcast.h"

namespace vecops::vec::aes {

/** Unsigned byte tags with an integral number of AES blocks. */
template <typename Tag>
concept BlockTag = VectorTag<Tag> && std::same_as<ElementOf<Tag>, uint8_t> &&
    []<VectorTag T>(T) consteval {
      if constexpr (is_fixed_tag_v<T>) {
#if defined(CPU_CAPABILITY_SVE) && !defined(HAS_FIXED_SVE_BITS)
        return fixed_lanes_v<T> == 16;
#else
        return fixed_lanes_v<T> % 16 == 0;
#endif
      } else if constexpr (scale_power_v<T> >= 0) {
        return true;
      } else {
#if defined(CPU_CAPABILITY_SVE) && !defined(HAS_FIXED_SVE_BITS)
        return false;
#else
        return size(T{}) >= 16;
#endif
      }
    }(std::remove_cvref_t<Tag>{});

/** Apply the key before the round transformation, as in Arm AESE/AESD. */
struct KeyBefore {};
inline constexpr KeyBefore before_key{};

/** A key vector containing the same 16-byte round key in every block. */
struct SharedKey {};
inline constexpr SharedKey shared_key{};

/** Each operation consumes complete, independent blocks of 16 consecutive
 * bytes in FIPS 197 column-major state order (byte 4*c+r is row r, column c).
 * Block k uses block k of the key. Use whole blocks for tails; these operations
 * have no individual byte mask. The first encryption key XOR, key expansion,
 * and round sequencing are performed by the caller.
 */
template <bool Inverse, bool Last, bool BeforeKey = false, bool Shared = false>
struct RoundOp {
  VECOPS_VEC_BROADCAST_BINARY(BlockTag)

  template <BlockTag Tag>
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(
      Tag tag, Vec<Tag> state, Vec<Tag> round_key) const;

  template <BlockTag Tag>
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(
      Tag tag, Vec<Tag> state, Vec<Tag> round_key, KeyBefore) const;

  /** Apply a pre-round key that is identical across the entire Tag. This
   * permits indexed multi-vector AES instructions without checking key bytes.
   */
  template <BlockTag Tag>
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(
      Tag tag, Vec<Tag> state, Vec<Tag> round_key, KeyBefore, SharedKey) const;

  template <TagInferableVector V>
    requires BlockTag<VecToTag<V>>
  VECOPS_ALWAYS_INLINE V operator()(V state, V round_key) const {
    return (*this)(VecToTag<V>{}, state, round_key);
  }

  template <TagInferableVector V>
    requires BlockTag<VecToTag<V>>
  VECOPS_ALWAYS_INLINE V operator()(V state, V round_key, KeyBefore order) const {
    return (*this)(VecToTag<V>{}, state, round_key, order);
  }
};

template <bool Inverse>
struct ColumnsOp {
  VECOPS_VEC_BROADCAST_UNARY(BlockTag)

  template <BlockTag Tag>
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(Tag tag, Vec<Tag> state) const;

  template <TagInferableVector V>
    requires BlockTag<VecToTag<V>>
  VECOPS_ALWAYS_INLINE V operator()(V state) const {
    return (*this)(VecToTag<V>{}, state);
  }
};

/** SubBytes, ShiftRows, MixColumns, then XOR with the round key. */
inline constexpr RoundOp<false, false> enc_round{};
/** SubBytes, ShiftRows, then XOR with the last round key. */
inline constexpr RoundOp<false, true> enc_last{};
/** InvShiftRows, InvSubBytes, InvMixColumns, then XOR with the round key.
 * In the equivalent inverse cipher, pass the encryption round key after
 * inv_mix_columns. Start decryption with the last encryption key XOR.
 */
inline constexpr RoundOp<true, false> dec_round{};
/** InvShiftRows, InvSubBytes, then XOR with the first encryption round key. */
inline constexpr RoundOp<true, true> dec_last{};
/** Applies the FIPS 197 MixColumns matrix to each block. */
inline constexpr ColumnsOp<false> mix_columns{};
/** Applies the FIPS 197 InvMixColumns matrix to each block. */
inline constexpr ColumnsOp<true> inv_mix_columns{};

/** Expand an AES-128, AES-192, or AES-256 key into FIPS 197 encryption
 * round keys in byte order, including the original AddRoundKey material.
 */
template <std::size_t KeyBytes>
  requires (KeyBytes == 16 || KeyBytes == 24 || KeyBytes == 32)
VECOPS_ALWAYS_INLINE auto expand_key(const std::array<uint8_t, KeyBytes>& key)
    -> std::array<std::array<uint8_t, 16>, KeyBytes / 4 + 7>;

} // namespace vecops::vec::aes

#include "vecops/vec/details/Dispatch.h"
#include "vecops/vec/details/AES.h"
#if defined(ARCH_X86_FAMILY) && !defined(CPU_CAPABILITY_GENERIC)
#include "vecops/vec/details/x86/AES.h"
#elif defined(CPU_CAPABILITY_SVE)
#include "vecops/vec/details/sve/AES.h"
#else
#include "vecops/vec/details/scalar/AES.h"
#endif

namespace vecops::vec::aes {

template <bool Inverse, bool Last, bool BeforeKey, bool Shared>
template <BlockTag Tag>
VECOPS_ALWAYS_INLINE Vec<Tag> RoundOp<Inverse, Last, BeforeKey, Shared>::operator()(
    Tag tag, Vec<Tag> state, Vec<Tag> round_key) const {
  return details::execute(*this, tag, state, round_key);
}

template <bool Inverse, bool Last, bool BeforeKey, bool Shared>
template <BlockTag Tag>
VECOPS_ALWAYS_INLINE Vec<Tag> RoundOp<Inverse, Last, BeforeKey, Shared>::operator()(
    Tag tag, Vec<Tag> state, Vec<Tag> round_key, KeyBefore) const {
  return details::execute(RoundOp<Inverse, Last, true>{}, tag, state, round_key);
}

template <bool Inverse, bool Last, bool BeforeKey, bool Shared>
template <BlockTag Tag>
VECOPS_ALWAYS_INLINE Vec<Tag> RoundOp<Inverse, Last, BeforeKey, Shared>::operator()(
    Tag tag, Vec<Tag> state, Vec<Tag> round_key, KeyBefore, SharedKey) const {
  return details::execute(RoundOp<Inverse, Last, true, true>{}, tag, state, round_key);
}

template <bool Inverse>
template <BlockTag Tag>
VECOPS_ALWAYS_INLINE Vec<Tag> ColumnsOp<Inverse>::operator()(
    Tag tag, Vec<Tag> state) const {
  return details::execute(*this, tag, state);
}

template <std::size_t KeyBytes>
  requires (KeyBytes == 16 || KeyBytes == 24 || KeyBytes == 32)
VECOPS_ALWAYS_INLINE auto expand_key(const std::array<uint8_t, KeyBytes>& key)
    -> std::array<std::array<uint8_t, 16>, KeyBytes / 4 + 7> {
  return details::aes_expand_key<details::CurrentBackend>(key);
}

} // namespace vecops::vec::aes

#endif // VECOPS_VEC_AES_H
