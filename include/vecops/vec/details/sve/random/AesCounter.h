// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#ifndef VECOPS_VEC_DETAILS_SVE_RANDOM_AESCOUNTER_H
#define VECOPS_VEC_DETAILS_SVE_RANDOM_AESCOUNTER_H

#include "vecops/vec/details/random/aes_counter/Rounds.h"

namespace vecops::vec::details::random {

template <bool Shared, vec::aes::BlockTag Tag>
consteval bool aes_counter_has_pre_round_key() {
#if defined(HAS_SVE2_AES)
  return true;
#else
#if defined(HAS_SVE_AES2)
  if constexpr (Shared && (vec::num_words(Tag{}) == 2 || vec::num_words(Tag{}) == 4))
    return true;
#endif
#if defined(HAS_AES) && defined(__ARM_NEON_SVE_BRIDGE)
  if constexpr (!vec::is_runtime_size_v<Tag>) return vec::size(Tag{}) == 16;
#endif
  return false;
#endif
}

template <bool Shared, vec::aes::BlockTag Tag, typename RoundOp>
VECOPS_ALWAYS_INLINE vec::Vec<Tag> aes_counter_apply(
    Tag tag, RoundOp operation, vec::Vec<Tag> state, vec::Vec<Tag> key) {
  if constexpr (Shared)
    return operation(tag, state, key, vec::aes::before_key, vec::aes::shared_key);
  else
    return operation(tag, state, key, vec::aes::before_key);
}

template <bool Shared, vec::aes::BlockTag Tag, typename KeyAt, std::size_t... Round>
VECOPS_ALWAYS_INLINE vec::Vec<Tag> aes_counter_sve(
    Tag tag, vec::Vec<Tag> counter, const KeyAt& key_at,
    std::index_sequence<Round...>) {
  if constexpr (aes_counter_has_pre_round_key<Shared, Tag>()) {
    // AESE fuses the previous AddRoundKey into the next encryption round.
    auto state = counter;
    ((state = aes_counter_apply<Shared>(tag, vec::aes::enc_round, state, key_at(Round))), ...);
    state = aes_counter_apply<Shared>(tag, vec::aes::enc_last, state, key_at(sizeof...(Round)));
    return vec::bit_xor(tag, state, key_at(sizeof...(Round) + 1));
  } else {
    return aes_counter_rounds(tag, counter, key_at, std::index_sequence<Round...>{});
  }
}

} // namespace vecops::vec::details::random

#endif // VECOPS_VEC_DETAILS_SVE_RANDOM_AESCOUNTER_H
