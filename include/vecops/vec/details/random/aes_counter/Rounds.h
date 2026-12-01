// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#ifndef VECOPS_VEC_DETAILS_RANDOM_AES_COUNTER_ROUNDS_H
#define VECOPS_VEC_DETAILS_RANDOM_AES_COUNTER_ROUNDS_H

#include <cstddef>
#include <utility>

#include "vecops/vec/AES.h"
#include "vecops/vec/Bit.h"

namespace vecops::vec::details::random {

template <vec::aes::BlockTag Tag, typename KeyAt, std::size_t... Round>
VECOPS_ALWAYS_INLINE vec::Vec<Tag> aes_counter_rounds(
    Tag tag, vec::Vec<Tag> counter, const KeyAt& key_at,
    std::index_sequence<Round...>) {
  auto state = vec::bit_xor(tag, counter, key_at(0));
  ((state = vec::aes::enc_round(tag, state, key_at(Round + 1))), ...);
  return vec::aes::enc_last(tag, state, key_at(sizeof...(Round) + 1));
}

} // namespace vecops::vec::details::random

#endif // VECOPS_VEC_DETAILS_RANDOM_AES_COUNTER_ROUNDS_H
