// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#ifndef VECOPS_VEC_DETAILS_X86_RANDOM_AESCOUNTER_H
#define VECOPS_VEC_DETAILS_X86_RANDOM_AESCOUNTER_H

#include <array>
#include <cstddef>
#include <utility>

#include "vecops/vec/AES.h"
#include "vecops/vec/Bit.h"

namespace vecops::vec::details::random {

using AesBlockTag = vec::FixedTag<uint8_t, 16>;
using AesBlockVec = vec::Vec<AesBlockTag>;

template <std::size_t Block, vec::aes::BlockTag Tag>
VECOPS_ALWAYS_INLINE AesBlockVec aes_counter_block(Tag tag, vec::Vec<Tag> input) {
  constexpr auto blocks = vec::size(Tag{}) / 16;
  if constexpr (blocks == 1) return input;
  else if constexpr (Block < blocks / 2)
    return aes_counter_block<Block>(vec::Half<Tag>{}, vec::lower(tag, input));
  else return aes_counter_block<Block - blocks / 2>(
      vec::Half<Tag>{}, vec::upper(tag, input));
}

template <std::size_t Block, vec::aes::BlockTag Tag, std::size_t Count>
VECOPS_ALWAYS_INLINE vec::Vec<Tag> aes_counter_join(
    Tag tag, const std::array<AesBlockVec, Count>& blocks) {
  if constexpr (vec::size(Tag{}) == 16) return blocks[Block];
  else return vec::concat(tag,
      aes_counter_join<Block>(vec::Half<Tag>{}, blocks),
      aes_counter_join<Block + vec::size(Tag{}) / 32>(vec::Half<Tag>{}, blocks));
}

template <vec::aes::BlockTag Tag, std::size_t Count, std::size_t... Block>
VECOPS_ALWAYS_INLINE void aes_counter_block_round(
    Tag tag, std::array<AesBlockVec, Count>& states, vec::Vec<Tag> key,
    std::index_sequence<Block...>) {
  constexpr AesBlockTag block_tag{};
  ((states[Block] = vec::aes::enc_round(
        block_tag, states[Block], aes_counter_block<Block>(tag, key))), ...);
}

template <vec::aes::BlockTag Tag, typename KeyAt, std::size_t... Round,
          std::size_t... Block>
VECOPS_ALWAYS_INLINE vec::Vec<Tag> aes_counter_aesni(
    Tag tag, vec::Vec<Tag> counter, const KeyAt& key_at,
    std::index_sequence<Round...>, std::index_sequence<Block...>) {
  // AES-NI operates on XMM registers. Keep each block there throughout the
  // chain, joining them only once after the final round.
  constexpr AesBlockTag block_tag{};
  counter = vec::bit_xor(tag, counter, key_at(0));
  std::array states{aes_counter_block<Block>(tag, counter)...};

  (aes_counter_block_round(tag, states, key_at(Round + 1),
                           std::index_sequence<Block...>{}), ...);
  const auto final_key = key_at(sizeof...(Round) + 1);
  ((states[Block] = vec::aes::enc_last(
        block_tag, states[Block], aes_counter_block<Block>(tag, final_key))), ...);
  return aes_counter_join<0>(tag, states);
}

} // namespace vecops::vec::details::random

#endif // VECOPS_VEC_DETAILS_X86_RANDOM_AESCOUNTER_H
