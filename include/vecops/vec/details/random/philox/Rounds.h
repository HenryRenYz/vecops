// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#ifndef VECOPS_VEC_DETAILS_RANDOM_PHILOX_ROUNDS_H
#define VECOPS_VEC_DETAILS_RANDOM_PHILOX_ROUNDS_H

#include "vecops/vec/details/random/CounterWords.h"
#include "vecops/vec/details/random/philox/Constants.h"
#include "vecops/vec/Arithmetic.h"
#include "vecops/vec/Bit.h"

namespace vecops::vec::details::random {

template <unsigned Round, unsigned Word, CounterTag Tag>
VECOPS_ALWAYS_INLINE vec::Vec<Tag> philox_round_key(Tag tag, vec::Vec<Tag> key) {
  if constexpr (Round == 0) return key;
  else return vec::add(tag, key, vec::fill(tag, static_cast<vec::ElementOf<Tag>>(
      Round * philox_key_steps<wide_counter_word_v<Tag>>[Word])));
}

template <unsigned Round, CounterTag Tag>
VECOPS_ALWAYS_INLINE void philox2_rounds(
    Tag tag, vec::Vec<Tag>& x0, vec::Vec<Tag>& x1,
    vec::Vec<Tag> key, vec::Vec<Tag> multiplier) {
  vec::Vec<Tag> low, high;
  vec::mul_lohi(tag, multiplier, x0, low, high);
  x0 = vec::bit_xor(tag, high, vec::bit_xor(tag, x1, philox_round_key<Round, 0>(tag, key)));
  x1 = low;
  if constexpr (Round + 1 < 10)
    philox2_rounds<Round + 1>(tag, x0, x1, key, multiplier);
}

template <unsigned Round, CounterTag Tag>
VECOPS_ALWAYS_INLINE void philox4_rounds(
    Tag tag, vec::Vec<Tag>& x0, vec::Vec<Tag>& x1,
    vec::Vec<Tag>& x2, vec::Vec<Tag>& x3, vec::Vec<Tag> key0,
    vec::Vec<Tag> key1, vec::Vec<Tag> multiplier0, vec::Vec<Tag> multiplier1) {
  vec::Vec<Tag> low0, high0, low1, high1;
  vec::mul_lohi(tag, multiplier0, x0, low0, high0);
  vec::mul_lohi(tag, multiplier1, x2, low1, high1);
  x0 = vec::bit_xor(tag, high1, vec::bit_xor(tag, x1, philox_round_key<Round, 0>(tag, key0)));
  x2 = vec::bit_xor(tag, high0, vec::bit_xor(tag, x3, philox_round_key<Round, 1>(tag, key1)));
  x1 = low1;
  x3 = low0;
  if constexpr (Round + 1 < 10)
    philox4_rounds<Round + 1>(tag, x0, x1, x2, x3, key0, key1, multiplier0, multiplier1);
}

struct Philox2 {
  template <CounterTag Tag>
  VECOPS_ALWAYS_INLINE void operator()(
      Tag tag, vec::Vec<Tag>& x0, vec::Vec<Tag>& x1, vec::Vec<Tag> key) const {
    const auto multiplier = vec::fill(tag, static_cast<vec::ElementOf<Tag>>(
        philox2_multiplier<wide_counter_word_v<Tag>>));
    philox2_rounds<0>(tag, x0, x1, key, multiplier);
  }
};

struct Philox4 {
  template <CounterTag Tag>
  VECOPS_ALWAYS_INLINE void operator()(
      Tag tag, vec::Vec<Tag>& x0, vec::Vec<Tag>& x1,
      vec::Vec<Tag>& x2, vec::Vec<Tag>& x3, vec::Vec<Tag> key0, vec::Vec<Tag> key1) const {
    using T = vec::ElementOf<Tag>;
    constexpr auto multiplier = philox4_multipliers<wide_counter_word_v<Tag>>;
    philox4_rounds<0>(tag, x0, x1, x2, x3, key0, key1,
        vec::fill(tag, static_cast<T>(multiplier[0])),
        vec::fill(tag, static_cast<T>(multiplier[1])));
  }
};

} // namespace vecops::vec::details::random

#endif // VECOPS_VEC_DETAILS_RANDOM_PHILOX_ROUNDS_H
