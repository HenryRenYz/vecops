// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#ifndef VECOPS_VEC_DETAILS_RANDOM_THREEFRY_ROUNDS_H
#define VECOPS_VEC_DETAILS_RANDOM_THREEFRY_ROUNDS_H

#include "vecops/vec/details/random/CounterWords.h"
#include "vecops/vec/details/random/threefry/Constants.h"
#include "vecops/vec/Arithmetic.h"
#include "vecops/vec/Bit.h"

namespace vecops::vec::details::random {

template <nint_t Rotate, CounterTag Tag>
VECOPS_ALWAYS_INLINE void threefry_mix(
    Tag tag, vec::Vec<Tag>& sum, vec::Vec<Tag>& rotated) {
  sum = vec::add(tag, sum, rotated);
  rotated = vec::bit_xor(tag, vec::rotl(tag, rotated, meta::Const<Rotate>{}), sum);
}

template <unsigned Group, CounterTag Tag>
VECOPS_ALWAYS_INLINE void threefry2_group(
    Tag tag, vec::Vec<Tag>& x0, vec::Vec<Tag>& x1,
    vec::Vec<Tag> k0, vec::Vec<Tag> k1, vec::Vec<Tag> k2) {
  constexpr auto rotate = threefry2_rotation<wide_counter_word_v<Tag>>;
  constexpr unsigned first = (Group % 2) * 4;
  threefry_mix<rotate[first]>(tag, x0, x1);
  threefry_mix<rotate[first + 1]>(tag, x0, x1);
  threefry_mix<rotate[first + 2]>(tag, x0, x1);
  threefry_mix<rotate[first + 3]>(tag, x0, x1);
  x0 = vec::add(tag, x0, k1);
  x1 = vec::add(tag, x1, vec::add(tag, k2, vec::fill(tag, Group + 1)));
  if constexpr (Group + 1 < 5)
    threefry2_group<Group + 1>(tag, x0, x1, k1, k2, k0);
}

template <unsigned Step, CounterTag Tag>
VECOPS_ALWAYS_INLINE void threefry4_step(
    Tag tag, vec::Vec<Tag>& x0, vec::Vec<Tag>& x1,
    vec::Vec<Tag>& x2, vec::Vec<Tag>& x3) {
  constexpr auto rotate = threefry4_rotation<wide_counter_word_v<Tag>>;
  if constexpr (Step % 2 == 0) {
    threefry_mix<rotate[2 * Step]>(tag, x0, x1);
    threefry_mix<rotate[2 * Step + 1]>(tag, x2, x3);
  } else {
    threefry_mix<rotate[2 * Step]>(tag, x0, x3);
    threefry_mix<rotate[2 * Step + 1]>(tag, x2, x1);
  }
}

template <unsigned Group, CounterTag Tag>
VECOPS_ALWAYS_INLINE void threefry4_group(
    Tag tag, vec::Vec<Tag>& x0, vec::Vec<Tag>& x1,
    vec::Vec<Tag>& x2, vec::Vec<Tag>& x3, vec::Vec<Tag> k0,
    vec::Vec<Tag> k1, vec::Vec<Tag> k2, vec::Vec<Tag> k3, vec::Vec<Tag> k4) {
  constexpr unsigned first = (Group % 2) * 4;
  threefry4_step<first>(tag, x0, x1, x2, x3);
  threefry4_step<first + 1>(tag, x0, x1, x2, x3);
  threefry4_step<first + 2>(tag, x0, x1, x2, x3);
  threefry4_step<first + 3>(tag, x0, x1, x2, x3);
  x0 = vec::add(tag, x0, k1);
  x1 = vec::add(tag, x1, k2);
  x2 = vec::add(tag, x2, k3);
  x3 = vec::add(tag, x3, vec::add(tag, k4, vec::fill(tag, Group + 1)));
  if constexpr (Group + 1 < 5)
    threefry4_group<Group + 1>(tag, x0, x1, x2, x3, k1, k2, k3, k4, k0);
}

struct Threefry2 {
  template <CounterTag Tag>
  VECOPS_ALWAYS_INLINE void operator()(
      Tag tag, vec::Vec<Tag>& x0, vec::Vec<Tag>& x1,
      vec::Vec<Tag> k0, vec::Vec<Tag> k1) const {
    const auto parity = vec::fill(tag, static_cast<vec::ElementOf<Tag>>(
        threefry_parity<wide_counter_word_v<Tag>>));
    const auto k2 = vec::bit_xor(tag, parity, vec::bit_xor(tag, k0, k1));
    x0 = vec::add(tag, x0, k0);
    x1 = vec::add(tag, x1, k1);
    threefry2_group<0>(tag, x0, x1, k0, k1, k2);
  }
};

struct Threefry4 {
  template <CounterTag Tag>
  VECOPS_ALWAYS_INLINE void operator()(
      Tag tag, vec::Vec<Tag>& x0, vec::Vec<Tag>& x1,
      vec::Vec<Tag>& x2, vec::Vec<Tag>& x3, vec::Vec<Tag> k0,
      vec::Vec<Tag> k1, vec::Vec<Tag> k2, vec::Vec<Tag> k3) const {
    const auto parity = vec::fill(tag, static_cast<vec::ElementOf<Tag>>(
        threefry_parity<wide_counter_word_v<Tag>>));
    const auto k4 = vec::bit_xor(tag, parity, vec::bit_xor(
        tag, vec::bit_xor(tag, k0, k1), vec::bit_xor(tag, k2, k3)));
    x0 = vec::add(tag, x0, k0);
    x1 = vec::add(tag, x1, k1);
    x2 = vec::add(tag, x2, k2);
    x3 = vec::add(tag, x3, k3);
    threefry4_group<0>(tag, x0, x1, x2, x3, k0, k1, k2, k3, k4);
  }
};

} // namespace vecops::vec::details::random

#endif // VECOPS_VEC_DETAILS_RANDOM_THREEFRY_ROUNDS_H
