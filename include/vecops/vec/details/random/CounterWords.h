// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#ifndef VECOPS_VEC_DETAILS_RANDOM_COUNTERWORDS_H
#define VECOPS_VEC_DETAILS_RANDOM_COUNTERWORDS_H

#include <cstddef>
#include <utility>

#include "vecops/vec/Basic.h"
#include "vecops/vec/details/random/Tags.h"

namespace vecops::vec::details::random {

template <CounterTag Tag>
inline constexpr bool wide_counter_word_v = sizeof(vec::ElementOf<Tag>) == 8;

// Keep an entire chain in one SIMD word before touching the next one. This
// avoids keeping the state and key words of every physical register live.
template <nint_t Index, CounterTag Tag, typename Op, typename... Keys>
VECOPS_ALWAYS_INLINE void map_counter2_word(
    Tag tag, Op op, vec::Vec<Tag>& x0, vec::Vec<Tag>& x1, const Keys&... keys) {
  auto a = vec::get_word<Index>(tag, x0);
  auto b = vec::get_word<Index>(tag, x1);
  op(vec::VecToTag<decltype(a)>{}, a, b, vec::get_word<Index>(tag, keys)...);
  x0 = vec::set_word<Index>(tag, x0, a);
  x1 = vec::set_word<Index>(tag, x1, b);
}

template <CounterTag Tag, typename Op, std::size_t... Index, typename... Keys>
VECOPS_ALWAYS_INLINE void map_counter2(
    Tag tag, Op op, vec::Vec<Tag>& x0, vec::Vec<Tag>& x1,
    std::index_sequence<Index...>, const Keys&... keys) {
  if constexpr (sizeof...(Index) == 1) {
    auto a = x0;
    auto b = x1;
    op(tag, a, b, keys...);
    x0 = a;
    x1 = b;
  } else (map_counter2_word<Index>(tag, op, x0, x1, keys...), ...);
}

template <nint_t Index, CounterTag Tag, typename Op, typename... Keys>
VECOPS_ALWAYS_INLINE void map_counter4_word(
    Tag tag, Op op, vec::Vec<Tag>& x0, vec::Vec<Tag>& x1,
    vec::Vec<Tag>& x2, vec::Vec<Tag>& x3, const Keys&... keys) {
  auto a = vec::get_word<Index>(tag, x0);
  auto b = vec::get_word<Index>(tag, x1);
  auto c = vec::get_word<Index>(tag, x2);
  auto d = vec::get_word<Index>(tag, x3);
  op(vec::VecToTag<decltype(a)>{}, a, b, c, d, vec::get_word<Index>(tag, keys)...);
  x0 = vec::set_word<Index>(tag, x0, a);
  x1 = vec::set_word<Index>(tag, x1, b);
  x2 = vec::set_word<Index>(tag, x2, c);
  x3 = vec::set_word<Index>(tag, x3, d);
}

template <CounterTag Tag, typename Op, std::size_t... Index, typename... Keys>
VECOPS_ALWAYS_INLINE void map_counter4(
    Tag tag, Op op, vec::Vec<Tag>& x0, vec::Vec<Tag>& x1,
    vec::Vec<Tag>& x2, vec::Vec<Tag>& x3, std::index_sequence<Index...>, const Keys&... keys) {
  if constexpr (sizeof...(Index) == 1) {
    auto a = x0;
    auto b = x1;
    auto c = x2;
    auto d = x3;
    op(tag, a, b, c, d, keys...);
    x0 = a;
    x1 = b;
    x2 = c;
    x3 = d;
  } else (map_counter4_word<Index>(tag, op, x0, x1, x2, x3, keys...), ...);
}

} // namespace vecops::vec::details::random

#endif // VECOPS_VEC_DETAILS_RANDOM_COUNTERWORDS_H
