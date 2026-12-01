// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#ifndef VECOPS_VEC_DETAILS_RANDOM_H
#define VECOPS_VEC_DETAILS_RANDOM_H

#include <concepts>
#include <cstddef>

#include "vecops/vec/details/random/aes_counter/Rounds.h"
#include "vecops/vec/details/random/box_muller/BoxMuller.h"
#include "vecops/vec/details/random/inverse_cdf/InverseCdf.h"
#include "vecops/vec/details/random/philox/Rounds.h"
#include "vecops/vec/details/random/threefry/Rounds.h"
#include "vecops/vec/details/random/uniform/Uniform.h"

namespace vecops::vec::details::random {

template <typename Option>
inline constexpr bool is_aes_rounds_option_v = false;
template <std::size_t N>
inline constexpr bool is_aes_rounds_option_v<opt::random::Rounds<N>> = true;

template <typename Option>
inline constexpr std::size_t aes_round_count_v = 0;
template <std::size_t N>
inline constexpr std::size_t aes_round_count_v<opt::random::Rounds<N>> = N;

template <typename... Options>
consteval bool valid_aes_counter_options() {
  constexpr auto rounds = (std::size_t{} + ... + is_aes_rounds_option_v<Options>);
  constexpr auto shared = (std::size_t{} + ... + std::same_as<Options, aes::SharedKey>);
  constexpr auto count = (std::size_t{} + ... + aes_round_count_v<Options>);
  return rounds <= 1 && shared <= 1 && rounds + shared == sizeof...(Options) &&
      (rounds == 0 || count == 10 || count == 12 || count == 14);
}

template <typename... Options>
consteval std::size_t selected_aes_counter_rounds() {
  constexpr auto count = (std::size_t{} + ... + aes_round_count_v<Options>);
  return count == 0 ? 10 : count;
}

} // namespace vecops::vec::details::random

#endif // VECOPS_VEC_DETAILS_RANDOM_H
