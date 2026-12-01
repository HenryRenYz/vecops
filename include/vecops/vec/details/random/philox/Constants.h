// SPDX-FileCopyrightText: 2010-2012 D. E. Shaw Research
// SPDX-License-Identifier: BSD-3-Clause
#ifndef VECOPS_VEC_DETAILS_RANDOM_PHILOX_CONSTANTS_H
#define VECOPS_VEC_DETAILS_RANDOM_PHILOX_CONSTANTS_H

#include <array>

namespace vecops::vec::details::random {

// Random123 Threefry and Philox parameters adapted as C++ constants from
// include/Random123/{threefry,philox}.h at
// https://github.com/DEShawResearch/random123/tree/9545ff6413f258be2f04c1d319d99aaef7521150
template <bool Wide>
inline constexpr auto philox2_multiplier = Wide ? 0xd2b74407b1ce6e93ULL : 0xd256d193ULL;

template <bool Wide>
inline constexpr auto philox4_multipliers = Wide
    ? std::array{0xd2e7470ee14c6c93ULL, 0xca5a826395121157ULL}
    : std::array{0xd2511f53ULL, 0xcd9e8d57ULL};

template <bool Wide>
inline constexpr auto philox_key_steps = Wide
    ? std::array{0x9e3779b97f4a7c15ULL, 0xbb67ae8584caa73bULL}
    : std::array{0x9e3779b9ULL, 0xbb67ae85ULL};

} // namespace vecops::vec::details::random

#endif // VECOPS_VEC_DETAILS_RANDOM_PHILOX_CONSTANTS_H
