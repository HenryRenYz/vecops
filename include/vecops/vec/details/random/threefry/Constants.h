// SPDX-FileCopyrightText: 2010-2011 D. E. Shaw Research
// SPDX-License-Identifier: BSD-3-Clause
#ifndef VECOPS_VEC_DETAILS_RANDOM_THREEFRY_CONSTANTS_H
#define VECOPS_VEC_DETAILS_RANDOM_THREEFRY_CONSTANTS_H

#include <array>

namespace vecops::vec::details::random {

// Random123 Threefry and Philox parameters adapted as C++ constants from
// include/Random123/{threefry,philox}.h at
// https://github.com/DEShawResearch/random123/tree/9545ff6413f258be2f04c1d319d99aaef7521150
template <bool Wide>
inline constexpr auto threefry2_rotation = Wide
    ? std::array{16, 42, 12, 31, 16, 32, 24, 21}
    : std::array{13, 15, 26, 6, 17, 29, 16, 24};

template <bool Wide>
inline constexpr auto threefry4_rotation = Wide
    ? std::array{14, 16, 52, 57, 23, 40, 5, 37, 25, 33, 46, 12, 58, 22, 32, 32}
    : std::array{10, 26, 11, 21, 13, 27, 23, 5, 6, 20, 17, 11, 25, 10, 18, 20};

template <bool Wide>
inline constexpr auto threefry_parity = Wide ? 0x1bd11bdaa9fc1a22ULL : 0x1bd11bdaULL;

} // namespace vecops::vec::details::random

#endif // VECOPS_VEC_DETAILS_RANDOM_THREEFRY_CONSTANTS_H
