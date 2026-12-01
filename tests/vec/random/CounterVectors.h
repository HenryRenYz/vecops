// SPDX-FileCopyrightText: 2010-2012 D. E. Shaw Research
// SPDX-License-Identifier: BSD-3-Clause
#ifndef VECOPS_TEST_RANDOM_COUNTERVECTORS_H
#define VECOPS_TEST_RANDOM_COUNTERVECTORS_H

#include <array>
#include <cstdint>

// Random123 known-answer vectors, converted from tests/kat_vectors at
// https://github.com/DEShawResearch/random123/tree/9545ff6413f258be2f04c1d319d99aaef7521150
// Each row contains the counter, key, and output words in that order.

namespace counter_test {

inline constexpr std::array<std::array<std::uint32_t, 5>, 3> philox2x32{{
    {0x00000000U, 0x00000000U, 0x00000000U, 0xff1dae59U,
     0x6cd10df2U},
    {0xffffffffU, 0xffffffffU, 0xffffffffU, 0x2c3f628bU,
     0xab4fd7adU},
    {0x243f6a88U, 0x85a308d3U, 0x13198a2eU, 0xdd7ce038U,
     0xf62a4c12U},
}};

inline constexpr std::array<std::array<std::uint64_t, 5>, 3> philox2x64{{
    {0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL,
     0xca00a0459843d731ULL, 0x66c24222c9a845b5ULL},
    {0xffffffffffffffffULL, 0xffffffffffffffffULL, 0xffffffffffffffffULL,
     0x65b021d60cd8310fULL, 0x4d02f3222f86df20ULL},
    {0x243f6a8885a308d3ULL, 0x13198a2e03707344ULL, 0xa4093822299f31d0ULL,
     0x0a5e742c2997341cULL, 0xb0f883d38000de5dULL},
}};

inline constexpr std::array<std::array<std::uint32_t, 10>, 3> philox4x32{{
    {0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U,
     0x00000000U, 0x00000000U, 0x6627e8d5U, 0xe169c58dU,
     0xbc57ac4cU, 0x9b00dbd8U},
    {0xffffffffU, 0xffffffffU, 0xffffffffU, 0xffffffffU,
     0xffffffffU, 0xffffffffU, 0x408f276dU, 0x41c83b0eU,
     0xa20bc7c6U, 0x6d5451fdU},
    {0x243f6a88U, 0x85a308d3U, 0x13198a2eU, 0x03707344U,
     0xa4093822U, 0x299f31d0U, 0xd16cfe09U, 0x94fdccebU,
     0x5001e420U, 0x24126ea1U},
}};

inline constexpr std::array<std::array<std::uint64_t, 10>, 3> philox4x64{{
    {0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL,
     0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL,
     0x16554d9eca36314cULL, 0xdb20fe9d672d0fdcULL, 0xd7e772cee186176bULL,
     0x7e68b68aec7ba23bULL},
    {0xffffffffffffffffULL, 0xffffffffffffffffULL, 0xffffffffffffffffULL,
     0xffffffffffffffffULL, 0xffffffffffffffffULL, 0xffffffffffffffffULL,
     0x87b092c3013fe90bULL, 0x438c3c67be8d0224ULL, 0x9cc7d7c69cd777b6ULL,
     0xa09caebf594f0ba0ULL},
    {0x243f6a8885a308d3ULL, 0x13198a2e03707344ULL, 0xa4093822299f31d0ULL,
     0x082efa98ec4e6c89ULL, 0x452821e638d01377ULL, 0xbe5466cf34e90c6cULL,
     0xa528f45403e61d95ULL, 0x38c72dbd566e9788ULL, 0xa5a1610e72fd18b5ULL,
     0x57bd43b5e52b7fe6ULL},
}};

inline constexpr std::array<std::array<std::uint32_t, 6>, 3> threefry2x32{{
    {0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U,
     0x6b200159U, 0x99ba4efeU},
    {0xffffffffU, 0xffffffffU, 0xffffffffU, 0xffffffffU,
     0x1cb996fcU, 0xbb002be7U},
    {0x243f6a88U, 0x85a308d3U, 0x13198a2eU, 0x03707344U,
     0xc4923a9cU, 0x483df7a0U},
}};

inline constexpr std::array<std::array<std::uint64_t, 6>, 3> threefry2x64{{
    {0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL,
     0x0000000000000000ULL, 0xc2b6e3a8c2c69865ULL, 0x6f81ed42f350084dULL},
    {0xffffffffffffffffULL, 0xffffffffffffffffULL, 0xffffffffffffffffULL,
     0xffffffffffffffffULL, 0xe02cb7c4d95d277aULL, 0xd06633d0893b8b68ULL},
    {0x243f6a8885a308d3ULL, 0x13198a2e03707344ULL, 0xa4093822299f31d0ULL,
     0x082efa98ec4e6c89ULL, 0x263c7d30bb0f0af1ULL, 0x56be8361d3311526ULL},
}};

inline constexpr std::array<std::array<std::uint32_t, 12>, 3> threefry4x32{{
    {0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U,
     0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U,
     0x9c6ca96aU, 0xe17eae66U, 0xfc10ecd4U, 0x5256a7d8U},
    {0xffffffffU, 0xffffffffU, 0xffffffffU, 0xffffffffU,
     0xffffffffU, 0xffffffffU, 0xffffffffU, 0xffffffffU,
     0x2a881696U, 0x57012287U, 0xf6c7446eU, 0xa16a6732U},
    {0x243f6a88U, 0x85a308d3U, 0x13198a2eU, 0x03707344U,
     0xa4093822U, 0x299f31d0U, 0x082efa98U, 0xec4e6c89U,
     0x59cd1dbbU, 0xb8879579U, 0x86b5d00cU, 0xac8b6d84U},
}};

inline constexpr std::array<std::array<std::uint64_t, 12>, 3> threefry4x64{{
    {0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL,
     0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL,
     0x0000000000000000ULL, 0x0000000000000000ULL, 0x09218ebde6c85537ULL,
     0x55941f5266d86105ULL, 0x4bd25e16282434dcULL, 0xee29ec846bd2e40bULL},
    {0xffffffffffffffffULL, 0xffffffffffffffffULL, 0xffffffffffffffffULL,
     0xffffffffffffffffULL, 0xffffffffffffffffULL, 0xffffffffffffffffULL,
     0xffffffffffffffffULL, 0xffffffffffffffffULL, 0x29c24097942bba1bULL,
     0x0371bbfb0f6f4e11ULL, 0x3c231ffa33f83a1cULL, 0xcd29113fde32d168ULL},
    {0x243f6a8885a308d3ULL, 0x13198a2e03707344ULL, 0xa4093822299f31d0ULL,
     0x082efa98ec4e6c89ULL, 0x452821e638d01377ULL, 0xbe5466cf34e90c6cULL,
     0xbe5466cf34e90c6cULL, 0xc0ac29b7c97c50ddULL, 0xa7e8fde591651bd9ULL,
     0xbaafd0c30138319bULL, 0x84a5c1a729e685b9ULL, 0x901d406ccebc1ba4ULL},
}};

} // namespace counter_test

#endif // VECOPS_TEST_RANDOM_COUNTERVECTORS_H
