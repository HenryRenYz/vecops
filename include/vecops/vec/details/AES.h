// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#ifndef VECOPS_VEC_DETAILS_AES_H
#define VECOPS_VEC_DETAILS_AES_H

#include <array>
#include <bit>
#include <cstddef>

#include "vecops/vec/details/Elementwise.h"

namespace vecops::vec::details {

template <bool Inverse, bool Last, bool BeforeKey, bool Shared>
struct EnableElementwiseWordBatching<aes::RoundOp<Inverse, Last, BeforeKey, Shared>>
    : std::true_type {};

template <bool Inverse>
struct EnableElementwiseWordBatching<aes::ColumnsOp<Inverse>>
    : std::true_type {};

// Tables are generated from the field polynomial and affine map specified in
// FIPS 197, sections 4.2 and 5.1.1 (https://csrc.nist.gov/pubs/fips/197/final).
constexpr uint8_t aes_gf_multiply(uint8_t a, uint8_t b) {
  uint8_t result = 0;
  for (unsigned bit = 0; bit < 8; ++bit) {
    result ^= static_cast<uint8_t>(a & (0u - (b & 1u)));
    a = static_cast<uint8_t>((a << 1) ^ (0x1b & (0u - (a >> 7))));
    b >>= 1;
  }
  return result;
}

constexpr uint8_t aes_forward_byte(uint8_t value) {
  // a^-1 = a^254 for nonzero a, with 0 mapped to 0.
  uint8_t inverse = 1;
  for (unsigned exponent = 254; exponent != 0; exponent >>= 1) {
    if (exponent & 1) inverse = aes_gf_multiply(inverse, value);
    value = aes_gf_multiply(value, value);
  }
  return static_cast<uint8_t>(
      inverse ^ std::rotl(inverse, 1) ^ std::rotl(inverse, 2) ^
      std::rotl(inverse, 3) ^ std::rotl(inverse, 4) ^ 0x63);
}

consteval auto aes_make_sboxes() {
  std::array<std::array<uint8_t, 256>, 2> tables{};
  for (unsigned value = 0; value < 256; ++value) {
    const auto sbox = aes_forward_byte(static_cast<uint8_t>(value));
    tables[0][value] = sbox;
    tables[1][sbox] = static_cast<uint8_t>(value);
  }
  return tables;
}

template <typename Backend>
struct AesKeyAssist {
  template <bool Rotate>
  static VECOPS_ALWAYS_INLINE uint32_t subword(uint32_t word) {
    uint32_t result = 0;
    for (unsigned byte = 0; byte < 4; ++byte)
      result |= uint32_t(aes_forward_byte(static_cast<uint8_t>(word >> (8 * byte))))
                << (8 * byte);
    if constexpr (Rotate) return std::rotr(result, 8);
    else return result;
  }
};

template <typename Backend, std::size_t KeyBytes>
VECOPS_ALWAYS_INLINE auto aes_expand_key(const std::array<uint8_t, KeyBytes>& key)
    -> std::array<std::array<uint8_t, 16>, KeyBytes / 4 + 7> {
  constexpr auto columns = KeyBytes / 4;
  constexpr auto rounds_with_initial = columns + 7;
  std::array<uint32_t, 4 * rounds_with_initial> words;
  for (std::size_t column = 0; column < columns; ++column) {
    words[column] = 0;
    for (unsigned byte = 0; byte < 4; ++byte)
      words[column] |= uint32_t(key[4 * column + byte]) << (8 * byte);
  }
  uint8_t round_constant = 1;
  for (std::size_t i = columns; i < words.size(); ++i) {
    auto previous = words[i - 1];
    if (i % columns == 0) {
      previous = AesKeyAssist<Backend>::template subword<true>(previous)
                 ^ round_constant;
      round_constant = aes_gf_multiply(round_constant, 2);
    } else if constexpr (KeyBytes == 32) {
      if (i % columns == 4)
        previous = AesKeyAssist<Backend>::template subword<false>(previous);
    }
    words[i] = words[i - columns] ^ previous;
  }
  std::array<std::array<uint8_t, 16>, rounds_with_initial> result;
  for (std::size_t i = 0; i < words.size(); ++i)
    for (unsigned byte = 0; byte < 4; ++byte)
      result[i / 4][4 * (i % 4) + byte] = static_cast<uint8_t>(words[i] >> (8 * byte));
  return result;
}

alignas(64) inline constexpr auto aes_sboxes = aes_make_sboxes();

template <bool Inverse>
consteval auto aes_shift_rows_indices() {
  std::array<uint8_t, 16> result{};
  for (unsigned byte = 0; byte < result.size(); ++byte) {
    const unsigned row = byte % 4;
    const unsigned column = byte / 4;
    const unsigned source = (column + (Inverse ? 4 - row : row)) % 4;
    result[byte] = static_cast<uint8_t>(source * 4 + row);
  }
  return result;
}

template <bool Inverse>
alignas(16) inline constexpr auto aes_rows = aes_shift_rows_indices<Inverse>();

} // namespace vecops::vec::details

#endif // VECOPS_VEC_DETAILS_AES_H
