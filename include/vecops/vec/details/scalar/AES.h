// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#ifndef VECOPS_VEC_DETAILS_SCALAR_AES_H
#define VECOPS_VEC_DETAILS_SCALAR_AES_H

/** @file AES.h
 * @brief Scalar FIPS 197 reference, using byte-indexed substitution tables.
 */

namespace vecops::vec::details {

template <bool Inverse, typename Word>
VECOPS_ALWAYS_INLINE Word scalar_aes_columns(Word state) {
  constexpr std::array<uint8_t, 4> coefficients = Inverse
      ? std::array<uint8_t, 4>{14, 11, 13, 9}
      : std::array<uint8_t, 4>{2, 3, 1, 1};
  Word result;
  for (unsigned byte = 0; byte < 16; ++byte) {
    const unsigned column = byte & ~3u;
    const unsigned row = byte % 4;
    result.lanes[byte] = 0;
    for (unsigned term = 0; term < 4; ++term)
      result.lanes[byte] ^= aes_gf_multiply(
          state.lanes[column + (row + term) % 4], coefficients[term]);
  }
  return result;
}

template <bool Inverse, bool Last, bool BeforeKey, bool Shared>
struct NativeWordImpl<ScalarBackend, aes::RoundOp<Inverse, Last, BeforeKey, Shared>> {
  template <nint_t Index, aes::BlockTag Tag>
  static VECOPS_ALWAYS_INLINE NativeWordVec<Tag> call(
      aes::RoundOp<Inverse, Last, BeforeKey, Shared>, Tag, NativeWordVec<Tag> state,
      NativeWordVec<Tag> key) {
    if constexpr (BeforeKey) {
      for (unsigned byte = 0; byte < 16; ++byte)
        state.lanes[byte] ^= key.lanes[byte];
    }
    NativeWordVec<Tag> result;
    for (unsigned byte = 0; byte < 16; ++byte)
      result.lanes[byte] = aes_sboxes[Inverse][state.lanes[aes_rows<Inverse>[byte]]];
    if constexpr (!Last) result = scalar_aes_columns<Inverse>(result);
    if constexpr (!BeforeKey) {
      for (unsigned byte = 0; byte < 16; ++byte)
        result.lanes[byte] ^= key.lanes[byte];
    }
    return result;
  }
};

template <bool Inverse>
struct NativeWordImpl<ScalarBackend, aes::ColumnsOp<Inverse>> {
  template <nint_t Index, aes::BlockTag Tag>
  static VECOPS_ALWAYS_INLINE NativeWordVec<Tag> call(
      aes::ColumnsOp<Inverse>, Tag, NativeWordVec<Tag> state) {
    return scalar_aes_columns<Inverse>(state);
  }
};

} // namespace vecops::vec::details

#endif // VECOPS_VEC_DETAILS_SCALAR_AES_H
