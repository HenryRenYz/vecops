// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once

#include <immintrin.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace vecops::ops::byte_layout_details {

inline constexpr std::size_t x86_affine_word_lanes=16;

inline __m512i x86_affine_word_offsets(std::size_t stride) noexcept {
  const auto indices=_mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);
  return _mm512_mullo_epi32(indices,_mm512_set1_epi32(static_cast<std::int32_t>(stride)));
}

template<bool ReadDense,bool WriteDense>
inline void x86_copy_affine_words(std::uint8_t* out,const std::uint8_t* in,
    std::size_t count,std::size_t write_stride,std::size_t read_stride) noexcept {
  const auto read_offsets=ReadDense ? _mm512_setzero_si512() : x86_affine_word_offsets(read_stride);
  const auto write_offsets=WriteDense ? _mm512_setzero_si512() : x86_affine_word_offsets(write_stride);
  for (std::size_t i=0;i<count;) {
    const auto active=std::min(x86_affine_word_lanes,count-i);
    const auto mask=static_cast<__mmask16>((std::uint32_t{1}<<active)-1);
    // AVX-512 integer memory intrinsics take untyped addresses and preserve
    // the payload bits, regardless of the C++ type underlying the view.
    const void* source=in+i*read_stride;
    const auto bits=ReadDense ? _mm512_maskz_loadu_epi32(mask,source)
        : _mm512_mask_i32gather_epi32(_mm512_setzero_si512(),mask,read_offsets,source,1);
    void* destination=out+i*write_stride;
    if constexpr (WriteDense)
      _mm512_mask_storeu_epi32(destination,mask,bits);
    else
      _mm512_mask_i32scatter_epi32(destination,mask,write_offsets,bits,1);
    i+=active;
  }
}

inline bool try_x86_affine_copy_4(std::uint8_t* out,const std::uint8_t* in,
    std::size_t count,std::size_t write_stride,std::size_t read_stride) noexcept {
  // Scatter may reorder overlapping writes. The signed byte offsets must
  // fit for every lane, including offsets we precompute for masked tails.
  constexpr auto max_stride=static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())/
                            (x86_affine_word_lanes-1);
  if (write_stride<4 || std::max(write_stride,read_stride)>max_stride) return false;
  // A run dense on both sides already takes the common suffix path.
  if (read_stride==4)
    x86_copy_affine_words<true,false>(out,in,count,write_stride,read_stride);
  else if (write_stride==4)
    x86_copy_affine_words<false,true>(out,in,count,write_stride,read_stride);
  else
    x86_copy_affine_words<false,false>(out,in,count,write_stride,read_stride);
  return true;
}

} // namespace vecops::ops::byte_layout_details
