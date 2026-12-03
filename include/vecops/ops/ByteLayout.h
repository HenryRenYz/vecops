// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once

#include "vecops/ops/ByteTransferAbi.h"

#include <algorithm>

namespace vecops::ops {

namespace byte_layout_details {

// Keep common scalar strides within the same kernel. An indirect bulk
// call per element inhibits vectorization when one operand is strided.
template<size_t Bytes>
inline void copy_elements(char* output,const char* input,size_t count,
                          size_t destination_stride,size_t source_stride) noexcept {
  for (size_t index=0;index<count;++index) {
    const auto* in=input+index*source_stride;
    auto* out=output+index*destination_stride;
    for (size_t byte=0;byte<Bytes;++byte) out[byte]=in[byte];
  }
}

} // namespace byte_layout_details

/** Copy a prevalidated interval of logical elements between disjoint views. */
template<class Copy>
inline void copy_byte_layout(const VecopsByteLayoutCopyV1& range, Copy copy) noexcept {
  const auto last=range.rank-1;
  const bool row_copy=range.source_strides[last]==1 && range.destination_strides[last]==1;
  const auto width=static_cast<size_t>(range.sizes[last]);
  const auto read_stride=static_cast<size_t>(range.source_strides[last])*range.element_bytes;
  const auto write_stride=static_cast<size_t>(range.destination_strides[last])*range.element_bytes;
  auto* destination=static_cast<char*>(range.destination);
  const auto* source=static_cast<const char*>(range.source);
  for (size_t at=range.begin;at<range.end;) {
    size_t index=at,source_index=0,destination_index=0;
    for (size_t d=range.rank;d;--d) {
      const auto axis=d-1;
      const auto size=static_cast<size_t>(range.sizes[axis]);
      const auto coordinate=index%size;
      index/=size;
      source_index+=coordinate*static_cast<size_t>(range.source_strides[axis]);
      destination_index+=coordinate*static_cast<size_t>(range.destination_strides[axis]);
    }
    const auto elements=std::min(width-at%width,range.end-at);
    auto* out=destination+destination_index*range.element_bytes;
    const auto* in=source+source_index*range.element_bytes;
    if (row_copy) {
      copy(out,in,elements*range.element_bytes);
    } else {
      using byte_layout_details::copy_elements;
      switch (range.element_bytes) {
      case 1: copy_elements<1>(out,in,elements,write_stride,read_stride); break;
      case 2: copy_elements<2>(out,in,elements,write_stride,read_stride); break;
      case 4: copy_elements<4>(out,in,elements,write_stride,read_stride); break;
      case 8: copy_elements<8>(out,in,elements,write_stride,read_stride); break;
      default:
        for (size_t column=0;column<elements;++column)
          copy(out+column*write_stride,in+column*read_stride,range.element_bytes);
      }
    }
    at+=elements;
  }
}

} // namespace vecops::ops
