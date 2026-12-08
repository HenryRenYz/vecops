// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once

#include "vecops/ops/ByteTransferAbi.h"
#include "vecops/vec/ConversionMemory.h"
#if defined(CPU_CAPABILITY_SVE)
#include "vecops/ops/details/ByteLayoutSVE.h"
#elif defined(CPU_CAPABILITY_AVX512)
#include "vecops/ops/details/ByteLayoutX86.h"
#endif

#include <algorithm>
#include <limits>

namespace vecops::ops {

struct ByteLayoutSuffix {
  size_t outer_rank;
  size_t elements;
};

/** Find the largest logical suffix contiguous in both validated views. */
inline ByteLayoutSuffix common_contiguous_suffix(const int64_t* sizes,
    const int64_t* source, const int64_t* destination, size_t rank) noexcept {
  size_t elements=1;
  while (rank) {
    const auto axis=rank-1;
    if (sizes[axis]!=1) {
      if (source[axis]!=static_cast<int64_t>(elements) ||
          destination[axis]!=static_cast<int64_t>(elements)) break;
      elements*=static_cast<size_t>(sizes[axis]);
    }
    --rank;
  }
  return {rank,elements};
}

namespace byte_layout_details {

template<size_t Bytes,class Copy>
inline void copy_elements(uint8_t* output,const uint8_t* input,size_t count,
                          size_t destination_stride,size_t source_stride,Copy copy) noexcept {
#if defined(CPU_CAPABILITY_SVE)
  if (try_sve_affine_copy<Bytes>(output,input,count,destination_stride,source_stride)) return;
#elif defined(CPU_CAPABILITY_AVX512)
  if constexpr (Bytes==4) {
    if (try_x86_affine_copy_4(output,input,count,destination_stride,source_stride)) return;
  }
#endif
  const auto tag=vec::ScalableTag<uint32_t,0>{};
  const auto lanes=static_cast<size_t>(vec::size(tag));
  // The generic byte gather uses signed 32-bit lane offsets, even when the
  // enclosing view and its strides fit in the platform's address space.
  if (std::max(destination_stride,source_stride)>
      static_cast<size_t>(std::numeric_limits<int32_t>::max())/std::max(size_t{1},lanes-1)) {
    for (size_t i=0;i<count;++i)
      copy(output+i*destination_stride,input+i*source_stride,Bytes);
    return;
  }
  const auto read=vec::opt::strided(static_cast<nint_t>(source_stride));
  const auto write=vec::opt::strided(static_cast<nint_t>(destination_stride));
  for (size_t index=0;index<count;index+=lanes) {
    const auto active=vec::opt::first(static_cast<nint_t>(std::min(lanes,count-index)));
    for (size_t byte=0;byte<Bytes;++byte) {
      const auto value=vec::load_convert(tag,input+index*source_stride+byte,read,active);
      vec::store_convert(tag,output+index*destination_stride+byte,value,write,active);
    }
  }
}

} // namespace byte_layout_details

/** Copy a prevalidated interval of logical elements between disjoint views. */
template<class Copy>
inline void copy_byte_layout(const VecopsByteLayoutCopyV1& range, Copy copy) noexcept {
  if (range.begin==range.end) return;
  if (!range.rank) {
    copy(range.destination,range.source,range.element_bytes);
    return;
  }
  const auto last=range.rank-1;
  const auto [outer_rank,block]=common_contiguous_suffix(
      range.sizes,range.source_strides,range.destination_strides,range.rank);
  auto* destination=static_cast<char*>(range.destination);
  const auto* source=static_cast<const char*>(range.source);
  if (outer_rank<range.rank) {
    if (!outer_rank) {
      copy(destination+range.begin*range.element_bytes,source+range.begin*range.element_bytes,
           (range.end-range.begin)*range.element_bytes);
      return;
    }
    for (size_t at=range.begin;at<range.end;) {
      const auto inner=at%block;
      size_t index=at/block,source_index=inner,destination_index=inner;
      for (size_t axis=outer_rank;axis--;) {
        const auto size=static_cast<size_t>(range.sizes[axis]);
        const auto coordinate=index%size;
        index/=size;
        source_index+=coordinate*static_cast<size_t>(range.source_strides[axis]);
        destination_index+=coordinate*static_cast<size_t>(range.destination_strides[axis]);
      }
      const auto elements=std::min(block-inner,range.end-at);
      copy(destination+destination_index*range.element_bytes,
           source+source_index*range.element_bytes,elements*range.element_bytes);
      at+=elements;
    }
    return;
  }
  const auto width=static_cast<size_t>(range.sizes[last]);
  const auto read_stride=static_cast<size_t>(range.source_strides[last])*range.element_bytes;
  const auto write_stride=static_cast<size_t>(range.destination_strides[last])*range.element_bytes;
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
    auto* out=reinterpret_cast<uint8_t*>(destination+destination_index*range.element_bytes);
    const auto* in=reinterpret_cast<const uint8_t*>(source+source_index*range.element_bytes);
    if (elements==1) {
      copy(out,in,range.element_bytes);
      ++at;
      continue;
    }
    using byte_layout_details::copy_elements;
    switch (range.element_bytes) {
    case 1: copy_elements<1>(out,in,elements,write_stride,read_stride,copy); break;
    case 2: copy_elements<2>(out,in,elements,write_stride,read_stride,copy); break;
    case 4: copy_elements<4>(out,in,elements,write_stride,read_stride,copy); break;
    case 8: copy_elements<8>(out,in,elements,write_stride,read_stride,copy); break;
    default:
      for (size_t column=0;column<elements;++column)
        copy(out+column*write_stride,in+column*read_stride,range.element_bytes);
    }
    at+=elements;
  }
}

} // namespace vecops::ops
