// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once

#include <arm_sve.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace vecops::ops::byte_layout_details {

template<std::size_t Bytes>
using SVELayoutWord = std::conditional_t<Bytes==8, svuint64_t, svuint32_t>;

// The memory operands are untyped addresses. The instruction determines
// how many bytes each active lane touches, independently of the tensor dtype.
#define VECOPS_SVE_AFFINE_LOAD(Mnemonic, Lane, Extend)                         \
  if constexpr (Dense) {                                                    \
    asm volatile(#Mnemonic " {%[bits]." #Lane "}, %[active]/z, [%[base]]"      \
        : [bits] "=w"(bits) : [active] "Upl"(active), [base] "r"(base)         \
        : "memory");                                                        \
  } else {                                                                   \
    asm volatile(#Mnemonic " {%[bits]." #Lane "}, %[active]/z, "              \
                 "[%[base], %[offsets]." #Lane Extend "]"                     \
        : [bits] "=w"(bits) : [active] "Upl"(active), [base] "r"(base),        \
          [offsets] "w"(offsets) : "memory");                                \
  }

#define VECOPS_SVE_AFFINE_STORE(Mnemonic, Lane, Extend)                        \
  if constexpr (Dense) {                                                    \
    asm volatile(#Mnemonic " {%[bits]." #Lane "}, %[active], [%[base]]"        \
        : : [bits] "w"(bits), [active] "Upl"(active), [base] "r"(base)         \
        : "memory");                                                        \
  } else {                                                                   \
    asm volatile(#Mnemonic " {%[bits]." #Lane "}, %[active], "                \
                 "[%[base], %[offsets]." #Lane Extend "]"                     \
        : : [bits] "w"(bits), [active] "Upl"(active), [base] "r"(base),        \
            [offsets] "w"(offsets) : "memory");                              \
  }

template<std::size_t Bytes,bool Dense>
inline SVELayoutWord<Bytes> sve_affine_load(const void* base,svbool_t active,
                                          SVELayoutWord<Bytes> offsets) noexcept {
  SVELayoutWord<Bytes> bits;
  if constexpr (Bytes==1) {
    VECOPS_SVE_AFFINE_LOAD(ld1b,s,", uxtw")
  } else if constexpr (Bytes==2) {
    VECOPS_SVE_AFFINE_LOAD(ld1h,s,", uxtw")
  } else if constexpr (Bytes==4) {
    VECOPS_SVE_AFFINE_LOAD(ld1w,s,", uxtw")
  } else {
    static_assert(Bytes==8);
    VECOPS_SVE_AFFINE_LOAD(ld1d,d,"")
  }
  return bits;
}

template<std::size_t Bytes,bool Dense>
inline void sve_affine_store(void* base,svbool_t active,SVELayoutWord<Bytes> offsets,
                             SVELayoutWord<Bytes> bits) noexcept {
  if constexpr (Bytes==1) {
    VECOPS_SVE_AFFINE_STORE(st1b,s,", uxtw")
  } else if constexpr (Bytes==2) {
    VECOPS_SVE_AFFINE_STORE(st1h,s,", uxtw")
  } else if constexpr (Bytes==4) {
    VECOPS_SVE_AFFINE_STORE(st1w,s,", uxtw")
  } else {
    static_assert(Bytes==8);
    VECOPS_SVE_AFFINE_STORE(st1d,d,"")
  }
}

#undef VECOPS_SVE_AFFINE_LOAD
#undef VECOPS_SVE_AFFINE_STORE

template<std::size_t Bytes>
inline SVELayoutWord<Bytes> sve_affine_offsets(std::size_t stride) noexcept {
  if constexpr (Bytes==8) return svindex_u64(0,stride);
  else return svindex_u32(0,static_cast<std::uint32_t>(stride));
}

template<std::size_t Bytes,bool ReadDense,bool WriteDense>
inline void sve_copy_affine(std::uint8_t* out,const std::uint8_t* in,std::size_t count,
                           std::size_t write_stride,std::size_t read_stride,
                           std::size_t lanes) noexcept {
  const auto read_offsets=sve_affine_offsets<Bytes>(read_stride);
  const auto write_offsets=sve_affine_offsets<Bytes>(write_stride);
  for (std::size_t i=0;i<count;) {
    const auto active=[&] {
      if constexpr (Bytes==8) return svwhilelt_b64(i,count);
      else return svwhilelt_b32(i,count);
    }();
    const auto bits=sve_affine_load<Bytes,ReadDense>(in+i*read_stride,active,read_offsets);
    sve_affine_store<Bytes,WriteDense>(out+i*write_stride,active,write_offsets,bits);
    i+=std::min(lanes,count-i);
  }
}

template<std::size_t Bytes>
inline bool try_sve_affine_copy(std::uint8_t* out,const std::uint8_t* in,std::size_t count,
                               std::size_t write_stride,std::size_t read_stride) noexcept {
  if ((reinterpret_cast<std::uintptr_t>(out) | reinterpret_cast<std::uintptr_t>(in)) & (Bytes-1))
    return false;
  const std::size_t lanes=Bytes==8 ? svcntd() : svcntw();
  constexpr auto offset_limit=std::numeric_limits<
      std::conditional_t<Bytes==8,std::uint64_t,std::uint32_t>>::max();
  if (std::max(write_stride,read_stride)>offset_limit/(lanes-1)) return false;
  // A run dense on both sides has already used the common suffix path.
  if (read_stride==Bytes)
    sve_copy_affine<Bytes,true,false>(out,in,count,write_stride,read_stride,lanes);
  else if (write_stride==Bytes)
    sve_copy_affine<Bytes,false,true>(out,in,count,write_stride,read_stride,lanes);
  else
    sve_copy_affine<Bytes,false,false>(out,in,count,write_stride,read_stride,lanes);
  return true;
}

} // namespace vecops::ops::byte_layout_details
