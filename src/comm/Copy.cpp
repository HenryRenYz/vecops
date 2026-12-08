// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
/** @file Copy.cpp
 * Byte transport through the public vec API. Dispatch once per worker/job,
 * not per peer fragment. Four independent vectors cover long runs;
 * predication handles short runs/tails without reading outside a snapshot.
 */
#include "vecops/comm/Copy.h"
#include "vecops/comm/details/PhaseTrace.h"
#include "vecops/ops/ByteLayout.h"
#include "vecops/ops/ByteTransfer.h"
#include <algorithm>
#ifndef VECOPS_COMM_COPY_VARIANT
#define VECOPS_COMM_COPY_VARIANT portable
#endif
namespace vecops::comm::detail::VECOPS_COMM_COPY_VARIANT {
namespace {
template<std::size_t Run>
void rows(const CopyRows& job,std::uint32_t lane,std::uint32_t lanes) noexcept {
  const std::size_t first=job.rows*lane/lanes,last=job.rows*(lane+1)/lanes;
  for(std::size_t row=first;row<last;++row)
    for(std::size_t peer=0;peer<job.peers;++peer)
      ops::copy_bytes(static_cast<uint8_t*>(job.destination)+row*job.row_stride+peer*Run,
           static_cast<const uint8_t*>(job.sources[peer])+row*Run,Run);
}
}
void copy_rows(void* opaque,std::uint32_t lane,std::uint32_t lanes) noexcept {
  const auto& job=*static_cast<const CopyRows*>(opaque);
  const phase_trace::Scope timing(phase_trace::Kind::cpu, "shm.copy_rows_lane");
  switch(job.run) {
    case 16:return rows<16>(job,lane,lanes);
    case 32:return rows<32>(job,lane,lanes);
    case 64:return rows<64>(job,lane,lanes);
    case 128:return rows<128>(job,lane,lanes);
    case 192:return rows<192>(job,lane,lanes);
    default:
      const std::size_t first=job.rows*lane/lanes,last=job.rows*(lane+1)/lanes;
      for(std::size_t row=first;row<last;++row)
        for(std::size_t peer=0;peer<job.peers;++peer)
          ops::copy_bytes(static_cast<uint8_t*>(job.destination)+row*job.row_stride+peer*job.run,
               static_cast<const uint8_t*>(job.sources[peer])+row*job.run,job.run);
  }
}
void copy_bytes(void* destination,const void* source,std::size_t bytes) noexcept {
  ops::copy_bytes(destination,source,bytes);
}
void copy_layout(const VecopsByteLayoutCopyV1& range) noexcept {
  ops::copy_byte_layout(range,[](void* destination,const void* source,std::size_t bytes) {
    ops::copy_bytes(destination,source,bytes);
  });
}
template<std::size_t Run>
void strided(uint8_t* to,const uint8_t* from,const std::size_t* offsets,
             std::size_t first,std::size_t last,bool pack) noexcept {
  for(std::size_t row=first;row<last;++row) {
    if(pack)ops::copy_bytes(to+row*Run,from+offsets[row],Run);
    else ops::copy_bytes(to+offsets[row],from+row*Run,Run);
  }
}
void copy_strided(void* destination,const void* source,const std::size_t* offsets,
                  std::size_t first,std::size_t last,std::size_t run,bool pack) noexcept {
  auto* to=static_cast<uint8_t*>(destination);
  auto* from=static_cast<const uint8_t*>(source);
  switch(run) {
    case 16:return strided<16>(to,from,offsets,first,last,pack);
    case 32:return strided<32>(to,from,offsets,first,last,pack);
    case 64:return strided<64>(to,from,offsets,first,last,pack);
    case 128:return strided<128>(to,from,offsets,first,last,pack);
    case 192:return strided<192>(to,from,offsets,first,last,pack);
    default:
      for(std::size_t row=first;row<last;++row) {
        if(pack)ops::copy_bytes(to+row*run,from+offsets[row],run);
        else ops::copy_bytes(to+offsets[row],from+row*run,run);
      }
  }
}
static void fill_bytes(void* destination,std::uint8_t byte,std::size_t bytes) noexcept {
  ops::fill_bytes(destination,byte,bytes);
}
const CopyBackend& backend() noexcept {
  static const CopyBackend result{copy_bytes,copy_layout,copy_strided,copy_rows,fill_bytes};
  return result;
}
}
