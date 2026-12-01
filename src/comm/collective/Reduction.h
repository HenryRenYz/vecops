// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once

#include "vecops/comm/Copy.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace vecops::comm {
namespace [[gnu::visibility("hidden")]] collective {

// All peers partition the same contiguous wire payload. The last owner
// retains any tail that does not fill a cross-domain isolation block.
struct ReductionShards {
  size_t bytes;
  size_t alignment;
  size_t ranks;

  bool partitions() const noexcept { return ranks>1 && bytes/alignment>=ranks; }

  size_t boundary(size_t part) const noexcept {
    if(part==ranks)return bytes;
    const auto units=bytes/alignment;
    return ((units/ranks)*part+(units%ranks)*part/ranks)*alignment;
  }
};

struct FloatSum {
  float* destination;
  const std::vector<const void*>* sources;
  size_t count;
  size_t alignment;

  size_t source_offset = 0;
  float* result_shard = nullptr;

  template<bool PublishShard>
  static void work(void* opaque, uint32_t lane, uint32_t lanes) noexcept {
    const auto& sum=*static_cast<const FloatSum*>(opaque);
    const auto boundary=[&](size_t part) {
      if(part==lanes)return sum.count;
      const auto offset=(sum.count/lanes*part+(sum.count%lanes)*part/lanes)*sizeof(float);
      const auto* base=PublishShard?sum.result_shard:sum.destination;
      const auto address=reinterpret_cast<uintptr_t>(base)+offset;
      return (offset-std::min(offset,address&(sum.alignment-1)))/sizeof(float);
    };
    const auto end=boundary(lane+1);
    // Keep the output tile hot while adding rank inputs in the same order.
    constexpr size_t tile_elements=2048;
    for(auto first=boundary(lane);first<end;) {
      const auto size=std::min(tile_elements,end-first);
      auto* out=sum.destination+first;
      std::fill_n(out,size,0.0f);
      for(const void* source:*sum.sources) {
        const auto* in=static_cast<const float*>(source)+first;
        if constexpr(PublishShard)in+=sum.source_offset;
        for(size_t i=0;i<size;++i)out[i]+=in[i];
      }
      if constexpr(PublishShard)
        std::memcpy(sum.result_shard+first,out,size*sizeof(float));
      first+=size;
    }
  }
};

// The owner computed its local stripe directly into its output. The other
// stripes are acquired via the result-ready rendezvous and read once here.
struct MaterializeReduction {
  const ReductionShards& shards;
  const std::vector<const void*>& sources;
  char* destination;
  const detail::CopyBackend& copy;
  size_t rank;

  static void work(void* opaque,uint32_t lane,uint32_t lanes) noexcept {
    const auto& job=*static_cast<MaterializeReduction*>(opaque);
    const auto boundary=[&](size_t part) {
      if(part==lanes)return job.shards.bytes;
      const auto bytes=job.shards.bytes;
      const auto start=(bytes/lanes)*part+(bytes%lanes)*part/lanes;
      const auto address=reinterpret_cast<uintptr_t>(job.destination)+start;
      return start-std::min(start,address&(job.shards.alignment-1));
    };
    const auto first=boundary(lane),last=boundary(lane+1);
    for(size_t peer=0;peer<job.shards.ranks;++peer) {
      if(peer==job.rank)continue;
      const auto start=job.shards.boundary(peer);
      const auto begin=std::max(first,start);
      const auto end=std::min(last,job.shards.boundary(peer+1));
      if(begin<end)
        job.copy.bytes(job.destination+begin,
            static_cast<const char*>(job.sources[peer])+begin-start,end-begin);
    }
  }
};

} // namespace collective
} // namespace vecops::comm
