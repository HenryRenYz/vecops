// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once

#include "vecops/comm/Copy.h"
#include "vecops/comm/details/PhaseTrace.h"
#include "vecops/ops/OrderedSum.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace vecops::comm {
namespace [[gnu::visibility("hidden")]] collective {

using ops::ReductionShards;

struct FloatSum {
  float* destination;
  const std::vector<const void*>* sources;
  size_t count;
  size_t alignment;
  const detail::CopyBackend& copy;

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
    const auto first=boundary(lane), end=boundary(lane+1);
    if (first==end) return;
    const detail::phase_trace::Scope timing(detail::phase_trace::Kind::cpu, "shm.reduce_lane");
    auto* out=sum.destination+first;
    ops::ordered_sum_float32(out,end-first,sum.sources->size(),[&](size_t rank) {
      const auto* in=static_cast<const float*>((*sum.sources)[rank])+first;
      if constexpr(PublishShard)in+=sum.source_offset;
      return in;
    },[&](size_t,float* destination,size_t bytes) {
      sum.copy.fill(destination,0,bytes);
    },[&](size_t offset,const float* source,size_t bytes) {
      if constexpr(PublishShard)sum.copy.bytes(sum.result_shard+first+offset,source,bytes);
    });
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
    const detail::phase_trace::Scope timing(detail::phase_trace::Kind::cpu, "shm.reduce_materialize_lane",
                                            first < last);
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
