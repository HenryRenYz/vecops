// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once

#include "../shm/Wire.h"
#include "vecops/comm/Communication.h"
#include "vecops/comm/Copy.h"
#include "vecops/comm/TransferPlan.h"
#include "vecops/platform/Isolation.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <span>
#include <string_view>
#include <sys/syscall.h>
#include <unistd.h>

namespace vecops::comm {
namespace [[gnu::visibility("hidden")]] collective {

using shm::add;
using shm::mul;

struct CopyShape {
  size_t bytes = 0, run = 1, extent = 0;
  size_t cpu_tasks = 0;
  bool dma_rows = false;
  std::vector<size_t> offsets;
  CopyShape(const Layout& layout, const Options& options) {
    if (!layout.element_bytes || layout.sizes.size()!=layout.strides.size())
      throw std::invalid_argument("invalid comm tensor layout");
    size_t count=1;
    for (size_t i=0;i<layout.sizes.size();++i) {
      if (layout.sizes[i]<0 || layout.strides[i]<0)
        throw std::invalid_argument("negative comm tensor size/stride");
      count=mul(count,layout.sizes[i]);
    }
    bytes=mul(count,layout.element_bytes); run=layout.element_bytes;
    if (!count) return;
    size_t prefix=layout.sizes.size();
    while (prefix && (layout.sizes[prefix-1]==1 ||
           mul(layout.strides[prefix-1],layout.element_bytes)==run)) {
      --prefix; run=mul(run,layout.sizes[prefix]);
    }
    const size_t rows=bytes/run;
    offsets.reserve(rows);
    for (size_t row=0;row<rows;++row) {
      size_t index=row, offset=0;
      for (size_t d=prefix;d-->0;) {
        offset=add(offset,mul(index%layout.sizes[d],layout.strides[d]));
        index/=layout.sizes[d];
      }
      offsets.push_back(mul(offset,layout.element_bytes));
      extent=std::max(extent,add(offsets.back(),run));
    }
    const auto chunk = options.small_copy && bytes <= options.small_copy->max_bytes
        ? options.small_copy->chunk_bytes : options.chunk_bytes;
    cpu_tasks = tasks(chunk);
    if (!prefix) {
      dma_rows=true;
      return;
    }
    constexpr std::size_t max_dma_dimensions=5;
    if(layout.sizes.size()>max_dma_dimensions || run<layout.element_bytes ||
       layout.strides.back()!=1) return;
    // Prove disjoint rows even for permuted outer dimensions. Disjoint rows
    // may appear in any order, but cannot share a destination cache line.
    const auto mask=platform::isolation().line_bytes-1;
    if(run&mask)return;
    std::array<std::pair<size_t,size_t>,max_dma_dimensions> axes;
    size_t axes_used=0;
    for(size_t i=0;i<prefix;++i)if(layout.sizes[i]>1) {
      const auto stride=mul(layout.strides[i],layout.element_bytes);
      if(stride&mask)return;
      axes[axes_used++]={stride,layout.sizes[i]};
    }
    std::sort(axes.begin(),axes.begin()+axes_used);
    size_t required=run;
    for(size_t i=0;i<axes_used;++i) {
      const auto [stride,count]=axes[i];
      if(stride<required)return;
      required=add(required,mul(stride,count-1));
    }
    dma_rows=true;
  }
  size_t tasks(size_t chunk) const {
    if (!bytes) return 0;
    const size_t count = 1 + (bytes - 1) / chunk;
    return offsets.size() == 1 ? count : std::min(count, offsets.size());
  }
};
struct Job {
  const CopyShape* shape;
  const char* source;
  char* destination;
  bool pack;
  size_t tasks;
  int peer = -1;
  LocalTransferMethod method = LocalTransferMethod::native;
  std::string_view source_pool{},destination_pool{};
};
struct Batch {
  struct WorkerTiming {
    std::chrono::steady_clock::time_point first{},last{};
    uint64_t payload_ns=0;
    int tid=0;
  };
  const std::vector<Job>* jobs;
  size_t count;
  const detail::CopyBackend* copy;
  size_t destination_alignment = 1;
  std::span<WorkerTiming> worker_timing{};
  static void work(void* opaque, uint32_t lane, uint32_t lanes) noexcept {
    run<false>(opaque,lane,lanes);
  }
  static void profiled_work(void* opaque,uint32_t lane,uint32_t lanes) noexcept {
    run<true>(opaque,lane,lanes);
  }
private:
  template<bool profiled>
  static void run(void* opaque,uint32_t lane,uint32_t lanes) noexcept {
    const auto& batch=*static_cast<Batch*>(opaque);
    const auto perform=[&](auto&& operation) {
      if constexpr (profiled) {
        auto& worker=batch.worker_timing[lane];
        if (!worker.tid) worker.tid=static_cast<int>(syscall(SYS_gettid));
        const auto start=std::chrono::steady_clock::now();
        operation();
        const auto end=std::chrono::steady_clock::now();
        if (worker.first==std::chrono::steady_clock::time_point{}) worker.first=start;
        worker.last=end;
        worker.payload_ns+=std::chrono::duration_cast<std::chrono::nanoseconds>(end-start).count();
      } else {
        operation();
      }
    };
    size_t begin=batch.count*lane/lanes, end=batch.count*(lane+1)/lanes, base=0;
    for (const auto& job:*batch.jobs) {
      size_t first=begin>base ? begin-base:0;
      size_t last=std::min(end>base ? end-base:0,job.tasks);
      if (first<last) {
        const auto& s=*job.shape;
        if (s.offsets.size()==1) {
          size_t a=s.bytes*first/job.tasks,b=s.bytes*last/job.tasks;
          if(batch.destination_alignment>1) {
            const auto base=reinterpret_cast<uintptr_t>(job.destination);
            const auto mask=batch.destination_alignment-1;
            a-=std::min(a,(base+a)&mask);
            if(last<job.tasks)b-=std::min(b,(base+b)&mask);
          }
          if(a<b)perform([&]{batch.copy->bytes(job.destination+a,job.source+a,b-a);});
        } else {
          size_t a=s.offsets.size()*first/job.tasks, b=s.offsets.size()*last/job.tasks;
          perform([&]{batch.copy->strided(job.destination,job.source,s.offsets.data(),a,b,s.run,job.pack);});
        }
      }
      base+=job.tasks;
      if (base>=end) break;
    }
  }
};

} // namespace collective
} // namespace vecops::comm
