// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once

#include "../shm/Wire.h"
#include "vecops/comm/Communication.h"
#include "vecops/comm/Copy.h"
#include "vecops/comm/TransferPlan.h"
#include "vecops/comm/details/PhaseTrace.h"
#include "vecops/platform/Isolation.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <optional>
#include <span>
#include <string_view>
#include <sys/syscall.h>
#include <unistd.h>

namespace vecops::comm {
namespace [[gnu::visibility("hidden")]] collective {

using shm::add;
using shm::mul;

struct CopyShape {
  static size_t chunk_bytes_for(size_t bytes, const Options& options) noexcept {
    return options.small_copy && bytes <= options.small_copy->max_bytes
        ? options.small_copy->chunk_bytes : options.chunk_bytes;
  }
  size_t bytes = 0, run = 1, extent = 0, rows = 0, element_bytes;
  size_t cpu_tasks = 0;
  bool dma_rows = false;
  std::optional<size_t> regular_row_stride;
  std::vector<int64_t> sizes, strides, packed_strides;
  std::vector<size_t> dma_offsets;
  CopyShape(const Layout& layout, const Options& options, size_t dma_row_limit=0)
      :element_bytes(layout.element_bytes) {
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
    rows=bytes/run;
    cpu_tasks = tasks(chunk_bytes_for(bytes,options));
    extent=run;
    if (!prefix) {
      dma_rows=true;
      return;
    }
    sizes=layout.sizes;
    strides=layout.strides;
    packed_strides.resize(sizes.size());
    size_t packed=1, row_width=1;
    bool regular=true;
    for (size_t d=sizes.size();d--;) {
      const auto size=static_cast<size_t>(sizes[d]);
      if (size>1 && packed>static_cast<size_t>(INT64_MAX))
        throw std::overflow_error("packed collective stride exceeds the layout range");
      packed_strides[d]=size>1 ? static_cast<int64_t>(packed) : 0;
      packed=mul(packed,size);
      if (d>=prefix || size==1) continue;
      const auto stride=mul(strides[d],element_bytes);
      extent=add(extent,mul(size-1,stride));
      if (!regular_row_stride) regular_row_stride=stride;
      regular&=stride%row_width==0 && stride/row_width==*regular_row_stride;
      row_width=mul(row_width,size);
    }
    if (!regular) regular_row_stride.reset();
    constexpr std::size_t max_dma_dimensions=5;
    if(rows>dma_row_limit || layout.sizes.size()>max_dma_dimensions || run<layout.element_bytes ||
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
    dma_offsets=row_offsets();
  }
  // DMA requires an explicit bounded row list. CPU copies use the affine
  // views directly. Output validation only enumerates irregular views that
  // cannot be proved disjoint from their stride ordering.
  std::vector<size_t> row_offsets() const {
    std::vector<size_t> result(rows);
    if (regular_row_stride) {
      for (size_t row=0;row<rows;++row) result[row]=row*(*regular_row_stride);
    } else {
      for (size_t row=0;row<rows;++row) {
        size_t index=row*(run/element_bytes),offset=0;
        for (size_t d=sizes.size();d--;) {
          const auto size=static_cast<size_t>(sizes[d]);
          offset+=index%size*static_cast<size_t>(strides[d]);
          index/=size;
        }
        result[row]=offset*element_bytes;
      }
    }
    return result;
  }
  bool disjoint_rows() const {
    if (rows<=1) return true;
    if (regular_row_stride) return *regular_row_stride>=run;
    if (dma_rows) return true;
    std::vector<std::pair<size_t,size_t>> axes;
    size_t dense=1;
    for (size_t d=sizes.size();d--;) {
      const auto size=static_cast<size_t>(sizes[d]);
      if (size==1) continue;
      if (!strides[d]) return false;
      if (mul(dense,element_bytes)<run) {
        dense=mul(dense,size);
      } else {
        axes.emplace_back(mul(strides[d],element_bytes),size);
      }
    }
    std::sort(axes.begin(),axes.end());
    size_t span=run;
    for (const auto& [stride,count]:axes) {
      if (stride<span) {
        auto offsets=row_offsets();
        std::sort(offsets.begin(),offsets.end());
        for (size_t i=1;i<offsets.size();++i)
          if (offsets[i]-offsets[i-1]<run) return false;
        return true;
      }
      span=add(span,mul(count-1,stride));
    }
    return true;
  }
  size_t tasks(size_t chunk) const {
    if (!bytes) return 0;
    const size_t count = 1 + (bytes - 1) / chunk;
    return rows==1 ? count : std::min(count,rows);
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
  std::span<const Job> jobs;
  size_t count;
  const detail::CopyBackend* copy;
  size_t destination_alignment = 1;
  std::span<WorkerTiming> worker_timing{};
  const char* trace_site="shm.copy_lane";
  struct DenseTail {
    std::span<const VecopsByteCopyRangeV1> ranges{};
    const Options* options=nullptr;
    size_t count=0;
    size_t isolation=1;

    size_t tasks(size_t bytes) const noexcept {
      return 1+(bytes-1)/CopyShape::chunk_bytes_for(bytes,*options);
    }
  } direct{};
  static void work(void* opaque, uint32_t lane, uint32_t lanes) noexcept {
    run<false>(opaque,lane,lanes);
  }
  static void profiled_work(void* opaque,uint32_t lane,uint32_t lanes) noexcept {
    run<true>(opaque,lane,lanes);
  }
  static void fused_work(void* opaque,uint32_t lane,uint32_t lanes) noexcept {
    run<false,false,true>(opaque,lane,lanes);
  }
  static void profiled_fused_work(void* opaque,uint32_t lane,uint32_t lanes) noexcept {
    run<true,false,true>(opaque,lane,lanes);
  }
  /** Recover the CPU ranges of jobs prepared for DMA. Empty jobs contribute
   * no work, and CPU jobs already ran in the ordinary batch. */
  static size_t fallback_tasks(std::span<const Job> jobs) {
    size_t tasks=0;
    for (const auto& job:jobs)
      tasks=add(tasks,fallback_tasks(job));
    return tasks;
  }
  static void fallback_work(void* opaque,uint32_t lane,uint32_t lanes) noexcept {
    run<false,true>(opaque,lane,lanes);
  }
private:
  static size_t fallback_tasks(const Job& job) noexcept {
    return job.tasks ? 0 : job.shape->cpu_tasks;
  }
  template<bool profiled,bool fallback=false,bool fused=false>
  static void run(void* opaque,uint32_t lane,uint32_t lanes) noexcept {
    const auto& batch=*static_cast<Batch*>(opaque);
    const size_t begin=batch.count*lane/lanes, end=batch.count*(lane+1)/lanes;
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
    const auto dense=[&](char* destination,const char* source,size_t bytes,size_t first,
                         size_t last,size_t tasks,size_t alignment,auto&& copy) {
      size_t a=bytes*first/tasks,b=bytes*last/tasks;
      if (alignment>1) {
        const auto address=reinterpret_cast<uintptr_t>(destination);
        const auto mask=alignment-1;
        a-=std::min(a,(address+a)&mask);
        if (last<tasks) b-=std::min(b,(address+b)&mask);
      }
      if (a<b) copy(destination+a,source+a,b-a);
    };
    size_t base=0;
    if (begin<end) {
      const detail::phase_trace::Scope timing(detail::phase_trace::Kind::cpu,
          fallback ? "shm.sdma_fallback_copy" : batch.trace_site);
      for (const auto& job:batch.jobs) {
        const auto tasks=fallback ? fallback_tasks(job) : job.tasks;
        const size_t first=begin>base ? begin-base:0;
        const size_t last=std::min(end>base ? end-base:0,tasks);
        if (first<last) {
          const auto& s=*job.shape;
          if (s.rows==1) {
            dense(job.destination,job.source,s.bytes,first,last,tasks,batch.destination_alignment,
                [&](char* out,const char* in,size_t bytes) {
                  perform([&]{batch.copy->bytes(out,in,bytes);});
                });
          } else {
            const auto elements=s.run/s.element_bytes;
            const auto start=s.rows*first/tasks*elements;
            const auto stop=s.rows*last/tasks*elements;
            perform([&]{batch.copy->layout({job.destination,job.source,s.sizes.data(),
                (job.pack ? s.packed_strides : s.strides).data(),
                (job.pack ? s.strides : s.packed_strides).data(),
                s.sizes.size(),s.element_bytes,start,stop});});
          }
        }
        base+=tasks;
        if (base>=end) break;
      }
    }
    if constexpr (fused) {
      const size_t start=batch.direct.count*lane/lanes;
      const size_t stop=batch.direct.count*(lane+1)/lanes;
      if (start==stop) return;
      base=0;
      for (const auto& range:batch.direct.ranges) {
        const auto tasks=batch.direct.tasks(range.bytes);
        const size_t first=start>base ? start-base:0;
        const size_t last=std::min(stop>base ? stop-base:0,tasks);
        if (first<last) {
          dense(static_cast<char*>(range.destination),static_cast<const char*>(range.source),
                range.bytes,first,last,tasks,batch.direct.isolation,[&](char* out,const char* in,size_t bytes) {
                  const detail::phase_trace::Scope timing(detail::phase_trace::Kind::cpu,"eager.direct_copy_lane");
                  perform([&]{batch.copy->bytes(out,in,bytes);});
                });
        }
        base+=tasks;
        if (base>=stop) break;
      }
    }
  }
};

} // namespace collective
} // namespace vecops::comm
