// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once

#include "CopyBatch.h"
#include "Materialization.h"
#include "SdmaProgress.h"
#include "vecops/platform/Isolation.h"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/syscall.h>
#include <unistd.h>

namespace vecops::comm {
namespace [[gnu::visibility("hidden")]] collective {

namespace mm = memory::model;

struct CopyEngine {
  size_t sdma_min_bytes=0;
  std::shared_ptr<SdmaProgress> dma;
  std::vector<DmaRegion> dma_regions;
  std::vector<int> dma_devices;
  Materialization materialization;
  const detail::CopyBackend* backend=&detail::copy_backend();
  bool dma_started=false;
  size_t team_dma_fallback_tasks=0;
  static bool profile_phases() noexcept {
    static const bool enabled=[] {
      const auto* value=std::getenv("VECOPS_COMM_PROFILE_PHASES");
      return value && std::strcmp(value,"1")==0;
    }();
    return enabled;
  }
  enum class DmaCompletion { immediate, deferred, cancelled };
  bool dma_placement(const void* address,size_t bytes,const Options& options,size_t page) const {
    if(options.sdma_numa_nodes.empty())return true;
    // Query without faulting pages. Policy is intentionally conservative
    // for missing residency and disjoint/interleaved mappings.
    constexpr size_t probe_stride=2<<20;
    const auto first=reinterpret_cast<uintptr_t>(address);
    std::array<void*,32> pages;
    std::array<int,32> nodes;
    size_t offset=0;
    for(;;) {
      size_t count=0;
      bool last=false;
      while(count<pages.size()) {
        pages[count++]=reinterpret_cast<void*>((first+offset)&~(page-1));
        last=offset==bytes-1;
        if(last)break;
        offset=std::min(bytes-1,offset+probe_stride);
      }
      if(syscall(SYS_move_pages,0,count,pages.data(),nullptr,nodes.data(),0))return false;
      for(size_t i=0;i<count;++i)
        if(nodes[i]<0 || std::find(options.sdma_numa_nodes.begin(),options.sdma_numa_nodes.end(),
                                   static_cast<unsigned>(nodes[i]))==options.sdma_numa_nodes.end())return false;
      if(last)return true;
    }
  }
  void start_dma(std::chrono::steady_clock::time_point deadline) {
    if (!dma_regions.empty()) {
      const auto transfer_deadline=std::min(deadline,std::chrono::steady_clock::now()+std::chrono::seconds(5));
      dma->start(dma_regions,transfer_deadline);
      dma_started=true;
    }
  }
  void cancel_dma(Statistics& stats,shm::Header own) noexcept {
    if (dma_started)(void)finish_dma(stats,own,DmaCompletion::cancelled);
    else dma_regions.clear();
  }
  /** Reap the DMA receipt. True permits CPU recovery of its prepared jobs.
   * A cancelled invocation drains the device without starting CPU work. */
  [[nodiscard]] bool finish_dma(Statistics& stats,shm::Header own,
                                DmaCompletion completion=DmaCompletion::immediate) noexcept {
    if (dma_regions.empty()) return false;
    bool fallback=false;
    switch(dma->finish()) {
    case mm::details::DmaResult::completed: {
      uint64_t bytes=0;
      for (const auto& region:dma_regions) bytes+=region.row_bytes*region.rows();
      ++stats.sdma_batches;
      stats.sdma_bytes+=bytes;
      if(completion==DmaCompletion::deferred) {
        ++stats.sdma_deferred_batches;
        stats.sdma_deferred_bytes+=bytes;
      }
      break;
    }
    case mm::details::DmaResult::unavailable:
      ++stats.sdma_fallbacks;
      fallback=completion!=DmaCompletion::cancelled;
      dma.reset();
      break;
    case mm::details::DmaResult::unsafe:
      // The synchronous ABI borrows raw pointers. It cannot release them or
      // report stopped to peers while an unconfirmed device may access them.
      shm::store(&own.termination().aborted,1);
      std::fputs("vecops: SDMA did not certify completion; aborting the rank\n",stderr);
      std::abort();
    }
    dma_started=false;
    dma_regions.clear();
    return fallback;
  }
  void batch(std::vector<Job>& jobs, unsigned copy_lanes, const Options& options,
             Statistics& stats, size_t page, const VecopsThreadPoolV1* executor,
             std::chrono::steady_clock::time_point deadline, shm::Header own) {
    const auto tasks=prepare_batch(jobs,options,stats,page);
    const auto copy=[&](size_t count,VecopsParallelTaskFn work) {
      if (!count) return;
      Batch b{jobs,count,backend};
      const uint32_t lanes=std::min<size_t>(copy_lanes?copy_lanes:options.threads,count);
      if(executor && lanes>1) {
        char message[512]{}; VecopsError error{sizeof(VecopsError),0,message,sizeof(message),0};
        if(executor->parallel_for(executor->context,lanes,&b,work,&error))
          throw std::runtime_error(std::string("vecops comm executor: ")+message);
      } else work(&b,0,1);
    };
    start_dma(deadline);
    try {
      copy(tasks,Batch::work);
    } catch (...) {
      cancel_dma(stats,own);
      throw;
    }
    if (finish_dma(stats,own)) copy(Batch::fallback_tasks(jobs),Batch::fallback_work);
  }
  /** Execute a prepared batch on the current team. The existing completion
   * join publishes the DMA result. Only recovery adds a second join. */
  template<class Sync>
  void batch_on_team(Batch batch,uint32_t lane,uint32_t lane_limit,Statistics& stats,
                     std::chrono::steady_clock::time_point deadline,shm::Header own,Sync&& sync) {
    const auto run=[&](VecopsParallelTaskFn work) {
      const uint32_t lanes=std::min<size_t>(lane_limit,batch.count);
      if(lane<lanes)work(&batch,lane,lanes);
    };
    if(lane==0)start_dma(deadline);
    run(Batch::work);
    if(lane==0 && finish_dma(stats,own))
      team_dma_fallback_tasks=Batch::fallback_tasks(batch.jobs);
    sync();
    if(team_dma_fallback_tasks) {
      batch.count=team_dma_fallback_tasks;
      run(Batch::fallback_work);
      sync();
      // Every lane has passed the recovery decision and its writes. The
      // next batch still joins the team at its existing preparation barrier.
      if(lane==0)team_dma_fallback_tasks=0;
    }
  }
  size_t prepare_batch(std::vector<Job>& jobs,const Options& options,Statistics& stats,size_t page) {
    size_t tasks=0;
    auto dma_rows_left=dma?dma->launch_window():0;
    auto* profile=profile_phases() ? &stats : nullptr;
    if(dma)dma_regions.clear();
    for(auto& job:jobs) {
      const auto bytes=job.shape->bytes;
      job.tasks=0;
      if (!bytes) continue;
      stats.copy_bytes+=bytes;
      if(job.method==LocalTransferMethod::cpu_copy) {
        if(profile) ++profile->profile_sdma_cpu_choice;
      } else if(dma_rows_left) {
        if(try_dma(job,options,stats.sdma_device,page,dma_rows_left,profile))continue;
      } else if(profile) {
        if(dma) ++profile->profile_sdma_busy;
        else ++profile->profile_sdma_no_channel;
      }
      job.tasks=job.shape->cpu_tasks;
      tasks=add(tasks,job.tasks);
    }
    return tasks;
  }
  [[gnu::noinline]] bool try_dma(const Job& job,const Options& options,int device,
                                size_t page,size_t& dma_rows_left,Statistics* profile) {
    const auto line_mask = platform::isolation().line_bytes - 1;
    const auto src=reinterpret_cast<uintptr_t>(job.source);
    const auto dst=reinterpret_cast<uintptr_t>(job.destination);
    const auto& shape=*job.shape;
    const auto bytes=shape.bytes,rows=shape.rows,run=shape.run;
    const auto source_extent=job.pack?shape.extent:bytes;
    const auto destination_extent=job.pack?bytes:shape.extent;
    // Aligned whole cache lines keep concurrently copied CPU/DMA spans
    // disjoint even at boundaries between adjacent jobs.
    if(!qualifies_dma_shape(shape,job.peer,options,device,dma_rows_left)) {
      if(profile) {
        const auto minimum_run=options.sdma_min_strided_run_bytes.value_or(sdma_min_bytes);
        if(bytes<sdma_min_bytes || run>UINT32_MAX || (rows>1 && (!minimum_run || run<minimum_run)))
          ++profile->profile_sdma_size;
        else if(!shape.dma_rows) ++profile->profile_sdma_alignment;
        else if(rows>dma_rows_left) ++profile->profile_sdma_busy;
        else ++profile->profile_sdma_affinity;
      }
      return false;
    }
    if(((src|dst|run)&line_mask) || source_extent-1>UINTPTR_MAX-src || destination_extent-1>UINTPTR_MAX-dst ||
        (src<dst ? dst-src<source_extent : src-dst<destination_extent)) {
      if(profile) ++profile->profile_sdma_alignment;
      return false;
    }
    const auto start=profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const bool placed=dma_placement(job.source,source_extent,options,page) &&
        dma_placement(job.destination,destination_extent,options,page);
    if(profile)
      profile->profile_sdma_probe_ns+=std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now()-start).count();
    if(!placed) {
      if(profile) ++profile->profile_sdma_residency;
      return false;
    }
    if(rows==1 && job.method==LocalTransferMethod::native &&
       materialization.choose(job.source_pool,job.destination_pool,bytes)==
           LocalTransferMethod::cpu_copy) {
      if(profile)++profile->profile_sdma_cpu_choice;
      return false;
    }
    const std::span<const size_t> strided = shape.dma_offsets, packed;
    dma_regions.push_back({job.destination,job.source,run,
                           job.pack ? strided : packed, job.pack ? packed : strided});
    dma_rows_left-=rows;
    if(profile) ++profile->profile_sdma_submitted;
    return true;
  }
  bool qualifies_dma_shape(const CopyShape& shape,int peer,const Options& options,int device,
                           size_t row_budget) const noexcept {
    const auto strided_minimum=options.sdma_min_strided_run_bytes.value_or(sdma_min_bytes);
    const auto rows=shape.rows;
    return shape.dma_rows && shape.bytes>=sdma_min_bytes && shape.run<=UINT32_MAX && rows<=row_budget &&
        (rows==1 || (strided_minimum && shape.run>=strided_minimum)) &&
        (!options.sdma_cross_engine_only ||
         (peer>=0 && dma_devices[peer]>=0 && dma_devices[peer]!=device));
  }
  bool row_batch(std::vector<Job>& jobs,const std::vector<const void*>& sources,size_t rows,size_t stride,const Options& options,Statistics& stats,const VecopsThreadPoolV1* executor) {
    if(!options.row_owned_copy || !rows || jobs.size()<2)return false;
    if(dma && std::ranges::any_of(jobs,[](const Job& job){return job.method==LocalTransferMethod::sdma;}))return false;
    const size_t run=jobs.front().shape->run;
    auto* first=jobs.front().destination;
    for(size_t peer=0;peer<jobs.size();++peer)
      if(reinterpret_cast<uintptr_t>(jobs[peer].destination)!=reinterpret_cast<uintptr_t>(first)+peer*run)
        return false;
    detail::CopyRows job{sources.data(),first,jobs.size(),rows,run,stride};
    const auto work=backend->rows;
    const uint32_t lanes=std::min<size_t>(options.threads,rows);
    if(executor && lanes>1) {
      char message[512]{};VecopsError error{sizeof(VecopsError),0,message,sizeof(message),0};
      if(executor->parallel_for(executor->context,lanes,&job,work,&error))
        throw std::runtime_error(std::string("vecops comm row executor: ")+message);
    } else work(&job,0,1);
    const auto bytes=mul(mul(rows,run),jobs.size());
    stats.copy_bytes+=bytes;stats.row_copy_bytes+=bytes;++stats.row_copy_calls;
    return true;
  }
};

} // namespace collective
} // namespace vecops::comm
