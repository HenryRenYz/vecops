// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once

#include "Plan.h"

namespace vecops::comm {

template<class Address>
void Plan::State::build_push_jobs(const void* const* sources,const std::vector<size_t>& offsets,
                                 const Address& address) {
  auto& publish=use_push_waves?push_jobs:jobs;
  publish.clear();
  for(size_t peer=0;peer<inputs.size();++peer)
    publish.push_back({&inputs[peer],static_cast<const char*>(sources[peer]),
                       address(peer)+offsets[peer],true,0,static_cast<int>(peer)});
}

inline void Plan::State::build_inbox_outputs(void* const* destinations,char* inbox) {
  for(size_t source=0;source<outputs.size();++source)
    jobs.push_back({&outputs[source],inbox+receive_offsets[source],
                    static_cast<char*>(destinations[source]),false,0});
}

template<class Address,class Pool>
void Plan::State::build_relay_jobs(size_t level,const std::vector<int>& groups,int rank,
                                  const Address& address,const Pool& pool) {
  jobs.clear();
  for(size_t source=0;source<groups.size();++source) {
    if(groups[source]==groups[rank])continue;
    const int rep=relay_targets[level][source];
    const int origin=origins[source];
    const auto slot=source+1;
    const auto source_slot=replicas[source]?slot:0;
    const char* from=address(origin,source_slot);
    char* to=address(rep,slot);
    if(rep==rank && from!=to)
      jobs.push_back({&relay_shapes[source],from,to,true,0,origin,LocalTransferMethod::native,
                      pool(origin,source_slot),pool(rank,slot)});
    origins[source]=rep;replicas[source]=1;
  }
}

template<class Address,class Pool>
void Plan::State::build_native_relay_jobs(size_t level,const Address& address,const Pool& pool) {
  jobs.clear();
  const int rank=owner->rank();
  for (const auto& copy:native_relay_copies[level]) {
    const auto slot=static_cast<size_t>(copy.shard)+1;
    const auto source_slot=copy.replica ? slot : 0;
    jobs.push_back({&relay_shapes[copy.shard],address(copy.publisher,source_slot),
                    address(rank,slot),true,0,copy.publisher,copy.method,
                    pool(copy.publisher,source_slot),pool(rank,slot)});
  }
}

template<class Address,class Pool>
void Plan::State::build_gather_outputs(void* const* destinations,bool borrow_outputs,
                                      const Address& address,const Pool& pool) {
  for(size_t source=0;source<outputs.size();++source) {
    const auto reader=spec.gather_route ? native_readers[source] : NativeRead{
        replicas[source] ? origins[source] : static_cast<int>(source), replicas[source]!=0};
    const int publisher=reader.publisher;
    const auto slot=reader.replica ? source+1 : 0;
    const char* base=address(publisher,slot);
    borrowed[source]=base;
    if(borrow_outputs) {
      if((reader.method==LocalTransferMethod::cpu_copy || reader.method==LocalTransferMethod::sdma) &&
         outputs[source].bytes) {
        const auto rank=owner->rank();
        auto* local=address(rank,source+1);
        jobs.push_back({&relay_shapes[source],base,local,true,0,publisher,reader.method,
                        pool(publisher,slot),pool(rank,source+1)});
        borrowed[source]=local;
      }
    } else {
      // This entry point promises a materialized destination. A caller of
      // consume() can borrow the published range instead.
      const auto method=reader.method==LocalTransferMethod::readonly_view
          ? LocalTransferMethod::cpu_copy : reader.method;
      jobs.push_back({&outputs[source],base,static_cast<char*>(destinations[source]),false,0,
                      publisher,method,pool(publisher,slot)});
    }
  }
}

inline void Plan::State::select_gather_rows(bool same_pool_cpu,bool dma_available,Statistics& stats) {
  if(!interleaved_rows || jobs.size()<2)return;
  if(dma_available &&
     std::ranges::any_of(jobs,[](const Job& job){return job.method==LocalTransferMethod::sdma;}))return;
  const auto first=reinterpret_cast<uintptr_t>(jobs.front().destination);
  team_rows=!packed_row_alignment || (same_pool_cpu && !relay && first%packed_row_alignment==0);
  const auto run=jobs.front().shape->run;
  for(size_t peer=0;peer<jobs.size();++peer)
    team_rows &= reinterpret_cast<uintptr_t>(jobs[peer].destination)==first+peer*run;
  if(team_rows) {
    const auto bytes=shm::mul(shm::mul(interleaved_rows,run),jobs.size());
    stats.copy_bytes+=bytes;
    stats.row_copy_bytes+=bytes;
    ++stats.row_copy_calls;
  }
}

} // namespace vecops::comm
