// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once

#include "../shm/Mapping.h"
#include "CopyBatch.h"
#include "Reduction.h"
#include "vecops/comm/details/AllToAll.h"

#include <mutex>

namespace vecops::comm {

using collective::CopyShape, collective::Job;
using shm::PayloadWindow, shm::Root, shm::WorkspaceStop;
using shm::load, shm::store, shm::wait_stopped, shm::retain_unproven;

struct [[gnu::visibility("hidden")]] Plan::State {
  std::shared_ptr<Communicator> owner;
  Specification spec;
  std::vector<CopyShape> inputs, outputs;
  std::vector<size_t> send_offsets, receive_offsets;
  std::vector<Job> jobs;
  std::vector<Job> push_jobs;
  detail::AllToAllPlanner::Schedule all_to_all;
  bool use_push_waves=false, direct_local_all_to_all=false;
  std::vector<CopyShape> relay_shapes;
  std::vector<uint64_t> validated_descriptors;
  std::vector<size_t> remote_inbox_offsets;
  std::vector<const void*> borrowed;
  std::vector<int> origins;
  std::vector<uint8_t> replicas;
  size_t descriptor_id=0, required=0, largest=0;
  std::optional<collective::ReductionShards> reduction_shards;
  bool relay=false;
  bool skip_root_broadcast_copy=false;
  size_t interleaved_rows=0,interleaved_stride=0;
  size_t packed_row_alignment=0;
  size_t team_tasks=0;
  uint64_t team_epoch=0;
  bool team_rows=false;
  std::vector<int> copy_levels;
  std::vector<std::vector<int>> relay_targets;
  struct NativeCopy {
    int shard, publisher;
    bool replica;
    LocalTransferMethod method;
  };
  struct NativeRead {
    int publisher = -1;
    bool replica = false;
    LocalTransferMethod method = LocalTransferMethod::native;
  };
  std::vector<std::vector<NativeCopy>> native_relay_copies;
  std::vector<NativeRead> native_readers;
  uint64_t native_route_signature = 0;
  bool scoped_gather_route = false;
  void lower_gather_route();
  template<class Address,class Pool>
  void build_native_relay_jobs(size_t level,const Address& address,const Pool& pool);
  std::vector<size_t> relay_needed;
  explicit State(std::shared_ptr<Communicator> comm, Specification value);
  void prepare_gather_rows();
  void prepare_gather_relays();
  void prepare_all_to_all();
  bool build_local_all_to_all(const void* source,void* destination);

  template<class Address>
  void build_push_jobs(const void* const* sources,const std::vector<size_t>& offsets,const Address& address);
  void build_inbox_outputs(void* const* destinations,char* inbox);
  template<class Address,class Pool>
  void build_relay_jobs(size_t level,const std::vector<int>& groups,int rank,const Address& address,const Pool& pool);
  template<class Address,class Pool>
  void build_gather_outputs(void* const* destinations,bool borrow_outputs,const Address& address,const Pool& pool);
  void select_gather_rows(bool same_pool_cpu,bool dma_available,Statistics& stats);
};

struct [[gnu::visibility("hidden")]] CollectiveWorkspace::State {
  struct Site {
    uint64_t logical_site=0;
    size_t descriptor=0;
    std::vector<char*> primary;
    std::vector<std::vector<char*>> relays;
    std::vector<std::string> primary_pools;
    std::vector<std::vector<std::string>> relay_pools;
    std::vector<size_t> inbox_offsets;
    bool push_waves=false;
    bool uniform_primary_pool=false;
    bool split_payload=false;
    bool retire_before_reuse=false;
  };
  std::shared_ptr<Communicator> owner;
  uint64_t generation=0;
  std::vector<Site> sites;
  std::vector<WorkspaceStop> stops;
  std::vector<std::unique_ptr<PayloadWindow>> windows;
  std::vector<Root> roots;
  std::mutex close_mutex;
  bool live=false;

  void unbind_local() {
    windows.clear();
    store(stops[owner->rank()].word,1);
  }
  ~State();
};

} // namespace vecops::comm
