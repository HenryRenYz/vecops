// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once
#include "vecops/comm/details/PhaseTrace.h"

#include "Mapping.h"
#include "vecops/comm/Communication.h"

#include <map>

namespace vecops::comm {
namespace [[gnu::visibility("hidden")]] shm {

// Immutable topology plans are shared by communicator and page exchanges.
// Each phase owns independent rank-local signals and an epoch.
struct RankRendezvous {
  struct Phase {
    std::unique_ptr<barriers::Binding> binding;
    barriers::Binding::Lane lane;
  };
  std::vector<Phase> phases;

  void bind(const std::shared_ptr<const barriers::Plan>& plan, std::span<const Mapping> peers,
            unsigned rank, size_t count) {
    const auto stride=plan->lane_bytes();
    if(count>(payload_offset-rendezvous_offset)/stride)
      throw std::invalid_argument("shared communication barrier storage exhausted");
    const barriers::WorkerId local=rank;
    auto* own=peers[rank].header.base+rendezvous_offset;
    std::memset(own,0,count*stride);
    for(size_t i=0;i<count;++i) {
      std::vector<std::byte*> owners;
      for(const auto& peer:peers)
        owners.push_back(reinterpret_cast<std::byte*>(peer.header.base+rendezvous_offset+i*stride));
      auto binding=std::make_unique<barriers::Binding>(plan,owners,std::span{&local,1});
      auto lane=binding->lane(rank);
      phases.push_back({std::move(binding),lane});
    }
  }
};

inline std::shared_ptr<const barriers::Plan> rank_barrier_plan(const Options& options, int size,
                                                       size_t page, size_t isolation) {
  std::map<std::vector<std::uint32_t>,barriers::DomainId> paths;
  std::vector<barriers::Domain> domains;
  std::vector<barriers::Worker> workers;
  std::vector<barriers::WorkerId> members;
  for(int rank=0;rank<size;++rank) {
    std::vector<std::uint32_t> path;
    for(const auto& level:options.replica_levels) path.push_back(static_cast<std::uint32_t>(level[rank]));
    auto [entry,inserted]=paths.emplace(path,static_cast<barriers::DomainId>(paths.size()));
    if(inserted) domains.push_back({entry->second,path});
    workers.push_back({static_cast<barriers::WorkerId>(rank),entry->second});
    members.push_back(static_cast<barriers::WorkerId>(rank));
  }
  barriers::Planner planner(domains,workers,page,{},isolation);
  return planner.prepare(members);
}

struct ControlWait {
  std::span<const Mapping> peers;
  std::span<const Mapping> communicator;
  std::chrono::steady_clock::time_point deadline;
  const char* failure=nullptr;

  static bool check(void* opaque) noexcept {
    auto& self=*static_cast<ControlWait*>(opaque);
    for(auto group:{self.peers,self.communicator})
      for(const auto& peer:group)
        if(load(&peer.header.termination().aborted)) {
          self.failure="vecops communication peer aborted";
          return true;
        }
    if(std::chrono::steady_clock::now()>self.deadline) {
      self.failure="vecops communication sequence timeout";
      return true;
    }
    return false;
  }
  void epoch(const uint64_t* token,uint64_t expected) {
    const detail::phase_trace::Scope timing(detail::phase_trace::Kind::wait, "shm.epoch");
    if(!barriers::detail::receive(token,expected,{this,check,true}))
      throw std::runtime_error(failure);
  }
  void rendezvous(const RankRendezvous& group,size_t phase) {
    const detail::phase_trace::Scope timing(detail::phase_trace::Kind::wait, "shm.rendezvous");
    if(!group.phases[phase].lane.wait({this,check,true}))
      throw std::runtime_error(failure?failure:"vecops communication barrier epoch overflow");
  }
};

} // namespace shm
} // namespace vecops::comm
