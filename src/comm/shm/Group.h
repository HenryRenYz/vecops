// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once

#include "Control.h"
#include "PointToPointState.h"
#include "../collective/CopyEngine.h"
#include "vecops/comm/details/AllToAll.h"
#include "vecops/platform/Isolation.h"

#include <mutex>

namespace vecops::comm {

using shm::Mapping, shm::PayloadStore, shm::PayloadWindow, shm::PayloadWire, shm::Root;
using shm::RankRendezvous, shm::ControlWait, shm::load, shm::store, shm::hint, shm::payloads;
using shm::add, shm::mul;
namespace mm=memory::model;
namespace barriers=runtime::detail::barrier;

struct [[gnu::visibility("hidden")]] Communicator::State {
  // Each isolated control word owns its whole stride before the payload.
  size_t control_stride = 0;
  size_t message_offset() const { return control_stride; }
  size_t paired_message_offset() const { return 2 * control_stride; }
  int rank, size;
  Options options;
  static constexpr size_t native_relay_phases = 4;
  size_t relay_phases() const noexcept {
    return std::max(native_relay_phases,options.replica_levels.size());
  }
  Exchange exchange;
  const VecopsThreadPoolV1* executor;
  std::vector<Mapping> peers;
  std::shared_ptr<const barriers::Plan> barrier_plan;
  detail::AllToAllPlanner all_to_all;
  std::unique_ptr<PayloadStore> payload;
  std::vector<std::weak_ptr<ExchangeBuffer>> exchanges;
  std::vector<std::weak_ptr<LocalTransferSchedule>> local_transfers;
  bool closed=false;
  std::mutex mutex;
  shm::PointToPointState p2p;
  struct CollectiveControl {
    RankRendezvous barrier;
    uint64_t epoch=0, provision_epoch=0, workspace_generation=0;
    size_t descriptor_count=0;
    std::chrono::steady_clock::time_point deadline;
  } collective;
  struct EagerPublication {
    std::vector<Root> roots;
    std::vector<std::pair<uint64_t,Root>> retired_roots;
    size_t registered_required=0;
    std::vector<size_t> registered_relays;
  } eager;
  uint64_t preparation_epoch=0;
  bool sealed=false;
  Statistics stats;
  collective::CopyEngine transfers;
  void prepare_eager_messages(size_t small_slots,size_t small_bytes,size_t slots,size_t bytes);
  void validate_message_peer(int peer,int tag) const;
  bool progress_message(shm::PointToPointState::PendingMessage&);
  void retire_overflow_messages();
  bool has_eager_publications();
  ~State();
  void wait_message_epoch(const uint64_t* token,uint64_t expected,int peer);
  void wait(const uint64_t* token, uint64_t expected) {
    ControlWait{peers,{},collective.deadline}.epoch(token,expected);
  }
  void rendezvous(size_t phase) { ControlWait{peers,{},collective.deadline}.rendezvous(collective.barrier,phase); }
  bool covers(size_t required,const std::vector<size_t>& needed) const {
    const auto own=peers[rank].header;
    const size_t capacity=load(&own.publication().capacity);
    if(required>capacity)return false;
    for(size_t source=0;source<needed.size();++source)
      if(needed[source]>payloads(own)[source+1].bytes)return false;
    return true;
  }
  void reserve(size_t required,const std::vector<size_t>& needed={},bool exact_capacity=false) {
    if(covers(required,needed))return;
    auto& own=peers[rank];
    const size_t cap=load(&own.header.publication().capacity);
    if(sealed)throw std::runtime_error("vecops comm sealed capacity exceeded; prepare first");
    size_t next=std::max(cap,payload->page);
    if(exact_capacity) {
      const auto pages=required/payload->page+(required%payload->page!=0);
      next=std::max(next,mul(pages,payload->page));
    } else {
      const auto minimum=cap?required:std::max(required,options.initial_capacity);
      while(next<minimum)next=mul(next,2);
    }
    std::vector<PayloadWire> descriptors(size+1);
    std::copy_n(payloads(own.header),size+1,descriptors.begin());
    // All slots retain the primary capacity as their virtual stride. Only
    // the primary publication needs its full size. A relay stores one
    // AllGather source, independent of the largest AllToAll inbox.
    eager.roots.resize(size+1);
    std::vector<Root> replacements(size+1);
    if(next!=cap) {
      replacements[0]=payload->allocate(next,descriptors[0],next);
      for(size_t source=1;source<descriptors.size();++source)
        if(descriptors[source].physical_page && next%descriptors[source].physical_page)
          replacements[source]=payload->allocate(descriptors[source].bytes,descriptors[source],next);
    }
    for(size_t source=0;source<needed.size();++source) {
      auto& wire=descriptors[source+1];
      if(needed[source]<=wire.bytes)continue;
      const size_t bytes=mul(add(needed[source],payload->page-1)/payload->page,payload->page);
      if(bytes>next)throw std::logic_error("relay payload exceeds publication stride");
      replacements[source+1]=payload->allocate(bytes,wire,next);
    }
    for(size_t index=0;index<replacements.size();++index) {
      if(!replacements[index].allocation)continue;
      if(!eager.roots[index].backing.empty())
        eager.retired_roots.emplace_back(std::max<uint64_t>(1,collective.epoch),std::move(eager.roots[index]));
      eager.roots[index]=std::move(replacements[index]);
    }
    std::copy(descriptors.begin(),descriptors.end(),payloads(own.header));
    store(&own.header.publication().capacity,next);
    store(&own.header.publication().payload_generation,load(&own.header.publication().payload_generation)+1);
    own.map_data(*payload,next,size+1);
    ++stats.capacity_growths;
  }

};

} // namespace vecops::comm
