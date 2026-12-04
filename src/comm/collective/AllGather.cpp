// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#include "Plan.h"
#include "../shm/Group.h"
#include "vecops/comm/details/ReplicaRouting.h"
#include "vecops/comm/TransferPlan.h"

namespace vecops::comm {

void Plan::State::prepare_gather_rows() {
  // Cold proof of a regular peer-interleaved destination. Ragged/irregular
  // shapes retain generic scheduling; runtime checks only pointer rebinding.
  if(outputs.size()>1) {
    const auto& first=outputs.front();
    bool regular=first.run>0 && first.offsets.size()>1 && first.offsets[0]==0;
    const size_t stride=regular?first.offsets[1]:0;
    const size_t packed=mul(outputs.size(),first.run);
    regular &= stride>=packed;
    if(first.run>256) {
      const auto line=platform::isolation().line_bytes;
      // Within one locality, a resident team can parallelize complete packed
      // output rows even when the generic peer jobs contain few copy chunks.
      regular &= stride==packed && first.run%line==0;
      if(regular)packed_row_alignment=line;
    }
    if(regular)for(size_t row=0;row<first.offsets.size();++row)
      regular &= first.offsets[row]==mul(row,stride);
    if(regular)for(const auto& shape:outputs)
      regular &= shape.run==first.run && shape.offsets==first.offsets;
    if(regular){interleaved_rows=first.offsets.size();interleaved_stride=stride;}
  }
}

void Plan::State::lower_gather_route() {
  const auto& route=*spec.gather_route;
  const auto rank=owner->rank();
  std::vector<bool> intermediate(route.transfers.size(),false);
  std::vector<size_t> stages(route.transfers.size(),0);
  native_readers.resize(outputs.size());
  uint64_t signature=1469598103934665603ULL;
  const auto hash=[&](uint64_t value){signature=(signature^value)*1099511628211ULL;};
  for (size_t i=0;i<route.transfers.size();++i) {
    const auto& edge=route.transfers[i];
    if (edge.kind!=TransferKind::local || edge.source.rank<0 || edge.source.rank>=owner->size() ||
        edge.destination.rank<0 || edge.destination.rank>=owner->size() ||
        edge.source.offset || edge.destination.offset || !edge.destination.output ||
        edge.destination.tensor>=outputs.size() || outputs[edge.destination.tensor].bytes!=edge.bytes ||
        edge.source.output!=edge.dependency.has_value())
      throw std::invalid_argument("native AllGather cannot lower the selected endpoint extent");
    if (edge.dependency) {
      const auto parent=*edge.dependency;
      if (parent>=i || route.transfers[parent].destination!=edge.source)
        throw std::invalid_argument("native AllGather has an unbound relay producer");
      intermediate[parent]=true;
      stages[i]=stages[parent]+1;
    } else if (edge.source.tensor || edge.destination.tensor!=static_cast<size_t>(edge.source.rank)) {
      throw std::invalid_argument("native AllGather has an unexpected source shard");
    }
    hash(edge.source.rank);
    hash(edge.destination.rank);
    hash(edge.destination.tensor);
    hash(edge.bytes);
    hash(edge.dependency ? 1+*edge.dependency : 0);
    hash(static_cast<uint64_t>(edge.local_method));
    hash(edge.read_passes);
  }
  for (size_t i=0;i<route.transfers.size();++i) {
    const auto& edge=route.transfers[i];
    const auto shard=edge.destination.tensor;
    const auto stage=stages[i];
    if (intermediate[i]) {
      if (edge.local_method == LocalTransferMethod::readonly_view)
        throw std::invalid_argument("native AllGather relay requires materialized storage");
      if (stage>=owner->state_->relay_phases())
        throw std::invalid_argument("native AllGather relay depth exceeds available phases");
      if (native_relay_copies.size()<=stage) native_relay_copies.resize(stage+1);
    }
    if (edge.destination.rank!=rank) continue;
    auto& reader=native_readers[shard];
    if (reader.publisher>=0) throw std::invalid_argument("native AllGather has more than one output producer");
    if (intermediate[i]) {
      native_relay_copies[stage].push_back({static_cast<int>(shard),edge.source.rank,edge.source.output,
                                          edge.local_method});
      relay_needed[shard]=edge.bytes;
      reader={rank,true};
    } else {
      reader={edge.source.rank,edge.source.output,edge.local_method};
      // The borrowed entry point can still materialize a terminal edge into
      // this receiver's local snapshot storage before passing its address
      // to the consumer. Those slots must be charged even for eager use.
      if(edge.local_method==LocalTransferMethod::cpu_copy || edge.local_method==LocalTransferMethod::sdma)
        relay_needed[shard]=edge.bytes;
    }
  }
  for (size_t shard=0;shard<outputs.size();++shard) {
    if (native_readers[shard].publisher<0) {
      if (outputs[shard].bytes) throw std::invalid_argument("native AllGather has no output producer");
      native_readers[shard]={static_cast<int>(shard),false};
    }
  }
  native_route_signature=signature;
  relay=!native_relay_copies.empty();
}

void Plan::State::prepare_gather_relays() {
  if (spec.gather_route) {
    lower_gather_route();
    return;
  }
  // Immutable for every lane: it must not depend on a leader publication
  // between ready and the following copy-preparation barrier.
  relay=spec.gather_receivers.empty() && owner->state_->options.relay &&
        largest>=owner->state_->options.relay_threshold;
  if(relay) {
    std::vector<uint64_t> bytes;bytes.reserve(outputs.size());
    for(const auto& output:outputs)bytes.push_back(output.bytes);
    for(const auto& partition:owner->state_->options.replica_levels)
      relay_targets.push_back(detail::balanced_relay_targets(partition,owner->rank(),bytes));
    for(size_t level=0;level<relay_targets.size();++level)if(copy_levels[level])
      for(size_t source=0;source<relay_needed.size();++source)
        if(relay_targets[level][source]==owner->rank())relay_needed[source]=outputs[source].bytes;
  }
}

} // namespace vecops::comm
