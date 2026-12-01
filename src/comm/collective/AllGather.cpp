// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#include "Plan.h"
#include "../shm/Group.h"
#include "vecops/comm/details/ReplicaRouting.h"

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

void Plan::State::prepare_gather_relays() {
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
