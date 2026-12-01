// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#include "Plan.h"
#include "../shm/Group.h"

namespace vecops::comm {

void Plan::State::prepare_all_to_all() {
  if(inputs.empty())return;
  const auto bytes=inputs.front().bytes;
  const auto packed=[&](const auto& shape) {
    return shape.bytes==bytes && shape.offsets.size()==1 && shape.offsets.front()==0;
  };
  if(bytes && std::ranges::all_of(inputs,packed) && std::ranges::all_of(outputs,packed)) {
    const auto& state=*owner->state_;
    if(!state.transfers.dma)
      all_to_all=state.all_to_all.prepare(owner->rank(),bytes,true,true,true);
    if(!all_to_all.push_waves.empty()) push_jobs.reserve(inputs.size());
  }
}

bool Plan::State::build_local_all_to_all(const void* source,void* destination) {
  const auto& input=inputs.front();
  const auto& output=outputs.front();
  if(!source || !destination || input.bytes!=output.bytes ||
     input.offsets.size()!=1 || output.offsets.size()!=1)
    return false;
  if(source==destination)return true;
  const auto from=reinterpret_cast<uintptr_t>(source);
  const auto to=reinterpret_cast<uintptr_t>(destination);
  if(std::max(from,to)-std::min(from,to)<input.bytes)
    return false;
  jobs.push_back({&input,static_cast<const char*>(source),static_cast<char*>(destination),
                  true,0,0});
  return true;
}

} // namespace vecops::comm
