// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once

#include "vecops/comm/TransferPlan.h"

#include <algorithm>
#include <map>
#include <mutex>
#include <set>
#include <string_view>
#include <tuple>

namespace vecops::comm::collective {

/** Chooses a CPU/device materialization only with comparable calibrated
 * methods and single-pool endpoint proofs. All callers still enforce their
 * own shape, alignment, DMA queue, and completion constraints.
 */
class [[gnu::visibility("hidden")]] Materialization {
public:
  void bind(const memory::model::MemoryRuntime& runtime,
            const memory::model::ResourceView& view, int device) {
    const auto device_path="/dev/sdma"+std::to_string(device);
    std::string agent;
    for(const auto& binding:runtime.describe_bindings()) {
      const auto id=binding.labels.find("device");
      if(binding.backend!="linux_sdma" || id==binding.labels.end() || id->second!=device_path ||
         std::ranges::find(view.executable_agents,binding.object)==view.executable_agents.end())
        continue;
      if(!agent.empty())return;
      agent=binding.object;
    }
    if(agent.empty())return;
    const auto& samples=runtime.performance().cases;
    for(const auto& method:view.graph.methods)
      for(const auto& route:method.routes)
        if(route.agent==agent && std::ranges::any_of(samples,[&](const auto& sample) {
          return sample.method==method.id && sample.route==route.id && sample.operation=="copy" &&
                 (!sample.executor || sample.executor==route.controller || sample.executor==route.agent);
        }))
          calibrated_sources_.insert(route.source);
    if(calibrated_sources_.empty())return;
    runtime_=&runtime;
    view_=&view;
    agent_=std::move(agent);
  }

  bool uses_calibration() const noexcept {return runtime_!=nullptr;}

  LocalTransferMethod choose(std::string_view source_pool,const void* target,std::size_t bytes,
                             std::string_view target_pool={}) {
    constexpr auto native=LocalTransferMethod::native;
    if(!calibrated_sources_.contains(source_pool) || !bytes)return native;
    if(target_pool.empty()) {
      // Observe the exact current range. A prior invocation's VA is not a
      // placement proof for this invocation.
      using namespace memory::model;
      const ExternalMemoryView range{"comm-copy-target",{"host",reinterpret_cast<uintptr_t>(target)},
                                     bytes,std::nullopt,{},false,std::nullopt};
      auto observed=runtime_->observe_external(*view_,range);
      if(!observed)return native;
      const auto& receipt=std::get<ResidencyObservation>(observed.state);
      if(!receipt.complete || receipt.observed_placement.size()!=1)return native;
      const auto& placed=receipt.observed_placement.front();
      if(placed.offset_bytes || placed.size_bytes!=bytes)return native;
      return compare(source_pool,placed.pool,bytes);
    }
    return compare(source_pool,target_pool,bytes);
  }

private:
  LocalTransferMethod compare(std::string_view source,std::string_view target,std::size_t bytes) {
    using Key=std::tuple<std::string_view,std::string_view,std::size_t>;
    std::lock_guard lock(mutex_);
    const auto found=decisions_.find(Key{source,target,bytes});
    if(found!=decisions_.end())return found->second;
    const std::string src(source),dst(target);
    const auto method=calibrated_materialization(runtime_->costs(),runtime_->performance(),*view_,
                                                  src,dst,agent_,bytes,.05);
    decisions_.emplace(std::tuple{src,dst,bytes},method);
    return method;
  }

  const memory::model::MemoryRuntime* runtime_=nullptr;
  const memory::model::ResourceView* view_=nullptr;
  std::string agent_;
  std::set<std::string,std::less<>> calibrated_sources_;
  std::mutex mutex_;
  std::map<std::tuple<std::string,std::string,std::size_t>,LocalTransferMethod,std::less<>> decisions_;
};

} // namespace vecops::comm::collective
