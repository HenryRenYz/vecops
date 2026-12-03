// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#include "Schedules.h"
#include "../shm/Group.h"
#include "vecops/platform/CacheInfo.h"

#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <numeric>

namespace vecops::comm {
using namespace shm;
using namespace collective;

Plan::State::State(std::shared_ptr<Communicator> comm, Specification value):owner(std::move(comm)),spec(std::move(value)) {
    const auto& options = owner->state_->options;
    copy_levels=spec.copy_levels.empty()?options.copy_levels:spec.copy_levels;
    for(const auto& l:spec.inputs) inputs.emplace_back(l, options);
    for(const auto& l:spec.outputs) outputs.emplace_back(l, options);
    if(spec.operation==Operation::AllToAll)prepare_all_to_all();
    if(spec.operation==Operation::AllGather)prepare_gather_rows();
    jobs.reserve(max_ranks); relay_shapes.reserve(max_ranks);
    send_offsets.resize(max_ranks); receive_offsets.resize(max_ranks);
    validated_descriptors.assign(max_ranks,UINT64_MAX);
    remote_inbox_offsets.resize(max_ranks);
    borrowed.resize(owner->size());origins.resize(owner->size());replicas.resize(owner->size());
    for(const auto& output:outputs)
      relay_shapes.emplace_back(Layout{{static_cast<int64_t>(output.bytes)},{1},1}, options);
    size_t send=0,receive=0;
    for(size_t i=0;i<inputs.size();++i){send_offsets[i]=send;send=add(send,inputs[i].bytes);}
    for(size_t i=0;i<outputs.size();++i){receive_offsets[i]=receive;receive=add(receive,outputs[i].bytes);largest=std::max(largest,outputs[i].bytes);}
    required=std::max(send,spec.operation==Operation::AllToAll?receive:size_t(0));
    if(spec.operation==Operation::AllGather)required=std::max(required,largest);
    relay_needed.assign(owner->size(),0);
    if(spec.operation==Operation::AllGather)prepare_gather_relays();

  }

Plan::Plan(std::unique_ptr<State> state):state_(std::move(state)) {}
Plan::~Plan()=default;

std::shared_ptr<Plan> Communicator::prepare(Specification spec, bool defer_capacity) {
  const auto op=spec.operation;
  if(static_cast<uint32_t>(op)>static_cast<uint32_t>(Operation::SumFloat32))
    throw std::invalid_argument("unknown collective operation");
  if(spec.root<0 || spec.root>=state_->size) throw std::invalid_argument("invalid collective root");
  if((op==Operation::AllGather && (spec.inputs.size()!=1 || spec.outputs.size()!=static_cast<size_t>(state_->size))) ||
     (op==Operation::AllToAll && (spec.inputs.size()!=static_cast<size_t>(state_->size) || spec.outputs.size()!=static_cast<size_t>(state_->size))) ||
     ((op==Operation::Broadcast || op==Operation::SumFloat32) && (spec.inputs.size()!=1 || spec.outputs.size()!=1)) ||
     (op==Operation::Barrier && (!spec.inputs.empty() || !spec.outputs.empty())))
    throw std::invalid_argument("invalid collective tensor arity");
  if(!spec.copy_levels.empty()) {
    if(spec.copy_levels.size()!=state_->options.replica_levels.size() ||
       std::any_of(spec.copy_levels.begin(),spec.copy_levels.end(),[](int v){return v!=0 && v!=1;}))
      throw std::invalid_argument("invalid plan replica modes");
  }
  if(spec.gather_route && (op!=Operation::AllGather || !spec.copy_levels.empty() ||
                          !spec.gather_receivers.empty()))
    throw std::invalid_argument("native transfer DAG requires an unrestricted AllGather");
  if(!spec.gather_receivers.empty()) {
    const auto& readers=spec.gather_receivers;
    if(op!=Operation::AllGather || readers.front()<0 || readers.back()>=state_->size ||
       std::adjacent_find(readers.begin(),readers.end(),std::greater_equal<int>{})!=readers.end())
      throw std::invalid_argument("invalid directed gather receiver ranks");
  }
  if(spec.sum_publication_tasks && op!=Operation::SumFloat32)
    throw std::invalid_argument("sharded FP32 SUM schedule requires a SUM collective");
  auto plan=std::shared_ptr<Plan>(new Plan(std::make_unique<Plan::State>(shared_from_this(),std::move(spec))));
  if(op==Operation::Broadcast) {
    const auto& input=plan->state_->spec.inputs.front();
    const auto& output=plan->state_->spec.outputs.front();
    const auto llc=platform::cache_info().llc_bytes;
    // Keep the existing peer materialization schedule for cache-resident
    // broadcasts. For larger payloads avoid repeating an in-place root copy.
    plan->state_->skip_root_broadcast_copy=llc>0 &&
        plan->state_->inputs.front().bytes>=static_cast<size_t>(llc) &&
        input.sizes==output.sizes && input.strides==output.strides && input.element_bytes==output.element_bytes;
  }
  if(op==Operation::SumFloat32 && (plan->state_->spec.inputs[0].element_bytes!=4 ||
      plan->state_->spec.outputs[0].element_bytes!=4 ||
      (plan->state_->outputs[0].bytes && plan->state_->outputs[0].offsets.size()!=1)))
    throw std::invalid_argument("FP32 SUM requires float32 input and contiguous float32 output");
  if(op==Operation::SumFloat32 && plan->state_->spec.sum_publication_tasks) {
    auto& p=*plan->state_;
    const ReductionShards shards{p.outputs[0].bytes,state_->control_stride,static_cast<size_t>(state_->size)};
    if(shards.partitions()) {
      p.reduction_shards=shards;
      p.inputs[0].cpu_tasks=std::min<size_t>(p.inputs[0].cpu_tasks,p.spec.sum_publication_tasks);
      const auto rank=state_->rank;
      p.relay_needed[rank]=shards.boundary(rank+1)-shards.boundary(rank);
    }
  }
  for(const auto& shape:plan->state_->outputs) {
    const auto& readers=plan->state_->spec.gather_receivers;
    if(shape.bytes && !readers.empty() && !std::binary_search(readers.begin(),readers.end(),state_->rank))
      throw std::invalid_argument("directed gather nonreceiver has a nonempty output");
    auto offsets=shape.offsets;
    std::sort(offsets.begin(),offsets.end());
    for(size_t i=1;i<offsets.size();++i)
      if(offsets[i]-offsets[i-1]<shape.run)
        throw std::invalid_argument("overlapping collective output view");
  }
  {
    std::lock_guard lock(state_->mutex);
    if(state_->closed)throw std::runtime_error("cannot prepare a collective after communicator close");
    if(state_->sealed)throw std::runtime_error("cannot prepare a collective after communicator seal");
    if(state_->collective.descriptor_count==max_plans)throw std::runtime_error("vecops communication plan capacity exceeded");
    auto& p=*plan->state_;
    state_->eager.registered_required=std::max(state_->eager.registered_required,p.required);
    if(state_->eager.registered_relays.empty())state_->eager.registered_relays.assign(state_->size,0);
    for(size_t source=0;source<p.relay_needed.size();++source)
      state_->eager.registered_relays[source]=std::max(state_->eager.registered_relays[source],p.relay_needed[source]);
    p.descriptor_id=state_->collective.descriptor_count++;
    auto* d=descriptor(state_->peers[state_->rank].header,p.descriptor_id);
    d->operation=static_cast<uint64_t>(p.spec.operation);d->root=p.spec.root;
    d->element_type=p.spec.element_type;
    d->push_waves=p.all_to_all.push_waves.size();
    if(op==Operation::SumFloat32)d->route=p.reduction_shards.has_value();
    if(op==Operation::AllGather) {
      uint64_t route=1469598103934665603ULL;
      for(size_t level=0;level<p.copy_levels.size();++level) {
        route=(route^static_cast<uint64_t>(p.copy_levels[level]))*1099511628211ULL;
        for(int group:state_->options.replica_levels[level])route=(route^static_cast<uint64_t>(group))*1099511628211ULL;
      }
      route=(route^static_cast<uint64_t>(p.relay))*1099511628211ULL;
      if (p.spec.gather_route) route=(route^p.native_route_signature)*1099511628211ULL;
      for(int receiver:p.spec.gather_receivers)
        route=(route^static_cast<uint64_t>(receiver+1))*1099511628211ULL;
      d->route=route;
    }
    for(int i=0;i<state_->size;++i) {
      d->sends[i]=op==Operation::AllToAll?p.inputs[i].bytes:(p.inputs.empty()?0:p.inputs[0].bytes);
      if(!p.spec.gather_receivers.empty() &&
         !std::binary_search(p.spec.gather_receivers.begin(),p.spec.gather_receivers.end(),i))
        d->sends[i]=0;
      d->receives[i]=op==Operation::AllGather || op==Operation::AllToAll?p.outputs[i].bytes:(p.outputs.empty()?0:p.outputs[0].bytes);
    }
    // Before the first invocation there are no publication readers. Provision
    // exact registered relay requirements cold, so metadata-only preparation
    // followed by seal does not depend on a hidden warm-up allocation.
    if(!state_->collective.epoch && !defer_capacity) {
      state_->reserve(p.required,p.relay_needed);
    }
    ++state_->stats.plans;
  }
  return plan;
}

const Specification& Plan::specification()const noexcept{return state_->spec;}
void Plan::execute(void* const* outputs,const void* const* inputs) {
  execute_impl<RunPhase::synchronous>(outputs,inputs,nullptr);
}
void Plan::consume(const void* const* inputs,const Consumer& consumer) {
  if(state_->spec.operation!=Operation::AllGather || !consumer)
    throw std::invalid_argument("a borrowed consumer requires AllGather and a callback");
  execute_impl<RunPhase::synchronous>(nullptr,inputs,&consumer);
}
const VecopsThreadPoolV1* Plan::thread_pool()const noexcept{return state_->owner->state_->executor;}
uint32_t Plan::workers()const noexcept{return state_->owner->state_->options.threads;}
namespace {
void validate_team(const VecopsTeamContextV1& team) {
  if(!team.worker_count || team.worker_id>=team.worker_count || (team.worker_count>1 && !team.barrier))
    throw std::invalid_argument("invalid resident communication team");
}
}
void Plan::execute_on_team(void* const* outputs,const void* const* inputs,
    const VecopsTeamContextV1& team,const TeamConsumer* consumer,uint64_t logical_site,
    const CollectiveWorkspace* workspace,size_t workspace_site) {
  validate_team(team);
  if(consumer && (state_->spec.operation!=Operation::AllGather || !*consumer))
    throw std::invalid_argument("a team consumer requires AllGather and a callback");
  execute_impl<RunPhase::synchronous>(outputs,inputs,nullptr,&team,consumer,logical_site,workspace,workspace_site);
}

std::unique_ptr<Plan::Deferred> Plan::prepare_deferred(std::shared_ptr<CollectiveWorkspace> workspace,
    size_t workspace_site,uint64_t logical_site) {
  const auto op=state_->spec.operation;
  if(op!=Operation::AllToAll && op!=Operation::AllGather && op!=Operation::Broadcast)
    throw std::invalid_argument("split publication requires a materialized copy collective");
  if(!workspace || workspace->state_->owner!=state_->owner || !logical_site)
    throw std::invalid_argument("split publication requires a matching graph workspace");
  const auto& site=workspace->state_->sites.at(workspace_site);
  if(site.descriptor!=state_->descriptor_id || site.logical_site!=logical_site)
    throw std::invalid_argument("split publication requires the bound plan and logical site");
  return std::unique_ptr<Deferred>(new Deferred(shared_from_this(),std::move(workspace),workspace_site,logical_site));
}

bool Plan::qualifies_deferred_publication() const {
  const auto& p=*state_;
  auto& group=*p.owner->state_;
  const auto& copy=group.transfers;
  std::lock_guard lock(group.mutex);
  if(!copy.dma)return false;
  const auto budget=copy.dma->launch_window();
  auto eligible=[&](const CopyShape& shape,int peer) {
    return copy.qualifies_dma_shape(shape,peer,group.options,group.stats.sdma_device,budget);
  };
  if(p.spec.operation==Operation::AllToAll) {
    for(size_t peer=0;peer<p.inputs.size();++peer)
      if(eligible(p.inputs[peer],peer))return true;
  } else if(p.spec.operation==Operation::AllGather) {
    // Small interleaved rows can use the resident, row-owned CPU kernel.
    if(group.options.row_owned_copy && p.interleaved_rows && !p.packed_row_alignment)return false;
    for(size_t source=0;source<p.outputs.size();++source) {
      int publisher=static_cast<int>(source);
      for(size_t level=0;level<p.relay_targets.size();++level)
        if(p.copy_levels[level] && p.relay_targets[level][source]>=0)
          publisher=p.relay_targets[level][source];
      if(p.spec.gather_route) publisher=p.native_readers[source].publisher;
      if(eligible(p.outputs[source],publisher))return true;
    }
  }
  return false;
}

Plan::Deferred::Deferred(std::shared_ptr<Plan> plan,std::shared_ptr<CollectiveWorkspace> workspace,
    size_t workspace_site,uint64_t logical_site)
    :plan_(std::move(plan)),workspace_(std::move(workspace)),outputs_(plan_->state_->outputs.size()),
     workspace_site_(workspace_site),logical_site_(logical_site) {}

Plan::Deferred::~Deferred() { cancel(); }

void Plan::Deferred::start_on_team(void* const* outputs,const void* const* inputs,
    const VecopsTeamContextV1& team,const std::shared_ptr<const void>& payload_owner) {
  validate_team(team);
  if(!payload_owner)throw std::invalid_argument("split collective publication must retain its payload");
  plan_->execute_impl<RunPhase::publish>(outputs,inputs,nullptr,&team,nullptr,logical_site_,
      workspace_.get(),workspace_site_,this,&payload_owner);
}

void Plan::Deferred::wait_on_team(const VecopsTeamContextV1& team) {
  validate_team(team);
  plan_->execute_impl<RunPhase::complete>(outputs_.data(),nullptr,nullptr,&team,nullptr,logical_site_,
      workspace_.get(),workspace_site_,this);
}

void Plan::Deferred::cancel() noexcept {
  const auto& owner=plan_->state_->owner;
  auto& c=*owner->state_;
  std::unique_lock lock(c.mutex);
  if(c.collective.pending!=this)return;
  owner->abort();
  c.transfers.cancel_dma(c.stats,c.peers[c.rank].header);
  c.collective.pending=nullptr;
  auto payload=std::move(payload_owner_);
  lock.unlock();
}

template<Plan::RunPhase run_phase>
void Plan::execute_impl(void* const* outputs,const void* const* inputs,const Consumer* consumer,
    const VecopsTeamContextV1* team,const TeamConsumer* team_consumer,uint64_t logical_site,
    const CollectiveWorkspace* workspace,size_t workspace_site,Deferred* deferred,
    const std::shared_ptr<const void>* payload_owner) {
  auto& p=*state_; auto& c=*p.owner->state_;
  const uint32_t lane=team?team->worker_id:0;
  const bool borrowed=consumer || team_consumer;
  if(borrowed && !p.spec.gather_receivers.empty())
    throw std::invalid_argument("directed gather requires materialized outputs");
  const auto op=p.spec.operation; const int rank=c.rank,size=c.size;
  // AllToAll pushes from private inputs into peer inboxes. AllGather reads
  // the already-published peer/replica pages into its final destination.
  const bool split_after_send=op==Operation::AllToAll;
  const bool can_copy_locally=run_phase==RunPhase::synchronous && split_after_send && size==1;
  const auto* graph=workspace?workspace->state_.get():nullptr;
  const auto* site=graph?&graph->sites.at(workspace_site):nullptr;
  const auto generation=graph?graph->generation:0;
  const bool graph_barrier=op==Operation::Barrier && logical_site!=0;
  const auto address=[&](int peer,size_t segment=0) {
    if(site)return segment?site->relays[peer][segment-1]:site->primary[peer];
    return c.peers[peer].data+(segment?segment*load(&c.peers[peer].header.publication().capacity):0);
  };
  const bool early_snapshot=c.options.early_snapshot && op==Operation::AllGather;
  // Record the protocol lane's boundaries inside the existing dependencies.
  // Keep diagnostic I/O outside the communicator lock and all team barriers.
  static const bool phase_profile = [] {
    const char* value = std::getenv("VECOPS_COMM_PROFILE_PHASES");
    return value && std::strcmp(value, "1") == 0;
  }();
  const bool record_phases = run_phase==RunPhase::synchronous && phase_profile && lane == 0 && op != Operation::Barrier;
  enum class Phase {
    Enter, Arrived, ArrivalsChecked, Ready, ReadyChecked, RelaysDone,
    ReceivePrepared, Done, Count
  };
  uint64_t phase_ns[static_cast<unsigned>(Phase::Count)];
  uint64_t profile_epoch = 0, copied_bytes = 0, copy_start = 0;
  auto mark = [&](Phase phase) {
    if (record_phases) {
      phase_ns[static_cast<unsigned>(phase)] = std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch()).count();
    }
  };
  mark(Phase::Enter);
  const auto own=c.peers[rank].header;
  std::unique_lock lock(c.mutex,std::defer_lock);
  auto sync=[&] {
    if(team && team->worker_count>1) {
      char message[256]{};VecopsError error{sizeof(VecopsError),0,message,sizeof(message),0};
      if(team->barrier(team->context,&error))throw std::runtime_error(message[0]?message:"communication team cancelled");
    }
  };
  // Protocol work is a one-lane action in the SAME resident submission. Other
  // lanes wait on the local generation, never all polling remote cache lines.
  auto control=[&](auto&& work){if(lane==0)work();sync();};
  auto prepare_copy=[&]{if(team)p.team_tasks=c.transfers.prepare_batch(p.jobs,c.options,c.stats,c.payload->base_page);};
  auto copy=[&](unsigned copy_lanes=0,bool defer_dma=false) {
    if(!team){c.transfers.batch(p.jobs,copy_lanes,c.options,c.stats,c.payload->base_page,c.executor,c.collective.deadline,own);return;}
    const uint32_t lanes=std::min<size_t>({copy_lanes?copy_lanes:c.options.threads,team->worker_count,p.team_tasks});
    if(lane==0)c.transfers.start_dma(c.collective.deadline);
    if(lane<lanes){
      // Distinct lanes writing a contiguous graph range should not share the
      // cache block at their chunk boundary, including writes to peer inboxes.
      Batch b{&p.jobs,p.team_tasks,c.transfers.backend,site?c.control_stride:1};
      Batch::work(&b,lane,lanes);
    }
    if(lane==0 && !defer_dma)c.transfers.finish_dma(c.stats,own);
    sync();
  };
  // AllGather's source snapshot touches only its own private publication
  // slot. It can precede peer arrival; remote maps/descriptor checks must
  // complete after ready acquires and before any consumer/output access.
  auto check_site=[&](int peer) {
    const auto& publication=c.peers[peer].header.publication();
    if(publication.logical_site!=logical_site)
      throw std::runtime_error("vecops collective logical site mismatch at rank "+std::to_string(peer));
    if(publication.workspace_generation!=generation || publication.workspace_site!=workspace_site)
      throw std::runtime_error("vecops collective workspace mismatch at rank "+std::to_string(peer));
  };
  auto validate_and_map=[&] {
    if(site || graph_barrier) {
      for(int peer=0;peer<size;++peer)check_site(peer);
      return;
    }
    const auto* local=descriptor(own,p.descriptor_id);
    p.use_push_waves=local->push_waves!=0;
      for(int peer=0;peer<size;++peer) {
        const auto h=c.peers[peer].header;
        if(p.use_push_waves)
          p.use_push_waves=descriptor(h,h.publication().descriptor)->push_waves==local->push_waves;
        check_site(peer);
        if(p.validated_descriptors[peer]!=h.publication().descriptor) {
          const auto* remote=descriptor(c.peers[peer].header,h.publication().descriptor);
          validate_descriptor(*local,*remote,rank,peer);
          size_t offset=0;for(int source=0;source<rank;++source)offset=add(offset,remote->receives[source]);
          p.remote_inbox_offsets[peer]=offset;p.validated_descriptors[peer]=h.publication().descriptor;
        }
        c.peers[peer].map_data(*c.payload,load(&h.publication().capacity),size+1);
      }
  };
  std::shared_ptr<const void> retired_payload;
  try {
    if constexpr(run_phase!=RunPhase::complete) {
      control([&] {
        lock.lock();
        if(c.collective.pending)throw std::runtime_error("previous collective publication has not completed");
        if (record_phases) copy_start = c.stats.copy_bytes;
        if(c.closed || load(&own.termination().stopped))throw std::runtime_error("vecops communicator is closed");
        if(load(&own.termination().aborted)) throw std::runtime_error("vecops communicator is aborted");
        if(site && (graph->owner.get()!=p.owner.get() || site->descriptor!=p.descriptor_id ||
                    site->logical_site!=logical_site || load(graph->stops[rank].word)))
          throw std::runtime_error("invalid or closed graph collective workspace");
        if constexpr(run_phase==RunPhase::publish) {
          std::copy_n(outputs,deferred->outputs_.size(),deferred->outputs_.begin());
          deferred->payload_owner_=*payload_owner;
          c.collective.pending=deferred;
        }
        c.collective.deadline=std::chrono::steady_clock::now()+std::chrono::milliseconds(c.options.timeout_ms);
        p.team_epoch=++c.collective.epoch;
        if (record_phases) profile_epoch = p.team_epoch;
        // A graph only reuses a staged span within its communicator domain.
        // Every previous local reader joins before this rank arrives, and
        // every writer waits for all arrivals. An early snapshot can write
        // before the arrivals are checked, so it keeps the completion fence.
        if((!site && !graph_barrier) || c.options.early_snapshot) {
          for(auto& peer:c.peers)c.wait(&peer.header.epochs().done,p.team_epoch-1);
          if(!site && !graph_barrier) {
            std::erase_if(c.eager.retired_roots,[&](const auto& retired){return retired.first<p.team_epoch;});
            c.reserve(p.required,p.relay_needed);
          }
        }
        own.publication().descriptor=p.descriptor_id;own.publication().logical_site=logical_site;
        own.publication().workspace_generation=generation;
        own.publication().workspace_site=workspace_site;
        if(site)p.use_push_waves=site->push_waves;
        else if(graph_barrier)p.use_push_waves=false;
        store(&own.epochs().arrived,p.team_epoch);
        mark(Phase::Arrived);
        if(!early_snapshot) {
          for(int peer=0;peer<size;++peer) {
            c.wait(&c.peers[peer].header.epochs().arrived,p.team_epoch);
            if(site || graph_barrier)check_site(peer);
          }
          if(!site && !graph_barrier)validate_and_map();
        }
        mark(Phase::ArrivalsChecked);
        p.jobs.clear();
        if(op==Operation::AllToAll) {
          if(can_copy_locally)
            p.direct_local_all_to_all=!c.transfers.dma && !p.use_push_waves &&
                p.build_local_all_to_all(inputs[0],outputs[0]);
          if(!can_copy_locally || !p.direct_local_all_to_all)
            p.build_push_jobs(inputs,site?site->inbox_offsets:p.remote_inbox_offsets,address);
        } else if(op!=Operation::Barrier && (op!=Operation::Broadcast || rank==p.spec.root))
          p.jobs.push_back({&p.inputs[0],static_cast<const char*>(inputs[0]),address(rank),true,0});
        if(!p.use_push_waves)prepare_copy();
      });
      if(p.use_push_waves) {
        for(const auto& peers:p.all_to_all.push_waves) {
          control([&] {
            p.jobs.clear();
            for(auto peer:peers)p.jobs.push_back(p.push_jobs[peer]);
            prepare_copy();
          });
          copy();
          control([&] {c.rendezvous(1+c.relay_phases());});
        }
      } else if(op!=Operation::Barrier)copy(0,run_phase==RunPhase::publish && split_after_send);
      if constexpr(run_phase==RunPhase::publish) {
        if(split_after_send)return;
      }
    } else if(lane==0) {
      // The start node joined all CPU writers. Only the pending device
      // receipt can still touch the staging pages or final destination.
      lock.lock();
      if(c.collective.pending!=deferred)
        throw std::runtime_error("collective wait has no matching publication");
      if(load(&own.termination().aborted))throw std::runtime_error("vecops communication cancelled");
      c.transfers.finish_dma(c.stats,own,CopyEngine::DmaCompletion::deferred);
    }
    if(can_copy_locally && p.direct_local_all_to_all) {
      // The copy already joined the local team. This plan has no peers or
      // staged payload to rendezvous with before the output can be consumed.
      mark(Phase::Ready);
      mark(Phase::ReadyChecked);
      mark(Phase::RelaysDone);
      mark(Phase::ReceivePrepared);
    } else if(run_phase!=RunPhase::complete || split_after_send) {
      // Only lane 0 touches protocol state. All lanes next meet at the copy
      // preparation below; joining once here as well would be redundant.
      if(lane==0) {
        mark(Phase::Ready);
        c.rendezvous(0);
        if(early_snapshot)validate_and_map();
        std::iota(p.origins.begin(),p.origins.end(),0);std::fill(p.replicas.begin(),p.replicas.end(),0);
        mark(Phase::ReadyChecked);
      }
      const auto relay_stages=p.spec.gather_route ? p.native_relay_copies.size() : p.relay_targets.size();
      if(p.relay)for(size_t level=0;level<relay_stages;++level) {
        if(!p.spec.gather_route && !p.copy_levels[level])continue;
        control([&] {
          if (p.spec.gather_route) p.build_native_relay_jobs(level,address);
          else p.build_relay_jobs(level,c.options.replica_levels[level],rank,address);
          prepare_copy();
        });
        copy();
        if(lane==0) {
          // Includes readers in every group before a later level reuses a slot.
          c.rendezvous(1+level);
        }
      }
      control([&] {
        mark(Phase::RelaysDone);
        p.jobs.clear();p.team_rows=false;
        if(op==Operation::AllGather) {
          p.build_gather_outputs(outputs,borrowed,address);
        } else if(op==Operation::AllToAll) {
          p.build_inbox_outputs(outputs,address(rank));
        } else if(op==Operation::SumFloat32) {
          for(int peer=0;peer<size;++peer)p.borrowed[peer]=address(peer);
        } else if(op==Operation::Broadcast &&
                  (rank!=p.spec.root || !p.skip_root_broadcast_copy || outputs[0]!=inputs[0]))
          p.jobs.push_back({&p.outputs[0],address(p.spec.root),static_cast<char*>(outputs[0]),false,0,p.spec.root});
        if(team && !borrowed && c.options.row_owned_copy)
          p.select_gather_rows(site && site->same_payload_pool && !c.transfers.dma,c.stats);
        if(!p.team_rows)prepare_copy();
        mark(Phase::ReceivePrepared);
      });
      if(op==Operation::SumFloat32) {
        const auto* shards=p.reduction_shards?&*p.reduction_shards:nullptr;
        const auto begin=shards?shards->boundary(rank):0;
        const auto end=shards?shards->boundary(rank+1):p.outputs[0].bytes;
        auto* output=static_cast<char*>(outputs[0]);
        FloatSum reduction{reinterpret_cast<float*>(begin?output+begin:output),&p.borrowed,
                           (end-begin)/sizeof(float),c.control_stride,*c.transfers.backend,begin/sizeof(float),
                           shards?reinterpret_cast<float*>(address(rank,rank+1)):nullptr};
        const auto max_lanes=team?std::min(team->worker_count,c.options.threads):c.options.threads;
        const auto run_local=[&](void* job,auto work,size_t tasks) {
          const auto lanes=static_cast<uint32_t>(std::min<size_t>(tasks,max_lanes));
          if(team) {
            if(lane<lanes)work(job,lane,lanes);
          } else if(lanes>1 && c.executor) {
            char message[256]{};
            VecopsError error{sizeof(VecopsError),0,message,sizeof(message),0};
            if(c.executor->parallel_for(c.executor->context,lanes,job,work,&error))
              throw std::runtime_error(std::string("vecops reduction executor: ")+message);
          } else if(lanes) {
            work(job,0,1);
          }
          sync();
        };
        const auto chunk=c.options.chunk_bytes;
        if(shards) {
          run_local(&reduction,FloatSum::work<true>,1+(end-begin-1)/chunk);
          control([&] {
            c.rendezvous(1+c.relay_phases());
            for(int peer=0;peer<size;++peer)p.borrowed[peer]=address(peer,peer+1);
            c.stats.copy_bytes+=shards->bytes;
          });
          MaterializeReduction gather{*shards,p.borrowed,output,*c.transfers.backend,static_cast<size_t>(rank)};
          run_local(&gather,MaterializeReduction::work,p.outputs[0].tasks(chunk));
        } else {
          run_local(&reduction,FloatSum::work<false>,p.outputs[0].tasks(chunk));
        }
      } else if(team && p.team_rows) {
        detail::CopyRows job{p.borrowed.data(),p.jobs.front().destination,p.jobs.size(),p.interleaved_rows,p.jobs.front().shape->run,p.interleaved_stride};
        const auto lanes=std::min<size_t>({c.options.threads,team->worker_count,p.interleaved_rows});
        if(lane<lanes)c.transfers.backend->rows(&job,lane,lanes);
        sync();
      } else if(team){if(!borrowed)copy(p.all_to_all.pull_lanes,run_phase==RunPhase::publish);}
      else if(borrowed || !p.interleaved_rows || p.packed_row_alignment ||
              !c.transfers.row_batch(p.jobs,p.borrowed,p.interleaved_rows,p.interleaved_stride,c.options,c.stats,c.executor))
        c.transfers.batch(p.jobs,p.all_to_all.pull_lanes,c.options,c.stats,c.payload->base_page,c.executor,c.collective.deadline,own);
      if(consumer)(*consumer)(p.borrowed.data(),p.borrowed.size());
      if(team_consumer){(*team_consumer)(p.borrowed.data(),p.borrowed.size(),*team);sync();}
      if constexpr(run_phase==RunPhase::publish)return;
    } else {
      // This wait is the completion boundary for the destination. Do not
      // release compute lanes while lane zero still waits on the device.
      sync();
    }
    auto finish=[&] {
      if(load(&own.termination().aborted))throw std::runtime_error("vecops communication cancelled");
      store(&own.epochs().done,p.team_epoch);++c.stats.calls;
      if constexpr(run_phase==RunPhase::complete) {
        retired_payload=std::move(deferred->payload_owner_);
        c.collective.pending=nullptr;
      }
      if (record_phases) copied_bytes = c.stats.copy_bytes - copy_start;
      mark(Phase::Done);
    };
    // Every graph payload path already joins its copy or borrowed reader.
    // Updating the communicator receipt accesses no staged or user bytes.
    if(site) { if(lane==0)finish(); }
    else control(finish);
  }catch(...){p.owner->abort();throw;}
  if constexpr(run_phase==RunPhase::complete) {
    // Buffer owners can run arbitrary destructors. Release them after the
    // communicator lock, and only after all readers and writers have joined.
    if(lane==0)lock.unlock();
  }
  if (record_phases) {
    lock.unlock();
    char record[1024];
    const auto time = [&](Phase phase) { return phase_ns[static_cast<unsigned>(phase)]; };
    const int length = std::snprintf(record, sizeof(record),
        "[vecops_comm_phase] rank=%d world=%d epoch=%" PRIu64 " site=%" PRIu64
        " operation=%u borrowed=%d early_snapshot=%d workers=%u copy_bytes=%" PRIu64
        " enter_ns=%" PRIu64 " arrived_ns=%" PRIu64 " arrivals_checked_ns=%" PRIu64
        " ready_ns=%" PRIu64 " ready_checked_ns=%" PRIu64 " relays_done_ns=%" PRIu64
        " receive_prepared_ns=%" PRIu64 " done_ns=%" PRIu64 "\n",
        rank, size, profile_epoch, logical_site, static_cast<unsigned>(op),
        int(borrowed), int(early_snapshot), team?team->worker_count:1u, copied_bytes,
        time(Phase::Enter), time(Phase::Arrived), time(Phase::ArrivalsChecked),
        time(Phase::Ready), time(Phase::ReadyChecked), time(Phase::RelaysDone),
        time(Phase::ReceivePrepared), time(Phase::Done));
    if (length > 0 && static_cast<size_t>(length) < sizeof(record)) {
      [[maybe_unused]] const auto written = write(STDERR_FILENO, record, static_cast<size_t>(length));
    }
  }
}

} // namespace vecops::comm
