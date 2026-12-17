// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once

#include "Prepared.h"

#include <torch/csrc/distributed/c10d/Work.hpp>
#include <deque>

namespace vecops::comm {
namespace [[gnu::visibility("hidden")]] torch_bridge {

class Pending;
inline std::atomic<uint64_t> next_capacity_provider{1};
struct Queue {
  std::mutex mutex;
  std::deque<c10::intrusive_ptr<Pending>> works;
  std::shared_ptr<vc::Communicator> communicator;
  const VecopsThreadPoolV1* executor=nullptr;
  std::vector<std::string> workspace_pools;
  size_t payload_page=0;
  std::atomic<size_t> pending{0};
  const uint64_t capacity_provider_id=next_capacity_provider.fetch_add(1);
  void wait(Pending* target);
  void drain();
  bool provision_capacity(bool allow_growth);
  bool preparation_consensus(bool local_success,uint64_t signature=0);
private:
  void execute_front_locked();
  void drain_locked();
};
class Pending final:public c10d::Work {
  struct RankTag {
    std::shared_ptr<DistributedContext> owner;
    int tag;
    explicit RankTag(std::shared_ptr<DistributedContext> context)
        :owner(std::move(context)),tag(owner->reserve_tag()) {}
    ~RankTag(){owner->release_tag(tag);}
  };
  std::unique_ptr<RankTag> reduction_tag_;
public:
  std::weak_ptr<Queue> queue;
  std::shared_ptr<Prepared> prepared;
  std::shared_ptr<DistributedPlan::Invocation> distributed;
  std::vector<at::Tensor> outputs,inputs;
  Pending(int rank,std::shared_ptr<Queue> q,std::shared_ptr<Prepared> p,
      at::TensorList out,at::TensorList in):Work(rank,c10d::OpType::UNKNOWN),
      queue(q),prepared(std::move(p)),outputs(out.vec()),inputs(in.vec()) {}
  void start() {
    if (prepared->specification.operation==vc::Operation::SumFloat32) {
      if (prepared->reduction) {
        if (auto context=prepared->context.lock();context && context->mixed())
          reduction_tag_=std::make_unique<RankTag>(std::move(context));
      }
      return;
    }
    if (!prepared->distributed) return;
    std::lock_guard lock(prepared->mutex);
    prepared->bind_tensors(outputs, inputs);
    distributed = prepared->distributed->start(prepared->out_pointers.data(),prepared->in_pointers.data(),
                                                prepared->eager_operand_storage(outputs,inputs));
  }
  ~Pending() override { distributed.reset(); }
  bool wait(std::chrono::milliseconds timeout=kNoTimeout) override {
    TORCH_CHECK(timeout==kNoTimeout,"per-Work timeout overrides are unsupported; configure communicator timeout");
    if(!isCompleted()) {
      auto q=queue.lock();TORCH_CHECK(q,"communication backend destroyed before Work completion");q->wait(this);
    }
    if(auto error=exception())std::rethrow_exception(error);
    return true;
  }
  void execute() {
    try {
      if (distributed) prepared->distributed->finish(*distributed);
      else prepared->execute(outputs, inputs,reduction_tag_ ? reduction_tag_->tag : -1);
      reduction_tag_.reset();
      distributed.reset();
      inputs.clear();
      prepared.reset();
      finish();
    } catch (...) {
      distributed.reset();
      reduction_tag_.reset();
      finish(std::current_exception());
    }
  }
  std::vector<at::Tensor> result()override{return outputs;}
  void abort() override {
    if(auto q=queue.lock())q->communicator->abort();
  }
};
inline void Queue::wait(Pending* target) {
  std::lock_guard lock(mutex);
  while(!target->isCompleted()) {
    TORCH_CHECK(!works.empty(),"missing communication queue entry");
    execute_front_locked();
  }
}
inline void Queue::execute_front_locked() {
  auto current=std::move(works.front());
  works.pop_front();
  current->execute();
  pending.fetch_sub(1,std::memory_order_release);
  if(auto error=current->exception())std::rethrow_exception(error);
}
inline void Queue::drain_locked() {
  while(!works.empty())execute_front_locked();
}
inline void Queue::drain() {
  if(!pending.load(std::memory_order_acquire))return;
  std::lock_guard lock(mutex);
  drain_locked();
}
inline bool Queue::provision_capacity(bool allow_growth) {
  // Holding the queue lock through the cold collective also prevents a new
  // Work from being published between drain and the stopped handshake.
  std::lock_guard lock(mutex);
  drain_locked();
  return communicator->provision_registered_capacity(allow_growth);
}
inline bool Queue::preparation_consensus(bool local_success,uint64_t signature) {
  std::lock_guard lock(mutex);
  drain_locked();
  return communicator->preparation_consensus(local_success,signature);
}
inline bool group_preparation_consensus(DistributedContext& context,Queue& queue,bool local,uint64_t signature=0) {
  if (!context.remote) return local;
  struct TagLease {
    DistributedContext& context;
    int tag=context.reserve_tag();
    ~TagLease() {context.release_tag(tag);}
  } lease{context};
  return queue.preparation_consensus(context.agree_remote_preparation(lease.tag,local,signature),signature);
}
inline void drain_queue(const std::weak_ptr<Queue>& weak) {
  auto queue=weak.lock();TORCH_CHECK(queue,"prepared communication queue owner expired");
  queue->drain();
}
inline void abort_queue(const std::weak_ptr<Queue>& weak) noexcept {
  if(auto q=weak.lock())q->communicator->abort();
}
class PointToPointWork final : public c10d::Work {
  std::shared_ptr<vc::Communicator> communicator_;
  at::Tensor tensor_;
  std::function<void()> operation_;
  std::function<bool()> progress_;
  std::function<void()> materialize_;
  std::mutex wait_mutex_;
  int source_;
  void complete(std::exception_ptr failure={}) {
    if(!failure && materialize_) {
      try {materialize_();} catch(...) {failure=std::current_exception();}
    }
    materialize_={};
    operation_={};
    progress_={};
    finish(failure);
  }
public:
  PointToPointWork(int rank,int source,std::shared_ptr<vc::Communicator> communicator,
                   at::Tensor tensor,std::function<void()> operation,std::function<bool()> progress,bool sending,
                   std::function<void()> materialize={})
      :Work(rank,sending?c10d::OpType::SEND:c10d::OpType::RECV),
       communicator_(std::move(communicator)),tensor_(std::move(tensor)),
       operation_(std::move(operation)),progress_(std::move(progress)),
       materialize_(std::move(materialize)),source_(source) {}
  bool isCompleted() override {
    std::lock_guard guard(wait_mutex_);
    if(progress_) {
      std::exception_ptr failure;
      try {
        if(!progress_())return false;
      } catch(...) {failure=std::current_exception();}
      complete(failure);
    }
    return Work::isCompleted();
  }
  bool wait(std::chrono::milliseconds timeout=kNoTimeout) override {
    TORCH_CHECK(timeout==kNoTimeout,"point-to-point Work uses the communicator timeout");
    std::lock_guard guard(wait_mutex_);
    if(operation_) {
      std::exception_ptr failure;
      try {operation_();} catch(...) {failure=std::current_exception();}
      complete(failure);
    }
    if(auto error=exception())std::rethrow_exception(error);
    return true;
  }
  int sourceRank() const override {return source_;}
  std::vector<at::Tensor> result() override {return {tensor_};}
  void abort() override {communicator_->abort();}
};
// Per-graph-node bindings, not per-shape backend cache state. Several identical
// collectives in one resident island are bound before any of them executes.

} // namespace torch_bridge
} // namespace vecops::comm
