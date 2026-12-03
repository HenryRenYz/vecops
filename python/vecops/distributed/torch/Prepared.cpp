// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#include "Work.h"

#include <algorithm>
#include <functional>
#include "vecops/memory/RuntimeBridge.h"

namespace vecops::comm {
namespace [[gnu::visibility("hidden")]] torch_bridge {

std::shared_ptr<vecops::memory::model::MemoryRuntime> import_runtime_bridge(py::handle value) {
  namespace bridge=vecops::memory::bridge;
  if(!PyCapsule_CheckExact(value.ptr()) || !PyCapsule_IsValid(value.ptr(),bridge::capsule_name))
    throw py::type_error("expected a named MemoryRuntime bridge capsule from runtime.export_bridge()");
  auto* descriptor=static_cast<bridge::Descriptor*>(PyCapsule_GetPointer(value.ptr(),bridge::capsule_name));
  return bridge::acquire(*descriptor);
}
std::shared_ptr<vecops::memory::model::SharedBacking> import_backing_bridge(py::handle value) {
  namespace bridge=vecops::memory::bridge;
  if(!PyCapsule_IsValid(value.ptr(),bridge::backing_capsule_name))
    throw py::type_error("expected a shared backing bridge capsule");
  auto* descriptor=static_cast<bridge::Descriptor*>(PyCapsule_GetPointer(value.ptr(),bridge::backing_capsule_name));
  return bridge::acquire_backing(*descriptor);
}
std::vector<vc::SharedWorkspaceRange> import_workspace(
    const std::vector<std::pair<py::object,size_t>>& values) {
  std::vector<vc::SharedWorkspaceRange> ranges;
  ranges.reserve(values.size());
  for(const auto& [backing,offset]:values)
    ranges.push_back({backing.is_none()?nullptr:import_backing_bridge(backing),offset});
  return ranges;
}
vc::Layout layout(const at::Tensor& t) {
  TORCH_CHECK(t.device().is_cpu() || t.device().is_meta(),"vecops communication requires CPU tensors");
  TORCH_CHECK(t.layout()==at::kStrided,"vecops communication requires strided tensors");
  TORCH_CHECK(!t.is_conj() && !t.is_neg(),"unresolved conjugate/negative communication view");
  for(size_t d=0;d<t.dim();++d)TORCH_CHECK(t.stride(d)>=0,"negative communication stride");
  return {t.sizes().vec(),t.strides().vec(),static_cast<size_t>(t.element_size())};
}

std::mutex registry_mutex;
std::unordered_map<int64_t,std::weak_ptr<Prepared>> registry;
std::atomic<int64_t> next_id{1};
std::mutex p2p_mutex;
std::unordered_map<int64_t,std::weak_ptr<PreparedPointToPoint>> p2p_bindings;
using PointToPointPhase = vc::Communicator::PointToPointPhase;

static std::shared_ptr<PreparedPointToPoint> point_to_point_endpoint(int64_t id, const at::Tensor& slot) {
  std::shared_ptr<PreparedPointToPoint> endpoint;
  {
    std::lock_guard lock(p2p_mutex);
    if(auto it=p2p_bindings.find(id);it!=p2p_bindings.end())endpoint=it->second.lock();
  }
  TORCH_CHECK(endpoint && endpoint->binding.data==slot.const_data_ptr(),
              "point-to-point graph changed its prepared payload binding");
  return endpoint;
}
static void advance_point_to_point(const PreparedPointToPoint& endpoint, PointToPointPhase phase) {
  if (!endpoint.remote) {
    endpoint.communicator->point_to_point_phase(
        endpoint.peer, endpoint.tag, endpoint.sending, endpoint.binding, phase);
    return;
  }
  auto& state=*endpoint.remote;
  auto context=state.owner.lock();
  TORCH_CHECK(context && !context->closed.load(std::memory_order_acquire) && context->remote &&
              state.generation==context->point_to_point_generation.load(std::memory_order_acquire),
              "MPI point-to-point graph binding is stale or stopped");
  using Lease = RemotePointToPoint::Lease;
  std::lock_guard lock(state.mutex);
  const auto require=[&](Lease lease,bool sending) {
    TORCH_CHECK(state.lease==lease && endpoint.sending==sending,
                "MPI point-to-point graph state is out of order");
  };
  const auto start=[&](bool sending) {
    auto storage=std::make_shared<at::Tensor>(state.buffer);
    auto* data=storage->mutable_data_ptr();
    const RemoteTransfer message{endpoint.peer,endpoint.tag,storage->nbytes(),
        sending ? data : nullptr,sending ? nullptr : data,PayloadBacking::compute_staging};
    state.deadline=std::chrono::steady_clock::now()+context->timeout;
    state.work=context->remote->start(std::span(&message,1),std::move(storage),true);
  };
  const auto wait=[&] {
    if (!state.work->wait_until(state.deadline)) context->remote->abort();
    state.work.reset();
  };
  switch (phase) {
    case PointToPointPhase::acquire:
      require(Lease::idle,true);
      state.lease=Lease::writing;
      break;
    case PointToPointPhase::send:
      require(Lease::writing,true);
      start(true);
      state.lease=Lease::sending;
      break;
    case PointToPointPhase::send_wait:
      require(Lease::sending,true);
      wait();
      state.lease=Lease::idle;
      break;
    case PointToPointPhase::recv:
      require(Lease::idle,false);
      start(false);
      state.lease=Lease::receiving;
      break;
    case PointToPointPhase::recv_ready:
      require(Lease::receiving,false);
      wait();
      state.lease=Lease::reading;
      break;
    case PointToPointPhase::recv_retire:
      require(Lease::reading,false);
      state.lease=Lease::idle;
      break;
  }
}
void p2p_phase(int64_t id,int64_t phase,const at::Tensor& slot) {
  TORCH_CHECK(phase>=0 && phase<=static_cast<int64_t>(PointToPointPhase::recv_retire),
              "invalid point-to-point graph phase");
  advance_point_to_point(*point_to_point_endpoint(id,slot), static_cast<PointToPointPhase>(phase));
}
void meta_p2p_phase(int64_t,int64_t,const at::Tensor&) {}
void run(int64_t id,at::TensorList outputs,at::TensorList inputs) {
  std::shared_ptr<Prepared> p;
  {std::lock_guard lock(registry_mutex);auto it=registry.find(id);if(it!=registry.end())p=it->second.lock();}
  TORCH_CHECK(p,"expired prepared communication owner");
  auto queue=p->queue.lock();
  TORCH_CHECK(queue,"expired prepared communication queue");
  check_prepared_owner(*p,*queue);
  queue->drain();
  try{p->execute(outputs,inputs);}catch(...){abort_queue(p->queue);throw;}
}
void meta_run(int64_t,at::TensorList,at::TensorList) {}

std::unordered_map<int64_t,std::weak_ptr<PreparedConsumer>> consumers;
void consume(int64_t id,at::Tensor output,at::Tensor input) {
  std::shared_ptr<PreparedConsumer> p;
  {std::lock_guard lock(registry_mutex);auto it=consumers.find(id);if(it!=consumers.end())p=it->second.lock();}
  TORCH_CHECK(p,"expired borrowed consumer owner");
  auto queue=p->publication->queue.lock();
  TORCH_CHECK(queue,"expired borrowed communication queue");
  check_prepared_owner(*p->publication,*queue);
  try{p->execute(output,input);}catch(...){abort_queue(p->publication->queue);throw;}
}
void meta_consume(int64_t,at::Tensor,at::Tensor) {}

std::unordered_map<int64_t,std::weak_ptr<PreparedExchange>> exchanges;
void exchange_phase(int64_t id,int64_t phase,int64_t slot,at::TensorList storage) {
  std::shared_ptr<PreparedExchange> p;
  {std::lock_guard lock(registry_mutex);auto it=exchanges.find(id);if(it!=exchanges.end())p=it->second.lock();}
  TORCH_CHECK(p,"expired page exchange owner");
  try {
  TORCH_CHECK(slot>=0 && slot<p->producers.size(),"invalid exchange slot");
  // Explicit mutable arguments carry graph ordering and alias/liveness effects.
  auto same=[](const at::Tensor& actual,const at::Tensor& expected) {
    return actual.is_alias_of(expected) && actual.storage_offset()==expected.storage_offset() &&
        actual.scalar_type()==expected.scalar_type() && actual.sizes()==expected.sizes() && actual.strides()==expected.strides();
  };
  TORCH_CHECK(storage.size()==2 && same(storage[0],p->producers[slot]) && same(storage[1],p->consumers[slot]),
              "exchange storage bindings changed");
  drain_queue(p->queue);
  p->phase(phase,slot);
  }catch(...){p->buffer->abort();throw;}
}
void abort_exchange(int64_t id) {
  std::shared_ptr<PreparedExchange> p;
  {std::lock_guard lock(registry_mutex);auto it=exchanges.find(id);if(it!=exchanges.end())p=it->second.lock();}
  TORCH_CHECK(p,"expired page exchange owner");p->buffer->abort();
}
void close_exchange(int64_t id) {
  std::shared_ptr<PreparedExchange> p;
  {
    std::lock_guard lock(registry_mutex);
    auto it=exchanges.find(id);
    if(it!=exchanges.end())p=it->second.lock();
  }
  TORCH_CHECK(p && p->graph_owned,"graph does not own the page exchange");
  p->buffer->close();
  std::lock_guard lock(registry_mutex);
  exchanges.erase(id);
}
void copy_exchange(int64_t id,bool push,uint32_t slot,at::Tensor tensor,uint64_t logical_site) {
  std::shared_ptr<PreparedExchange> p;
  {std::lock_guard lock(registry_mutex);auto it=exchanges.find(id);if(it!=exchanges.end())p=it->second.lock();}
  TORCH_CHECK(p && slot<p->producers.size(),"invalid packed exchange owner or slot");
  const auto& view=p->consumers[slot];
  try {
    TORCH_CHECK(tensor.device().is_cpu() && tensor.is_contiguous() && tensor.scalar_type()==view.scalar_type() &&
                tensor.numel()==view.numel() && !tensor.is_alias_of(view) && !tensor.is_alias_of(p->producers[slot]),
                "packed exchange requires a matching private contiguous CPU tensor");
    drain_queue(p->queue);
    auto body=[&](const VecopsTeamContextV1& team) {
      if(push)p->buffer->push_packed_on_team(slot,tensor.const_data_ptr(),logical_site,team);
      else p->buffer->pull_packed_on_team(slot,tensor.mutable_data_ptr(),team);
    };
    using Body=decltype(body);
    if(p->workers>1 && p->pool && p->pool->team_executor) {
      char message[256]{};
      VecopsError error{sizeof(VecopsError),0,message,sizeof(message),0};
      auto* team=p->pool->team_executor;
      auto invoke=[](void* context,const VecopsTeamContextV1* lane) {
        (*static_cast<Body*>(context))(*lane);
      };
      TORCH_CHECK(team->run(p->pool->context,p->workers,&body,invoke,&error)
                  ==VECOPS_STATUS_OK,"packed exchange team failed: ",message);
    } else {
      body(VecopsTeamContextV1{sizeof(VecopsTeamContextV1),0,1,nullptr,nullptr});
    }
  }catch(...){p->buffer->abort();throw;}
}
void meta_exchange(int64_t,int64_t,int64_t,at::TensorList){}

} // namespace torch_bridge
} // namespace vecops::comm
