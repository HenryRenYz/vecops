// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#include "Work.h"

#include <algorithm>
#include <functional>
#include <ATen/MemoryOverlap.h>
#include <ATen/ops/add.h>
#include "vecops/comm/Copy.h"
#include "vecops/memory/RuntimeBridge.h"
#include "vecops/platform/Isolation.h"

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
  endpoint.communicator->point_to_point_phase(
      endpoint.peer, endpoint.tag, endpoint.sending, endpoint.binding, phase);
}
void p2p_phase(int64_t id,int64_t phase,const at::Tensor& slot) {
  TORCH_CHECK(phase>=0 && phase<=static_cast<int64_t>(PointToPointPhase::recv_retire),
              "invalid point-to-point graph phase");
  advance_point_to_point(*point_to_point_endpoint(id,slot), static_cast<PointToPointPhase>(phase));
}
void meta_p2p_phase(int64_t,int64_t,const at::Tensor&) {}
void check_p2p_tensor(const at::Tensor& tensor) {
  constexpr c10::DispatchKeySet allowed({c10::DispatchKey::CPU, c10::DispatchKey::ADInplaceOrView,
                                        c10::DispatchKey::AutogradCPU, c10::DispatchKey::AutocastCPU});
  const auto keys=tensor.key_set();
  TORCH_CHECK(tensor.defined() && (keys & allowed)==keys && tensor.device().is_cpu() &&
              tensor.layout()==at::kStrided && !tensor.is_quantized() && !tensor.is_nested() &&
              !tensor.is_conj() && !tensor.is_neg(),
              "point-to-point graph requires a plain dense-strided CPU tensor");
}
void p2p_copy(const at::Tensor& output,const at::Tensor& slot) {
  check_p2p_tensor(output);
  TORCH_CHECK(output.is_contiguous() && slot.is_contiguous() &&
              output.sizes().equals(slot.sizes()) && output.scalar_type()==slot.scalar_type(),
              "point-to-point export requires an identical contiguous output layout");
  vc::detail::copy_backend().bytes(output.mutable_data_ptr(),slot.const_data_ptr(),slot.nbytes());
}
void meta_p2p_copy(const at::Tensor&,const at::Tensor&) {}

struct SharedSlotAdd {
  float* output;
  const float* left;
  const float* right;
  size_t elements;
  size_t alignment;

  static void run(void* context, uint32_t lane, uint32_t lanes) noexcept {
    const auto& job = *static_cast<const SharedSlotAdd*>(context);
    const auto boundary = [&](uint32_t part) {
      if (part == lanes) return job.elements;
      const size_t index = job.elements / lanes * part + job.elements % lanes * part / lanes;
      return index / job.alignment * job.alignment;
    };
    const auto first = boundary(lane);
    const auto last = boundary(lane + 1);
    std::transform(job.left + first, job.left + last, job.right + first, job.output + first,
                   std::plus<float>{});
  }
};

static void add_to_shared_slot(const PreparedPointToPoint& endpoint, at::Tensor& slot,
                               const at::Tensor& left, const at::Tensor& right) {
  SharedSlotAdd job{slot.mutable_data_ptr<float>(), left.const_data_ptr<float>(),
                    right.const_data_ptr<float>(), static_cast<size_t>(slot.numel()),
                    platform::isolation().inter_numa / sizeof(float)};
  if (endpoint.add_lanes == 1) {
    SharedSlotAdd::run(&job, 0, 1);
    return;
  }
  const auto* pool = endpoint.producer_pool;
  char message[256]{};
  VecopsError error{sizeof(VecopsError), 0, message, sizeof(message), 0};
  TORCH_CHECK(pool->parallel_for(pool->context, endpoint.add_lanes, &job, SharedSlotAdd::run, &error)
              == VECOPS_STATUS_OK, "point-to-point producer failed: ", message);
}

void p2p_send_add(int64_t id,at::Tensor slot,const at::Tensor& left,const at::Tensor& right) {
  check_p2p_tensor(left);
  check_p2p_tensor(right);
  const auto matches=[&](const at::Tensor& value) {
    return value.is_contiguous() &&
        value.sizes().equals(slot.sizes()) && value.scalar_type()==slot.scalar_type();
  };
  TORCH_CHECK(matches(left) && matches(right),"point-to-point producer layout changed");
  at::assert_no_overlap(slot,left);
  at::assert_no_overlap(slot,right);
  c10::InferenceMode inference;
  const auto endpoint = point_to_point_endpoint(id, slot);
  advance_point_to_point(*endpoint, PointToPointPhase::acquire);
  if (endpoint->add_lanes) add_to_shared_slot(*endpoint, slot, left, right);
  else at::add_out(slot,left,right);
  advance_point_to_point(*endpoint, PointToPointPhase::send);
}
void p2p_recv_copy(int64_t id,const at::Tensor& slot,const at::Tensor& output) {
  check_p2p_tensor(output);
  at::assert_no_overlap(slot,output);
  using Phase=vc::Communicator::PointToPointPhase;
  p2p_phase(id,static_cast<int64_t>(Phase::recv_ready),slot);
  p2p_copy(output,slot);
  p2p_phase(id,static_cast<int64_t>(Phase::recv_retire),slot);
}
void run(int64_t id,at::TensorList outputs,at::TensorList inputs) {
  std::shared_ptr<Prepared> p;
  {std::lock_guard lock(registry_mutex);auto it=registry.find(id);if(it!=registry.end())p=it->second.lock();}
  TORCH_CHECK(p,"expired prepared communication owner");
  drain_queue(p->queue);
  try{p->execute(outputs,inputs);}catch(...){abort_queue(p->queue);throw;}
}
void meta_run(int64_t,at::TensorList,at::TensorList) {}

std::unordered_map<int64_t,std::weak_ptr<PreparedConsumer>> consumers;
void consume(int64_t id,at::Tensor output,at::Tensor input) {
  std::shared_ptr<PreparedConsumer> p;
  {std::lock_guard lock(registry_mutex);auto it=consumers.find(id);if(it!=consumers.end())p=it->second.lock();}
  TORCH_CHECK(p,"expired borrowed consumer owner");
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
