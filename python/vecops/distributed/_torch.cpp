// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
// Optional c10d adapter. Shared-memory protocol and copy execution live in the
// framework-neutral core. Prepared graph nodes bypass c10d Work construction.
#include <ATen/core/Tensor.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <ATen/EmptyTensor.h>
#include <ATen/MemoryOverlap.h>
#include <ATen/ops/add.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/from_blob.h>
#include <ATen/record_function.h>
#include <torch/library.h>
#include <torch/csrc/distributed/c10d/Backend.hpp>
#include <torch/csrc/distributed/c10d/Store.hpp>
#include <torch/csrc/distributed/c10d/Work.hpp>
#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>
#include "vecops/comm/Communication.h"
#include "vecops/comm/Copy.h"
#include "vecops/memory/Model.h"
#include "vecops/memory/RuntimeBridge.h"
#include "vecops/runtime/KernelPlanAbi.h"
#include <atomic>
#include <chrono>
#include <deque>
#include <dlfcn.h>
#include <mutex>
#include <sstream>
#include <unordered_map>
#include <cstring>

namespace vc=vecops::comm;
namespace py=pybind11;
namespace {
std::shared_ptr<vecops::memory::model::MemoryRuntime> import_runtime_bridge(py::handle value) {
  namespace bridge=vecops::memory::bridge;
  if(!PyCapsule_CheckExact(value.ptr()) || !PyCapsule_IsValid(value.ptr(),bridge::capsule_name))
    throw py::type_error("expected a named MemoryRuntime bridge capsule from runtime.export_bridge()");
  auto* descriptor=static_cast<bridge::Descriptor*>(PyCapsule_GetPointer(value.ptr(),bridge::capsule_name));
  return bridge::acquire(*descriptor);
}
vc::Layout layout(const at::Tensor& t) {
  TORCH_CHECK(t.device().is_cpu() || t.device().is_meta(),"vecops communication requires CPU tensors");
  TORCH_CHECK(t.layout()==at::kStrided,"vecops communication requires strided tensors");
  TORCH_CHECK(!t.is_conj() && !t.is_neg(),"unresolved conjugate/negative communication view");
  for(size_t d=0;d<t.dim();++d)TORCH_CHECK(t.stride(d)>=0,"negative communication stride");
  return {t.sizes().vec(),t.strides().vec(),static_cast<size_t>(t.element_size())};
}
struct Ref {size_t argument,offset;};
struct Queue;
void drain_queue(const std::weak_ptr<Queue>&);
void abort_queue(const std::weak_ptr<Queue>&) noexcept;
struct Prepared {
  std::shared_ptr<vc::Plan> plan;
  vc::Specification specification;
  std::vector<Ref> in_refs,out_refs;
  std::vector<const void*> in_pointers;
  std::vector<void*> out_pointers;
  std::vector<vc::Layout> input_metadata,output_metadata;
  std::vector<at::ScalarType> input_types,output_types;
  std::mutex mutex;
  std::weak_ptr<Queue> queue;
  int64_t id=0;
  void execute(at::TensorList outputs,at::TensorList inputs) {
    std::unique_lock lock(mutex,std::try_to_lock);
    TORCH_CHECK(lock.owns_lock(),"concurrent use of one prepared communication instance");
    TORCH_CHECK(inputs.size()==input_metadata.size() && outputs.size()==output_metadata.size(),"prepared communication arity changed");
    auto check=[](const at::Tensor& t,const vc::Layout& l,at::ScalarType type) {
      TORCH_CHECK(t.device().is_cpu() && t.scalar_type()==type &&
                  t.sizes().equals(l.sizes) && t.strides().equals(l.strides),
                  "prepared communication metadata changed; prepare a new plan");
    };
    for(size_t i=0;i<inputs.size();++i)check(inputs[i],input_metadata[i],input_types[i]);
    for(size_t i=0;i<outputs.size();++i)check(outputs[i],output_metadata[i],output_types[i]);
    for(size_t i=0;i<in_refs.size();++i) {
      const auto& r=in_refs[i];
      auto* base=static_cast<const char*>(inputs[r.argument].const_data_ptr());
      in_pointers[i]=base?base+r.offset:nullptr;
    }
    for(size_t i=0;i<out_refs.size();++i) {
      const auto& r=out_refs[i];
      auto* base=static_cast<char*>(outputs[r.argument].mutable_data_ptr());
      out_pointers[i]=base?base+r.offset:nullptr;
    }
    plan->execute(out_pointers.data(),in_pointers.data());
  }
};
std::mutex registry_mutex;
std::unordered_map<int64_t,std::weak_ptr<Prepared>> registry;
std::atomic<int64_t> next_id{1};
struct PreparedPointToPoint {
  std::shared_ptr<vc::Communicator> communicator;
  vc::Communicator::PointToPointBinding binding;
  int64_t id;
  int peer,tag;
  bool sending;
};
std::mutex p2p_mutex;
std::unordered_map<int64_t,std::weak_ptr<PreparedPointToPoint>> p2p_bindings;
void p2p_phase(int64_t id,int64_t phase,const at::Tensor& slot) {
  std::shared_ptr<PreparedPointToPoint> endpoint;
  {
    std::lock_guard lock(p2p_mutex);
    if(auto it=p2p_bindings.find(id);it!=p2p_bindings.end())endpoint=it->second.lock();
  }
  TORCH_CHECK(endpoint && endpoint->binding.data==slot.const_data_ptr(),
              "point-to-point graph changed its prepared payload binding");
  using Phase=vc::Communicator::PointToPointPhase;
  TORCH_CHECK(phase>=0 && phase<=static_cast<int64_t>(Phase::recv_retire),
              "invalid point-to-point graph phase");
  endpoint->communicator->point_to_point_phase(
      endpoint->peer,endpoint->tag,endpoint->sending,endpoint->binding,static_cast<Phase>(phase));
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
  using Phase=vc::Communicator::PointToPointPhase;
  p2p_phase(id,static_cast<int64_t>(Phase::acquire),slot);
  at::add_out(slot,left,right);
  p2p_phase(id,static_cast<int64_t>(Phase::send),slot);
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
// The pointer table never crosses the Python boundary. A synchronous native
// consumer owns its output and joins every reader before the transport retires.
struct PreparedConsumer {
  std::shared_ptr<Prepared> publication;
  at::Tensor addresses;
  vc::Layout source_layout, destination_layout;
  at::ScalarType source_type, destination_type;
  const size_t source_bytes;
  const bool source_contiguous;
  c10::OperatorHandle operation;
  std::vector<int64_t> specs;
  c10::Stack stack;
  std::mutex mutex;
  int64_t id=0;
  PreparedConsumer(std::shared_ptr<Prepared> p,at::Tensor source,at::Tensor output,
                   const std::string& name,std::vector<int64_t> values,int size)
    :publication(std::move(p)),addresses(at::empty({size},at::kLong)),
     source_layout(layout(source)),destination_layout(layout(output)),
     source_type(source.scalar_type()),destination_type(output.scalar_type()),
     source_bytes(source.nbytes()),source_contiguous(source.is_contiguous()),
     operation(c10::Dispatcher::singleton().findSchemaOrThrow(name.c_str(),"")),specs(std::move(values)) {
    auto& schema=operation.schema();
    TORCH_CHECK(schema.arguments().size()==2+specs.size() && schema.returns().empty(),
                "borrowed consumer requires (Tensor addresses, Tensor(a!) output, int...)->()");
    for(size_t i=0;i<schema.arguments().size();++i) {
      auto type=schema.arguments()[i].type();
      // DSL specialization parameters have int? schemas so callers can leave
      // them inferred. This prebound consumer supplies every concrete value.
      if(i>=2 && type->kind()==c10::TypeKind::OptionalType)
        type=type->cast<c10::OptionalType>()->getElementType();
      TORCH_CHECK(type->kind()==(i<2?c10::TypeKind::TensorType:c10::TypeKind::IntType),
                  "unsupported borrowed consumer argument type: ",schema.arguments()[i].type()->str());
    }
    TORCH_CHECK(schema.arguments()[1].alias_info() && schema.arguments()[1].alias_info()->isWrite(),
                "borrowed consumer output must be declared mutable");
    stack.reserve(2+specs.size());
  }
  void execute(at::Tensor out,at::Tensor in) {
    std::unique_lock lock(mutex,std::try_to_lock);
    TORCH_CHECK(lock.owns_lock(),"concurrent borrowed consumer use");
    auto check=[](const at::Tensor& t,const vc::Layout& l,at::ScalarType type) {
      TORCH_CHECK(t.device().is_cpu() && t.scalar_type()==type && t.sizes().equals(l.sizes) && t.strides().equals(l.strides),
                  "borrowed consumer metadata changed");
    };
    check(in,source_layout,source_type);check(out,destination_layout,destination_type);
    drain_queue(publication->queue);
    const void* input=in.const_data_ptr();
    publication->plan->consume(&input,[&](const void* const* pointers,size_t count) {
      static_assert(sizeof(void*)==sizeof(int64_t));
      auto* target=addresses.mutable_data_ptr<int64_t>();
      for(size_t peer=0;peer<count;++peer)
        target[peer]=static_cast<int64_t>(reinterpret_cast<uintptr_t>(pointers[peer]));
      stack.clear();stack.emplace_back(addresses);stack.emplace_back(out);
      for(auto v:specs)stack.emplace_back(v);
      operation.callBoxed(&stack);
    });
  }
};
std::unordered_map<int64_t,std::weak_ptr<PreparedConsumer>> consumers;
void consume(int64_t id,at::Tensor output,at::Tensor input) {
  std::shared_ptr<PreparedConsumer> p;
  {std::lock_guard lock(registry_mutex);auto it=consumers.find(id);if(it!=consumers.end())p=it->second.lock();}
  TORCH_CHECK(p,"expired borrowed consumer owner");
  try{p->execute(output,input);}catch(...){abort_queue(p->publication->queue);throw;}
}
void meta_consume(int64_t,at::Tensor,at::Tensor) {}
struct PreparedExchange {
  std::shared_ptr<vc::ExchangeBuffer> buffer;
  std::weak_ptr<Queue> queue;
  const VecopsThreadPoolV1* pool=nullptr;
  std::vector<at::Tensor> producers,consumers;
  int64_t id=0;
  void phase(int64_t phase, uint32_t slot,uint64_t logical_site=0) {
    if(phase==0)buffer->begin(slot,logical_site);
    else if(phase==1)buffer->publish(slot);
    else if(phase==2)buffer->retire(slot);
    else TORCH_CHECK(false,"invalid exchange phase");
  }
};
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
void meta_exchange(int64_t,int64_t,int64_t,at::TensorList){}
class Pending;
std::atomic<uint64_t> next_capacity_provider{1};
struct Queue {
  std::mutex mutex;
  std::deque<c10::intrusive_ptr<Pending>> works;
  std::shared_ptr<vc::Communicator> communicator;
  std::atomic<size_t> pending{0};
  const uint64_t capacity_provider_id=next_capacity_provider.fetch_add(1);
  void wait(Pending* target);
  void drain();
  bool provision_capacity(bool allow_growth);
  bool preparation_consensus(bool local_success);
};
class Pending final:public c10d::Work {
public:
  std::weak_ptr<Queue> queue;
  std::shared_ptr<Prepared> prepared;
  std::vector<at::Tensor> outputs,inputs;
  Pending(int rank,std::shared_ptr<Queue> q,std::shared_ptr<Prepared> p,
      at::TensorList out,at::TensorList in):Work(rank,c10d::OpType::UNKNOWN),
      queue(q),prepared(std::move(p)),outputs(out.vec()),inputs(in.vec()) {}
  bool wait(std::chrono::milliseconds timeout=kNoTimeout) override {
    TORCH_CHECK(timeout==kNoTimeout,"per-Work timeout overrides are unsupported; configure communicator timeout");
    if(!isCompleted()) {
      auto q=queue.lock();TORCH_CHECK(q,"communication backend destroyed before Work completion");q->wait(this);
    }
    if(auto error=exception())std::rethrow_exception(error);
    return true;
  }
  void execute() {
    try{prepared->execute(outputs,inputs);finish();}catch(...){finish(std::current_exception());}
  }
  std::vector<at::Tensor> result()override{return outputs;}
  void abort() override {
    if(auto q=queue.lock())q->communicator->abort();
  }
};
void Queue::wait(Pending* target) {
  std::lock_guard lock(mutex);
  while(!target->isCompleted()) {
    TORCH_CHECK(!works.empty(),"missing communication queue entry");
    auto current=std::move(works.front());works.pop_front();current->execute();
    pending.fetch_sub(1,std::memory_order_release);
    if(auto error=current->exception())std::rethrow_exception(error);
  }
}
void Queue::drain() {
  if(!pending.load(std::memory_order_acquire))return;
  std::lock_guard lock(mutex);
  while(!works.empty()) {
    auto current=std::move(works.front());works.pop_front();current->execute();
    pending.fetch_sub(1,std::memory_order_release);
    if(auto error=current->exception())std::rethrow_exception(error);
  }
}
bool Queue::provision_capacity(bool allow_growth) {
  // Holding the queue lock through the cold collective also prevents a new
  // Work from being published between drain and the stopped handshake.
  std::lock_guard lock(mutex);
  while(!works.empty()) {
    auto current=std::move(works.front());works.pop_front();current->execute();
    pending.fetch_sub(1,std::memory_order_release);
    if(auto error=current->exception())std::rethrow_exception(error);
  }
  return communicator->provision_registered_capacity(allow_growth);
}
bool Queue::preparation_consensus(bool local_success) {
  std::lock_guard lock(mutex);
  while(!works.empty()) {
    auto current=std::move(works.front());works.pop_front();current->execute();
    pending.fetch_sub(1,std::memory_order_release);
    if(auto error=current->exception())std::rethrow_exception(error);
  }
  return communicator->preparation_consensus(local_success);
}
void drain_queue(const std::weak_ptr<Queue>& weak) {
  auto queue=weak.lock();TORCH_CHECK(queue,"prepared communication queue owner expired");
  queue->drain();
}
void abort_queue(const std::weak_ptr<Queue>& weak) noexcept {
  if(auto q=weak.lock())q->communicator->abort();
}
class PointToPointWork final : public c10d::Work {
  std::shared_ptr<vc::Communicator> communicator_;
  at::Tensor tensor_;
  std::function<void()> operation_;
  std::mutex wait_mutex_;
  int source_;
public:
  PointToPointWork(int rank,int source,std::shared_ptr<vc::Communicator> communicator,
                   at::Tensor tensor,std::function<void()> operation,bool sending)
      :Work(rank,sending?c10d::OpType::SEND:c10d::OpType::RECV),
       communicator_(std::move(communicator)),tensor_(std::move(tensor)),
       operation_(std::move(operation)),source_(source) {}
  bool wait(std::chrono::milliseconds timeout=kNoTimeout) override {
    TORCH_CHECK(timeout==kNoTimeout,"point-to-point Work uses the communicator timeout");
    std::lock_guard guard(wait_mutex_);
    if(operation_) {
      try {operation_();finish();} catch(...) {finish(std::current_exception());}
      operation_={};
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
struct ResidentKernel {
  std::atomic<uint32_t> references{1};
  std::shared_ptr<Prepared> publication;
  std::shared_ptr<PreparedConsumer> borrowed;
  std::shared_ptr<Queue> queue;
  std::vector<void*> data,out;
  std::vector<const void*> in;
  std::vector<vc::Layout> metadata;
  std::vector<uint32_t> types;
  std::vector<int64_t> addresses;
  std::vector<VecopsValue> consumer_values;
  VecopsPreparedKernelV1 consumer{},abi{};
  struct ConsumerOwner {
    VecopsPreparedKernelV1 abi{};
    ~ConsumerOwner(){if(abi.destroy)abi.destroy(abi.context);}
  } consumer_owner;
  VecopsExecutionContext execution{};
  vc::Plan::TeamConsumer team_consumer;
  std::mutex mutex;
  bool consumer_entered=false;
  size_t outputs=0;
  bool entered_once=false;
  uint64_t logical_site=0;
  std::vector<int> configured_modes;
  std::shared_ptr<PreparedExchange> direct_source;

  void bind_shared_source(int64_t handle) {
    std::unique_lock execution_lock(mutex,std::try_to_lock);
    TORCH_CHECK(execution_lock.owns_lock() && !entered_once && borrowed && !direct_source,
        "shared source requires a cold borrowed consumer");
    std::lock_guard registry_lock(registry_mutex);
    const auto at=exchanges.find(handle);
    auto exchange=at==exchanges.end()?nullptr:at->second.lock();
    TORCH_CHECK(exchange && exchange->queue.lock()==queue &&
        exchange->producers.size()==1 && exchange->consumers.size()==1,
        "shared source belongs to a different communicator or slot layout");
    const auto& producer=exchange->producers[0];
    const auto& gathered=exchange->consumers[0];
    TORCH_CHECK(producer.dim()==1 && gathered.dim()==2 && gathered.is_contiguous() &&
        gathered.size(0)==addresses.size() && gathered.size(1)==producer.numel() &&
        producer.scalar_type()==borrowed->source_type &&
        gathered.scalar_type()==producer.scalar_type() &&
        borrowed->source_contiguous && producer.nbytes()==borrowed->source_bytes,
        "shared source does not match the borrowed tensor geometry");
    const auto* base=static_cast<const char*>(gathered.const_data_ptr());
    for(size_t peer=0;peer<addresses.size();++peer)
      addresses[peer]=reinterpret_cast<int64_t>(base+peer*producer.nbytes());
    direct_source=std::move(exchange);
  }

  void set_logical_site(uint64_t site) {
    std::unique_lock lock(mutex,std::try_to_lock);
    TORCH_CHECK(lock.owns_lock() && !entered_once && site && (!logical_site || site==logical_site),
        "logical communication site must be set once before first execution");
    logical_site=site;
  }

  void configure_route(std::vector<int> modes) {
    std::unique_lock lock(mutex,std::try_to_lock);
    TORCH_CHECK(lock.owns_lock() && !entered_once,"configure communication placement before its first execution");
    auto replacement=std::make_shared<Prepared>();
    replacement->queue=publication->queue;
    replacement->specification=publication->specification;
    replacement->specification.copy_levels=modes;
    replacement->plan=queue->communicator->prepare(replacement->specification, /*defer_capacity=*/true);
    replacement->in_refs=publication->in_refs;replacement->out_refs=publication->out_refs;
    replacement->input_metadata=publication->input_metadata;replacement->output_metadata=publication->output_metadata;
    replacement->input_types=publication->input_types;replacement->output_types=publication->output_types;
    replacement->in_pointers.resize(replacement->in_refs.size());
    replacement->out_pointers.resize(replacement->out_refs.size());
    publication=std::move(replacement);
    configured_modes=std::move(modes);
  }

  template<class Fn> static int guard(VecopsError* error,Fn&& fn) noexcept {
    try{fn();return VECOPS_STATUS_OK;}catch(const std::exception& e){
      if(error){error->code=VECOPS_STATUS_EXECUTION_ERROR;error->message_required=std::strlen(e.what())+1;
        if(error->message && error->message_capacity){auto n=std::min<size_t>(std::strlen(e.what()),error->message_capacity-1);std::memcpy(error->message,e.what(),n);error->message[n]=0;}}
      return VECOPS_STATUS_EXECUTION_ERROR;
    }catch(...){return VECOPS_STATUS_EXECUTION_ERROR;}
  }
  ResidentKernel(std::shared_ptr<Prepared> p,std::shared_ptr<PreparedConsumer> b,
      const VecopsPreparedKernelV1* source,std::vector<uint32_t> wire_types)
      :publication(std::move(p)),borrowed(std::move(b)),types(std::move(wire_types)) {
    queue=publication->queue.lock();TORCH_CHECK(queue,"expired resident communication queue");
    configured_modes=publication->specification.copy_levels;
    const auto* pool=publication->plan->thread_pool();
    TORCH_CHECK(pool && pool->struct_size>=sizeof(VecopsThreadPoolV1) && pool->team_executor &&
        pool->team_executor->abi_major==1 && pool->team_executor->run && pool->max_parallelism,"resident communication requires a physical team");
    if(borrowed){metadata={borrowed->destination_layout,borrowed->source_layout};outputs=1;}
    else{metadata=publication->output_metadata;outputs=metadata.size();metadata.insert(metadata.end(),publication->input_metadata.begin(),publication->input_metadata.end());}
    TORCH_CHECK(types.size()==metadata.size(),"resident wire metadata arity changed");
    data.resize(metadata.size());in.resize(publication->in_refs.size());out.resize(publication->out_refs.size());
    execution.struct_size=sizeof(execution);execution.requested_threads=publication->plan->workers();execution.thread_pool=pool;
    if(borrowed) {
      TORCH_CHECK(source && source->struct_size>=sizeof(VecopsPreparedKernelV1) && source->abi_major==1 &&
          source->thread_pool==pool && source->bind_prevalidated && source->enter && source->run_lane && source->leave && source->retain && source->destroy,
          "borrowed resident consumer must expose the same physical provider");
      consumer=*source;consumer.retain(consumer.context);consumer_owner.abi=consumer;
      addresses.resize(borrowed->addresses.numel());consumer_values.resize(2);
      for(auto& value:consumer_values){value.struct_size=sizeof(VecopsValue);value.kind=VECOPS_VALUE_TENSOR;value.value.tensor.struct_size=sizeof(VecopsTensorView);}
      team_consumer=[this](const void* const* pointers,size_t count,const VecopsTeamContextV1& team) {
        TORCH_CHECK(count==addresses.size(),"borrowed pointer count changed");
        if(team.worker_id==0)for(size_t i=0;i<count;++i)addresses[i]=static_cast<int64_t>(reinterpret_cast<uintptr_t>(pointers[i]));
        char message[512]{};VecopsError error{sizeof(VecopsError),0,message,sizeof(message),0};
        if(team.worker_count>1)TORCH_CHECK(team.barrier(team.context,&error)==VECOPS_STATUS_OK,"borrowed address publication cancelled: ",message);
        if(team.worker_id==0) {
          RECORD_FUNCTION("vecops_comm::resident_consumer_kernel",c10::ArrayRef<c10::IValue>());
          TORCH_CHECK(consumer.run_lane(consumer.context,&team,&error)==VECOPS_STATUS_OK,"resident consumer failed: ",message);
        } else TORCH_CHECK(consumer.run_lane(consumer.context,&team,&error)==VECOPS_STATUS_OK,"resident consumer failed: ",message);
      };
    }
    abi.struct_size=sizeof(abi);abi.abi_major=1;abi.context=this;
    abi.workers=std::max(std::min(publication->plan->workers(),pool->max_parallelism(pool->context)),consumer.workers);abi.grids=1;
    abi.thread_pool=pool;abi.execution_context=&execution;
    abi.retain=[](void* c){static_cast<ResidentKernel*>(c)->references.fetch_add(1,std::memory_order_relaxed);};
    abi.destroy=[](void* c){auto* self=static_cast<ResidentKernel*>(c);if(self->references.fetch_sub(1,std::memory_order_acq_rel)==1)delete self;};
    abi.bind_prevalidated=[](void* c,const VecopsCall* call,VecopsError* error){return guard(error,[&]{static_cast<ResidentKernel*>(c)->bind(call,false);});};
    abi.bind=[](void* c,const VecopsCall* call,VecopsError* error){return guard(error,[&]{static_cast<ResidentKernel*>(c)->bind(call,true);});};
    abi.enter=[](void* c,VecopsError* error){return guard(error,[&]{
      auto& self=*static_cast<ResidentKernel*>(c);
      TORCH_CHECK(self.mutex.try_lock(),"concurrent resident communication instance use");
      try{self.entered_once=true;self.queue->drain();if(self.borrowed){TORCH_CHECK(self.consumer.enter(self.consumer.context,error)==VECOPS_STATUS_OK,"consumer enter failed");self.consumer_entered=true;}}
      catch(...){if(self.direct_source)self.direct_source->buffer->abort();self.queue->communicator->abort();self.mutex.unlock();throw;}
    });};
    abi.run_lane=[](void* c,const VecopsTeamContextV1* team,VecopsError* error){return guard(error,[&]{
      auto& self=*static_cast<ResidentKernel*>(c);
      if(self.direct_source) {
        TORCH_CHECK(self.consumer.run_lane(self.consumer.context,team,error)==VECOPS_STATUS_OK,
                    "shared source consumer failed");
        return;
      }
      if(team->worker_id==0) {
        RECORD_FUNCTION(self.borrowed?"vecops_comm::resident_consume":"vecops_comm::resident_run",c10::ArrayRef<c10::IValue>());
        self.publication->plan->execute_on_team(self.out.data(),self.in.data(),*team,self.borrowed?&self.team_consumer:nullptr,self.logical_site);
      } else self.publication->plan->execute_on_team(self.out.data(),self.in.data(),*team,self.borrowed?&self.team_consumer:nullptr,self.logical_site);
    });};
    abi.leave=[](void* c,uint32_t success){auto& self=*static_cast<ResidentKernel*>(c);if(!success){if(self.direct_source)self.direct_source->buffer->abort();self.queue->communicator->abort();}if(self.consumer_entered){self.consumer.leave(self.consumer.context,success);self.consumer_entered=false;}self.mutex.unlock();};
    abi.replay=[](void* c,VecopsError* error){auto& self=*static_cast<ResidentKernel*>(c);
      auto status=self.abi.enter(c,error);if(status)return status;
      status=self.abi.thread_pool->team_executor->run(self.abi.thread_pool->context,self.abi.workers,c,
        [](void* c,const VecopsTeamContextV1* team){auto& self=*static_cast<ResidentKernel*>(c);char message[512]{};VecopsError e{sizeof(VecopsError),0,message,sizeof(message),0};TORCH_CHECK(self.abi.run_lane(c,team,&e)==VECOPS_STATUS_OK,"resident collective failed: ",message);},error);
      self.abi.leave(c,status==VECOPS_STATUS_OK);return status;
    };
  }
  void bind(const VecopsCall* call,bool validate) {
    TORCH_CHECK(call && call->num_values==data.size(),"resident communication argument count changed");
    for(size_t i=0;i<data.size();++i) {
      const auto& value=call->values[i];TORCH_CHECK(value.kind==VECOPS_VALUE_TENSOR,"resident communication requires tensors");
      const auto& t=value.value.tensor;const auto& m=metadata[i];
      if(validate){TORCH_CHECK(t.dtype==types[i] && t.rank==m.sizes.size(),"resident communication dtype/rank changed");
        for(size_t d=0;d<m.sizes.size();++d)TORCH_CHECK(t.sizes[d]==m.sizes[d] && t.strides[d]==m.strides[d],"resident communication layout changed");}
      data[i]=t.data?static_cast<char*>(t.data)+t.byte_offset:nullptr;
    }
    for(size_t i=0;i<in.size();++i){auto r=publication->in_refs[i];auto* p=static_cast<const char*>(data[outputs+r.argument]);in[i]=p?p+r.offset:nullptr;}
    if(!borrowed)for(size_t i=0;i<out.size();++i){auto r=publication->out_refs[i];auto* p=static_cast<char*>(data[r.argument]);out[i]=p?p+r.offset:nullptr;}
    if(borrowed) {
      TORCH_CHECK(!direct_source || in[0]==direct_source->producers[0].const_data_ptr(),
                  "borrowed input does not match its shared source");
      consumer_values[0].value.tensor.data=addresses.data();consumer_values[1].value.tensor.data=data[0];
      VecopsCall frame{sizeof(VecopsCall),2,consumer_values.data(),nullptr,0,consumer.execution_context};
      char message[512]{};VecopsError error{sizeof(VecopsError),0,message,sizeof(message),0};
      TORCH_CHECK(consumer.bind_prevalidated(consumer.context,&frame,&error)==VECOPS_STATUS_OK,"resident consumer binding failed: ",message);
    }
  }
};
struct ResidentLease {
  ResidentKernel* kernel;
  explicit ResidentLease(ResidentKernel* p):kernel(p){}
  ~ResidentLease(){kernel->abi.destroy(kernel);}
  uint64_t address()const{return reinterpret_cast<uintptr_t>(&kernel->abi);}
  void configure_route(std::vector<int> modes){kernel->configure_route(std::move(modes));}
  void bind_shared_source(int64_t handle){kernel->bind_shared_source(handle);}
  std::vector<int> route_modes()const{return kernel->configured_modes;}
  std::string capacity_provider_id()const{return "comm-capacity/"+std::to_string(kernel->queue->capacity_provider_id);}
  bool provision_capacity(bool allow_growth){std::lock_guard lock(kernel->mutex);return kernel->queue->provision_capacity(allow_growth);}
  bool preparation_consensus(bool success){std::lock_guard lock(kernel->mutex);return kernel->queue->preparation_consensus(success);}
};
void check_metadata(at::TensorList actual,const std::vector<vc::Layout>& expected,const std::vector<at::ScalarType>& types) {
  TORCH_CHECK(actual.size()==expected.size(),"resident graph communication arity changed");
  for(size_t i=0;i<actual.size();++i){auto m=layout(actual[i]);TORCH_CHECK(actual[i].scalar_type()==types[i] && m.sizes==expected[i].sizes && m.strides==expected[i].strides,"resident graph communication metadata changed");}
}
struct ResidentExchangePhase {
  std::atomic<uint32_t> references{1};
  std::shared_ptr<PreparedExchange> exchange;
  VecopsExecutionContext execution{};
  VecopsPreparedKernelV1 abi{};
  int64_t phase;
  uint32_t slot;
  uint64_t logical_site;

  ResidentExchangePhase(std::shared_ptr<PreparedExchange> owner,int64_t operation,uint32_t index,uint64_t site)
      :exchange(std::move(owner)),phase(operation),slot(index),logical_site(site) {
    execution.struct_size=sizeof(execution);
    execution.requested_threads=1;
    execution.thread_pool=exchange->pool;
    abi.struct_size=sizeof(abi);
    abi.abi_major=1;
    abi.context=this;
    abi.workers=1;
    abi.grids=1;
    abi.thread_pool=exchange->pool;
    abi.execution_context=&execution;
    abi.retain=[](void* c){static_cast<ResidentExchangePhase*>(c)->references.fetch_add(1,std::memory_order_relaxed);};
    abi.destroy=[](void* c){
      auto* self=static_cast<ResidentExchangePhase*>(c);
      if(self->references.fetch_sub(1,std::memory_order_acq_rel)==1)delete self;
    };
    abi.bind_prevalidated=abi.bind=[](void* c,const VecopsCall* call,VecopsError* error) {
      return ResidentKernel::guard(error,[&]{
        auto& self=*static_cast<ResidentExchangePhase*>(c);
        TORCH_CHECK(call && call->num_values==2,"exchange requires exactly two storage bindings");
        const auto& producer=call->values[0];
        const auto& consumer=call->values[1];
        auto matches=[](const VecopsValue& value,const at::Tensor& expected) {
          return value.kind==VECOPS_VALUE_TENSOR && value.value.tensor.byte_offset==0 &&
              value.value.tensor.data==expected.const_data_ptr();
        };
        TORCH_CHECK(matches(producer,self.exchange->producers[self.slot]) &&
            matches(consumer,self.exchange->consumers[self.slot]),"exchange storage bindings changed");
      });
    };
    abi.enter=[](void* c,VecopsError* error) {
      return ResidentKernel::guard(error,[&]{
        auto& self=*static_cast<ResidentExchangePhase*>(c);
        try { drain_queue(self.exchange->queue); }
        catch (...) { self.exchange->buffer->abort();throw; }
      });
    };
    abi.run_lane=[](void* c,const VecopsTeamContextV1* team,VecopsError* error) {
      return ResidentKernel::guard(error,[&]{
        auto& self=*static_cast<ResidentExchangePhase*>(c);
        auto barrier=[&]{
          if(team->worker_count>1)
            TORCH_CHECK(team->barrier(team->context,error)==VECOPS_STATUS_OK,"exchange team cancelled");
        };
        // All producer stores / consumer reads must finish before lane zero
        // releases ready / retired. On begin and publish all lanes must also
        // observe lane zero's acquire before accessing the shared aliases.
        if(self.phase!=0)barrier();
        if(team->worker_id==0)self.exchange->phase(self.phase,self.slot,self.logical_site);
        if(self.phase!=2)barrier();
      });
    };
    abi.leave=[](void* c,uint32_t success) {
      if(!success)static_cast<ResidentExchangePhase*>(c)->exchange->buffer->abort();
    };
    abi.replay=[](void* c,VecopsError* error) {
      auto& self=*static_cast<ResidentExchangePhase*>(c);
      auto status=self.abi.enter(c,error);
      if(status!=VECOPS_STATUS_OK)return status;
      status=ResidentKernel::guard(error,[&]{self.exchange->phase(self.phase,self.slot,self.logical_site);});
      self.abi.leave(c,status==VECOPS_STATUS_OK);
      return status;
    };
  }
};
std::shared_ptr<ResidentExchangePhase> resident_exchange(int64_t id,int64_t phase,int64_t slot,
    const std::vector<at::Tensor>& meta,uint64_t logical_site) {
  std::shared_ptr<PreparedExchange> p;
  {std::lock_guard lock(registry_mutex);auto it=exchanges.find(id);if(it!=exchanges.end())p=it->second.lock();}
  TORCH_CHECK(p && phase>=0 && phase<=2 && slot>=0 && slot<p->producers.size(),"invalid resident exchange phase");
  const auto& producer=p->producers[slot];
  const auto& consumer=p->consumers[slot];
  check_metadata(meta,{layout(producer),layout(consumer)},{producer.scalar_type(),consumer.scalar_type()});
  return std::shared_ptr<ResidentExchangePhase>(new ResidentExchangePhase(std::move(p),phase,slot,logical_site),
      [](ResidentExchangePhase* plan){plan->abi.destroy(plan);});
}
std::shared_ptr<ResidentLease> resident_plan(int64_t id,const std::vector<at::Tensor>& out,const std::vector<at::Tensor>& in,std::vector<uint32_t> types,uint64_t consumer_address) {
  std::shared_ptr<Prepared> p;std::shared_ptr<PreparedConsumer> b;
  {std::lock_guard lock(registry_mutex);
    if(consumer_address){auto it=consumers.find(id);if(it!=consumers.end())b=it->second.lock();if(b)p=b->publication;}
    else{auto it=registry.find(id);if(it!=registry.end())p=it->second.lock();}}
  TORCH_CHECK(p,"expired resident communication plan");
  const auto* pool=p->plan->thread_pool();
  if(!pool || pool->struct_size<sizeof(VecopsThreadPoolV1) || !pool->max_parallelism || !pool->team_executor ||
      pool->team_executor->struct_size<sizeof(VecopsTeamExecutorV1) || pool->team_executor->abi_major!=1 || !pool->team_executor->run)return {};
  if(consumer_address && reinterpret_cast<const VecopsPreparedKernelV1*>(consumer_address)->thread_pool!=pool)return {};
  if(b){check_metadata(out,{b->destination_layout},{b->destination_type});check_metadata(in,{b->source_layout},{b->source_type});}
  else{check_metadata(out,p->output_metadata,p->output_types);check_metadata(in,p->input_metadata,p->input_types);}
  return std::make_shared<ResidentLease>(new ResidentKernel(std::move(p),std::move(b),
      reinterpret_cast<const VecopsPreparedKernelV1*>(consumer_address),std::move(types)));
}
py::tuple resident_consumer_info(int64_t id) {
  std::shared_ptr<PreparedConsumer> p;
  {std::lock_guard lock(registry_mutex);auto it=consumers.find(id);if(it!=consumers.end())p=it->second.lock();}
  TORCH_CHECK(p,"expired resident consumer");return py::make_tuple(p->operation.schema().name(),p->addresses,p->specs);
}
struct RoutingLifetime {std::atomic<bool> alive{true};};
std::atomic<uint64_t> next_routing_id{1};
class Backend final:public c10d::Backend {
  std::shared_ptr<vc::Communicator> communicator_;
  vc::Options sample_options_;
  vc::Exchange sample_exchange_;
  const VecopsThreadPoolV1* executor_=nullptr;
  std::shared_ptr<Queue> queue_=std::make_shared<Queue>();
  mutable std::mutex plans_mutex_;
  bool sealed_=false;
  bool shutdown_confirmed_=false;
  std::string shutdown_error_;
  std::vector<int> route_override_;
  std::unordered_map<std::string,std::vector<int>> routes_;
  std::vector<std::shared_ptr<PreparedConsumer>> consumers_;
  std::unordered_map<std::string,std::shared_ptr<PreparedConsumer>> consumer_cache_;
  std::vector<std::shared_ptr<PreparedExchange>> exchanges_;
  std::unordered_map<std::string,std::shared_ptr<Prepared>> plans_;
  std::shared_ptr<RoutingLifetime> routing_lifetime_=std::make_shared<RoutingLifetime>();
  uint64_t routing_id_=next_routing_id.fetch_add(1,std::memory_order_relaxed);
  // This metadata is accessed only by bindings that hold the Python GIL.
  std::string tuning_context_;
  std::string template_context_digest_;
  uint64_t tuning_context_revision_ = 0;
public:
  const std::string& tuning_context() const { return tuning_context_; }
  void set_tuning_context(std::string context) {
    tuning_context_ = std::move(context);
    template_context_digest_.clear();
    ++tuning_context_revision_;
  }
  py::tuple template_context_snapshot() const {
    if (template_context_digest_.empty())
      return py::make_tuple(tuning_context_revision_, py::none(), tuning_context_);
    return py::make_tuple(tuning_context_revision_, template_context_digest_, py::none());
  }
  void remember_template_context(uint64_t revision, std::string digest) {
    // Python's digest computation can release the GIL. Never publish a
    // digest computed from a context superseded during that computation.
    if (tuning_context_revision_ == revision)
      template_context_digest_ = std::move(digest);
  }
  std::string payload_pool;
  uint64_t payload_page=0;
  uint64_t routing_id()const{return routing_id_;}
  std::shared_ptr<RoutingLifetime> routing_lifetime()const{return routing_lifetime_;}
  Backend(c10::intrusive_ptr<c10d::Store> store,int rank,int size,uint64_t timeout,
      uint32_t threads,uint64_t executor,std::shared_ptr<vecops::memory::model::MemoryRuntime> runtime,
      std::string pool,std::vector<int> groups,
      size_t initial,size_t threshold,size_t chunk,bool relay,
      std::vector<std::vector<int>> levels,std::vector<int> modes,
      bool row_owned,bool early_snapshot,std::optional<size_t> sdma_min_bytes,int sdma_progress_cpu,bool sdma_cross_engine_only,std::vector<unsigned> sdma_numa_nodes):c10d::Backend(rank,size) {
    auto phase=std::make_shared<size_t>(0);
    vc::Exchange exchange=[store,rank,size,phase](const std::string& own) {
      std::string prefix="vecops-comm/bootstrap/"+std::to_string((*phase)++)+"/";
      store->set(prefix+std::to_string(rank),std::vector<uint8_t>(own.begin(),own.end()));
      std::vector<std::string> result;result.reserve(size);
      for(int p=0;p<size;++p){auto data=store->get(prefix+std::to_string(p));result.emplace_back(data.begin(),data.end());}
      return result;
    };
    vc::Options options;options.threads=threads;
    payload_pool=pool;
    options.memory_runtime=std::move(runtime);options.payload_pool=std::move(pool);
    options.locality_groups=std::move(groups);options.timeout_ms=timeout;
    options.initial_capacity=initial;options.relay_threshold=threshold;
    options.chunk_bytes=chunk;options.relay=relay;
    options.replica_levels=std::move(levels);options.copy_levels=std::move(modes);
    options.row_owned_copy=row_owned;options.early_snapshot=early_snapshot;
    options.sdma_min_bytes=sdma_min_bytes;options.sdma_progress_cpu=sdma_progress_cpu;
    options.sdma_cross_engine_only=sdma_cross_engine_only;
    options.sdma_numa_nodes=std::move(sdma_numa_nodes);
    sample_options_=options;sample_options_.sdma_min_bytes=0;sample_options_.initial_capacity=1;sample_options_.relay=false;
    sample_options_.replica_levels.clear();sample_options_.copy_levels.clear();
    sample_exchange_=exchange;executor_=reinterpret_cast<const VecopsThreadPoolV1*>(executor);
    vc::Mailbox mailbox{
      [store](const std::string& key,const std::string& value) {
        store->set(key,std::vector<uint8_t>(value.begin(),value.end()));
      },
      [store](const std::string& key)->std::optional<std::string> {
        if(!store->check({key}))return std::nullopt;
        auto value=store->get(key);
        return std::string(value.begin(),value.end());
      },
      [store](const std::string& key) {store->deleteKey(key);}
    };
    communicator_=vc::Communicator::create(rank,size,options,std::move(exchange),
        reinterpret_cast<const VecopsThreadPoolV1*>(executor),std::move(mailbox));
    queue_->communicator=communicator_;
  }
  ~Backend()override {
    routing_lifetime_->alive.store(false,std::memory_order_release);
    communicator_->abort();
    std::lock_guard lock(registry_mutex);
    for(auto& [key,p]:plans_)registry.erase(p->id);
    for(auto& p:consumers_)consumers.erase(p->id);
    for(auto& p:exchanges_)exchanges.erase(p->id);
  }
  const std::string getBackendName()const override{return "vecops";}
  std::shared_ptr<Prepared> prepare(const std::string& kind,at::TensorList outputs,
      at::TensorList inputs,std::vector<int64_t> out_splits={},std::vector<int64_t> in_splits={},int root=0,std::vector<int> requested_modes={},bool materialized_calibration=true,
      std::vector<int> gather_receivers={}) {
    std::ostringstream stream;stream<<kind<<':'<<root;
    for(auto list:{outputs,inputs})for(const auto& t:list) {
      stream<<'/'<<t.scalar_type()<<':'<<t.sizes()<<':'<<t.strides();
    }
    for(auto n:out_splits)stream<<'o'<<n;
    for(auto n:in_splits)stream<<'i'<<n;
    for(auto receiver:gather_receivers)stream<<'r'<<receiver;
    std::string base_key=stream.str(),key=base_key;
    std::lock_guard lock(plans_mutex_);
    auto modes=requested_modes.empty()?route_override_:requested_modes;
    if(materialized_calibration && modes.empty())if(auto it=routes_.find(base_key);it!=routes_.end())modes=it->second;
    if(!materialized_calibration)key="borrowed/"+key;
    for(int mode:modes)key+="@"+std::to_string(mode);
    if(auto found=plans_.find(key);found!=plans_.end())return found->second;
    auto p=std::make_shared<Prepared>();p->queue=queue_;vc::Specification spec;spec.root=root;spec.copy_levels=modes;
    spec.gather_receivers=std::move(gather_receivers);
    if(!inputs.empty())spec.element_type=static_cast<uint64_t>(inputs[0].scalar_type())+1;
    for(const auto& t:inputs){p->input_metadata.push_back(layout(t));p->input_types.push_back(t.scalar_type());}
    for(const auto& t:outputs){p->output_metadata.push_back(layout(t));p->output_types.push_back(t.scalar_type());}
    auto add_input=[&](size_t arg,vc::Layout l,size_t offset=0){spec.inputs.push_back(std::move(l));p->in_refs.push_back({arg,offset});};
    auto add_output=[&](size_t arg,vc::Layout l,size_t offset=0){spec.outputs.push_back(std::move(l));p->out_refs.push_back({arg,offset});};
    auto require_type=[&] {
      for(const auto& t:outputs)TORCH_CHECK(inputs.empty() || t.scalar_type()==inputs[0].scalar_type(),"collective dtype mismatch");
      for(const auto& t:inputs)TORCH_CHECK(t.scalar_type()==inputs[0].scalar_type(),"collective dtype mismatch");
    };
    require_type();
    if(kind=="barrier")spec.operation=vc::Operation::Barrier;
    else if(kind=="all_gather" || kind=="all_gather_into_tensor" || kind=="all_gatherv") {
      TORCH_CHECK(inputs.size()==1,"AllGather requires one input");spec.operation=vc::Operation::AllGather;
      add_input(0,layout(inputs[0]));
      if(kind=="all_gather")for(size_t i=0;i<outputs.size();++i)add_output(i,layout(outputs[i]));
      else {
        TORCH_CHECK(outputs.size()==1 && outputs[0].is_contiguous(),"joined AllGather output must be contiguous");
        if(out_splits.empty())out_splits.assign(getSize(),inputs[0].numel());
        TORCH_CHECK(out_splits.size()==getSize(),"invalid gather counts");
        size_t offset=0;for(auto n:out_splits){TORCH_CHECK(n>=0,"negative gather count");add_output(0,{{n},{1},static_cast<size_t>(inputs[0].element_size())},offset);offset+=n*inputs[0].element_size();}
        TORCH_CHECK(offset==outputs[0].nbytes(),"gather output capacity/count mismatch");
      }
    }else if(kind=="all_to_all" || kind=="all_to_all_single") {
      spec.operation=vc::Operation::AllToAll;
      if(kind=="all_to_all") {
        for(size_t i=0;i<inputs.size();++i)add_input(i,layout(inputs[i]));
        for(size_t i=0;i<outputs.size();++i)add_output(i,layout(outputs[i]));
      }else {
        TORCH_CHECK(inputs.size()==1 && outputs.size()==1,"AllToAllSingle requires one input/output");
        auto split=[&](const at::Tensor& t,std::vector<int64_t> counts,bool input) {
          TORCH_CHECK(t.dim()>0 && t.is_contiguous(),"AllToAllSingle requires contiguous nonscalar tensors");
          if(counts.empty()){TORCH_CHECK(t.size(0)%getSize()==0,"uneven split without explicit counts");counts.assign(getSize(),t.size(0)/getSize());}
          TORCH_CHECK(counts.size()==getSize(),"invalid AllToAll counts");
          int64_t total=0;size_t offset=0;
          size_t row=t.element_size();for(int d=1;d<t.dim();++d)row*=t.size(d);
          for(auto n:counts){TORCH_CHECK(n>=0,"negative AllToAll count");auto l=layout(t);l.sizes[0]=n;
            if(input)add_input(0,std::move(l),offset);else add_output(0,std::move(l),offset);
            offset+=n*row;total+=n;}
          TORCH_CHECK(total==t.size(0),"AllToAll counts do not match dim0");
        };split(inputs[0],in_splits,true);split(outputs[0],out_splits,false);
      }
    }else if(kind=="broadcast" || kind=="sum") {
      TORCH_CHECK(outputs.size()==1 && inputs.size()==1,"broadcast/reduce requires one tensor");
      spec.operation=kind=="sum"?vc::Operation::SumFloat32:vc::Operation::Broadcast;
      if(kind=="sum")TORCH_CHECK(inputs[0].scalar_type()==at::kFloat,"SUM supports float32 only");
      add_input(0,layout(inputs[0]));add_output(0,layout(outputs[0]));
    }else TORCH_CHECK(false,"unsupported vecops collective: ",kind);
    p->specification=spec;
    p->plan=communicator_->prepare(std::move(spec));
    p->in_pointers.resize(p->in_refs.size());p->out_pointers.resize(p->out_refs.size());
    p->id=next_id.fetch_add(1);
    {std::lock_guard guard(registry_mutex);registry[p->id]=p;}
    plans_.emplace(std::move(key),p);return p;
  }
  std::string plan_key(const std::string& kind,at::TensorList out,at::TensorList in) {
    std::ostringstream stream;stream<<kind<<':'<<0;
    for(auto list:{out,in})for(const auto& t:list)stream<<'/'<<t.scalar_type()<<':'<<t.sizes()<<':'<<t.strides();
    return stream.str();
  }
  void set_route(std::vector<int> modes) {
    std::lock_guard lock(plans_mutex_);TORCH_CHECK(!sealed_,"cannot tune routing after seal");route_override_=std::move(modes);
  }
  void configure_routes(std::unordered_map<std::string,std::vector<int>> routes) {
    std::lock_guard lock(plans_mutex_);TORCH_CHECK(!sealed_,"cannot configure routing after seal");routes_=std::move(routes);route_override_.clear();
  }
  std::vector<double> measure_barriers(unsigned warmup,unsigned rounds) {
    TORCH_CHECK(warmup<=31 && rounds>=3 && rounds<=31,"invalid bounded barrier sample counts");
    // A dedicated tiny control communicator keeps the real transport's first
    // payload invocation unstarted, so prepare+seal can still provision all
    // source/relay roots cold. Its actual page is charged by the same Runtime.
    auto control=vc::Communicator::create(getRank(),getSize(),sample_options_,sample_exchange_,executor_);
    vc::Specification specification;specification.operation=vc::Operation::Barrier;
    auto plan=control->prepare(std::move(specification));
    std::vector<double> samples;samples.reserve(rounds);
    for(unsigned i=0;i<warmup+rounds;++i) {
      auto start=std::chrono::steady_clock::now();
      plan->execute(nullptr,nullptr);
      if(i>=warmup)samples.push_back(std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count());
    }
    control->close();
    return samples;
  }
  py::tuple prepare_exchange(std::vector<int64_t> shape,at::ScalarType type,uint32_t slots,
      const std::string& placement,const std::string& operation,
      size_t stripe_bytes,bool interleaved_producer,bool interleaved_consumer,bool reuse_publication) {
    TORCH_CHECK(placement=="source" || placement=="destination","page placement must be source or destination");
    const bool gather=operation=="all_gather";
    TORCH_CHECK(gather || operation=="all_to_all","unsupported page exchange operation");
    auto sizes=shape;sizes.insert(sizes.begin(),getSize());
    std::vector<int64_t> strides(sizes.size());
    int64_t step=1;bool empty=false;
    for(size_t d=shape.size();d>0;--d) {
      const auto n=shape[d-1];
      TORCH_CHECK(n>=0 && step<=INT64_MAX/std::max<int64_t>(n,1),"invalid exchange shape");
      strides[d]=step;
      step*=std::max<int64_t>(n,1);
      empty|=n==0;
    }
    const size_t item=c10::elementSize(type),count=empty?0:step;
    TORCH_CHECK(count<=SIZE_MAX/item,"exchange byte count overflow");
    auto p=std::make_shared<PreparedExchange>();p->queue=queue_;p->pool=executor_;
    p->buffer=communicator_->prepare_exchange(count*item,slots,
        placement=="source"?vc::PagePlacement::Source:vc::PagePlacement::Destination,
        gather?vc::PageExchangeKind::AllGather:vc::PageExchangeKind::AllToAll,
        {stripe_bytes,interleaved_producer,interleaved_consumer},reuse_publication);
    TORCH_CHECK(p->buffer->block_stride()%item==0 && p->buffer->block_stride()/item<=INT64_MAX,
        "page stride cannot be represented in dtype elements");
    strides[0]=p->buffer->block_stride()/item;
    for(uint32_t slot=0;slot<slots;++slot) {
      auto owner=p->buffer;
      auto producer_sizes=gather?at::IntArrayRef(shape):at::IntArrayRef(sizes);
      auto producer_strides=gather?at::IntArrayRef(strides).slice(1):at::IntArrayRef(strides);
      p->producers.push_back(at::from_blob(owner->producer(slot),producer_sizes,producer_strides,[owner](void*){},at::TensorOptions().dtype(type)));
      p->consumers.push_back(at::from_blob(const_cast<void*>(owner->consumer(slot)),sizes,strides,[owner](void*){},at::TensorOptions().dtype(type)));
    }
    p->id=next_id.fetch_add(1);
    {std::lock_guard lock(registry_mutex);exchanges[p->id]=p;}
    exchanges_.push_back(p);return py::make_tuple(p->id,p->producers,p->consumers);
  }
  int64_t prepare_consumer(at::Tensor source,at::Tensor output,const std::string& name,std::vector<int64_t> specs) {
    // Layout-only placeholders: no P-way full-result allocation.
    std::vector<at::Tensor> outputs(getSize(),source);
    auto publication=prepare("all_gather",outputs,{source},{},{},0,{},false);
    std::ostringstream key_stream;key_stream<<publication->id<<'/'<<name<<'/'<<output.scalar_type()<<':'<<output.sizes()<<':'<<output.strides();
    for(auto value:specs)key_stream<<'/'<<value;
    auto key=key_stream.str();std::lock_guard lock(plans_mutex_);
    if(auto it=consumer_cache_.find(key);it!=consumer_cache_.end())return it->second->id;
    TORCH_CHECK(!sealed_,"cannot prepare a new borrowed consumer after seal");
    auto p=std::make_shared<PreparedConsumer>(publication,source,output,name,std::move(specs),getSize());
    p->id=next_id.fetch_add(1);
    {std::lock_guard lock(registry_mutex);consumers[p->id]=p;}
    consumers_.push_back(p);consumer_cache_[key]=p;return p->id;
  }
  c10::intrusive_ptr<c10d::Work> submit(const std::string& kind,at::TensorList out,at::TensorList in,
      std::vector<int64_t> os={},std::vector<int64_t> is={},int root=0,std::vector<int> gather_receivers={}) {
    std::shared_ptr<Prepared> p;
    try {p=prepare(kind,out,in,std::move(os),std::move(is),root,{},true,std::move(gather_receivers));}
    catch(...){communicator_->abort();throw;}
    auto work=c10::make_intrusive<Pending>(getRank(),queue_,std::move(p),out,in);
    {std::lock_guard lock(queue_->mutex);queue_->works.push_back(work);queue_->pending.fetch_add(1,std::memory_order_release);}return work;
  }
  c10::intrusive_ptr<c10d::Work> allgather(std::vector<std::vector<at::Tensor>>& out,std::vector<at::Tensor>& in,const c10d::AllgatherOptions&)override {
    TORCH_CHECK(out.size()==1,"vecops supports one CPU input per AllGather");return submit("all_gather",out[0],in);
  }
  c10::intrusive_ptr<c10d::Work> _allgather_base(at::Tensor& out,at::Tensor& in,const c10d::AllgatherOptions&)override{return submit("all_gather_into_tensor",{out},{in});}
  c10::intrusive_ptr<c10d::Work> alltoall(std::vector<at::Tensor>& out,std::vector<at::Tensor>& in,const c10d::AllToAllOptions&)override{return submit("all_to_all",out,in);}
  c10::intrusive_ptr<c10d::Work> alltoall_base(at::Tensor& out,at::Tensor& in,std::vector<int64_t>& os,std::vector<int64_t>& is,const c10d::AllToAllOptions&)override{return submit("all_to_all_single",{out},{in},os,is);}
  c10::intrusive_ptr<c10d::Work> broadcast(std::vector<at::Tensor>& t,const c10d::BroadcastOptions& o)override{return submit("broadcast",t,t,{}, {},o.rootRank);}
  c10::intrusive_ptr<c10d::Work> allreduce(std::vector<at::Tensor>& t,const c10d::AllreduceOptions& o)override {
    TORCH_CHECK(o.reduceOp==c10d::ReduceOp::SUM,"vecops supports SUM only");return submit("sum",t,t);
  }
  c10::intrusive_ptr<c10d::Work> barrier(const c10d::BarrierOptions&)override{return submit("barrier",{},{});}
  c10::intrusive_ptr<c10d::Work> point_to_point(std::vector<at::Tensor>& tensors,int peer,int tag,bool sending) {
    TORCH_CHECK(tensors.size()==1,"vecops point-to-point requires one tensor");
    const auto& tensor=tensors.front();
    layout(tensor);
    TORCH_CHECK(tensor.device().is_cpu() && tensor.is_contiguous(),
                "vecops point-to-point requires a contiguous CPU tensor");
    const auto type=static_cast<uint64_t>(tensor.scalar_type())+1;
    auto operation=sending
        ?communicator_->send(peer,tag,tensor.const_data_ptr(),tensor.nbytes(),type)
        :communicator_->recv(peer,tag,tensor.mutable_data_ptr(),tensor.nbytes(),type);
    return c10::make_intrusive<PointToPointWork>(getRank(),peer,communicator_,tensor,
                                               std::move(operation),sending);
  }
  c10::intrusive_ptr<c10d::Work> send(std::vector<at::Tensor>& tensors,int peer,int tag) override {
    return point_to_point(tensors,peer,tag,true);
  }
  c10::intrusive_ptr<c10d::Work> recv(std::vector<at::Tensor>& tensors,int peer,int tag) override {
    return point_to_point(tensors,peer,tag,false);
  }
  py::dict statistics()const {
    std::lock_guard lock(plans_mutex_);
    auto s=communicator_->statistics();py::dict d;d["calls"]=s.calls;d["plans"]=s.plans;
    d["capacity_growths"]=s.capacity_growths;d["copy_bytes"]=s.copy_bytes;
    d["row_copy_calls"]=s.row_copy_calls;d["row_copy_bytes"]=s.row_copy_bytes;
    d["sdma_batches"]=s.sdma_batches;d["sdma_bytes"]=s.sdma_bytes;
    d["sdma_fallbacks"]=s.sdma_fallbacks;d["sdma_device"]=s.sdma_device;
    d["sends"]=s.sends;d["receives"]=s.receives;
    d["p2p_send_bytes"]=s.p2p_send_bytes;d["p2p_receive_bytes"]=s.p2p_receive_bytes;
    d["p2p_staging_slots"]=s.p2p_staging_slots;d["p2p_dynamic_allocations"]=s.p2p_dynamic_allocations;
    d["p2p_prepared_edges"]=s.p2p_prepared_edges;d["p2p_prepared_sends"]=s.p2p_prepared_sends;
    d["p2p_prepared_receives"]=s.p2p_prepared_receives;
    d["p2p_graph_sends"]=s.p2p_graph_sends;d["p2p_graph_receives"]=s.p2p_graph_receives;
    d["shutdown_confirmed"]=shutdown_confirmed_;d["shutdown_error"]=shutdown_error_;
    return d;
  }
  void shutdown()override {
    std::lock_guard lock(plans_mutex_);
    routing_lifetime_->alive.store(false,std::memory_order_release);
    try {
      queue_->drain();communicator_->close();
      shutdown_confirmed_=true;sealed_=true;
    }catch(const std::exception& error) {
      // Teardown of an already failed collective must not mask its original
      // error. No stopped proof means no refund; core owners remain retained.
      shutdown_error_=error.what();abort();
    }
  }
  void prepare_point_to_point(size_t max_payload_bytes,uint32_t slots) {
    std::lock_guard lock(plans_mutex_);communicator_->prepare_point_to_point(max_payload_bytes,slots);
  }
  void prepare_point_to_point_edges(
      const std::vector<std::tuple<int,int,int,size_t,at::ScalarType>>& descriptions,
      bool graph_payloads) {
    std::vector<vc::PointToPointEdge> edges;
    edges.reserve(descriptions.size());
    for(const auto& [source,destination,tag,bytes,type]:descriptions)
      edges.push_back({source,destination,tag,bytes,static_cast<uint64_t>(type)+1});
    std::lock_guard lock(plans_mutex_);
    communicator_->prepare_point_to_point_edges(edges,graph_payloads);
  }
  std::pair<int64_t,at::Tensor> bind_point_to_point_graph(
      int peer,int tag,bool sending,const std::vector<int64_t>& shape,at::ScalarType type) {
    TORCH_CHECK(std::all_of(shape.begin(),shape.end(),[](int64_t size){return size>0;}),
                "point-to-point graph requires positive payload dimensions");
    const auto bytes=at::detail::computeStorageNbytesContiguous(shape,c10::elementSize(type));
    auto binding=communicator_->bind_point_to_point(peer,tag,sending,
        bytes,static_cast<uint64_t>(type)+1);
    auto endpoint=std::make_shared<PreparedPointToPoint>(
        PreparedPointToPoint{communicator_,binding,next_id.fetch_add(1),peer,tag,sending});
    {
      std::lock_guard lock(p2p_mutex);
      std::erase_if(p2p_bindings,[](const auto& entry){return entry.second.expired();});
      p2p_bindings.emplace(endpoint->id,endpoint);
    }
    auto tensor=at::from_blob(binding.data,shape,[endpoint](void*){},at::TensorOptions().dtype(type));
    return {endpoint->id,std::move(tensor)};
  }
  void seal(){std::lock_guard lock(plans_mutex_);communicator_->seal();sealed_=true;}
  std::string capacity_provider_id()const{return "comm-capacity/"+std::to_string(queue_->capacity_provider_id);}
  bool provision_capacity(bool allow_growth){std::lock_guard lock(plans_mutex_);return queue_->provision_capacity(allow_growth);}
  bool preparation_consensus(bool success){std::lock_guard lock(plans_mutex_);return queue_->preparation_consensus(success);}
  void abort(){communicator_->abort();for(auto& p:exchanges_)p->buffer->abort();}
};
} // namespace
TORCH_LIBRARY(vecops_comm,m) {
  m.def("run(int plan, Tensor(a!)[] outputs, Tensor[] inputs) -> ()");
  m.def("consume(int plan, Tensor(a!) output, Tensor input) -> ()");
  m.def("exchange(int plan, int phase, int slot, Tensor(a!)[] storage) -> ()");
  m.def("p2p(int endpoint, int phase, Tensor(a!) slot) -> ()");
  m.def("p2p_copy(Tensor(a!) output, Tensor slot) -> ()");
}
TORCH_LIBRARY_IMPL(vecops_comm,CPU,m){m.impl("run",run);m.impl("consume",consume);m.impl("exchange",exchange_phase);m.impl("p2p",p2p_phase);m.impl("p2p_copy",p2p_copy);}
TORCH_LIBRARY_IMPL(vecops_comm,Meta,m){m.impl("run",meta_run);m.impl("consume",meta_consume);m.impl("exchange",meta_exchange);m.impl("p2p",meta_p2p_phase);m.impl("p2p_copy",meta_p2p_copy);}
// Barrier has no tensor dispatch key. Use an explicit fallback: CatchAll is
// registered as CompositeImplicitAutograd and FakeTensor decomposes it before
// considering Meta, which would execute raw communication on fake addresses.
TORCH_LIBRARY_IMPL(vecops_comm,CompositeExplicitAutograd,m){m.impl("run",run);m.impl("consume",consume);m.impl("exchange",exchange_phase);}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {
  py::register_exception<vc::ExchangeCapacityError>(m,"ExchangeCapacityError",PyExc_RuntimeError);
  m.def("p2p_phase",p2p_phase,py::call_guard<py::gil_scoped_release>());
  m.def("p2p_send_add",p2p_send_add,py::call_guard<py::gil_scoped_release>());
  m.def("p2p_recv_copy",p2p_recv_copy,py::call_guard<py::gil_scoped_release>());
  m.def("abort_exchange",abort_exchange);
  m.def("resident_plan",resident_plan);
  m.def("resident_consumer_info",resident_consumer_info);
  py::class_<ResidentExchangePhase,std::shared_ptr<ResidentExchangePhase>>(m,"ResidentExchangePhase")
    .def_property_readonly("abi_address",[](const ResidentExchangePhase& plan){return reinterpret_cast<uintptr_t>(&plan.abi);});
  m.def("resident_exchange",resident_exchange,py::arg("id"),py::arg("phase"),py::arg("slot"),py::arg("meta"),py::arg("logical_site")=0);
  m.def("shared_exchange_artifacts",[](const std::vector<uint64_t>& addresses) -> std::vector<std::string> {
    const VecopsThreadPoolV1* pool=nullptr;
    std::vector<std::string> artifacts;
    for(auto address:addresses) {
      const auto* plan=reinterpret_cast<const VecopsPreparedKernelV1*>(address);
      if(!plan || plan->struct_size<sizeof(VecopsPreparedKernelV1) || plan->abi_major!=1 ||
         !plan->thread_pool || !plan->enter || !plan->run_lane || !plan->leave)
        return {};
      if(pool && pool!=plan->thread_pool)return {};
      pool=plan->thread_pool;
      Dl_info loaded{};
      if(!dladdr(reinterpret_cast<const void*>(plan->run_lane),&loaded) || !loaded.dli_fname)return {};
      artifacts.emplace_back(loaded.dli_fname);
    }
    if(!pool || pool->struct_size<sizeof(VecopsThreadPoolV1) || !pool->team_executor ||
       pool->team_executor->struct_size<sizeof(VecopsTeamExecutorV1) ||
       pool->team_executor->abi_major!=1 || !pool->team_executor->run)return {};
    return artifacts;
  });
  py::class_<ResidentLease,std::shared_ptr<ResidentLease>>(m,"ResidentLease")
    .def_property_readonly("abi_address",&ResidentLease::address)
    .def("bind_shared_source",&ResidentLease::bind_shared_source)
    .def_property_readonly("route_modes",&ResidentLease::route_modes)
    .def_property_readonly("capacity_provider_id",&ResidentLease::capacity_provider_id)
    .def("provision_capacity",&ResidentLease::provision_capacity,py::arg("allow_growth")=true,py::call_guard<py::gil_scoped_release>())
    .def("preparation_consensus",&ResidentLease::preparation_consensus,py::call_guard<py::gil_scoped_release>())
    .def("configure_route",&ResidentLease::configure_route)
    .def("set_logical_site",[](ResidentLease& lease,uint64_t site){lease.kernel->set_logical_site(site);});
  py::class_<RoutingLifetime,std::shared_ptr<RoutingLifetime>>(m,"_RoutingLifetime")
    .def_property_readonly("alive",[](const RoutingLifetime& state){return state.alive.load(std::memory_order_acquire);});
  py::class_<Backend,c10d::Backend,c10::intrusive_ptr<Backend>>(m,"Backend")
    .def(py::init([](c10::intrusive_ptr<c10d::Store> store,int rank,int size,uint64_t timeout,
        uint32_t threads,uint64_t executor,py::object capsule,std::string pool,std::vector<int> groups,
        size_t initial,size_t threshold,size_t chunk,bool relay,std::vector<std::vector<int>> levels,
        std::vector<int> modes,bool row_owned,bool early_snapshot,std::optional<size_t> sdma_min_bytes,int sdma_progress_cpu,bool sdma_cross_engine_only,std::vector<unsigned> sdma_numa_nodes) {
      auto runtime=import_runtime_bridge(capsule);
      py::gil_scoped_release release;
      return c10::make_intrusive<Backend>(std::move(store),rank,size,timeout,threads,executor,
          std::move(runtime),std::move(pool),std::move(groups),initial,threshold,chunk,relay,
          std::move(levels),std::move(modes),row_owned,early_snapshot,sdma_min_bytes,sdma_progress_cpu,sdma_cross_engine_only,std::move(sdma_numa_nodes));
    }),py::arg("store"),py::arg("rank"),py::arg("size"),py::arg("timeout"),
        py::arg("threads"),py::arg("executor"),py::arg("capsule"),py::arg("pool"),py::arg("groups"),
        py::arg("initial"),py::arg("threshold"),py::arg("chunk"),py::arg("relay"),py::arg("levels"),
        py::arg("modes"),py::arg("row_owned"),py::arg("early_snapshot"),
        py::arg("sdma_min_bytes")=py::none(),py::arg("sdma_progress_cpu")=-1,py::arg("sdma_cross_engine_only")=true,py::arg("sdma_numa_nodes")=std::vector<unsigned>{})
    .def("prepare",[](Backend& b,const std::string& kind,const std::vector<at::Tensor>& out,const std::vector<at::Tensor>& in,std::vector<int64_t> os,std::vector<int64_t> is,int root){return b.prepare(kind,out,in,std::move(os),std::move(is),root)->id;})
    .def("gatherv",[](Backend& b,at::Tensor out,at::Tensor in,std::vector<int64_t> counts){return b.submit("all_gatherv",{out},{in},std::move(counts));},py::call_guard<py::gil_scoped_release>())
    .def("gatherv_to",[](Backend& b,at::Tensor out,at::Tensor in,std::vector<int64_t> counts,std::vector<int> receivers){
      if(!std::binary_search(receivers.begin(),receivers.end(),b.getRank()))
        std::fill(counts.begin(),counts.end(),0);
      return b.submit("all_gatherv",{out},{in},std::move(counts),{},0,std::move(receivers));
    },py::call_guard<py::gil_scoped_release>())
    .def_property("tuning_context",&Backend::tuning_context,&Backend::set_tuning_context)
    .def("_template_context_snapshot",&Backend::template_context_snapshot)
    .def("_remember_template_context",&Backend::remember_template_context)
    .def_readonly("payload_pool",&Backend::payload_pool)
    .def_readwrite("payload_page",&Backend::payload_page)
    .def_property_readonly("_routing_id",&Backend::routing_id)
    .def_property_readonly("_routing_lifetime",&Backend::routing_lifetime)
    .def_property_readonly("capacity_provider_id",&Backend::capacity_provider_id)
    .def("provision_capacity",&Backend::provision_capacity,py::arg("allow_growth")=true,py::call_guard<py::gil_scoped_release>())
    .def("preparation_consensus",&Backend::preparation_consensus,py::call_guard<py::gil_scoped_release>())
    .def("prepare_routed",[](Backend& b,const std::string& k,const std::vector<at::Tensor>& o,const std::vector<at::Tensor>& i,std::vector<int> modes){return b.prepare(k,o,i,{}, {},0,std::move(modes))->id;})
    .def("plan_key",[](Backend& b,const std::string& k,const std::vector<at::Tensor>& o,const std::vector<at::Tensor>& i){return b.plan_key(k,o,i);})
    .def("set_route",&Backend::set_route)
    .def("configure_routes",&Backend::configure_routes)
    .def("measure_barriers",&Backend::measure_barriers,py::call_guard<py::gil_scoped_release>())
    .def("prepare_exchange",&Backend::prepare_exchange)
    .def("prepare_point_to_point",&Backend::prepare_point_to_point,py::call_guard<py::gil_scoped_release>())
    .def("prepare_point_to_point_edges",&Backend::prepare_point_to_point_edges,
         py::arg("edges"),py::arg("graph_payloads")=false,
         py::call_guard<py::gil_scoped_release>())
    .def("bind_point_to_point_graph",&Backend::bind_point_to_point_graph)
    .def("point_to_point",&Backend::point_to_point,py::call_guard<py::gil_scoped_release>())
    .def("prepare_consumer",&Backend::prepare_consumer)
    .def("statistics",&Backend::statistics)
    .def("shutdown",&Backend::shutdown,py::call_guard<py::gil_scoped_release>())
    .def("abort",&Backend::abort)
    .def("seal",&Backend::seal);
}
