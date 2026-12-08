// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once

#include <ATen/core/Tensor.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <ATen/ops/empty.h>
#include <c10/core/CPUAllocator.h>
#include <torch/csrc/utils/pybind.h>

#include "DistributedPlan.h"

#include <algorithm>
#include <atomic>
#include <mutex>
#include <unordered_map>

namespace vecops::comm {
namespace [[gnu::visibility("hidden")]] torch_bridge {

namespace vc=vecops::comm;
namespace py=pybind11;

std::shared_ptr<vecops::memory::model::MemoryRuntime> import_runtime_bridge(py::handle value);
std::shared_ptr<vecops::memory::model::SharedBacking> import_backing_bridge(py::handle value);
std::vector<vc::SharedWorkspaceRange> import_workspace(const std::vector<std::pair<py::object,size_t>>& values);
vc::Layout layout(const at::Tensor&);
struct Ref {
  static constexpr size_t absent=SIZE_MAX;
  size_t argument,offset;
  bool bound() const noexcept { return argument!=absent; }
};
struct Queue;
struct EagerReduction;
std::shared_ptr<EagerReduction> prepare_eager_reduction(const struct Prepared&,const std::string&,uint32_t workers);
void run_eager_reduction(EagerReduction&,void* output,const void* input,int reserved_tag);
void drain_queue(const std::weak_ptr<Queue>&);
void abort_queue(const std::weak_ptr<Queue>&) noexcept;
struct Prepared {
  std::shared_ptr<vc::Plan> plan;
  std::shared_ptr<DistributedPlan> distributed;
  std::shared_ptr<EagerReduction> reduction;
  std::weak_ptr<DistributedContext> context;
  vc::Specification specification;
  std::vector<int64_t> gather_counts;
  std::vector<Ref> in_refs,out_refs;
  std::vector<const void*> in_pointers;
  std::vector<void*> out_pointers;
  std::vector<vc::Layout> input_metadata,output_metadata;
  std::vector<at::ScalarType> input_types,output_types;
  std::mutex mutex;
  std::weak_ptr<Queue> queue;
  int64_t id=0;
  void execute(at::TensorList outputs,at::TensorList inputs,int reserved_tag=-1) {
    std::unique_lock lock(mutex,std::try_to_lock);
    TORCH_CHECK(lock.owns_lock(),"concurrent use of one prepared communication instance");
    bind_tensors(outputs,inputs);
    if (specification.operation==vc::Operation::SumFloat32) {
      if (reduction) run_eager_reduction(*reduction,out_pointers[0],in_pointers[0],reserved_tag);
      return;
    }
    if (distributed) distributed->execute(out_pointers.data(),in_pointers.data(),
                                          eager_operand_storage(outputs,inputs));
    else plan->execute(out_pointers.data(),in_pointers.data());
  }
  EagerOperandStorage eager_operand_storage(at::TensorList outputs,at::TensorList inputs) const {
    const auto* allocator=c10::GetDefaultCPUAllocator();
    const auto allocated=[&](const at::Tensor& tensor) {
      return !tensor.numel() || tensor.storage().allocator()==allocator;
    };
    const bool default_outputs=std::ranges::all_of(outputs,allocated);
    if (!default_outputs || !distributed->can_attach_eager_copies()) return {default_outputs,false};
    // Storage allocator metadata can wrap an existing mapping. Also require
    // the default CPU DataPtr ownership contract before two transfers can run together.
    const auto deleter=allocator->raw_deleter();
    if (!deleter) return {default_outputs,false};
    const auto owned=[&](const at::Tensor& tensor) {
      if (!tensor.numel()) return true;
      if (!allocated(tensor)) return false;
      const auto& data=tensor.storage().data_ptr();
      return data.get_deleter()==deleter && data.get_context()==data.get();
    };
    return {default_outputs,std::ranges::all_of(outputs,owned) && std::ranges::all_of(inputs,owned)};
  }
  void bind_tensors(at::TensorList outputs,at::TensorList inputs) {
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
      auto* base=r.bound() ? static_cast<char*>(outputs[r.argument].mutable_data_ptr()) : nullptr;
      out_pointers[i]=base?base+r.offset:nullptr;
    }
  }
};

struct RemotePointToPoint {
  enum class Lease { idle, writing, sending, receiving, reading };
  std::weak_ptr<DistributedContext> owner;
  at::Tensor buffer;
  std::shared_ptr<RemoteRequest> work;
  std::mutex mutex;
  Lease lease=Lease::idle;
  uint64_t generation;
  std::chrono::steady_clock::time_point deadline;
};

struct PreparedPointToPoint {
  std::shared_ptr<vc::Communicator> communicator;
  vc::Communicator::PointToPointBinding binding;
  int64_t id;
  int peer,tag;
  bool sending;
  std::shared_ptr<RemotePointToPoint> remote;
};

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
    const auto reader=[&](const void* const* pointers,size_t count) {
      static_assert(sizeof(void*)==sizeof(int64_t));
      auto* target=addresses.mutable_data_ptr<int64_t>();
      for(size_t peer=0;peer<count;++peer)
        target[peer]=static_cast<int64_t>(reinterpret_cast<uintptr_t>(pointers[peer]));
      stack.clear();stack.emplace_back(addresses);stack.emplace_back(out);
      for(auto v:specs)stack.emplace_back(v);
      operation.callBoxed(&stack);
    };
    if (publication->distributed) publication->distributed->consume(&input,reader);
    else publication->plan->consume(&input,reader);
  }
};

struct PreparedExchange {
  std::shared_ptr<vc::ExchangeBuffer> buffer;
  std::weak_ptr<Queue> queue;
  const VecopsThreadPoolV1* pool=nullptr;
  uint32_t workers=1;
  bool graph_owned=false;
  std::vector<at::Tensor> producers,consumers;
  int64_t id=0;
  void phase(int64_t phase, uint32_t slot,uint64_t logical_site=0) {
    if(phase==0)buffer->begin(slot,logical_site);
    else if(phase==1)buffer->publish(slot);
    else if(phase==2)buffer->retire(slot);
    else TORCH_CHECK(false,"invalid exchange phase");
  }
};

extern std::mutex registry_mutex;
at::Tensor start_publication(at::TensorList,at::TensorList,int64_t);
at::Tensor meta_start_publication(at::TensorList,at::TensorList,int64_t);
void wait_publication(const at::Tensor&,at::TensorList,at::TensorList,int64_t);
void meta_wait_publication(const at::Tensor&,at::TensorList,at::TensorList,int64_t);
extern std::unordered_map<int64_t,std::weak_ptr<Prepared>> registry;
extern std::atomic<int64_t> next_id;
extern std::mutex p2p_mutex;
extern std::unordered_map<int64_t,std::weak_ptr<PreparedPointToPoint>> p2p_bindings;
extern std::unordered_map<int64_t,std::weak_ptr<PreparedConsumer>> consumers;
extern std::unordered_map<int64_t,std::weak_ptr<PreparedExchange>> exchanges;

void run(int64_t id,at::TensorList outputs,at::TensorList inputs);
void meta_run(int64_t,at::TensorList,at::TensorList);
void consume(int64_t id,at::Tensor output,at::Tensor input);
void meta_consume(int64_t,at::Tensor,at::Tensor);
void exchange_phase(int64_t id,int64_t phase,int64_t slot,at::TensorList storage);
void meta_exchange(int64_t,int64_t,int64_t,at::TensorList);
void abort_exchange(int64_t id);
void close_exchange(int64_t id);
void copy_exchange(int64_t id,bool push,uint32_t slot,at::Tensor tensor,uint64_t logical_site);
void p2p_phase(int64_t id,int64_t phase,const at::Tensor& slot);
void meta_p2p_phase(int64_t,int64_t,const at::Tensor&);

void register_backend(py::module_& module);
void register_resident(py::module_& module);
void register_reduction_resident(py::module_& module);

} // namespace torch_bridge
} // namespace vecops::comm
