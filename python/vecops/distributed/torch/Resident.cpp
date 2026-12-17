// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#include "Work.h"

#include <ATen/record_function.h>
#include <ATen/ops/from_blob.h>
#include <pybind11/stl.h>
#include <dlfcn.h>
#include <exception>
#include <map>
#include <set>
#include "vecops/runtime/KernelPlanAbi.h"

namespace vecops::comm {
namespace [[gnu::visibility("hidden")]] torch_bridge {

namespace {
struct DistributedTicket {
  std::shared_ptr<Prepared> plan;
  std::vector<at::Tensor> outputs;
  std::vector<at::Tensor> inputs;
  std::shared_ptr<DistributedPlan::Invocation> state;

  DistributedTicket(std::shared_ptr<Prepared> prepared,at::TensorList out,at::TensorList in)
      : plan(std::move(prepared)), outputs(out.vec()), inputs(in.vec()) {
    auto queue=plan->queue.lock();
    TORCH_CHECK(queue,"expired graph transfer queue");
    queue->drain();
    std::lock_guard lock(plan->mutex);
    plan->bind_tensors(outputs, inputs);
    state = plan->distributed->start(plan->out_pointers.data(),plan->in_pointers.data());
  }

  void finish(at::TensorList out,at::TensorList in) {
    const auto same = [](at::TensorList bound, at::TensorList actual) {
      return bound.size() == actual.size() &&
          std::equal(bound.begin(), bound.end(), actual.begin(),
                     [](const at::Tensor& a, const at::Tensor& b) {
                       return a.is_alias_of(b) && a.storage_offset()==b.storage_offset() &&
                           a.scalar_type()==b.scalar_type() && a.sizes()==b.sizes() && a.strides()==b.strides();
                     });
    };
    TORCH_CHECK(state && same(outputs,out) && same(inputs,in), "distributed publication operands changed");
    plan->distributed->finish(*state);
    state.reset();
    plan.reset();
    outputs.clear();
    inputs.clear();
  }
};
void destroy_distributed_ticket(void* arg) {delete static_cast<DistributedTicket*>(arg);}

} // namespace

at::Tensor start_publication(at::TensorList outputs,at::TensorList inputs,int64_t id) {
  std::shared_ptr<Prepared> plan;
  {
    std::lock_guard lock(registry_mutex);
    if(auto it=registry.find(id);it!=registry.end())plan=it->second.lock();
  }
  TORCH_CHECK(plan,"expired collective publication plan");
  TORCH_CHECK(plan->specification.operation!=vc::Operation::SumFloat32,
              "reduction does not use a publication ticket");
  // Capture probes use a dispatcher token. Native graph replay materializes
  // neither the ticket nor a new thread-team submission for these actions.
  if (!plan->distributed) return at::empty({1},at::kByte);
  auto ticket=std::make_unique<DistributedTicket>(plan,outputs,inputs);
  auto* pointer=ticket.release();
  return at::for_blob(pointer,{1})
      .context(pointer,destroy_distributed_ticket).options(at::kByte).make_tensor();
}

void wait_publication(const at::Tensor& ticket,at::TensorList outputs,at::TensorList inputs,int64_t id) {
  if (auto* work=ticket.storage().data_ptr().cast_context<DistributedTicket>(destroy_distributed_ticket)) {
    TORCH_CHECK(work->plan && work->plan->id==id,"invalid or completed distributed publication ticket");
    work->finish(outputs,inputs);
  } else {
    run(id,outputs,inputs);
  }
}

at::Tensor meta_start_publication(at::TensorList,at::TensorList,int64_t) {
  return at::empty({1},at::TensorOptions().device(at::kMeta).dtype(at::kByte));
}
void meta_wait_publication(const at::Tensor&,at::TensorList,at::TensorList,int64_t) {}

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
  std::shared_ptr<PreparedExchange> direct_source;
  std::shared_ptr<vc::CollectiveWorkspace> workspace;
  size_t workspace_site=0;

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
      try{
        self.entered_once=true;
        self.queue->drain();
        TORCH_CHECK(self.workspace || self.direct_source ||
            self.publication->specification.operation==vc::Operation::Barrier,
            "graph collective has no memory-plan workspace");
        if(self.borrowed){TORCH_CHECK(self.consumer.enter(self.consumer.context,error)==VECOPS_STATUS_OK,"consumer enter failed");self.consumer_entered=true;}}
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
        self.publication->plan->execute_on_team(self.out.data(),self.in.data(),*team,self.borrowed?&self.team_consumer:nullptr,self.logical_site,self.workspace.get(),self.workspace_site);
      } else self.publication->plan->execute_on_team(self.out.data(),self.in.data(),*team,self.borrowed?&self.team_consumer:nullptr,self.logical_site,self.workspace.get(),self.workspace_site);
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
    if(!borrowed)for(size_t i=0;i<out.size();++i){auto r=publication->out_refs[i];auto* p=r.bound()?static_cast<char*>(data[r.argument]):nullptr;out[i]=p?p+r.offset:nullptr;}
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
  void bind_shared_source(int64_t handle){kernel->bind_shared_source(handle);}
  std::vector<int> route_modes()const{return kernel->publication->specification.copy_levels;}
  std::string capacity_provider_id()const{return "comm-capacity/"+std::to_string(kernel->queue->capacity_provider_id);}
  bool provision_capacity(bool allow_growth){std::lock_guard lock(kernel->mutex);return kernel->queue->provision_capacity(allow_growth);}
  bool preparation_consensus(bool success){std::lock_guard lock(kernel->mutex);return kernel->queue->preparation_consensus(success);}
  std::vector<size_t> workspace_sizes()const{return kernel->publication->plan->workspace_sizes();}
};
struct BoundGraphWorkspace {
  struct Site {
    std::shared_ptr<ResidentLease> lease;
    uint32_t original_join;
  };
  std::vector<Site> sites;
  std::shared_ptr<vc::CollectiveWorkspace> workspace;
  std::mutex mutex;

  ~BoundGraphWorkspace(){try { close(); } catch(...) {}}
  void close() {
    std::lock_guard guard(mutex);
    if(!workspace)return;
    // A program stops submissions before closing. A resident invocation in
    // progress still owns each kernel's mutex until it has left its team.
    std::vector<std::unique_lock<std::mutex>> locks;
    locks.reserve(sites.size());
    for(auto& site:sites)locks.emplace_back(site.lease->kernel->mutex);
    workspace->close();
    for(auto& site:sites) {
      auto& kernel=*site.lease->kernel;
      kernel.workspace.reset();
      kernel.workspace_site=0;
      kernel.abi.ends_with_team_join=site.original_join;
    }
    workspace.reset();
  }
};

std::shared_ptr<BoundGraphWorkspace> bind_graph_workspace(
    const std::vector<std::shared_ptr<ResidentLease>>& leases,
    const std::vector<std::vector<ExportedRange>>& bindings,
    const std::vector<bool>& retirement_fences) {
  TORCH_CHECK(!leases.empty(),"graph collective binding requires a group");
  const auto& queue=leases.front()->kernel->queue;
  std::vector<vc::CollectiveWorkspaceSite> sites;
  std::shared_ptr<BoundGraphWorkspace> bound;
  std::exception_ptr error;
  try {
    TORCH_CHECK(leases.size()==bindings.size() && leases.size()==retirement_fences.size(),
                "invalid graph collective binding");
    bound=std::make_shared<BoundGraphWorkspace>();
    sites.reserve(leases.size());
    bound->sites.reserve(leases.size());
    std::set<ResidentKernel*> distinct;
    for(size_t index=0;index<leases.size();++index) {
      auto& kernel=*leases[index]->kernel;
      TORCH_CHECK(kernel.queue==queue && distinct.insert(&kernel).second,
                  "graph collective binding requires distinct sites of one group");
      std::lock_guard guard(kernel.mutex);
      TORCH_CHECK(!kernel.entered_once && !kernel.workspace && !kernel.direct_source,
                  "graph collective binding requires stopped, unbound sites");
      std::vector<memory::model::BackingRange> ranges;
      for(const auto& range:bindings[index])ranges.push_back(import_range(range));
      sites.push_back({kernel.publication->plan,kernel.logical_site,std::move(ranges),retirement_fences[index]});
      bound->sites.push_back({leases[index],kernel.abi.ends_with_team_join});
    }
  } catch(...) {
    error=std::current_exception();
  }
  py::gil_scoped_release release;
  std::lock_guard lock(queue->mutex);
  const bool drained=queue->works.empty();
  const bool ready=queue->communicator->preparation_consensus(!error && drained);
  if(error)std::rethrow_exception(error);
  TORCH_CHECK(drained,"graph collective binding requires a drained queue");
  TORCH_CHECK(ready,"peer graph collective workspace validation failed");
  bound->workspace=queue->communicator->bind_graph_workspace(sites);
  for(size_t i=0;i<leases.size();++i) {
    auto& kernel=*leases[i]->kernel;
    kernel.workspace=bound->workspace;
    kernel.workspace_site=i;
    kernel.abi.ends_with_team_join=true;
  }
  return bound;
}
void check_metadata(at::TensorList actual,const std::vector<vc::Layout>& expected,const std::vector<at::ScalarType>& types) {
  TORCH_CHECK(actual.size()==expected.size(),"resident graph communication arity changed");
  for(size_t i=0;i<actual.size();++i){auto m=layout(actual[i]);TORCH_CHECK(actual[i].scalar_type()==types[i] && m.sizes==expected[i].sizes && m.strides==expected[i].strides,"resident graph communication metadata changed");}
}
struct GraphPublication {
  std::shared_ptr<void> copy_artifact;
  std::shared_ptr<Prepared> plan;
  std::shared_ptr<Queue> queue;
  std::unique_ptr<DistributedPlan::GraphTransfer> transfer;
  std::vector<uint32_t> types;
  std::vector<void*> arguments,out;
  std::vector<const void*> in;
  std::mutex gate;
  bool started=false;
  bool submit_grid=false;
  bool aliases_checked=false;
  std::string producer_pool;

  GraphPublication(std::shared_ptr<void> artifact,std::shared_ptr<Prepared> p,std::shared_ptr<Queue> q,
      std::unique_ptr<DistributedPlan::GraphTransfer> bound,std::vector<uint32_t> dtype)
      :copy_artifact(std::move(artifact)),plan(std::move(p)),queue(std::move(q)),
       transfer(std::move(bound)),types(std::move(dtype)),
       arguments(types.size()),out(plan->out_refs.size()),in(plan->in_refs.size()) {}
};

struct GraphPublicationAction {
  std::atomic<uint32_t> references{1};
  std::shared_ptr<GraphPublication> publication;
  const bool submit;
  std::vector<void*> pointers;
  VecopsExecutionContext execution{};
  VecopsPreparedGraphActionV1 action{};
  VecopsPreparedKernelV1 abi{};

  GraphPublicationAction(std::shared_ptr<GraphPublication>,bool,uint32_t);
  void bind(const VecopsCall*,bool checked);
  void enter();
  void check_aliases(const std::vector<std::tuple<size_t,size_t,std::string>>&,bool);
  bool producer_consensus(bool) const;
  void bind_producer(const ExportedRange&,uintptr_t);
  py::list receipt() const;
  static int32_t step(void*,uint32_t*,VecopsError*) noexcept;
};

GraphPublicationAction::GraphPublicationAction(std::shared_ptr<GraphPublication> binding,
    bool start,uint32_t workers)
    :publication(std::move(binding)),submit(start),pointers(publication->types.size()) {
  execution.struct_size=sizeof(execution);
  execution.thread_pool=publication->queue->executor;
  execution.requested_threads=workers;
  action={sizeof(action),1,&step,VECOPS_GRAPH_ACTION_CAN_RUN_GRID};
  abi.struct_size=sizeof(abi); abi.abi_major=1; abi.context=this;
  abi.workers=workers; abi.grids=1; abi.thread_pool=execution.thread_pool;
  abi.execution_context=&execution;
  abi.graph_action=&action;
  abi.retain=[](void* c){static_cast<GraphPublicationAction*>(c)->references.fetch_add(1,std::memory_order_relaxed);};
  abi.destroy=[](void* c){
    auto* self=static_cast<GraphPublicationAction*>(c);
    if(self->references.fetch_sub(1,std::memory_order_acq_rel)==1)delete self;
  };
  abi.bind=[](void* c,const VecopsCall* call,VecopsError* error){
    return ResidentKernel::guard(error,[&]{static_cast<GraphPublicationAction*>(c)->bind(call,true);});
  };
  abi.bind_prevalidated=[](void* c,const VecopsCall* call,VecopsError* error){
    return ResidentKernel::guard(error,[&]{static_cast<GraphPublicationAction*>(c)->bind(call,false);});
  };
  abi.enter=[](void* c,VecopsError* error){
    return ResidentKernel::guard(error,[&]{static_cast<GraphPublicationAction*>(c)->enter();});
  };
  abi.run_lane=[](void* c,const VecopsTeamContextV1* team,VecopsError* error) {
    auto& self=*static_cast<GraphPublicationAction*>(c);
    return self.publication->transfer->copy_lane(*team,error);
  };
  abi.leave=[](void* c,uint32_t) {
    auto& self=*static_cast<GraphPublicationAction*>(c);
    self.publication->transfer->close();
    if(self.submit)self.publication->gate.unlock();
  };
}

void GraphPublicationAction::bind(const VecopsCall* call,bool checked) {
  const auto& plan=*publication->plan;
  const auto outputs=plan.output_metadata.size();
  TORCH_CHECK(call && call->num_values==pointers.size(),"graph transfer argument count changed");
  for(size_t i=0;i<pointers.size();++i) {
    const auto& value=call->values[i];
    TORCH_CHECK(value.kind==VECOPS_VALUE_TENSOR,"graph transfer requires a tensor slot");
    const auto& tensor=value.value.tensor;
    if(checked) {
      const auto& layout=i<outputs ? plan.output_metadata[i] : plan.input_metadata[i-outputs];
      TORCH_CHECK(tensor.dtype==publication->types[i] && tensor.rank==layout.sizes.size(),
                  "graph transfer type or rank changed");
      for(size_t d=0;d<tensor.rank;++d)
        TORCH_CHECK(tensor.sizes[d]==layout.sizes[d] && tensor.strides[d]==layout.strides[d],
                    "graph transfer layout changed");
    }
    pointers[i]=tensor.data ? static_cast<char*>(tensor.data)+tensor.byte_offset : nullptr;
  }
}

void GraphPublicationAction::enter() {
  auto& bound=*publication;
  if(!submit) {
    TORCH_CHECK(pointers==bound.arguments,"graph await bindings differ from its submission");
    return;
  }
  std::unique_lock lock(bound.gate,std::try_to_lock);
  TORCH_CHECK(lock.owns_lock(),"overlapping execution of one graph transfer");
  TORCH_CHECK(bound.aliases_checked,"graph transfer has no physical operand proof");
  bound.queue->drain();
  bound.arguments=pointers;
  const auto outputs=bound.plan->output_metadata.size();
  for(size_t i=0;i<bound.out.size();++i) {
    const auto& ref=bound.plan->out_refs[i];
    auto* base=ref.bound() ? static_cast<char*>(bound.arguments[ref.argument]) : nullptr;
    bound.out[i]=base ? base+ref.offset : nullptr;
  }
  for(size_t i=0;i<bound.in.size();++i) {
    const auto& ref=bound.plan->in_refs[i];
    const auto* base=static_cast<const char*>(bound.arguments[outputs+ref.argument]);
    bound.in[i]=base ? base+ref.offset : nullptr;
  }
  bound.started=false;
  bound.submit_grid=false;
  lock.release();
}

void GraphPublicationAction::check_aliases(
    const std::vector<std::tuple<size_t,size_t,std::string>>& relations,bool local_only) {
  TORCH_CHECK(submit,"graph transfer aliases are bound on submission");
  auto& bound=*publication;
  const auto output_count=bound.plan->output_metadata.size();
  const auto isolated=[&](bool output,size_t argument) {
    const auto& refs=output ? bound.plan->out_refs : bound.plan->in_refs;
    for (size_t i=0;i<refs.size();++i)
      if (refs[i].argument==argument && !bound.transfer->stages_operand(output,i)) return false;
    return true;
  };
  bool safe=true;
  for (const auto& [first,second,relation]:relations) {
    TORCH_CHECK(first<bound.types.size() && second<bound.types.size() && first!=second,
                "invalid graph transfer alias receipt");
    if (relation=="disjoint") continue;
    const bool first_output=first<output_count,second_output=second<output_count;
    if (!first_output && !second_output) continue;
    // Every submit-side pack completes before transport and all writes from
    // unpack happen after its source receipts. Two overlapping destinations
    // remain illegal because concurrent resident lanes write them.
    if (first_output==second_output ||
        !(isolated(first_output,first_output ? first : first-output_count) ||
          isolated(second_output,second_output ? second : second-output_count)))
      safe=false;
  }
  auto context=bound.plan->context.lock();
  TORCH_CHECK(context,"expired graph transfer process group");
  // Model binding already votes across the declared cohort before making
  // the executable visible. Its local-only path keeps the same operand
  // proof and avoids a separate round trip for each publication.
  if (!local_only)
    safe=group_preparation_consensus(*context,*bound.queue,bound.queue->preparation_consensus(safe));
  TORCH_CHECK(safe,
              "cannot certify disjoint physical collective operands with the planned staging");
  bound.aliases_checked=true;
}

bool GraphPublicationAction::producer_consensus(bool ready) const {
  const auto& bound=*publication;
  auto context=bound.plan->context.lock();
  TORCH_CHECK(submit && context,"shared producer requires a live graph submission");
  return group_preparation_consensus(*context,*bound.queue,bound.queue->preparation_consensus(ready));
}

void GraphPublicationAction::bind_producer(const ExportedRange& exported,uintptr_t address) {
  auto& bound=*publication;
  memory::model::BackingRange range;
  std::string failure;
  try {
    range=import_range(exported);
  } catch (const std::exception& error) {failure=error.what();}
  py::gil_scoped_release release;
  std::unique_lock lock(bound.gate,std::try_to_lock);
  TORCH_CHECK(submit && lock.owns_lock(),"graph shared producer is busy");
  try {
    // Even a failed local export joins the cold exchange so no peer waits
    // after another rank discovers that its proposed backing is unavailable.
    bound.transfer->bind_direct_source(range,reinterpret_cast<void*>(address));
  } catch (const std::exception& error) {
    if (failure.empty()) failure=error.what();
  }
  TORCH_CHECK(producer_consensus(failure.empty()),"mixed graph producer binding failed",
              failure.empty() ? "" : ": "+failure);
  bound.producer_pool=range.size()==1 ? range.front().backing->info().segments.front().pool : std::string{};
}

int32_t GraphPublicationAction::step(void* context,uint32_t* result,VecopsError* error) noexcept {
  return ResidentKernel::guard(error,[&] {
    auto& self=*static_cast<GraphPublicationAction*>(context);
    auto& frame=*self.publication;
    using Step=DistributedPlan::GraphTransfer::Step;
    if(self.submit) {
      if(!frame.started) {
        frame.started=true;
        frame.submit_grid=frame.transfer->submit(frame.out.data(),frame.in.data())==Step::grid;
        *result=frame.submit_grid ? VECOPS_GRAPH_ACTION_GRID : VECOPS_GRAPH_ACTION_COMPLETE;
      } else {
        TORCH_CHECK(frame.submit_grid,"repeated completed graph transfer submission");
        frame.submit_grid=frame.transfer->publish_submit_grid()==Step::grid;
        *result=frame.submit_grid ? VECOPS_GRAPH_ACTION_GRID : VECOPS_GRAPH_ACTION_COMPLETE;
      }
    } else {
      switch(frame.transfer->await()) {
        case Step::pending: *result=VECOPS_GRAPH_ACTION_PENDING; break;
        case Step::complete: *result=VECOPS_GRAPH_ACTION_COMPLETE; break;
        case Step::grid: *result=VECOPS_GRAPH_ACTION_GRID; break;
      }
    }
  });
}

py::list GraphPublicationAction::receipt() const {
  py::list records;
  const auto& transfer=*publication->transfer;
  const auto add_layout=[&] {
    for (const auto& effect:transfer.layout_effects(submit)) {
      py::dict row;
      row["kind"]=submit ? "layout-pack" : "layout-unpack";
      row["operand"]=effect.operand;
      row["workspace_offset"]=effect.workspace_offset;
      row["bytes"]=effect.bytes;
      row["shape"]=effect.source.sizes;
      row["source_strides"]=effect.source.strides;
      row["target_strides"]=effect.target.strides;
      row["data_action"]="graph-grid";
      row["receipt"]=submit ? "pack-visible" : "target-visible";
      records.append(std::move(row));
    }
  };
  if (submit) {
    if (transfer.has_direct_source()) {
      py::dict row;
      row["kind"]="producer-publication";
      row["operand"]=0;
      row["bytes"]=transfer.direct_source_bytes();
      row["removed_snapshot_bytes"]=transfer.direct_source_bytes();
      row["data_action"]="publish-only";
      row["binding"]="graph-owned-shared-memory";
      row["pool"]=publication->producer_pool;
      row["page_bytes"]=publication->queue->payload_page;
      row["receipt"]="producer-visible";
      row["reuse_after"]="local-reader-ack-and-remote-send-completion";
      records.append(std::move(row));
    }
    add_layout();
    return records;
  }
  const auto address=[](const TransferAddress& operand) {
    return py::make_tuple(operand.rank,operand.tensor,operand.offset,operand.output);
  };
  const auto copy_candidate=[&](const RankTransferEffect& effect) {
    const auto& edge=effect.transfer;
    if(edge.kind==TransferKind::mpi && !effect.ingress_publication)return "none";
    if(edge.local_method==LocalTransferMethod::sdma)return "graph-grid-or-sdma";
    if(edge.destination.rank==transfer.rank() && transfer.direct_layout_output(edge.destination.tensor))
      return "graph-strided-grid";
    return "graph-grid";
  };
  size_t index=0;
  std::map<size_t,size_t> ingress_publications;
  for(const auto& effect:transfer.rank_effects()) {
    const auto& edge=effect.transfer;
    const auto& logical=transfer.logical_edge(index);
    const bool outgoing=edge.source.rank==transfer.rank();
    const auto kind=edge.kind==TransferKind::mpi ? outgoing ? "mpi-send" : "mpi-receive" :
        effect.local_slot ? outgoing ? "shared-publish" : "shared-read" : "local-copy";
    py::dict row;
    row["edge"]=index++;
    row["kind"]=kind;
    row["source_slice"]=address(edge.source);
    row["target_slice"]=address(edge.destination);
    row["bytes"]=edge.bytes;
    row["producer"]=effect.transfer.dependency;
    row["send_predecessor"]=effect.preceding_send;
    row["local_slot"]=effect.local_slot;
    row["ingress_publication"]=effect.ingress_publication;
    row["data_action"]=transfer.has_direct_source() && edge.kind==TransferKind::local &&
        effect.local_slot && outgoing && !edge.source.output && !logical.destination.domain_ingress
        ? "publish-only" : copy_candidate(effect);
    row["receipt"]=outgoing && edge.kind==TransferKind::mpi ? "source-reusable" :
        effect.ingress_publication ? "ingress-visible" : "target-visible";
    if (logical.destination.domain_ingress) {
      const auto id=*logical.destination.domain_ingress;
      const auto& ingress=transfer.route().ingresses.at(id);
      row["target_slice"]=py::none();
      row["target_ingress"]=id;
      row["ingress_writer"]=ingress.writer;
      row["ingress_backing_owner"]=ingress.backing_owner;
      row["ingress_pool"]=ingress.pool;
      if (edge.kind==TransferKind::local) {
        row["destination_binding"]="shared-publication";
        row["receipt"]="ingress-visible";
        row["source_receipt"]="copy-complete";
        row["reuse_after"]="local-reader-ack";
      } else if (!outgoing) {
        row["destination_binding"]="ingress-or-private-spill";
        row["data_action"]="none";
        row["receipt"]="transport-complete";
      }
    }
    if (logical.source.domain_ingress) {
      const auto id=*logical.source.domain_ingress;
      row["source_slice"]=py::none();
      row["source_ingress"]=id;
      if (outgoing && effect.local_slot) {
        ingress_publications.try_emplace(id,index-1);
        row["data_action"]="graph-grid-if-spilled";
        row["receipt"]="ingress-visible";
      }
    }
    records.append(std::move(row));
  }
  for (const auto& edge:transfer.route().transfers) {
    if (!edge.source.domain_ingress || edge.destination.rank!=transfer.rank() ||
        edge.source.rank!=transfer.rank()) continue;
    const auto id=*edge.source.domain_ingress;
    py::dict row;
    row["edge"]=index++;
    row["kind"]="ingress-materialize";
    row["source_ingress"]=id;
    row["target_slice"]=address(edge.destination);
    row["bytes"]=edge.bytes;
    row["producer"]=ingress_publications.at(id);
    row["data_action"]="graph-grid-if-shared";
    row["receipt"]="target-visible";
    records.append(std::move(row));
  }
  add_layout();
  return records;
}

std::shared_ptr<Prepared> publication_plan(int64_t id) {
  std::lock_guard lock(registry_mutex);
  const auto found=registry.find(id);
  return found==registry.end() ? nullptr : found->second.lock();
}

std::shared_ptr<Prepared> graph_publication(int64_t id) {
  auto plan=publication_plan(id);
  if (!plan || (plan->distributed ? !plan->distributed->supports_graph_transfer() :
      !plan->plan || !DistributedPlan::supports_local_graph_transfer(plan->specification))) return {};
  auto queue=plan->queue.lock();
  const auto* pool=queue ? queue->executor : nullptr;
  if(!pool || pool->struct_size<sizeof(VecopsThreadPoolV1) ||
      !(pool->flags&VECOPS_THREAD_POOL_RESIDENT_CALLER) || !pool->max_parallelism ||
      !pool->team_executor || !pool->team_executor->run)return {};
  return plan;
}

py::object resident_publication_actions(int64_t id,const std::vector<at::Tensor>& out,
    const std::vector<at::Tensor>& in,std::vector<uint32_t> types,uint64_t copy_address) {
  auto plan=graph_publication(id);
  if(!plan)return py::none();
  auto queue=plan->queue.lock();
  TORCH_CHECK(queue,"expired graph transfer queue");
  check_metadata(out,plan->output_metadata,plan->output_types);
  check_metadata(in,plan->input_metadata,plan->input_types);
  TORCH_CHECK(types.size()==out.size()+in.size(),"invalid graph transfer dtype mapping");
  auto* symbol=reinterpret_cast<void*>(copy_address);
  Dl_info library{};
  TORCH_CHECK(symbol && dladdr(symbol,&library) && library.dli_fname,
              "graph transfer requires a loaded byte copy artifact");
  auto artifact=std::shared_ptr<void>(dlopen(library.dli_fname,RTLD_NOW|RTLD_NOLOAD),
      [](void* handle){if(handle)dlclose(handle);});
  TORCH_CHECK(artifact && dlsym(artifact.get(),"vecops_graph_byte_copy_lane_v1")==symbol,
              "graph transfer copy artifact does not export the lane ABI");
  const auto* pool=queue->executor;
  const auto workers=pool->max_parallelism(pool->context);
  auto copy=reinterpret_cast<VecopsByteCopyLaneFnV1>(symbol);
  auto copy_layout=reinterpret_cast<VecopsByteLayoutCopyLaneFnV1>(
      dlsym(artifact.get(),"vecops_graph_byte_layout_copy_lane_v1"));
  std::unique_ptr<DistributedPlan::GraphTransfer> transfer;
  {
    py::gil_scoped_release release;
    if (plan->distributed)
      transfer=plan->distributed->prepare_graph_transfer(workers,copy,copy_layout);
    else
      transfer=DistributedPlan::prepare_local_graph_transfer(
          plan->context.lock(),plan->specification,plan->gather_counts,workers,copy,copy_layout);
  }
  if(!transfer)return py::none();
  auto binding=std::make_shared<GraphPublication>(std::move(artifact),std::move(plan),std::move(queue),
      std::move(transfer),std::move(types));
  const auto prepare=[&](bool submit) {
    return std::shared_ptr<GraphPublicationAction>(new GraphPublicationAction(binding,submit,workers),
        [](auto* action){action->abi.destroy(action);});
  };
  return py::make_tuple(prepare(true),prepare(false));
}

struct ResidentExchangePhase {
  std::atomic<uint32_t> references{1};
  std::shared_ptr<PreparedExchange> exchange;
  VecopsExecutionContext execution{};
  VecopsPreparedKernelV1 abi{};
  int64_t phase;
  uint32_t slot;
  uint64_t logical_site;

  template <bool Joined>
  static int run_lane(void* c,const VecopsTeamContextV1* team,VecopsError* error) {
    return ResidentKernel::guard(error,[&]{
      auto& self=*static_cast<ResidentExchangePhase*>(c);
      auto barrier=[&]{
        if(team->worker_count>1)
          TORCH_CHECK(team->barrier(team->context,error)==VECOPS_STATUS_OK,"exchange team cancelled");
      };
      // The predecessor join can cover stores and last reads. Lane zero's
      // acquire on begin/publish still needs to reach every worker afterwards.
      if(!Joined && self.phase!=0)barrier();
      if(team->worker_id==0)self.exchange->phase(self.phase,self.slot,self.logical_site);
      if(self.phase!=2 || self.exchange->graph_owned)barrier();
    });
  }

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
    abi.run_lane=run_lane<false>;
    if(phase!=0)abi.run_lane_after_team_join=run_lane<true>;
    abi.ends_with_team_join=phase!=2 || exchange->graph_owned;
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
  if (!p->plan) return {};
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

void register_resident(py::module_& m) {
  py::class_<BoundGraphWorkspace,std::shared_ptr<BoundGraphWorkspace>>(m,"_CollectiveWorkspace")
    .def("close",&BoundGraphWorkspace::close,py::call_guard<py::gil_scoped_release>());
  m.def("bind_graph_workspace",bind_graph_workspace);
  m.def("resident_plan",resident_plan);
  m.def("graph_publication_workers",[](int64_t id) -> uint32_t {
    auto plan=graph_publication(id);
    auto queue=plan ? plan->queue.lock() : nullptr;
    return queue ? queue->executor->max_parallelism(queue->executor->context) : 0;
  },py::call_guard<py::gil_scoped_release>());
  m.def("graph_publication_is_local",[](int64_t id) {
    auto plan=graph_publication(id);
    return plan && plan->plan;
  },py::call_guard<py::gil_scoped_release>());
  m.def("graph_publication_consensus",[](int64_t id,bool ready) {
    auto plan=publication_plan(id);
    TORCH_CHECK(plan,"expired collective publication plan");
    auto queue=plan->queue.lock();
    auto context=plan->context.lock();
    TORCH_CHECK(queue && context,"expired graph publication process group");
    const auto& spec=plan->specification;
    uint64_t signature=0x5643500000000000ULL |
        (static_cast<uint64_t>(spec.operation)<<32) | static_cast<uint32_t>(spec.root);
    if(!spec.gather_receivers.empty()) {
      const auto add=[&](uint64_t value){signature=(signature^value)*1099511628211ULL;};
      add(spec.gather_receivers.size());
      for(int receiver:spec.gather_receivers)add(receiver);
      for(int64_t count:plan->gather_counts)add(count);
    }
    return group_preparation_consensus(*context,*queue,
        queue->preparation_consensus(ready,signature),signature);
  },py::call_guard<py::gil_scoped_release>());
  m.def("resident_publication_actions",resident_publication_actions);
  py::class_<GraphPublicationAction,std::shared_ptr<GraphPublicationAction>>(m,"GraphPublicationAction")
    .def_property_readonly("abi_address",[](const GraphPublicationAction& plan){return reinterpret_cast<uintptr_t>(&plan.abi);})
    .def_property_readonly("workspace_bytes",[](const GraphPublicationAction& action) {
      return action.submit ? action.publication->transfer->workspace_bytes() : 0;
    })
    .def_property_readonly("workspace_alignment",[](const GraphPublicationAction& action) {
      return action.publication->transfer->workspace_alignment();
    })
    .def("bind_workspace",[](GraphPublicationAction& action,uintptr_t address,size_t bytes) {
      auto& binding=*action.publication;
      std::unique_lock lock(binding.gate,std::try_to_lock);
      TORCH_CHECK(action.submit && lock.owns_lock(),"graph transfer workspace is busy");
      binding.transfer->bind_workspace(reinterpret_cast<void*>(address),bytes);
    })
    .def("check_aliases",&GraphPublicationAction::check_aliases,py::arg("relations"),
         py::arg("local_only")=false,py::call_guard<py::gil_scoped_release>())
    .def_property_readonly("producer_geometry",[](const GraphPublicationAction& action) -> py::object {
      if (!action.submit || !action.publication->transfer->supports_direct_source()) return py::none();
      return py::make_tuple(action.publication->transfer->direct_source_bytes(),action.publication->queue->payload_page);
    })
    .def("producer_consensus",&GraphPublicationAction::producer_consensus,py::call_guard<py::gil_scoped_release>())
    .def("producer_pools",[](const GraphPublicationAction& action,const std::vector<std::string>& candidates) {
      auto pools=action.publication->transfer->producer_pools(candidates);
      if (!action.producer_consensus(!pools.empty())) pools.clear();
      return pools;
    },py::call_guard<py::gil_scoped_release>())
    .def("bind_producer",&GraphPublicationAction::bind_producer)
    .def_property_readonly("receipt",&GraphPublicationAction::receipt);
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
    .def_property_readonly("workspace_pools",[](const ResidentLease& lease){
      return lease.kernel->queue->workspace_pools;
    })
    .def_property_readonly("payload_page",[](const ResidentLease& lease){return lease.kernel->queue->payload_page;})
    .def("workspace_sizes",&ResidentLease::workspace_sizes)
    .def("provision_capacity",&ResidentLease::provision_capacity,py::arg("allow_growth")=true,py::call_guard<py::gil_scoped_release>())
    .def("preparation_consensus",&ResidentLease::preparation_consensus,py::call_guard<py::gil_scoped_release>())
    .def("set_logical_site",[](ResidentLease& lease,uint64_t site){lease.kernel->set_logical_site(site);});
}

} // namespace torch_bridge
} // namespace vecops::comm
