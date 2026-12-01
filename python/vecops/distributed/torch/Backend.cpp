// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#include "Work.h"
#include "vecops/comm/Progress.h"

#include <ATen/EmptyTensor.h>
#include <ATen/ops/from_blob.h>
#include <torch/csrc/distributed/c10d/Backend.hpp>
#include <torch/csrc/distributed/c10d/Store.hpp>
#include <pybind11/stl.h>

#include "vecops/memory/Model.h"
#include "vecops/platform/Isolation.h"

#include <sstream>

namespace vecops::comm {
namespace [[gnu::visibility("hidden")]] torch_bridge {

struct RoutingLifetime {std::atomic<bool> alive{true};};
std::atomic<uint64_t> next_routing_id{1};
class Backend final:public c10d::Backend {
  std::shared_ptr<vc::Communicator> communicator_;
  vc::Options sample_options_;
  vc::Exchange sample_exchange_;
  const VecopsThreadPoolV1* executor_=nullptr;
  const std::optional<std::pair<size_t,size_t>> p2p_add_;
  std::shared_ptr<Queue> queue_=std::make_shared<Queue>();
  mutable std::mutex plans_mutex_;
  bool sealed_=false;
  bool shutdown_confirmed_=false;
  std::string shutdown_error_;
  std::vector<int> route_override_;
  std::unordered_map<std::string,std::vector<int>> routes_;
  std::unordered_map<size_t,uint32_t> sum_routes_;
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
  size_t payload_page() const {return queue_->payload_page;}
  void set_payload_page(size_t page) {queue_->payload_page=page;}
  uint64_t routing_id()const{return routing_id_;}
  std::shared_ptr<RoutingLifetime> routing_lifetime()const{return routing_lifetime_;}
  Backend(c10::intrusive_ptr<c10d::Store> store,int rank,int size,uint64_t timeout,
      uint32_t threads,uint64_t executor,std::shared_ptr<vecops::memory::model::MemoryRuntime> runtime,
      std::string pool,std::vector<int> groups,
      size_t initial,size_t threshold,size_t chunk,bool relay,
      std::vector<std::vector<int>> levels,std::vector<int> modes,
      bool row_owned,bool early_snapshot,std::optional<size_t> sdma_min_bytes,
      std::optional<size_t> sdma_min_strided_run_bytes,
      std::shared_ptr<vc::ProgressExecutor> progress,bool sdma_cross_engine_only,
      std::vector<unsigned> sdma_numa_nodes,std::optional<vc::AllToAllCalibration> all_to_all,
      std::optional<vc::SmallCopyChunks> small_copy,
      std::optional<std::pair<size_t,size_t>> p2p_add):c10d::Backend(rank,size),p2p_add_(p2p_add) {
    TORCH_CHECK(!p2p_add_ || (p2p_add_->first && p2p_add_->second),
                "point-to-point add limit and chunk must be positive");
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
    queue_->payload_pool=pool;
    options.memory_runtime=std::move(runtime);options.payload_pool=std::move(pool);
    options.locality_groups=std::move(groups);options.timeout_ms=timeout;
    options.initial_capacity=initial;options.relay_threshold=threshold;
    options.chunk_bytes=chunk;options.relay=relay;
    options.small_copy=small_copy;
    options.replica_levels=std::move(levels);options.copy_levels=std::move(modes);
    options.row_owned_copy=row_owned;options.early_snapshot=early_snapshot;
    options.sdma_min_bytes=sdma_min_bytes;options.sdma_min_strided_run_bytes=sdma_min_strided_run_bytes;
    options.progress=std::move(progress);
    options.sdma_cross_engine_only=sdma_cross_engine_only;
    options.sdma_numa_nodes=std::move(sdma_numa_nodes);
    options.all_to_all_calibration=std::move(all_to_all);
    sample_options_=options;sample_options_.sdma_min_bytes=0;sample_options_.initial_capacity=1;sample_options_.relay=false;
    sample_options_.replica_levels.clear();sample_options_.copy_levels.clear();
    sample_options_.all_to_all_calibration.reset();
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
    uint32_t sum_tasks=0;
    if(kind=="sum" && outputs.size()==1) {
      if(auto route=sum_routes_.find(outputs[0].nbytes());route!=sum_routes_.end()) {
        sum_tasks=route->second;
        key+="@sum/"+std::to_string(sum_tasks);
      }
    }
    if(auto found=plans_.find(key);found!=plans_.end())return found->second;
    auto p=std::make_shared<Prepared>();p->queue=queue_;vc::Specification spec;spec.root=root;spec.copy_levels=modes;
    spec.sum_publication_tasks=sum_tasks;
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
  void configure_routes(std::unordered_map<std::string,std::vector<int>> routes,
      std::unordered_map<size_t,uint32_t> sums) {
    for(const auto& [bytes,tasks]:sums)
      TORCH_CHECK(bytes && bytes%sizeof(float)==0 && tasks,"invalid FP32 SUM schedule");
    std::lock_guard lock(plans_mutex_);
    TORCH_CHECK(!sealed_,"cannot configure routing after seal");
    routes_=std::move(routes);
    sum_routes_=std::move(sums);
    route_override_.clear();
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
      size_t stripe_bytes,bool interleaved_producer,bool interleaved_consumer,
      py::object planned_backing,size_t backing_offset) {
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
    p->workers=sample_options_.threads;
    auto backing=planned_backing.is_none()?nullptr:import_backing_bridge(planned_backing);
    p->graph_owned=static_cast<bool>(backing);
    {
      py::gil_scoped_release release;
      p->buffer=communicator_->prepare_exchange(count*item,slots,
          placement=="source"?vc::PagePlacement::Source:vc::PagePlacement::Destination,
          gather?vc::PageExchangeKind::AllGather:vc::PageExchangeKind::AllToAll,
          {stripe_bytes,interleaved_producer,interleaved_consumer},
          {std::move(backing),backing_offset});
    }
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
    py::object owner=py::none();
    if(p->graph_owned)
      owner=py::capsule(new std::shared_ptr<PreparedExchange>(p),
          [](void* pointer){
            auto* owner=static_cast<std::shared_ptr<PreparedExchange>*>(pointer);
            {
              std::lock_guard lock(registry_mutex);
              exchanges.erase((*owner)->id);
            }
            delete owner;
          });
    else
      exchanges_.push_back(p);
    return py::make_tuple(p->id,p->producers,p->consumers,owner);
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
    d["sdma_deferred_batches"]=s.sdma_deferred_batches;d["sdma_deferred_bytes"]=s.sdma_deferred_bytes;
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
    uint32_t add_lanes=0;
    if (sending && type==at::kFloat && p2p_add_ && bytes<=p2p_add_->first && executor_ &&
        executor_->max_parallelism) {
      const auto alignment=platform::isolation().inter_numa;
      if (reinterpret_cast<std::uintptr_t>(binding.data)%alignment==0) {
        const auto capacity=executor_->max_parallelism(executor_->context);
        const auto chunk=std::max(p2p_add_->second,alignment);
        add_lanes=static_cast<uint32_t>(std::min<size_t>(capacity,1+(bytes-1)/chunk));
      }
    }
    auto endpoint=std::make_shared<PreparedPointToPoint>(
        PreparedPointToPoint{communicator_,binding,next_id.fetch_add(1),peer,tag,sending,executor_,add_lanes});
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

void register_backend(py::module_& m) {
  py::class_<vc::ProgressExecutor,std::shared_ptr<vc::ProgressExecutor>>(m,"ProgressExecutor")
    .def(py::init([](int cpu) {
      return std::make_shared<vc::ProgressExecutor>(vc::ProgressExecutor::Options{.cpu=cpu});
    }),py::arg("cpu"))
    .def_property_readonly("dedicated",&vc::ProgressExecutor::dedicated)
    .def("cooperative_hook",[](vc::ProgressExecutor& progress) {
      if (progress.dedicated()) return std::pair<int64_t,int64_t>{};
      const auto poll = +[](void* context) {
        static_cast<vc::ProgressExecutor*>(context)->poll_between_kernels();
      };
      return std::pair{reinterpret_cast<int64_t>(&progress),reinterpret_cast<int64_t>(poll)};
    })
    .def("pause_after_drain",&vc::ProgressExecutor::pause_after_drain,py::call_guard<py::gil_scoped_release>())
    .def("resume",&vc::ProgressExecutor::resume,py::call_guard<py::gil_scoped_release>())
    .def("run_replay",[](vc::ProgressExecutor& progress,const py::function& run,const py::args& args) {
      const vc::ProgressExecutor::ReplayScope scope(progress);
      return run(*args);
    });
  py::class_<RoutingLifetime,std::shared_ptr<RoutingLifetime>>(m,"_RoutingLifetime")
    .def_property_readonly("alive",[](const RoutingLifetime& state){return state.alive.load(std::memory_order_acquire);});
  py::class_<Backend,c10d::Backend,c10::intrusive_ptr<Backend>>(m,"Backend")
    .def(py::init([](c10::intrusive_ptr<c10d::Store> store,int rank,int size,uint64_t timeout,
        uint32_t threads,uint64_t executor,py::object capsule,std::string pool,std::vector<int> groups,
        size_t initial,size_t threshold,size_t chunk,bool relay,std::vector<std::vector<int>> levels,
        std::vector<int> modes,bool row_owned,bool early_snapshot,std::optional<size_t> sdma_min_bytes,
        std::optional<size_t> sdma_min_strided_run_bytes,
        std::shared_ptr<vc::ProgressExecutor> progress,
        bool sdma_cross_engine_only,std::vector<unsigned> sdma_numa_nodes,py::object calibration,
        std::optional<std::pair<size_t,size_t>> small_copy,
        std::optional<std::pair<size_t,size_t>> p2p_add) {
      auto runtime=import_runtime_bridge(capsule);
      std::optional<vc::AllToAllCalibration> all_to_all;
      if(!calibration.is_none()) {
        const auto dictionary=calibration.cast<py::dict>();
        const auto number=[&](const char* key,size_t otherwise=0) {
          return dictionary.contains(key)?dictionary[key].cast<size_t>():otherwise;
        };
        const auto rule=[&](const char* key) {
          return dictionary.contains(key)?dictionary[key].cast<std::string>():std::string{};
        };
        all_to_all=vc::AllToAllCalibration{
          rule("fabric_rule"),
          number("partition"),number("min_remote_peers"),number("min_lane_pressure"),
          number("push_min_bytes"),number("push_max_bytes"),number("push_wave_peers"),number("pull_min_bytes"),
          number("pull_lane_numerator",1),number("pull_lane_denominator",1),
          dictionary.contains("staged") && dictionary["staged"].cast<bool>(),
          rule("payload_service_rule")};
      }
      py::gil_scoped_release release;
      return c10::make_intrusive<Backend>(std::move(store),rank,size,timeout,threads,executor,
          std::move(runtime),std::move(pool),std::move(groups),initial,threshold,chunk,relay,
          std::move(levels),std::move(modes),row_owned,early_snapshot,sdma_min_bytes,sdma_min_strided_run_bytes,
          std::move(progress),
          sdma_cross_engine_only,std::move(sdma_numa_nodes),std::move(all_to_all),
          small_copy ? std::optional{vc::SmallCopyChunks{small_copy->first, small_copy->second}} : std::nullopt,
          p2p_add);
    }),py::arg("store"),py::arg("rank"),py::arg("size"),py::arg("timeout"),
        py::arg("threads"),py::arg("executor"),py::arg("capsule"),py::arg("pool"),py::arg("groups"),
        py::arg("initial"),py::arg("threshold"),py::arg("chunk"),py::arg("relay"),py::arg("levels"),
        py::arg("modes"),py::arg("row_owned"),py::arg("early_snapshot"),
        py::arg("sdma_min_bytes")=py::none(),py::arg("sdma_min_strided_run_bytes")=py::none(),
        py::arg("progress")=nullptr,py::arg("sdma_cross_engine_only")=true,
        py::arg("sdma_numa_nodes")=std::vector<unsigned>{},py::arg("all_to_all")=py::none(),
        py::arg("small_copy")=py::none(),py::arg("p2p_add")=py::none())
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
    .def_property("payload_page",&Backend::payload_page,&Backend::set_payload_page)
    .def_property_readonly("_routing_id",&Backend::routing_id)
    .def_property_readonly("_routing_lifetime",&Backend::routing_lifetime)
    .def_property_readonly("capacity_provider_id",&Backend::capacity_provider_id)
    .def("provision_capacity",&Backend::provision_capacity,py::arg("allow_growth")=true,py::call_guard<py::gil_scoped_release>())
    .def("preparation_consensus",&Backend::preparation_consensus,py::call_guard<py::gil_scoped_release>())
    .def("prepare_routed",[](Backend& b,const std::string& k,const std::vector<at::Tensor>& o,const std::vector<at::Tensor>& i,std::vector<int> modes){return b.prepare(k,o,i,{}, {},0,std::move(modes))->id;})
    .def("plan_key",[](Backend& b,const std::string& k,const std::vector<at::Tensor>& o,const std::vector<at::Tensor>& i){return b.plan_key(k,o,i);})
    .def("set_route",&Backend::set_route)
    .def("configure_routes",&Backend::configure_routes,py::arg("routes"),
         py::arg("sums")=std::unordered_map<size_t,uint32_t>{})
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

} // namespace torch_bridge
} // namespace vecops::comm
