// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#include "Work.h"
#include "TransferTopology.h"
#include "vecops/comm/Copy.h"
#include "vecops/comm/Progress.h"
#include "vecops/comm/details/PhaseTrace.h"

#include <algorithm>
#include <array>
#include <ATen/EmptyTensor.h>
#include <ATen/ops/from_blob.h>
#include <torch/csrc/distributed/c10d/Backend.hpp>
#include <torch/csrc/distributed/c10d/Store.hpp>
#include <pybind11/stl.h>

#include "vecops/memory/Model.h"

#include <cstdlib>
#include <cstring>
#include <sched.h>
#include <sstream>
#include <sys/syscall.h>
#include <unistd.h>

namespace vecops::comm {
namespace [[gnu::visibility("hidden")]] torch_bridge {

// Read every worker's effective mask from the already initialized native
// provider. A caller's affinity or a changed environment cannot describe it.
std::vector<unsigned> native_team_affinity(uintptr_t address,uint32_t workers) {
  const auto* pool=reinterpret_cast<const VecopsThreadPoolV1*>(address);
  if (!pool || !pool->max_parallelism || !pool->parallel_for || !workers ||
      pool->max_parallelism(pool->context)<workers ||
      (pool->in_parallel_region && pool->in_parallel_region(pool->context)))
    return {};
  std::vector<cpu_set_t> masks(workers);
  const auto read=[](void* argument,uint32_t lane,uint32_t) {
    auto& mask=static_cast<cpu_set_t*>(argument)[lane];
    if (sched_getaffinity(0,sizeof(mask),&mask)) CPU_ZERO(&mask);
  };
  char message[256]{};
  VecopsError error{sizeof(VecopsError),0,message,sizeof(message),0};
  if (pool->parallel_for(pool->context,workers,masks.data(),read,&error)) return {};
  cpu_set_t combined{};
  for (const auto& mask : masks) {
    if (!CPU_COUNT(&mask)) return {};
    CPU_OR(&combined,&combined,&mask);
  }
  std::vector<unsigned> cpus;
  for (unsigned cpu=0;cpu<CPU_SETSIZE;++cpu)
    if (CPU_ISSET(cpu,&combined)) cpus.push_back(cpu);
  return cpus;
}

static c10::DataPtr snapshot_point_to_point(const at::Tensor& source,size_t bytes,
                                           const DistributedContext& context) {
  if (!bytes) return {};
  namespace trace=detail::phase_trace;
  const trace::Scope snapshot(trace::Kind::cpu,"eager.p2p_snapshot");
  auto result=c10::GetCPUAllocator()->allocate(bytes);
  struct Copy {
    std::byte* destination;
    const std::byte* source;
    const detail::CopyBackend& backend;
    size_t bytes, chunk, chunks;
  };
  Copy copy{static_cast<std::byte*>(result.get()),
            static_cast<const std::byte*>(source.const_data_ptr()),detail::copy_backend(),
            bytes,context.chunk_bytes,1+(bytes-1)/context.chunk_bytes};
  const auto run=[](void* argument,uint32_t lane,uint32_t lanes) noexcept {
    const auto& work=*static_cast<const Copy*>(argument);
    const auto chunks_per_lane=work.chunks/lanes;
    const auto extra=work.chunks%lanes;
    const auto first=(chunks_per_lane*lane+std::min<size_t>(lane,extra))*work.chunk;
    const auto end=lane+1==lanes ? work.bytes
        : (chunks_per_lane*(lane+1)+std::min<size_t>(lane+1,extra))*work.chunk;
    const trace::Scope timing(trace::Kind::cpu,"eager.p2p_snapshot_copy");
    work.backend.bytes(work.destination+first,work.source+first,end-first);
  };
  const auto* executor=context.compute_executor;
  const auto lanes=static_cast<uint32_t>(std::min<size_t>(context.compute_lanes,copy.chunks));
  if (!executor || lanes<2 || (executor->in_parallel_region && executor->in_parallel_region(executor->context))) {
    run(&copy,0,1);
  } else {
    char message[256]{};
    VecopsError error{sizeof(VecopsError),0,message,sizeof(message),0};
    TORCH_CHECK(!executor->parallel_for(executor->context,lanes,&copy,run,&error),
                "point-to-point snapshot copy failed: ",message);
  }
  return result;
}

struct RoutingLifetime {std::atomic<bool> alive{true};};
std::atomic<uint64_t> next_routing_id{1};
class Backend final:public c10d::Backend {
  std::shared_ptr<vc::Communicator> communicator_;
  std::shared_ptr<DistributedContext> context_;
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
  std::unordered_map<size_t,uint32_t> sum_routes_;
  std::vector<std::shared_ptr<PreparedConsumer>> consumers_;
  std::unordered_map<std::string,std::shared_ptr<PreparedConsumer>> consumer_cache_;
  std::vector<std::shared_ptr<PreparedExchange>> exchanges_;
  std::map<std::tuple<int,int,int>,std::pair<size_t,at::ScalarType>> remote_user_edges_;
  std::vector<std::weak_ptr<RemotePointToPoint>> remote_graph_endpoints_;
  std::mutex mpi_point_to_point_mutex_;
  bool remote_graph_enabled_=false;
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
      std::vector<vc::RankLocation> locations,
      std::shared_ptr<const vc::TransferCostModel> cost,
      std::shared_ptr<RemoteTransport> remote,
      std::vector<std::string> payload_fallbacks):c10d::Backend(rank,size) {
    context_ = std::make_shared<DistributedContext>();
    context_->rank = rank;
    context_->timeout = std::chrono::milliseconds(timeout);
    context_->progress = progress;
    if (const auto* setting=std::getenv("VECOPS_COMM_PROFILE_PHASES"))
      context_->profile.enabled=std::strcmp(setting,"1")==0;
    if (context_->profile.enabled && progress)
      progress->on_owner_thread([&]{context_->profile.owner_tid=static_cast<int>(syscall(SYS_gettid));});
    context_->chunk_bytes = chunk;
    if (locations.empty()) locations.assign(size, vc::RankLocation{0});
    TORCH_CHECK(rank >= 0 && rank < size && locations.size() == static_cast<size_t>(size),
                "communication rank does not match logical group topology");
    TORCH_CHECK(locations[rank].snapshot_socket<0 || locations[rank].snapshot_pool==pool,
                "observed snapshot placement does not match the communicator pool");
    std::set<int> hosts;
    for (int i=0; i<size; ++i) {
      if (locations[i].host == locations[rank].host)
        context_->local_members.push_back(i);
      if (hosts.insert(locations[i].host).second)
        context_->representatives.push_back(i);
    }
    TORCH_CHECK((context_->local_members.size() < locations.size()) == static_cast<bool>(remote),
                "cross-host VecOps group requires an MPI transport");
    context_->locations = std::move(locations);
    context_->remote = std::move(remote);
    context_->transfer_cost = std::move(cost);
    rank = context_->local_peer(rank);
    size = static_cast<int>(context_->local_members.size());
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
    queue_->workspace_pools.push_back(pool);
    queue_->workspace_pools.insert(queue_->workspace_pools.end(),
                                   payload_fallbacks.begin(),payload_fallbacks.end());
    options.memory_runtime=std::move(runtime);options.payload_pool=std::move(pool);
    options.payload_fallback_pools=std::move(payload_fallbacks);
    options.locality_groups=std::move(groups);options.timeout_ms=timeout;
    options.initial_capacity=initial;options.relay_threshold=threshold;
    options.eager_point_to_point=true;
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
    sample_options_.eager_point_to_point=false;
    sample_options_.replica_levels.clear();sample_options_.copy_levels.clear();
    sample_options_.all_to_all_calibration.reset();
    sample_exchange_=exchange;executor_=reinterpret_cast<const VecopsThreadPoolV1*>(executor);
    context_->compute_executor=executor_;
    context_->compute_lanes=threads;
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
    queue_->executor=executor_;
    context_->local=communicator_;
    if (context_->remote) context_->attach_progress();
  }
  ~Backend()override {
    routing_lifetime_->alive.store(false,std::memory_order_release);
    context_->detach_progress();
    communicator_->abort();
    std::lock_guard lock(registry_mutex);
    for(auto& [key,p]:plans_)registry.erase(p->id);
    for(auto& p:consumers_)consumers.erase(p->id);
    for(auto& p:exchanges_)exchanges.erase(p->id);
  }
  const std::string getBackendName()const override{return "vecops";}
  bool is_local() const { return context_->local_members.size() == context_->locations.size(); }
  std::shared_ptr<Prepared> prepare(const std::string& kind,at::TensorList outputs,
      at::TensorList inputs,std::vector<int64_t> out_splits={},std::vector<int64_t> in_splits={},int root=0,std::vector<int> requested_modes={},bool scoped_consumer=false,
      std::vector<int> gather_receivers={},unsigned gather_read_passes=0,bool graph_backing=false) {
    std::ostringstream stream;stream<<kind<<':'<<root;
    for(auto list:{outputs,inputs})for(const auto& t:list) {
      stream<<'/'<<t.scalar_type()<<':'<<t.sizes()<<':'<<t.strides();
    }
    for(auto n:out_splits)stream<<'o'<<n;
    for(auto n:in_splits)stream<<'i'<<n;
    for(auto receiver:gather_receivers)stream<<'r'<<receiver;
    std::string base_key=stream.str(),key=base_key;
    std::lock_guard lock(plans_mutex_);
    std::vector<int> modes;
    if (!scoped_consumer) {
      modes=requested_modes.empty()?route_override_:requested_modes;
      if(modes.empty())if(auto it=routes_.find(base_key);it!=routes_.end())modes=it->second;
    }
    if(scoped_consumer)key="borrowed/"+key;
    if(graph_backing)key="graph/"+key;
    if(gather_read_passes)key+="@passes/"+std::to_string(gather_read_passes);
    for(int mode:modes)key+="@"+std::to_string(mode);
    uint32_t sum_tasks=0;
    if(kind=="sum" && outputs.size()==1) {
      if(auto route=sum_routes_.find(outputs[0].nbytes());route!=sum_routes_.end()) {
        sum_tasks=route->second;
        key+="@sum/"+std::to_string(sum_tasks);
      }
    }
    if(auto found=plans_.find(key);found!=plans_.end())return found->second;
    auto p=std::make_shared<Prepared>();p->queue=queue_;p->context=context_;
    vc::Specification spec;spec.root=root;spec.copy_levels=modes;
    spec.sum_publication_tasks=sum_tasks;
    spec.gather_read_passes=gather_read_passes;
    spec.gather_receivers=std::move(gather_receivers);
    const bool gather=kind=="all_gather" || kind=="all_gather_into_tensor" || kind=="all_gatherv";
    TORCH_CHECK(gather || spec.gather_receivers.empty(),"gather receivers require a Gather operation");
    if(!inputs.empty())spec.element_type=static_cast<uint64_t>(inputs[0].scalar_type())+1;
    else if(!outputs.empty())spec.element_type=static_cast<uint64_t>(outputs[0].scalar_type())+1;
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
    else if(gather) {
      TORCH_CHECK(inputs.size()==1,"AllGather requires one input");spec.operation=vc::Operation::AllGather;
      add_input(0,layout(inputs[0]));
      const auto& receivers=spec.gather_receivers;
      TORCH_CHECK(out_splits.empty() || out_splits.size()==getSize(),"invalid gather counts");
      if(!receivers.empty()) {
        TORCH_CHECK(receivers.front()>=0 && receivers.back()<getSize() &&
                    std::adjacent_find(receivers.begin(),receivers.end(),std::greater_equal<int>{})==receivers.end(),
                    "invalid directed gather receiver ranks");
        TORCH_CHECK(out_splits.size()==getSize() &&
                    std::all_of(out_splits.begin(),out_splits.end(),[](auto count){return count>=0;}) &&
                    out_splits[getRank()]==inputs[0].numel(),"invalid directed gather counts");
        p->gather_counts=out_splits;
      }
      const bool receiving=receivers.empty() || std::binary_search(receivers.begin(),receivers.end(),getRank());
      const auto item=static_cast<size_t>(inputs[0].element_size());
      if(!receiving) {
        TORCH_CHECK(outputs.empty(),"directed gather nonreceiver has output tensors");
        // Maintain the canonical shard ordinal without binding any user storage.
        for(int peer=0;peer<getSize();++peer)add_output(Ref::absent,{{0},{1},item});
      }else if(kind=="all_gather") {
        TORCH_CHECK(outputs.size()==getSize(),"AllGather needs one output per shard");
        for(size_t i=0;i<outputs.size();++i) {
          TORCH_CHECK(out_splits.empty() || out_splits[i]==outputs[i].numel(),"gather output/count mismatch");
          add_output(i,layout(outputs[i]));
        }
      }else {
        TORCH_CHECK(outputs.size()==1,"joined AllGather requires one output");
        const auto& output=outputs.front();
        const bool contiguous=output.is_contiguous();
        TORCH_CHECK(contiguous || output.dim()==1,"strided joined AllGather output must be one-dimensional");
        const auto stride=contiguous ? 1 : output.stride(0);
        TORCH_CHECK(stride>0,"overlapping joined AllGather output view");
        TORCH_CHECK(static_cast<size_t>(stride)<=SIZE_MAX/item,"gather output stride overflow");
        const auto step=static_cast<size_t>(stride)*item;
        if(out_splits.empty())out_splits.assign(getSize(),inputs[0].numel());
        int64_t offset=0;
        for(auto n:out_splits) {
          TORCH_CHECK(n>=0 && n<=output.numel()-offset,"invalid gather count");
          TORCH_CHECK(!step || static_cast<size_t>(offset)<=SIZE_MAX/step,"gather split offset overflow");
          add_output(n ? 0 : Ref::absent,{{n},{stride},item},static_cast<size_t>(offset)*step);
          offset+=n;
        }
        TORCH_CHECK(offset==output.numel(),"gather output capacity/count mismatch");
      }
    }else if(kind=="all_to_all" || kind=="all_to_all_single") {
      spec.operation=vc::Operation::AllToAll;
      if(kind=="all_to_all") {
        for(size_t i=0;i<inputs.size();++i)add_input(i,layout(inputs[i]));
        for(size_t i=0;i<outputs.size();++i)add_output(i,layout(outputs[i]));
      }else {
        TORCH_CHECK(inputs.size()==1 && outputs.size()==1,"AllToAllSingle requires one input/output");
        auto split=[&](const at::Tensor& t,std::vector<int64_t> counts,bool input) {
          TORCH_CHECK(t.dim()>0,"AllToAllSingle requires nonscalar tensors");
          if(counts.empty()){TORCH_CHECK(t.size(0)%getSize()==0,"uneven split without explicit counts");counts.assign(getSize(),t.size(0)/getSize());}
          TORCH_CHECK(counts.size()==getSize(),"invalid AllToAll counts");
          int64_t total=0;
          const auto stride=static_cast<size_t>(t.stride(0));
          const auto item=static_cast<size_t>(t.element_size());
          TORCH_CHECK(stride<=SIZE_MAX/item,"AllToAll row stride overflow");
          const auto row_bytes=stride*item;
          for(auto n:counts) {
            TORCH_CHECK(n>=0 && n<=t.size(0)-total,"invalid AllToAll count");
            TORCH_CHECK(!row_bytes || static_cast<size_t>(total)<=SIZE_MAX/row_bytes,
                        "AllToAll split offset overflow");
            auto block=layout(t);
            block.sizes[0]=n;
            const auto offset=static_cast<size_t>(total)*row_bytes;
            if(input) add_input(0,std::move(block),offset);
            else add_output(0,std::move(block),offset);
            total+=n;
          }
          TORCH_CHECK(total==t.size(0),"AllToAll counts do not match dim0");
        };split(inputs[0],in_splits,true);split(outputs[0],out_splits,false);
      }
    }else if(kind=="scatter") {
      TORCH_CHECK(outputs.size()==1 && inputs.size()==(getRank()==root ? static_cast<size_t>(getSize()) : 0),
                  "scatter requires one output and one input per root peer");
      for (size_t i=0; i<inputs.size(); ++i) add_input(i,layout(inputs[i]));
      add_output(0,layout(outputs[0]));
    }else if(kind=="broadcast" || kind=="sum" || kind=="product" || kind=="min" || kind=="max") {
      TORCH_CHECK(outputs.size()==1 && inputs.size()==1,"broadcast/reduce requires one tensor");
      spec.operation=kind=="broadcast"?vc::Operation::Broadcast:vc::Operation::SumFloat32;
      add_input(0,layout(inputs[0]));add_output(0,layout(outputs[0]));
    }else TORCH_CHECK(false,"unsupported vecops collective: ",kind);
    if (is_local() && spec.operation==Operation::AllGather &&
        spec.copy_levels.empty() && spec.gather_receivers.empty())
      spec.gather_route=plan_native_gather(*context_,spec,scoped_consumer);
    p->specification=spec;
    if (spec.operation==vc::Operation::SumFloat32)
      p->reduction=prepare_eager_reduction(*p,kind,sample_options_.threads);
    else if (is_local() && kind!="scatter")
      p->plan=communicator_->prepare(std::move(spec),graph_backing
          ? vc::Communicator::CollectiveBacking::graph : vc::Communicator::CollectiveBacking::eager);
    else
      p->distributed=std::make_shared<DistributedPlan>(context_,spec,kind,std::move(out_splits),scoped_consumer);
    p->in_pointers.resize(p->in_refs.size());p->out_pointers.resize(p->out_refs.size());
    p->id=next_id.fetch_add(1);
    {std::lock_guard guard(registry_mutex);registry[p->id]=p;}
    plans_.emplace(std::move(key),p);return p;
  }
  py::dict route_receipt(int64_t id) const {
    std::shared_ptr<Prepared> prepared;
    {
      std::lock_guard lock(registry_mutex);
      if (const auto found=registry.find(id); found!=registry.end()) prepared=found->second.lock();
    }
    TORCH_CHECK(prepared && prepared->queue.lock()==queue_,"unknown communication plan");
    py::dict receipt;
    receipt["rank"]=getRank();
    receipt["native"]=static_cast<bool>(prepared->plan) || (is_local() && prepared->reduction);
    py::list edges;
    const auto& selected=prepared->specification.gather_route;
    if (prepared->distributed || selected) {
      const auto& plan=selected ? *selected : prepared->distributed->route();
      receipt["estimated_us"]=py::cast(plan.service_us);
      receipt["receive_depths"]=py::cast(plan.receive_depths);
      std::set<size_t> used_ingresses;
      for (size_t index=0;index<plan.transfers.size();++index) {
        const auto& edge=plan.transfers[index];
        if (edge.source.rank!=getRank() && edge.destination.rank!=getRank()) continue;
        py::dict row;
        row["index"]=index;
        row["transport"]=edge.kind==TransferKind::mpi ? "mpi" : "local";
        if (edge.kind==TransferKind::local) {
          switch(edge.local_method) {
            case LocalTransferMethod::native: row["local_method"]="native";break;
            case LocalTransferMethod::readonly_view: row["local_method"]="readonly_view";break;
            case LocalTransferMethod::cpu_copy: row["local_method"]="cpu_copy";break;
            case LocalTransferMethod::sdma: row["local_method"]="sdma";break;
          }
          row["source_pool"]=edge.source.pool;
          row["destination_pool"]=edge.destination.pool;
          row["read_passes"]=edge.read_passes;
        }
        row["source"]=edge.source.rank;
        row["destination"]=edge.destination.rank;
        row["source_host"]=context_->locations.at(edge.source.rank).host;
        row["destination_host"]=context_->locations.at(edge.destination.rank).host;
        row["bytes"]=edge.bytes;
        row["dependency"]=py::cast(edge.dependency);
        if (edge.source.domain_ingress) {
          row["source_ingress"]=*edge.source.domain_ingress;
          used_ingresses.insert(*edge.source.domain_ingress);
        }
        if (edge.destination.domain_ingress) {
          row["destination_ingress"]=*edge.destination.domain_ingress;
          used_ingresses.insert(*edge.destination.domain_ingress);
        }
        edges.append(std::move(row));
      }
      if (!used_ingresses.empty()) {
        py::list ingresses;
        for (const auto id:used_ingresses) {
          const auto& ingress=plan.ingresses.at(id);
          py::dict row;
          row["id"]=id;
          row["writer"]=ingress.writer;
          row["backing_owner"]=ingress.backing_owner;
          row["pool"]=ingress.pool;
          row["bytes"]=ingress.bytes;
          ingresses.append(std::move(row));
        }
        receipt["domain_ingresses"]=std::move(ingresses);
      }
    }
    receipt["edges"]=std::move(edges);
    return receipt;
  }
  std::string plan_key(const std::string& kind,at::TensorList out,at::TensorList in) {
    std::ostringstream stream;stream<<kind<<':'<<0;
    for(auto list:{out,in})for(const auto& t:list)stream<<'/'<<t.scalar_type()<<':'<<t.sizes()<<':'<<t.strides();
    return stream.str();
  }
  void set_native_stage_cost(std::optional<double> stage_us) {
    std::lock_guard lock(plans_mutex_);
    TORCH_CHECK(!sealed_ && plans_.empty(),"native stage costs must be installed before preparing a plan");
    if (!is_local() || !context_->transfer_cost) return;
    auto model=std::make_shared<TransferCostModel>(*context_->transfer_cost);
    model->native_barriers=true;
    model->native_stage_us=stage_us;
    context_->native_cost=std::move(model);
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
    auto control=vc::Communicator::create(context_->local_peer(getRank()),context_->local_members.size(),
        sample_options_,sample_exchange_,executor_);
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
      const ExportedRange& planned_backing) {
    TORCH_CHECK(is_local(),"a global PageExchange requires one shared-address host");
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
    auto backing=import_range(planned_backing);
    p->graph_owned=!backing.empty();
    {
      py::gil_scoped_release release;
      p->buffer=communicator_->prepare_exchange(count*item,slots,
          placement=="source"?vc::PagePlacement::Source:vc::PagePlacement::Destination,
          gather?vc::PageExchangeKind::AllGather:vc::PageExchangeKind::AllToAll,
          {stripe_bytes,interleaved_producer,interleaved_consumer},
          std::move(backing));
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
  int64_t prepare_consumer(at::Tensor source,at::Tensor output,const std::string& name,
                           std::vector<int64_t> specs,unsigned read_passes=0,bool graph_backing=false) {
    // Layout-only placeholders: no P-way full-result allocation.
    std::vector<at::Tensor> outputs(getSize(),source);
    auto publication=prepare("all_gather",outputs,{source},{},{},0,{},true,{},read_passes,graph_backing);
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
    try {p=prepare(kind,out,in,std::move(os),std::move(is),root,{},false,std::move(gather_receivers));}
    catch(...){communicator_->abort();throw;}
    auto work=c10::make_intrusive<Pending>(getRank(),queue_,std::move(p),out,in);
    {
      std::lock_guard lock(queue_->mutex);
      work->start();
      queue_->works.push_back(work);
      queue_->pending.fetch_add(1,std::memory_order_release);
    }
    return work;
  }
  c10::intrusive_ptr<c10d::Work> allgather(std::vector<std::vector<at::Tensor>>& out,std::vector<at::Tensor>& in,const c10d::AllgatherOptions&)override {
    TORCH_CHECK(out.size()==1,"vecops supports one CPU input per AllGather");return submit("all_gather",out[0],in);
  }
  c10::intrusive_ptr<c10d::Work> gather(std::vector<std::vector<at::Tensor>>& out,
      std::vector<at::Tensor>& in,const c10d::GatherOptions& opts)override {
    TORCH_CHECK(opts.rootRank>=0 && opts.rootRank<getSize() && in.size()==1 &&
                out.size()==(getRank()==opts.rootRank ? 1 : 0),"invalid Gather operands or root");
    return submit("all_gather",out.empty() ? at::TensorList{} : at::TensorList(out.front()),in,
                  std::vector<int64_t>(getSize(),in.front().numel()),{},0,
                  {static_cast<int>(opts.rootRank)});
  }
  c10::intrusive_ptr<c10d::Work> allgather_into_tensor_coalesced(
      std::vector<at::Tensor>& outputs, std::vector<at::Tensor>& inputs,
      const c10d::AllgatherOptions& options) override {
    TORCH_CHECK(!inputs.empty() && outputs.size() == inputs.size(), "invalid coalesced AllGather");
    // The communicator owns an ordered queue. Waiting on its tail also
    // completes the preceding transfers and propagates their first failure.
    c10::intrusive_ptr<c10d::Work> tail;
    for (std::size_t i = 0; i < inputs.size(); ++i)
      tail = _allgather_base(outputs[i], inputs[i], options);
    return tail;
  }
  c10::intrusive_ptr<c10d::Work> _allgather_base(at::Tensor& out,at::Tensor& in,const c10d::AllgatherOptions&)override{return submit("all_gather_into_tensor",{out},{in});}
  c10::intrusive_ptr<c10d::Work> alltoall(std::vector<at::Tensor>& out,std::vector<at::Tensor>& in,const c10d::AllToAllOptions&)override{return submit("all_to_all",out,in);}
  c10::intrusive_ptr<c10d::Work> alltoall_base(at::Tensor& out,at::Tensor& in,std::vector<int64_t>& os,std::vector<int64_t>& is,const c10d::AllToAllOptions&)override{return submit("all_to_all_single",{out},{in},os,is);}
  c10::intrusive_ptr<c10d::Work> broadcast(std::vector<at::Tensor>& t,const c10d::BroadcastOptions& o)override{return submit("broadcast",t,t,{}, {},o.rootRank);}
  c10::intrusive_ptr<c10d::Work> allreduce(std::vector<at::Tensor>& t,const c10d::AllreduceOptions& o)override {
    switch (o.reduceOp) {
      case c10d::ReduceOp::SUM: return submit("sum",t,t);
      case c10d::ReduceOp::PRODUCT: return submit("product",t,t);
      case c10d::ReduceOp::MIN: return submit("min",t,t);
      case c10d::ReduceOp::MAX: return submit("max",t,t);
      default: TORCH_CHECK(false,"unsupported VecOps reduction");
    }
  }
  c10::intrusive_ptr<c10d::Work> scatter(std::vector<at::Tensor>& out,
      std::vector<std::vector<at::Tensor>>& in, const c10d::ScatterOptions& opts) override {
    TORCH_CHECK(in.size() == (getRank()==opts.rootRank ? 1 : 0), "invalid scatter input lists");
    return submit("scatter",out,in.empty() ? at::TensorList{} : at::TensorList(in.front()),
                  {},{},opts.rootRank);
  }
  c10::intrusive_ptr<c10d::Work> barrier(const c10d::BarrierOptions&)override{return submit("barrier",{},{});}
  c10::intrusive_ptr<c10d::Work> point_to_point(std::vector<at::Tensor>& tensors,int peer,int tag,bool sending) {
    TORCH_CHECK(tensors.size()==1,"vecops point-to-point requires one tensor");
    const auto& tensor=tensors.front();
    const auto geometry=layout(tensor);
    TORCH_CHECK(tensor.device().is_cpu(),"vecops point-to-point requires a CPU tensor");
    const auto bytes=tensor.nbytes();
    const bool strided=bytes && !tensor.is_contiguous();
    const auto type=static_cast<uint64_t>(tensor.scalar_type())+1;
    TORCH_CHECK(!context_->closed.load(std::memory_order_acquire),
                "VecOps communication was already stopped");
    TORCH_CHECK(peer >= 0 && peer < getSize() && peer != getRank(), "invalid point-to-point peer");
    const auto local_peer = context_->local_peer(peer);
    std::function<void()> operation;
    std::function<bool()> progress;
    std::function<void()> materialize;
    if (local_peer >= 0) {
      vc::PointToPointRequest request;
      if(sending)request=strided ? communicator_->send(local_peer,tag,tensor.const_data_ptr(),geometry,type)
                                : communicator_->send(local_peer,tag,tensor.const_data_ptr(),bytes,type);
      else request=strided ? communicator_->recv(local_peer,tag,tensor.mutable_data_ptr(),geometry,type)
                           : communicator_->recv(local_peer,tag,tensor.mutable_data_ptr(),bytes,type);
      operation=std::move(request.wait);
      progress=std::move(request.test);
    } else {
      struct Message {
        at::Tensor receive;
        c10::DataPtr wire;
        std::byte empty{};
      };
      auto message = std::make_shared<Message>();
      // Capture the source before admitting MPI work. The request retains
      // wire storage until MPI certifies completion. The Work retains any
      // strided receive until its caller has written the user layout.
      if(!sending)message->receive=tensor;
      if(strided) {
        auto copy=detail::prepare_cpu_affine_copy(geometry,sample_options_,sending);
        if(sending) {
          const detail::phase_trace::Scope snapshot(detail::phase_trace::Kind::cpu,"eager.p2p_snapshot");
          message->wire=c10::GetCPUAllocator()->allocate(bytes);
          detail::run_cpu_affine_copy(*copy,message->wire.get(),tensor.const_data_ptr(),
              context_->compute_executor,context_->compute_lanes,"eager.p2p_snapshot_copy");
        } else {
          {
            const detail::phase_trace::Scope allocate(detail::phase_trace::Kind::cpu,"eager.p2p_wire_allocate");
            message->wire=c10::GetCPUAllocator()->allocate(bytes);
          }
          materialize=[message,destination=tensor.mutable_data_ptr(),copy=std::move(copy),context=context_] {
            const detail::phase_trace::Scope unpack(detail::phase_trace::Kind::cpu,"eager.p2p_unpack");
            detail::run_cpu_affine_copy(*copy,destination,message->wire.get(),
                context->compute_executor,context->compute_lanes,"eager.p2p_unpack_copy");
          };
        }
      } else if(sending)message->wire=snapshot_point_to_point(tensor,bytes,*context_);
      auto* pointer=bytes ? (sending || strided ? message->wire.get() : message->receive.mutable_data_ptr())
                          : &message->empty;
      const RemoteTransfer transfer{peer,tag,bytes,
          sending ? pointer : nullptr, sending ? nullptr : pointer};
      std::shared_ptr<RemoteTransport> remote;
      std::shared_ptr<RemoteRequest> request;
      {
        // Protect selection through admission so preparation cannot drain a
        // stream, switch it to the next protocol, and miss this submission.
        std::lock_guard lock(mpi_point_to_point_mutex_);
        remote=context_->remote;
        TORCH_CHECK(remote && !context_->closed.load(std::memory_order_acquire),
                    "VecOps communication was already stopped");
        const auto key=sending ? std::tuple(getRank(),peer,tag) : std::tuple(peer,getRank(),tag);
        const auto prepared=remote_user_edges_.find(key);
        TORCH_CHECK(prepared==remote_user_edges_.end() ||
                    prepared->second==std::pair(bytes,tensor.scalar_type()),
                    "MPI point-to-point dtype or size mismatch with the prepared endpoint");
        request = prepared==remote_user_edges_.end()
            ? remote->start_user(transfer,type,message)
            : remote->start_prepared_user(transfer,message);
      }
      const auto deadline = std::chrono::steady_clock::now() + context_->timeout;
      progress = [request,executor=context_->progress] {
        if (!request->ready() && executor->on_owner()) executor->progress_once();
        if (!request->ready()) return false;
        request->check();
        return true;
      };
      operation = [transport=std::weak_ptr(remote),request=std::move(request),deadline] {
        if (!request->ready() && !request->wait_until(deadline)) {
          if (const auto remote=transport.lock()) remote->abort();
          std::terminate();
        }
        request->check();
      };
    }
    return c10::make_intrusive<PointToPointWork>(getRank(),peer,communicator_,tensor,
                                               std::move(operation),std::move(progress),sending,std::move(materialize));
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
    d["range_cpu_waves"]=s.range_cpu_waves;d["range_cpu_jobs"]=s.range_cpu_jobs;
    d["range_cpu_dispatches"]=s.range_cpu_dispatches;
    d["range_cpu_direct_bytes"]=s.range_cpu_direct_bytes;
    if (context_->profile.enabled) {
      const auto& profile=context_->profile;
      const auto load=[](const auto& counter) {return counter.load(std::memory_order_relaxed);};
      d["progress_owner_tid"]=profile.owner_tid;
      d["profile_bind_ns"]=load(profile.bind_ns);d["profile_enqueue_ns"]=load(profile.enqueue_ns);
      d["profile_local_stage_ns"]=load(profile.local_stage_ns);
      d["profile_ingress_shared_receives"]=load(profile.ingress_shared_receives);
      d["profile_ingress_spilled_receives"]=load(profile.ingress_spilled_receives);
      d["profile_remote_wait_ns"]=load(profile.remote_wait_ns);
      d["profile_ready_wait_ns"]=load(profile.ready_wait_ns);d["profile_unpack_ns"]=load(profile.unpack_ns);
      d["profile_range_cpu_ns"]=s.profile_range_cpu_ns;
      d["profile_range_requested_lanes"]=s.profile_range_requested_lanes;
      d["profile_range_nested"]=s.profile_range_nested;
      d["profile_range_dispatch_ns"]=s.profile_range_dispatch_ns;
      d["profile_range_payload_envelope_ns"]=s.profile_range_payload_envelope_ns;
      d["profile_range_dispatch_gap_ns"]=s.profile_range_dispatch_gap_ns;
      d["profile_range_worker_copy_ns"]=s.profile_range_worker_copy_ns;
      d["compute_worker_tids"]=py::cast(s.compute_worker_tids);
      d["compute_executor_identity"]=executor_ ? executor_->identity : 0;
      constexpr std::array phase_names{"ready_scan","enqueue","copy","retire","no_ready"};
      for(size_t i=0;i<phase_names.size();++i) {
        const auto caller="profile_caller_"+std::string(phase_names[i])+"_ns";
        const auto owner="profile_owner_"+std::string(phase_names[i])+"_ns";
        d[caller.c_str()]=load(profile.caller[i]);
        d[owner.c_str()]=load(profile.owner[i]);
      }
      d["profile_caller_acquire_ns"]=load(profile.caller_acquire_ns);
      d["profile_caller_lock_attempts"]=load(profile.caller_attempts);
      d["profile_caller_lock_contentions"]=load(profile.caller_contentions);
      d["profile_caller_contended_acquire_ns"]=load(profile.caller_contended_acquire_ns);
      d["profile_caller_cooperative_ns"]=load(profile.caller_cooperative_ns);
      d["profile_caller_lock_held_ns"]=load(profile.caller_lock_held_ns);
      d["profile_owner_lock_attempts"]=load(profile.owner_attempts);
      d["profile_owner_lock_failures"]=load(profile.owner_failures);
      d["profile_owner_lock_acquisitions"]=load(profile.owner_acquisitions);
      d["profile_owner_no_progress_skips"]=load(profile.owner_no_progress_skips);
      d["profile_owner_handoff_deferrals"]=load(profile.owner_deferrals);
      d["profile_owner_lock_held_ns"]=load(profile.owner_lock_held_ns);
      d["profile_owner_visits_during_copy"]=load(profile.owner_visits_during_copy);
      d["profile_owner_mpi_ready_during_copy"]=load(profile.owner_mpi_ready_during_copy);
      d["profile_owner_sdma_ready_during_copy"]=load(profile.owner_sdma_ready_during_copy);
      d["profile_owner_observed_contention_ns"]=load(profile.owner_contention_ns);
      d["profile_graph_owner_slots_visited"]=load(profile.graph_owner_slots_visited);
      d["profile_graph_owner_peak_active"]=load(profile.graph_owner_peak_active);
      d["profile_sdma_size"]=s.profile_sdma_size;d["profile_sdma_affinity"]=s.profile_sdma_affinity;
      d["profile_sdma_alignment"]=s.profile_sdma_alignment;d["profile_sdma_residency"]=s.profile_sdma_residency;
      d["profile_sdma_cpu_choice"]=s.profile_sdma_cpu_choice;d["profile_sdma_no_channel"]=s.profile_sdma_no_channel;
      d["profile_sdma_busy"]=s.profile_sdma_busy;d["profile_sdma_submitted"]=s.profile_sdma_submitted;
      d["profile_sdma_probe_ns"]=s.profile_sdma_probe_ns;
      if (const auto remote=context_->remote) {
        const auto provider=remote->profile();
        d["profile_mpi_post_calls"]=provider.post_calls;d["profile_mpi_post_ns"]=provider.post_ns;
        d["profile_mpi_poll_calls"]=provider.poll_calls;d["profile_mpi_poll_ns"]=provider.poll_ns;
        d["profile_mpi_completions"]=provider.completions;
      }
    }
    d["owner_ready_publications"]=context_->owner_publications.load(std::memory_order_relaxed);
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
    std::scoped_lock lock(plans_mutex_,mpi_point_to_point_mutex_);
    routing_lifetime_->alive.store(false,std::memory_order_release);
    try {
      context_->stop_graph_admission();
      queue_->drain();
      if (context_->remote) {
        context_->drain_ready_work();
        context_->remote->drain();
      }
      context_->detach_progress();
      communicator_->close();
      context_->mark_closed();
      context_->remote.reset();
      shutdown_confirmed_=true;sealed_=true;
    }catch(const std::exception& error) {
      // Teardown of an already failed collective must not mask its original
      // error. No stopped proof means no refund; core owners remain retained.
      shutdown_error_=error.what();communicator_->abandon_close();
      for(auto& p:exchanges_)p->buffer->abort();
    }
  }
  void prepare_point_to_point(size_t max_payload_bytes,uint32_t slots) {
    std::lock_guard lock(plans_mutex_);communicator_->prepare_point_to_point(max_payload_bytes,slots);
  }
  using PointToPointEdges = std::vector<std::tuple<int,int,int,size_t,at::ScalarType>>;
  bool can_prepare_point_to_point_edges(const PointToPointEdges& descriptions) const {
    for (const auto& [source,destination,tag,bytes,type]:descriptions) {
      if (source<0 || source>=getSize() || destination<0 || destination>=getSize() ||
          source==destination || tag<0)
        throw std::invalid_argument("invalid prepared point-to-point endpoint");
      if (context_->locations[source].host!=context_->locations[destination].host &&
          (!context_->remote || tag>context_->remote->tag_upper_bound()))
        return false;
    }
    return true;
  }
  void prepare_point_to_point_edges(const PointToPointEdges& descriptions,bool graph_payloads) {
    std::scoped_lock lock(plans_mutex_,mpi_point_to_point_mutex_);
    std::vector<vc::PointToPointEdge> edges;
    decltype(remote_user_edges_) remote;
    std::vector<UserEndpoint> endpoints;
    const auto agree_preparation=[&](const std::exception_ptr& failure,const char* peer_error) {
      const bool accepted=!context_->mixed() ||
          group_preparation_consensus(*context_,*queue_,queue_->preparation_consensus(!failure));
      if (failure) std::rethrow_exception(failure);
      TORCH_CHECK(accepted,peer_error);
    };
    std::exception_ptr validation_error;
    try {
      TORCH_CHECK(can_prepare_point_to_point_edges(descriptions),
                  "prepared point-to-point peer is outside the provider capabilities");
      std::erase_if(remote_graph_endpoints_,[](const auto& endpoint) {return endpoint.expired();});
      for (const auto& binding:remote_graph_endpoints_)
        if (auto endpoint=binding.lock()) {
          std::lock_guard access(endpoint->mutex);
          TORCH_CHECK(endpoint->lease==RemotePointToPoint::Lease::idle,
                      "cannot replace prepared point-to-point ranges while they are active");
        }
      edges.reserve(descriptions.size());
      for (const auto& [source,destination,tag,bytes,type]:descriptions) {
        if (context_->locations[source].host==context_->locations[destination].host) {
          if (const auto local=context_->local_peer(source); local>=0)
            edges.push_back({local,context_->local_peer(destination),tag,bytes,static_cast<uint64_t>(type)+1});
        } else if (source==getRank() || destination==getRank()) {
          TORCH_CHECK(remote.try_emplace(std::tuple(source,destination,tag),bytes,type).second,
                      "duplicate prepared MPI point-to-point endpoint");
          const auto sending=source==getRank();
          const auto peer=sending ? destination : source;
          endpoints.push_back({peer,tag,bytes,static_cast<uint64_t>(type)+1,sending});
        }
      }
    } catch (...) {
      validation_error=std::current_exception();
    }
    agree_preparation(validation_error,"a peer rejected point-to-point preparation");
    if (context_->mixed()) {
      // A previous dynamic message must leave this private matching stream
      // before both peers change the edge to its prepared representation.
      context_->remote->drain();
      struct TagLease {
        DistributedContext& context;
        int tag=context.reserve_tag();
        ~TagLease() {context.release_tag(tag);}
      } lease{*context_};
      const bool matches=context_->remote->agree_user_endpoints(endpoints,lease.tag,graph_payloads);
      const bool local=queue_->preparation_consensus(matches);
      TORCH_CHECK(group_preparation_consensus(*context_,*queue_,local),
                  "MPI point-to-point endpoint agreement failed");
    }
    std::exception_ptr local_error;
    try {
      communicator_->prepare_point_to_point_edges(edges,graph_payloads);
    } catch (...) {
      local_error=std::current_exception();
    }
    agree_preparation(local_error,"point-to-point preparation failed on another host");
    if (remote_user_edges_!=remote || remote_graph_enabled_!=graph_payloads) {
      remote_user_edges_=std::move(remote);
      remote_graph_enabled_=graph_payloads;
      context_->point_to_point_generation.fetch_add(1,std::memory_order_release);
    }
  }
  std::pair<int64_t,at::Tensor> bind_point_to_point_graph(
      int peer,int tag,bool sending,const std::vector<int64_t>& shape,at::ScalarType type) {
    TORCH_CHECK(std::all_of(shape.begin(),shape.end(),[](int64_t size){return size>0;}),
                "point-to-point graph requires positive payload dimensions");
    const auto bytes=at::detail::computeStorageNbytesContiguous(shape,c10::elementSize(type));
    std::lock_guard lock(plans_mutex_);
    TORCH_CHECK(peer>=0 && peer<getSize() && peer!=getRank(),"invalid graph endpoint");
    const auto local=context_->local_peer(peer);
    vc::Communicator::PointToPointBinding binding;
    std::shared_ptr<RemotePointToPoint> remote;
    if (local>=0) {
      binding=communicator_->bind_point_to_point(local,tag,sending,bytes,static_cast<uint64_t>(type)+1);
    } else {
      const auto key=sending ? std::tuple(getRank(),peer,tag) : std::tuple(peer,getRank(),tag);
      const auto found=remote_user_edges_.find(key);
      TORCH_CHECK(remote_graph_enabled_ && found!=remote_user_edges_.end() &&
                  found->second==std::pair(bytes,type),
                  "MPI point-to-point graph layout must be prepared before binding");
      remote=std::make_shared<RemotePointToPoint>();
      remote->owner=context_;
      remote->buffer=at::empty(shape,at::TensorOptions().dtype(type).device(at::kCPU));
      remote->generation=context_->point_to_point_generation.load(std::memory_order_acquire);
      binding={remote->buffer.mutable_data_ptr(),remote->generation};
      remote_graph_endpoints_.push_back(remote);
    }
    auto endpoint=std::make_shared<PreparedPointToPoint>(
        PreparedPointToPoint{communicator_,binding,next_id.fetch_add(1),local>=0 ? local : peer,
                             tag,sending,std::move(remote)});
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
  bool provision_capacity(bool allow_growth) {
    std::lock_guard lock(plans_mutex_);
    return !group_preparation_consensus(*context_,*queue_,!queue_->provision_capacity(allow_growth));
  }
  bool preparation_consensus(bool success) {
    return graph_preparation_consensus(0,success);
  }
  bool graph_preparation_consensus(uint64_t signature,bool success) {
    std::lock_guard lock(plans_mutex_);
    return group_preparation_consensus(*context_,*queue_,queue_->preparation_consensus(success,signature),signature);
  }
  void abort(){communicator_->abort();for(auto& p:exchanges_)p->buffer->abort();}
};

void register_backend(py::module_& m) {
  m.def("_native_team_affinity",&native_team_affinity,py::call_guard<py::gil_scoped_release>());
  py::class_<RemoteTransport,std::shared_ptr<RemoteTransport>>(m,"RemoteTransport");
  py::class_<vc::ProgressExecutor,std::shared_ptr<vc::ProgressExecutor>>(m,"ProgressExecutor")
    .def(py::init([](int cpu) {
      return std::make_shared<vc::ProgressExecutor>(vc::ProgressExecutor::Options{.cpu=cpu});
    }),py::arg("cpu"))
    .def_property_readonly("dedicated",&vc::ProgressExecutor::dedicated)
    .def("replay_hooks",[](vc::ProgressExecutor& progress,bool spin) {
      using Hooks = std::array<int64_t,4>;
      const auto context = reinterpret_cast<int64_t>(&progress);
      if (!progress.dedicated()) {
        const auto poll = +[](void* owner) {
          static_cast<vc::ProgressExecutor*>(owner)->poll_between_kernels();
        };
        return Hooks{context,reinterpret_cast<int64_t>(poll),0,0};
      }
      if (!spin) return Hooks{};
      const auto begin = +[](void* owner) noexcept {
        static_cast<vc::ProgressExecutor*>(owner)->enter_replay();
      };
      const auto end = +[](void* owner) noexcept {
        static_cast<vc::ProgressExecutor*>(owner)->leave_replay();
      };
      return Hooks{context,0,reinterpret_cast<int64_t>(begin),reinterpret_cast<int64_t>(end)};
    })
    .def("pause_after_drain",&vc::ProgressExecutor::pause_after_drain,py::call_guard<py::gil_scoped_release>())
    .def("resume",&vc::ProgressExecutor::resume,py::call_guard<py::gil_scoped_release>());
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
        const RankLocations& locations, const TransferResources& resources,
        const TransferPaths& paths, double minimum_gain, size_t minimum_domain_traffic_bytes,
        std::shared_ptr<RemoteTransport> remote,std::vector<std::string> payload_fallbacks) {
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
      auto cost=std::make_shared<TransferCostModel>(
          read_transfer_cost(resources,paths,locations.size(),minimum_gain,minimum_domain_traffic_bytes));
      auto topology=read_rank_locations(locations);
      py::gil_scoped_release release;
      return c10::make_intrusive<Backend>(std::move(store),rank,size,timeout,threads,executor,
          std::move(runtime),std::move(pool),std::move(groups),initial,threshold,chunk,relay,
          std::move(levels),std::move(modes),row_owned,early_snapshot,sdma_min_bytes,sdma_min_strided_run_bytes,
          std::move(progress),
          sdma_cross_engine_only,std::move(sdma_numa_nodes),std::move(all_to_all),
          small_copy ? std::optional{vc::SmallCopyChunks{small_copy->first, small_copy->second}} : std::nullopt,
          std::move(topology),std::move(cost),std::move(remote),std::move(payload_fallbacks));
    }),py::arg("store"),py::arg("rank"),py::arg("size"),py::arg("timeout"),
        py::arg("threads"),py::arg("executor"),py::arg("capsule"),py::arg("pool"),py::arg("groups"),
        py::arg("initial"),py::arg("threshold"),py::arg("chunk"),py::arg("relay"),py::arg("levels"),
        py::arg("modes"),py::arg("row_owned"),py::arg("early_snapshot"),
        py::arg("sdma_min_bytes")=py::none(),py::arg("sdma_min_strided_run_bytes")=py::none(),
        py::arg("progress")=nullptr,py::arg("sdma_cross_engine_only")=true,
        py::arg("sdma_numa_nodes")=std::vector<unsigned>{},py::arg("all_to_all")=py::none(),
        py::arg("small_copy")=py::none(),
        py::arg("locations")=RankLocations{},py::arg("resources")=TransferResources{},
        py::arg("paths")=TransferPaths{},py::arg("minimum_gain")=0.05,
         py::arg("minimum_domain_traffic_bytes")=0,py::arg("remote_transport")=nullptr,
         py::arg("payload_fallback_pools")=std::vector<std::string>{})
    .def_property_readonly("is_local",&Backend::is_local)
    .def("route_receipt",&Backend::route_receipt)
    .def("can_prepare_point_to_point_edges",&Backend::can_prepare_point_to_point_edges)
    .def("prepare",[](Backend& b,const std::string& kind,const std::vector<at::Tensor>& out,const std::vector<at::Tensor>& in,
        std::vector<int64_t> os,std::vector<int64_t> is,int root,std::vector<int> receivers,bool graph_backing){
      return b.prepare(kind,out,in,std::move(os),std::move(is),root,{},false,std::move(receivers),0,graph_backing)->id;
    },py::arg("kind"),py::arg("outputs"),py::arg("inputs"),py::arg("output_splits"),py::arg("input_splits"),
      py::arg("root"),py::arg("gather_receivers")=std::vector<int>{},py::arg("graph_backing")=false)
    .def("gatherv",[](Backend& b,at::Tensor out,at::Tensor in,std::vector<int64_t> counts){return b.submit("all_gatherv",{out},{in},std::move(counts));},py::call_guard<py::gil_scoped_release>())
    .def("gatherv_to",[](Backend& b,const std::vector<at::Tensor>& out,at::Tensor in,
        std::vector<int64_t> counts,std::vector<int> receivers){
      return b.submit("all_gather",out,{in},std::move(counts),{},0,std::move(receivers));
    },py::call_guard<py::gil_scoped_release>())
    .def("gatherv_to",[](Backend& b,at::Tensor out,at::Tensor in,
        std::vector<int64_t> counts,std::vector<int> receivers){
      if(!out.numel() && !std::binary_search(receivers.begin(),receivers.end(),b.getRank()))
        return b.submit("all_gatherv",{},{in},std::move(counts),{},0,std::move(receivers));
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
    .def("graph_preparation_consensus",&Backend::graph_preparation_consensus,py::call_guard<py::gil_scoped_release>())
    .def("prepare_routed",[](Backend& b,const std::string& k,const std::vector<at::Tensor>& o,
        const std::vector<at::Tensor>& i,std::vector<int> modes,bool graph_backing){
      return b.prepare(k,o,i,{},{},0,std::move(modes),false,{},0,graph_backing)->id;
    },py::arg("kind"),py::arg("outputs"),py::arg("inputs"),py::arg("modes"),py::arg("graph_backing")=false)
    .def("plan_key",[](Backend& b,const std::string& k,const std::vector<at::Tensor>& o,const std::vector<at::Tensor>& i){return b.plan_key(k,o,i);})
    .def("set_native_stage_cost",&Backend::set_native_stage_cost)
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
    .def("prepare_consumer",&Backend::prepare_consumer,py::arg("source"),py::arg("output"),
         py::arg("name"),py::arg("specs"),py::arg("read_passes")=0,py::arg("graph_backing")=false)
    .def("statistics",&Backend::statistics)
    .def("shutdown",&Backend::shutdown,py::call_guard<py::gil_scoped_release>())
    .def("abort",&Backend::abort)
    .def("seal",&Backend::seal);
}

} // namespace torch_bridge
} // namespace vecops::comm
