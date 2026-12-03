// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#include "Work.h"
#include "ReductionPlan.h"

#include "vecops/comm/Copy.h"
#include "vecops/comm/LocalTransfer.h"
#include "vecops/ops/ByteLayout.h"
#include "vecops/ops/OrderedSum.h"
#include "vecops/ops/OrderedSumAbi.h"
#include "vecops/platform/Isolation.h"
#include "vecops/runtime/KernelPlanAbi.h"

#include <ATen/ops/from_blob.h>
#include <algorithm>
#include <array>
#include <bit>
#include <type_traits>
#include <cstdio>
#include <dlfcn.h>
#include <pybind11/stl.h>
#include <thread>

namespace vecops::comm::torch_bridge {
namespace {

using Clock=std::chrono::steady_clock;
constexpr size_t no_slot=SIZE_MAX;

bool caller_transport(const DistributedContext& context) noexcept {
  return context.progress && !context.progress->dedicated() && context.progress->on_owner();
}

bool qualified_workspace(const DistributedContext& context,const ChunkedReductionRoute& route,
                         size_t element_bytes,const std::byte* workspace) {
  const auto row_bytes=route.chunk_elements*element_bytes;
  for (const auto& tile:route.chunks) {
    for (const auto& peer:tile.peers) {
      const auto direction=peer.send ? PayloadDirection::send : PayloadDirection::receive;
      for (size_t replica=0;replica<2;++replica) {
        const auto* address=workspace+(replica*route.hosts+peer.row)*row_bytes;
        if (!context.remote->graph_payload_qualified(
                {peer.peer,tile.elements*element_bytes,direction,PayloadBacking::compute_staging,address}))
          return false;
      }
    }
  }
  return true;
}

bool qualified_transport(const DistributedContext& context,const ReductionPlan& plan) noexcept {
  if (!context.mixed()) return true;
  return context.progress->dedicated() ? plan.owner_payload_qualified() : caller_transport(context);
}

bool agree(DistributedContext& context,Queue& queue,bool local) {
  return group_preparation_consensus(context,queue,queue.preparation_consensus(local));
}

struct Artifact {
  std::shared_ptr<void> owner;
  void* symbol;
};

struct FoldGrid {
  std::byte* output;
  const void* const* rows;
  size_t ranks, offset, elements;
  bool host_partials=false;
};

template<ReductionOperation Operation,class T>
T integer_combine(T a,T b) noexcept {
  if constexpr (Operation==ReductionOperation::minimum) return std::min(a,b);
  if constexpr (Operation==ReductionOperation::maximum) return std::max(a,b);
  // Use at least an unsigned int for arithmetic so narrow types cannot
  // promote a product into signed int overflow. Keep the low dtype bits.
  using Bits=std::make_unsigned_t<T>;
  using Word=std::conditional_t<(sizeof(Bits)<sizeof(unsigned)),unsigned,Bits>;
  const auto x=static_cast<Word>(static_cast<Bits>(a));
  const auto y=static_cast<Word>(static_cast<Bits>(b));
  if constexpr (Operation==ReductionOperation::sum) return std::bit_cast<T>(static_cast<Bits>(x+y));
  else return std::bit_cast<T>(static_cast<Bits>(x*y));
}

template<class T,ReductionOperation Operation>
void fold_integers(const FoldGrid& fold,size_t first,size_t last) noexcept {
  auto* output=reinterpret_cast<T*>(fold.output)+first;
  constexpr size_t tile_elements=2048;
  for (size_t start=first;start<last;) {
    const auto length=std::min(tile_elements,last-start);
    const auto row=[&](size_t rank) {
      return static_cast<const T*>(fold.rows[rank])+fold.offset+start;
    };
    auto* target=output+(start-first);
    const auto* initial=row(0);
    const auto* next=fold.ranks>1 ? row(1) : initial;
    if (fold.ranks==1) {
      ops::copy_bytes(target,initial,length*sizeof(T));
    } else {
      for (size_t item=0;item<length;++item)
        target[item]=integer_combine<Operation>(initial[item],next[item]);
    }
    for (size_t peer=2;peer<fold.ranks;++peer) {
      const auto* input=row(peer);
      for (size_t item=0;item<length;++item)
        target[item]=integer_combine<Operation>(target[item],input[item]);
    }
    start+=length;
  }
}

struct ChunkSlot {
  enum class State { free, posting, waiting };
  State state=State::free;
  size_t chunk=0, posted=0;
  std::vector<const void*> partials;
  std::vector<std::shared_ptr<RemoteRequest>> requests;

  explicit ChunkSlot(size_t hosts=0) : partials(hosts) {}
};

struct HostFold {
  const ChunkedReductionRoute route;
  std::array<ChunkSlot,2> pipeline;
  std::vector<size_t> owned, publications;
  std::vector<bool> placed;
  const size_t row_bytes, slot_bytes, partial_bytes, snapshot_bytes;
  const size_t workspace_bytes;
  std::byte* workspace=nullptr;
  std::shared_ptr<void> workspace_owner;
  size_t next=0;
  bool readers_done=false;
  int tag=-1;

  HostFold(ChunkedReductionRoute value,size_t rank,size_t local_members,size_t input_bytes,
           size_t element_bytes,bool staged_output)
      :route(std::move(value)),pipeline{ChunkSlot(route.hosts),ChunkSlot(route.hosts)},
       publications(route.chunks.size(),no_slot),placed(route.chunks.size()),
       row_bytes(route.chunk_elements*element_bytes),slot_bytes(route.hosts*row_bytes),
       partial_bytes(route.hosts>1 ? pipeline.size()*slot_bytes : 0),
       snapshot_bytes(local_members==1 ? input_bytes : 0),
       workspace_bytes(partial_bytes+snapshot_bytes+(staged_output ? input_bytes : 0)) {
    for (size_t i=0;i<route.chunks.size();++i) {
      if (route.chunks[i].local_owner!=rank) continue;
      owned.push_back(i);
      for (auto& slot:pipeline) slot.requests.reserve(route.chunks[i].peers.size());
    }
  }

  void reset() {
    next=0;
    readers_done=false;
    std::fill(placed.begin(),placed.end(),false);
    for (auto& slot:pipeline) {
      slot.state=ChunkSlot::State::free;
      slot.requests.clear();
    }
  }

  std::byte* row(size_t slot,size_t host) const noexcept {
    return workspace+slot*slot_bytes+host*row_bytes;
  }

  std::byte* snapshot() const noexcept { return workspace+partial_bytes; }
  std::byte* packed_output() const noexcept { return snapshot()+snapshot_bytes; }
};

Artifact retain_artifact(uint64_t address,const char* name) {
  auto* symbol=reinterpret_cast<void*>(address);
  Dl_info library{};
  TORCH_CHECK(symbol && dladdr(symbol,&library) && library.dli_fname,
              "resident reduction requires a loaded kernel artifact");
  auto owner=std::shared_ptr<void>(dlopen(library.dli_fname,RTLD_NOW|RTLD_NOLOAD),
      [](void* handle){if(handle)dlclose(handle);});
  TORCH_CHECK(owner && dlsym(owner.get(),name)==symbol,"resident reduction kernel ABI mismatch");
  return {std::move(owner),symbol};
}

struct ResidentReduction {
  enum class Phase {
    publish, publication_grid, fold, fold_grid, materialize, output_grid,
    host_exchange, local_partial_grid, host_partial_grid, output_chunks_grid, retire, export_grid
  };
  std::atomic<uint32_t> references{1};
  const Layout input_layout,output_layout;
  std::weak_ptr<Queue> queue;
  std::shared_ptr<DistributedContext> context;
  std::shared_ptr<LocalTransferSchedule> transfers;
  std::shared_ptr<std::mutex> transfer_gate;
  const Artifact copy, sum;
  const detail::CopyBackend& native_copy;
  const VecopsThreadPoolV1* pool;
  const at::ScalarType dtype;
  const uint32_t dtype_code;
  const ReductionOperation operation;
  const size_t element_bytes;
  const bool fp32_sum,input_dense,output_dense;
  const size_t bytes, rank, peers, chunk, line;
  const std::chrono::milliseconds timeout;
  const std::vector<size_t> boundaries;
  const uint32_t publication_tasks;
  std::vector<size_t> input_slots, result_slots;
  const std::vector<int64_t> dense_strides;
  std::vector<const void*> rows, results;
  size_t input_publication=no_slot, result_publication=no_slot;
  std::unique_ptr<HostFold> host_fold;
  void* partial_fold=nullptr;
  void* strided_copy=nullptr;

  std::mutex gate;
  std::unique_lock<std::mutex> transfer_lease;
  const std::byte* source=nullptr;
  std::byte* destination=nullptr;
  std::byte* result=nullptr;
  FoldGrid fold{};
  std::vector<VecopsByteCopyRangeV1> output_copies;
  std::vector<size_t> copy_completions;
  size_t fold_slot=0;
  uint64_t generation=0;
  uint64_t materialized_bytes=0;
  bool active=false;
  bool owns_tag=false;
  Clock::time_point deadline;
  Phase phase=Phase::publish;
  VecopsExecutionContext execution{};
  VecopsPreparedGraphActionV1 action{};
  VecopsPreparedKernelV1 abi{};

  ResidentReduction(const Prepared& prepared,std::shared_ptr<Queue> queue,
      std::shared_ptr<DistributedContext> context,size_t bytes,uint32_t workers,Artifact copy,Artifact sum,
      std::optional<ChunkedReductionRoute> route,std::vector<int64_t> packed,
      bool input_dense,bool output_dense,uint32_t dtype_code,std::vector<size_t> boundaries,
      const ResidentReduction* transport=nullptr)
      :input_layout(prepared.input_metadata.front()),output_layout(prepared.output_metadata.front()),
       queue(queue),context(std::move(context)),copy(std::move(copy)),sum(std::move(sum)),
       native_copy(detail::copy_backend()),pool(queue->executor),dtype(prepared.input_types.front()),dtype_code(dtype_code),
       operation(route ? route->operation : ReductionOperation::sum),element_bytes(c10::elementSize(dtype)),
       fp32_sum(dtype==at::kFloat && operation==ReductionOperation::sum),
       input_dense(input_dense),output_dense(output_dense),bytes(bytes),rank(queue->communicator->rank()),
       peers(queue->communicator->size()),chunk(this->context->chunk_bytes),
       line(platform::isolation().line_bytes),timeout(this->context->timeout),
       boundaries(std::move(boundaries)),
       publication_tasks(this->boundaries.empty() ? UINT32_MAX : prepared.specification.sum_publication_tasks),
       input_slots(peers,no_slot),result_slots(peers,no_slot),dense_strides(std::move(packed)),
       rows(peers),results(this->boundaries.empty() ? 0 : peers) {
    TORCH_CHECK(chunk && line && (this->boundaries.empty() ||
                (this->boundaries.size()==peers+1 && this->boundaries.front()==0 &&
                 this->boundaries.back()==bytes)),
                "invalid resident reduction geometry");
    if (route) {
      TORCH_CHECK(route->chunk_elements && route->hosts && route->local_host<route->hosts &&
                  bytes<=SIZE_MAX/2 && route->hosts <= (SIZE_MAX-2*bytes)/(2*element_bytes)/route->chunk_elements,
                  "resident reduction workspace size overflow");
      if (fp32_sum && route->hosts>1 && this->sum.owner) {
        partial_fold=dlsym(this->sum.owner.get(),"vecops_graph_fold_float32_partials_lane_v1");
        TORCH_CHECK(partial_fold,"resident reduction artifact cannot fold host partials");
      }
      host_fold=std::make_unique<HostFold>(std::move(*route),rank,peers,bytes,element_bytes,!output_dense);
    }
    if ((!input_dense || !output_dense) && this->copy.owner)
      strided_copy=dlsym(this->copy.owner.get(),"vecops_graph_byte_layout_copy_lane_v1");
    TORCH_CHECK(!this->copy.owner || (input_dense && output_dense) || strided_copy,
                "resident reduction artifact cannot copy strided bindings");
    if (transport) {
      transfers=transport->transfers;
      transfer_gate=transport->transfer_gate;
      input_slots=transport->input_slots;
      result_slots=transport->result_slots;
      input_publication=transport->input_publication;
      result_publication=transport->result_publication;
      if (host_fold) host_fold->publications=transport->host_fold->publications;
    } else {
      transfer_gate=std::make_shared<std::mutex>();
      bind_transfers(*queue->communicator);
    }
    const auto copies=host_fold ? host_fold->route.chunks.size() : results.size();
    output_copies.reserve(copies);
    copy_completions.reserve(copies);

    execution.struct_size=sizeof(execution);
    execution.thread_pool=pool;
    execution.requested_threads=workers;
    action={sizeof(action),1,&step,VECOPS_GRAPH_ACTION_CAN_RUN_GRID};
    abi.struct_size=sizeof(abi);
    abi.abi_major=1;
    abi.context=this;
    abi.workers=workers;
    abi.grids=1;
    abi.thread_pool=pool;
    abi.execution_context=&execution;
    abi.graph_action=&action;
    abi.retain=[](void* c){static_cast<ResidentReduction*>(c)->references.fetch_add(1,std::memory_order_relaxed);};
    abi.destroy=[](void* c) {
      auto* owner=static_cast<ResidentReduction*>(c);
      if (owner->references.fetch_sub(1,std::memory_order_acq_rel)==1) delete owner;
    };
    abi.bind=&bind<true>;
    abi.bind_prevalidated=&bind<false>;
    abi.enter=[](void* c,VecopsError* error) {
      return guard(error,[&] {
        auto& reduction=*static_cast<ResidentReduction*>(c);
        drain_queue(reduction.queue);
        reduction.enter(-1);
      });
    };
    abi.run_lane=[](void* c,const VecopsTeamContextV1* team,VecopsError* error) {
      return static_cast<ResidentReduction*>(c)->run_lane(*team,error);
    };
    abi.leave=[](void* c,uint32_t) {static_cast<ResidentReduction*>(c)->leave();};
  }

  void bind_transfers(Communicator& communicator) {
    if (peers==1) return;
    std::vector<LocalTransfer> descriptors;
    const auto append=[&](size_t source,size_t target,size_t publication,size_t size) {
      const auto slot=descriptors.size();
      descriptors.push_back({static_cast<int>(source),static_cast<int>(target),publication,size});
      if (source==rank) {
        auto& own=publication ? result_publication : input_publication;
        if (own==no_slot) own=slot;
      } else if (target==rank) {
        auto& slots=publication ? result_slots : input_slots;
        slots[source]=slot;
      }
    };
    for (size_t source=0;source<peers;++source) {
      for (size_t target=0;target<peers;++target) {
        if (source==target) continue;
        append(source,target,0,bytes);
        if (!boundaries.empty())
          append(source,target,1,boundaries[source+1]-boundaries[source]);
      }
    }
    if (host_fold) {
      const auto& chunks=host_fold->route.chunks;
      for (size_t chunk_id=0;chunk_id<chunks.size();++chunk_id) {
        const auto& tile=chunks[chunk_id];
        for (size_t peer=0;peer<peers;++peer) {
          if (peer==tile.local_owner) continue;
          const auto slot=descriptors.size();
          descriptors.push_back({static_cast<int>(tile.local_owner),static_cast<int>(peer),
                                 chunk_id+1,tile.elements*element_bytes});
          auto& place=host_fold->publications[chunk_id];
          if (peer==rank || (tile.local_owner==rank && place==no_slot)) place=slot;
        }
      }
    }
    transfers=communicator.prepare_local_transfers(descriptors);
  }

  static int32_t fail(VecopsError* error,const char* message) noexcept {
    if (error && error->struct_size>=sizeof(VecopsError)) {
      error->code=VECOPS_STATUS_EXECUTION_ERROR;
      error->message_required=std::char_traits<char>::length(message)+1;
      if (error->message && error->message_capacity)
        std::snprintf(error->message,error->message_capacity,"%s",message);
    }
    return VECOPS_STATUS_EXECUTION_ERROR;
  }

  template<class Body>
  static int32_t guard(VecopsError* error,Body body) noexcept {
    try {
      body();
      return VECOPS_STATUS_OK;
    } catch (const std::exception& failure) {
      return fail(error,failure.what());
    } catch (...) {
      return fail(error,"unknown resident reduction error");
    }
  }

  template<bool Checked>
  static int32_t bind(void* c,const VecopsCall* call,VecopsError* error) noexcept {
    return guard(error,[&] {
      auto& self=*static_cast<ResidentReduction*>(c);
      TORCH_CHECK(call && call->num_values==2,"resident sum needs one input and one output");
      std::array<std::byte*,2> data{};
      for (size_t i=0;i<data.size();++i) {
        const auto& value=call->values[i];
        TORCH_CHECK(value.kind==VECOPS_VALUE_TENSOR,"resident sum needs tensor operands");
        const auto& tensor=value.value.tensor;
        TORCH_CHECK(tensor.data &&
                    (reinterpret_cast<uintptr_t>(tensor.data)+tensor.byte_offset)%self.element_bytes==0,
                    "resident reduction tensor storage is misaligned");
        if constexpr(Checked) {
          const auto& layout=i ? self.input_layout : self.output_layout;
          TORCH_CHECK(tensor.device_type==VECOPS_DEVICE_CPU && tensor.dtype==self.dtype_code &&
                      tensor.rank==layout.sizes.size(),"resident sum tensor type changed");
          for (size_t d=0;d<tensor.rank;++d)
            TORCH_CHECK(tensor.sizes[d]==layout.sizes[d] && tensor.strides[d]==layout.strides[d],
                        "resident sum layout changed");
        }
        data[i]=static_cast<std::byte*>(tensor.data)+tensor.byte_offset;
      }
      self.destination=data[0];
      self.source=data[1];
    });
  }

  void enter(int reserved_tag) {
    std::unique_lock lock(gate,std::try_to_lock);
    TORCH_CHECK(lock.owns_lock(),"overlapping resident reduction replay");
    TORCH_CHECK(!context->closed.load(std::memory_order_acquire),
                "cannot run a reduction on a closed group");
    TORCH_CHECK(destination && source,"resident reduction operands were not bound");
    phase=Phase::publish;
    std::fill(rows.begin(),rows.end(),nullptr);
    std::fill(results.begin(),results.end(),nullptr);
    output_copies.clear();
    copy_completions.clear();
    materialized_bytes=0;
    if (host_fold) {
      TORCH_CHECK((!host_fold->workspace_bytes || host_fold->workspace) &&
                  (!context->mixed() || context->progress->dedicated() || caller_transport(*context)),
                  "resident reduction needs its bound workspace");
      host_fold->reset();
      if (context->mixed()) {
        owns_tag=reserved_tag<0;
        host_fold->tag=owns_tag ? context->reserve_tag() : reserved_tag;
      }
    }
    result=output_dense ? destination : host_fold->packed_output();
    active=true;
    deadline=Clock::now()+timeout;
    lock.release();
  }

  void leave() noexcept {
    if (active) {
      // A peer may already be reading this generation. Preserve its backing
      // through group shutdown even if the local graph cancelled a grid.
      context->local->abort();
      if (context->mixed()) context->remote->abort();
      generation=0;
      active=false;
    }
    transfer_lease={};
    gate.unlock();
  }

  bool borrow(const std::vector<size_t>& slots,std::vector<const void*>& pointers) {
    bool ready=true;
    for (size_t peer=0;peer<peers;++peer) {
      if (peer!=rank && !pointers[peer])
        pointers[peer]=transfers->borrow(slots[peer],generation);
      ready &= pointers[peer]!=nullptr;
    }
    return ready;
  }

  void acknowledge(const std::vector<size_t>& slots) {
    for (size_t peer=0;peer<peers;++peer)
      if (peer!=rank) transfers->acknowledge(slots[peer],generation);
  }

  static int32_t step(void* c,uint32_t* result,VecopsError* error) noexcept {
    return guard(error,[&]{*result=static_cast<ResidentReduction*>(c)->advance();});
  }

  std::byte* chunk_target(size_t index) {
    const auto& host=*host_fold;
    const auto& tile=host.route.chunks[index];
    return transfers ? static_cast<std::byte*>(transfers->receive_target(host.publications[index],generation))
                     : result+tile.element_offset*element_bytes;
  }

  uint32_t advance_hosts() {
    auto& host=*host_fold;
    using SlotState=ChunkSlot::State;
    if (context->mixed() && caller_transport(*context)) context->progress->progress_once();
    for (auto& slot:host.pipeline) {
      if (slot.state!=SlotState::posting) continue;
      const auto& tile=host.route.chunks[slot.chunk];
      while (slot.posted<tile.peers.size()) {
        const auto& peer=tile.peers[slot.posted];
        auto* row=const_cast<void*>(slot.partials[peer.row]);
        const RemoteTransfer transfer{peer.peer,host.tag,tile.elements*element_bytes,
            peer.send ? row : nullptr,peer.send ? nullptr : row,PayloadBacking::compute_staging};
        auto receipt=context->remote->try_start(transfer);
        if (!receipt) return VECOPS_GRAPH_ACTION_PENDING;
        slot.requests.push_back(std::move(receipt));
        ++slot.posted;
      }
      slot.state=SlotState::waiting;
    }
    for (size_t index=0;index<host.pipeline.size();++index) {
      auto& slot=host.pipeline[index];
      if (slot.state!=SlotState::waiting ||
          !std::all_of(slot.requests.begin(),slot.requests.end(),[](const auto& receipt){return receipt->ready();}))
        continue;
      const auto& tile=host.route.chunks[slot.chunk];
      auto* output=chunk_target(slot.chunk);
      if (!output) continue;
      fold={output,slot.partials.data(),host.route.hosts,0,tile.elements,true};
      fold_slot=index;
      phase=Phase::host_partial_grid;
      return VECOPS_GRAPH_ACTION_GRID;
    }
    if (host.next<host.owned.size()) {
      for (size_t index=0;index<host.pipeline.size();++index) {
        auto& slot=host.pipeline[index];
        if (slot.state!=SlotState::free) continue;
        slot.chunk=host.owned[host.next];
        slot.posted=0;
        const auto& tile=host.route.chunks[slot.chunk];
        if (!context->mixed()) {
          auto* output=chunk_target(slot.chunk);
          if (!output) return VECOPS_GRAPH_ACTION_PENDING;
          ++host.next;
          fold={output,rows.data(),peers,tile.element_offset,tile.elements};
          fold_slot=index;
          phase=Phase::host_partial_grid;
          return VECOPS_GRAPH_ACTION_GRID;
        }
        ++host.next;
        for (size_t row=0;row<host.route.hosts;++row) slot.partials[row]=host.row(index,row);
        fold={host.row(index,host.route.local_host),rows.data(),peers,tile.element_offset,tile.elements};
        fold_slot=index;
        phase=Phase::local_partial_grid;
        return VECOPS_GRAPH_ACTION_GRID;
      }
    } else if (!host.readers_done) {
      if (transfers) acknowledge(input_slots);
      host.readers_done=true;
    }
    for (size_t index=0;transfers && index<host.route.chunks.size();++index) {
      if (host.placed[index]) continue;
      const auto& tile=host.route.chunks[index];
      // An owner places its own stripe in the host-fold grid; only other
      // readers use this materialization stage.
      if (tile.local_owner==rank) continue;
      if (const auto* data=transfers->borrow(host.publications[index],generation)) {
        output_copies.push_back({result+tile.element_offset*element_bytes,data,tile.elements*element_bytes});
        copy_completions.push_back(index);
      }
    }
    if (!output_copies.empty()) {
      phase=Phase::output_chunks_grid;
      return VECOPS_GRAPH_ACTION_GRID;
    }
    if (!std::all_of(host.placed.begin(),host.placed.end(),[](bool placed){return placed;}))
      return VECOPS_GRAPH_ACTION_PENDING;
    phase=Phase::retire;
    return VECOPS_GRAPH_ACTION_PENDING;
  }

  uint32_t advance() {
    TORCH_CHECK(active && Clock::now()<=deadline,"resident reduction timed out");
    if (transfers && !generation && phase==Phase::publish) {
      transfer_lease=std::unique_lock(*transfer_gate,std::try_to_lock);
      if (!transfer_lease.owns_lock()) return VECOPS_GRAPH_ACTION_PENDING;
      generation=transfers->begin();
    }
    using TransferStep=LocalTransferSchedule::Step;
    // Each loop advances the local control state. A pending peer or a data
    // grid always returns to the replay scheduler.
    for (;;) {
      switch (phase) {
      case Phase::publish: {
        auto* target=transfers ? transfers->receive_target(input_publication,generation) : host_fold->snapshot();
        if (!target) return VECOPS_GRAPH_ACTION_PENDING;
        rows[rank]=target;
        phase=Phase::publication_grid;
        return VECOPS_GRAPH_ACTION_GRID;
      }
      case Phase::publication_grid:
        TORCH_CHECK(!transfers ||
                    transfers->publish(input_publication,generation,rows[rank],nullptr)==TransferStep::ready,
                    "resident reduction input snapshot could not publish");
        materialized_bytes+=bytes;
        phase=Phase::fold;
        break;
      case Phase::fold:
        if (transfers && !borrow(input_slots,rows)) return VECOPS_GRAPH_ACTION_PENDING;
        if (host_fold) {
          phase=Phase::host_exchange;
          break;
        }
        if (boundaries.empty()) {
          fold={result,rows.data(),peers,0,bytes/element_bytes};
        } else {
          auto* output=static_cast<std::byte*>(transfers->receive_target(result_publication,generation));
          if (!output) return VECOPS_GRAPH_ACTION_PENDING;
          fold={output,rows.data(),peers,boundaries[rank]/element_bytes,
                (boundaries[rank+1]-boundaries[rank])/element_bytes};
        }
        phase=Phase::fold_grid;
        return VECOPS_GRAPH_ACTION_GRID;
      case Phase::fold_grid:
        acknowledge(input_slots);
        if (boundaries.empty()) {
          phase=Phase::retire;
        } else {
          TORCH_CHECK(transfers->publish(result_publication,generation,fold.output,nullptr)==TransferStep::ready,
                      "resident reduction shard could not publish");
          results[rank]=fold.output;
          phase=Phase::materialize;
        }
        break;
      case Phase::materialize:
        if (!borrow(result_slots,results)) return VECOPS_GRAPH_ACTION_PENDING;
        for (size_t peer=0;peer<peers;++peer)
          output_copies.push_back({result+boundaries[peer],
                                  results[peer],boundaries[peer+1]-boundaries[peer]});
        phase=Phase::output_grid;
        return VECOPS_GRAPH_ACTION_GRID;
      case Phase::output_grid:
        acknowledge(result_slots);
        for (const auto& range:output_copies) materialized_bytes+=range.bytes;
        phase=Phase::retire;
        break;
      case Phase::host_exchange:
        return advance_hosts();
      case Phase::local_partial_grid:
        host_fold->pipeline[fold_slot].state=ChunkSlot::State::posting;
        phase=Phase::host_exchange;
        break;
      case Phase::host_partial_grid: {
        auto& slot=host_fold->pipeline[fold_slot];
        if (transfers) {
          TORCH_CHECK(transfers->publish(host_fold->publications[slot.chunk],generation,fold.output,nullptr)
                      ==TransferStep::ready,"resident host reduction shard could not publish");
          const auto& tile=host_fold->route.chunks[slot.chunk];
          output_copies.push_back({result+tile.element_offset*element_bytes,fold.output,tile.elements*element_bytes});
          copy_completions.push_back(slot.chunk);
        } else host_fold->placed[slot.chunk]=true;
        slot.requests.clear();
        slot.state=ChunkSlot::State::free;
        phase=Phase::host_exchange;
        break;
      }
      case Phase::output_chunks_grid:
        for (const auto tile:copy_completions) {
          if (host_fold->route.chunks[tile].local_owner!=rank)
            transfers->acknowledge(host_fold->publications[tile],generation);
          host_fold->placed[tile]=true;
        }
        for (const auto& range:output_copies) materialized_bytes+=range.bytes;
        copy_completions.clear();
        output_copies.clear();
        phase=Phase::host_exchange;
        break;
      case Phase::retire:
        if (host_fold && !host_fold->readers_done) {
          if (transfers) acknowledge(input_slots);
          host_fold->readers_done=true;
        }
        if (transfers && !transfers->retire(generation)) return VECOPS_GRAPH_ACTION_PENDING;
        if (host_fold && owns_tag) context->release_tag(host_fold->tag);
        if (host_fold) host_fold->tag=-1;
        owns_tag=false;
        generation=0;
        transfer_lease={};
        if (!output_dense) {
          phase=Phase::export_grid;
          return VECOPS_GRAPH_ACTION_GRID;
        }
        context->local->record_collective_copies(materialized_bytes);
        active=false;
        return VECOPS_GRAPH_ACTION_COMPLETE;
      case Phase::export_grid:
        context->local->record_collective_copies(materialized_bytes+bytes);
        active=false;
        return VECOPS_GRAPH_ACTION_COMPLETE;
      }
    }
  }

  std::pair<size_t,size_t> lane_span(const void* base,size_t bytes,const VecopsTeamContextV1& team,
                                    uint32_t maximum=UINT32_MAX) const noexcept {
    const auto workers=std::min<size_t>({team.worker_count,maximum,1+(bytes-1)/chunk});
    if (team.worker_id>=workers) return {0,0};
    const auto bound=[&](size_t worker) {
      if (worker==workers) return bytes;
      const auto target=bytes/workers*worker+std::min(worker,bytes%workers);
      const auto address=reinterpret_cast<uintptr_t>(base)+target;
      return target-std::min(target,address%line);
    };
    return {bound(team.worker_id),bound(team.worker_id+1)};
  }

  int32_t copy_lane(const VecopsByteCopyRangeV1& range,const VecopsTeamContextV1& team,VecopsError* error,
                    uint32_t maximum=UINT32_MAX) const noexcept {
    const auto [first,last]=lane_span(range.destination,range.bytes,team,maximum);
    if (first==last) return VECOPS_STATUS_OK;
    const VecopsByteCopyRangeV1 slice{static_cast<std::byte*>(range.destination)+first,
        static_cast<const std::byte*>(range.source)+first,last-first};
    return copy_contiguous(slice,team,error);
  }

  int32_t copy_contiguous(const VecopsByteCopyRangeV1& range,const VecopsTeamContextV1& team,
                          VecopsError* error) const noexcept {
    if (copy.symbol)
      return reinterpret_cast<VecopsByteCopyLaneFnV1>(copy.symbol)(&range,1,&team,error);
    native_copy.bytes(range.destination,range.source,range.bytes);
    return VECOPS_STATUS_OK;
  }

  int32_t copy_layout_lane(bool input,const VecopsTeamContextV1& team,VecopsError* error) const noexcept {
    auto* target=input ? const_cast<void*>(rows[rank]) : destination;
    const auto [first,last]=lane_span(target,bytes,team,input ? publication_tasks : UINT32_MAX);
    if (first==last) return VECOPS_STATUS_OK;
    const auto& layout=input ? input_layout : output_layout;
    const VecopsByteLayoutCopyV1 span{target,input ? source : result,layout.sizes.data(),
        input ? dense_strides.data() : layout.strides.data(),
        input ? layout.strides.data() : dense_strides.data(),
        layout.sizes.size(),element_bytes,first/element_bytes,last/element_bytes};
    if (strided_copy)
      return reinterpret_cast<VecopsByteLayoutCopyLaneFnV1>(strided_copy)(&span,1,&team,error);
    ops::copy_byte_layout(span,native_copy.bytes);
    return VECOPS_STATUS_OK;
  }

  int32_t torch_fold(size_t first,size_t last,const VecopsTeamContextV1& team,VecopsError* error) const noexcept {
    return guard(error,[&] {
      const auto options=at::TensorOptions().dtype(dtype).device(at::kCPU);
      // Bounded tiles keep ATen's per-operation parallelization below its
      // grain. The resident team already owns parallelism across lanes.
      constexpr size_t tile_elements=2048;
      for (;first<last;) {
        const auto size=std::min(tile_elements,(last-first)/element_bytes);
        const auto extent=size*element_bytes;
        const auto input=[&](size_t rank) {
          return static_cast<const std::byte*>(fold.rows[rank])+fold.offset*element_bytes+first;
        };
        auto* target=fold.output+first;
        const VecopsByteCopyRangeV1 initial{target,input(0),extent};
        TORCH_CHECK(copy_contiguous(initial,team,error)==VECOPS_STATUS_OK,
                    "resident Torch fold could not initialize its output row");
        auto output=at::from_blob(target,{static_cast<int64_t>(size)},options);
        for (size_t peer=1;peer<fold.ranks;++peer) {
          const auto operand=at::from_blob(const_cast<std::byte*>(input(peer)),{static_cast<int64_t>(size)},options);
          accumulate_reduction(operation,output,operand);
        }
        first+=extent;
      }
    });
  }

  template<class T>
  int32_t integer_fold(size_t first,size_t last) const noexcept {
    first/=sizeof(T);
    last/=sizeof(T);
    switch(operation) {
    case ReductionOperation::sum: fold_integers<T,ReductionOperation::sum>(fold,first,last); break;
    case ReductionOperation::product: fold_integers<T,ReductionOperation::product>(fold,first,last); break;
    case ReductionOperation::minimum: fold_integers<T,ReductionOperation::minimum>(fold,first,last); break;
    case ReductionOperation::maximum: fold_integers<T,ReductionOperation::maximum>(fold,first,last); break;
    }
    return VECOPS_STATUS_OK;
  }

  int32_t run_lane(const VecopsTeamContextV1& team,VecopsError* error) const noexcept {
    if (phase==Phase::fold_grid || phase==Phase::local_partial_grid || phase==Phase::host_partial_grid) {
      const auto [first,last]=lane_span(fold.output,fold.elements*element_bytes,team);
      if (first==last) return VECOPS_STATUS_OK;
      if (!fp32_sum) {
        switch (dtype) {
        case at::kByte: return integer_fold<uint8_t>(first,last);
        case at::kChar: return integer_fold<int8_t>(first,last);
        case at::kShort: return integer_fold<int16_t>(first,last);
        case at::kInt: return integer_fold<int32_t>(first,last);
        case at::kLong: return integer_fold<int64_t>(first,last);
        default: return torch_fold(first,last,team,error);
        }
      }
      if (sum.symbol)
        return reinterpret_cast<VecopsOrderedSumFloat32LaneFnV1>(fold.host_partials ? partial_fold : sum.symbol)(
            fold.output+first,fold.rows,fold.ranks,fold.offset+first/element_bytes,
            (last-first)/element_bytes,&team,error);
      auto* target=reinterpret_cast<float*>(fold.output+first);
      const auto count=(last-first)/element_bytes;
      const auto row=[&](size_t index) {
        return static_cast<const float*>(fold.rows[index])+fold.offset+first/element_bytes;
      };
      if (fold.host_partials) ops::fold_float32_partials(target,count,fold.ranks,row);
      else ops::ordered_sum_float32(target,count,fold.ranks,row,[&](size_t,float* data,size_t size) {
        native_copy.fill(data,0,size);
      },[](size_t,const float*,size_t){});
      return VECOPS_STATUS_OK;
    }
    if (phase==Phase::publication_grid) {
      return input_dense ? copy_lane({const_cast<void*>(rows[rank]),source,bytes},team,error,publication_tasks)
                         : copy_layout_lane(true,team,error);
    }
    if (phase==Phase::export_grid) return copy_layout_lane(false,team,error);
    if (phase!=Phase::output_grid && phase!=Phase::output_chunks_grid)
      return fail(error,"resident reduction has no grid to execute");
    for (const auto& range:output_copies)
      if (const auto status=copy_lane(range,team,error);status!=VECOPS_STATUS_OK) return status;
    return VECOPS_STATUS_OK;
  }

  void bind_workspace(uint64_t address,size_t extent,py::object owner) {
    std::unique_lock lock(gate,std::try_to_lock);
    bool valid=lock.owns_lock() && host_fold && !host_fold->workspace && owner.ptr() && !owner.is_none() &&
        address && address%line==0 && extent==host_fold->workspace_bytes;
    auto* mapping=reinterpret_cast<std::byte*>(address);
    if (context->mixed() && context->progress->dedicated()) {
      auto group=queue.lock();
      TORCH_CHECK(group,"resident reduction group expired before workspace activation");
      py::gil_scoped_release release;
      valid=agree(*context,*group,valid && qualified_workspace(*context,host_fold->route,element_bytes,mapping));
      TORCH_CHECK(valid,
                  "resident reduction workspace does not qualify for the MPI owner");
    }
    TORCH_CHECK(valid,"invalid resident reduction workspace binding");
    host_fold->workspace_owner=std::shared_ptr<void>(owner.inc_ref().ptr(),[](void* value) {
      py::gil_scoped_acquire acquire;
      Py_DECREF(static_cast<PyObject*>(value));
    });
    host_fold->workspace=mapping;
  }

  void suspend_workspace() {
    std::unique_lock lock(gate,std::try_to_lock);
    TORCH_CHECK(lock.owns_lock(),"cannot suspend an active resident reduction");
    if (host_fold) {
      host_fold->workspace=nullptr;
      host_fold->workspace_owner.reset();
    }
  }

  void run_eager(void* output,const void* input,int reserved_tag) {
    destination=static_cast<std::byte*>(output);
    source=static_cast<const std::byte*>(input);
    if (host_fold && host_fold->workspace_bytes && !host_fold->workspace) {
      // Eager scratch belongs to the prepared Torch call. A captured call
      // uses the graph resource program instead and retains its mapping pin.
      TORCH_CHECK(host_fold->workspace_bytes<=INT64_MAX-line,"eager reduction scratch exceeds tensor capacity");
      auto storage=std::make_shared<at::Tensor>(at::empty({
          static_cast<int64_t>(host_fold->workspace_bytes+line-1)},at::kByte));
      auto* pointer=static_cast<std::byte*>(storage->mutable_data_ptr());
      auto* aligned=pointer+(line-reinterpret_cast<uintptr_t>(pointer)%line)%line;
      host_fold->workspace_owner=std::move(storage);
      host_fold->workspace=aligned;
    }
    enter(reserved_tag);
    try {
      if (context->mixed() && context->progress->dedicated()) {
        // Pending owns Queue's mutex while it waits. Use the already reserved
        // collective tag for this typed control agreement, before payload.
        const auto local=context->local->preparation_consensus(
            qualified_workspace(*context,host_fold->route,element_bytes,host_fold->workspace));
        const auto accepted=context->local->preparation_consensus(
            exchange_preparation_flag(*context,host_fold->tag,local));
        if (!accepted) {
          if (owns_tag) context->release_tag(host_fold->tag);
          host_fold->tag=-1;
          owns_tag=false;
          active=false;
          TORCH_CHECK(false,"eager reduction scratch does not qualify for the MPI owner");
        }
      }
      for (;;) {
        const auto next=advance();
        if (next==VECOPS_GRAPH_ACTION_COMPLETE) break;
        if (next==VECOPS_GRAPH_ACTION_PENDING) {
          std::this_thread::yield();
          continue;
        }
        eager_grid();
      }
    } catch (...) {
      leave();
      throw;
    }
    leave();
  }

  void eager_grid() {
    struct Work {
      const ResidentReduction& plan;
      std::atomic<int32_t> status{VECOPS_STATUS_OK};
    } work{*this};
    const auto run=[](void* frame,uint32_t lane,uint32_t lanes) {
      auto& work=*static_cast<Work*>(frame);
      const VecopsTeamContextV1 team{sizeof(VecopsTeamContextV1),lane,lanes,nullptr,nullptr};
      if (const auto status=work.plan.run_lane(team,nullptr); status!=VECOPS_STATUS_OK)
        work.status.store(status,std::memory_order_relaxed);
    };
    size_t largest=bytes;
    if (phase==Phase::fold_grid || phase==Phase::local_partial_grid || phase==Phase::host_partial_grid)
      largest=fold.elements*element_bytes;
    else if (phase==Phase::output_grid || phase==Phase::output_chunks_grid)
      largest=std::max_element(output_copies.begin(),output_copies.end(),
          [](const auto& a,const auto& b){return a.bytes<b.bytes;})->bytes;
    const auto limit=phase==Phase::publication_grid ? publication_tasks : UINT32_MAX;
    const auto lanes=static_cast<uint32_t>(std::min<size_t>({execution.requested_threads,limit,1+(largest-1)/chunk}));
    if (pool && pool->parallel_for && lanes>1) {
      char message[512]{};
      VecopsError error{sizeof(VecopsError),0,message,sizeof(message),0};
      TORCH_CHECK(pool->parallel_for(pool->context,lanes,&work,run,&error)==VECOPS_STATUS_OK,
                  "eager reduction compute team failed: ",message);
    } else {
      run(&work,0,1);
    }
    TORCH_CHECK(work.status.load(std::memory_order_relaxed)==VECOPS_STATUS_OK,
                "eager reduction data stage failed");
  }
};

std::shared_ptr<Prepared> prepared_reduction(int64_t id) {
  std::shared_ptr<Prepared> plan;
  {
    std::lock_guard lock(registry_mutex);
    if (const auto which=registry.find(id);which!=registry.end()) plan=which->second.lock();
  }
  return plan && plan->reduction ? plan : nullptr;
}

uint32_t worker_capacity(const Queue& queue,uint32_t workers) {
  const auto* pool=queue.executor;
  if (!pool || pool->struct_size<sizeof(VecopsThreadPoolV1) ||
      !(pool->flags&VECOPS_THREAD_POOL_RESIDENT_CALLER) || !pool->max_parallelism ||
      !pool->team_executor || !pool->team_executor->run) return 0;
  const auto maximum=pool->max_parallelism(pool->context);
  return std::min(workers,maximum);
}

struct LayoutFacts {
  size_t count=1;
  bool dense=true;
  std::vector<int64_t> packed;
};

LayoutFacts layout_facts(const Layout& layout) {
  LayoutFacts result;
  result.packed.resize(layout.sizes.size());
  size_t count=1;
  for (size_t d=layout.sizes.size();d>0;--d) {
    const auto extent=static_cast<size_t>(layout.sizes[d-1]);
    TORCH_CHECK(extent && count<=INT64_MAX/extent && layout.strides[d-1]>=0,
                "invalid resident reduction layout");
    result.packed[d-1]=static_cast<int64_t>(count);
    if (extent>1 && static_cast<size_t>(layout.strides[d-1])!=count) result.dense=false;
    count*=extent;
  }
  result.count=count;
  return result;
}

bool independent_output(const Layout& layout,size_t count) {
  std::vector<std::pair<size_t,size_t>> axes;
  for (size_t axis=0;axis<layout.sizes.size();++axis)
    if (layout.sizes[axis]>1) axes.emplace_back(layout.strides[axis],layout.sizes[axis]);
  std::sort(axes.begin(),axes.end());
  size_t span=1;
  bool separable=true;
  for (const auto [stride,extent]:axes) {
    if (!stride || stride>(SIZE_MAX-span)/(extent-1)) return false;
    separable &= stride>=span;
    span+=stride*(extent-1);
  }
  if (separable) return true;
  // Unusual interleaved strides can still be injective. Certify their exact
  // logical elements at preparation without retaining a replay offset table.
  std::vector<size_t> offsets(count);
  for (size_t index=0;index<count;++index) {
    size_t value=index;
    for (const auto [stride,extent]:axes) {
      offsets[index]+=(value%extent)*stride;
      value/=extent;
    }
  }
  std::sort(offsets.begin(),offsets.end());
  return std::adjacent_find(offsets.begin(),offsets.end())==offsets.end();
}

} // namespace

struct EagerReduction {
  std::unique_ptr<ReductionPlan> topology;
  std::unique_ptr<ResidentReduction> implementation;
};

bool reduction_owner_payload_qualified(const EagerReduction& plan) noexcept {
  return plan.topology->owner_payload_qualified();
}

std::shared_ptr<EagerReduction> prepare_eager_reduction(const Prepared& plan,const std::string& kind,
                                                       uint32_t workers) {
  auto queue=plan.queue.lock();
  auto context=plan.context.lock();
  TORCH_CHECK(queue && context,"expired eager reduction group");
  auto topology=std::make_unique<ReductionPlan>(context,plan.specification,kind);
  if (!topology->has_data()) return {};
  const auto& input=plan.input_metadata.front();
  const auto& output=plan.output_metadata.front();
  auto input_facts=layout_facts(input);
  auto output_facts=layout_facts(output);
  const auto item=c10::elementSize(plan.input_types.front());
  TORCH_CHECK(input.sizes==output.sizes && input.element_bytes==item && output.element_bytes==item &&
              plan.output_types.front()==plan.input_types.front() && input_facts.count<=SIZE_MAX/item &&
              independent_output(output,output_facts.count),"unsupported eager reduction geometry");
  const auto bytes=input_facts.count*item;
  const auto peers=static_cast<size_t>(queue->communicator->size());
  const bool compact_sum=!context->mixed() && output_facts.dense && topology->uses_float32_sum();
  auto route=compact_sum ? std::nullopt : topology->resident_route();
  if (compact_sum && peers==1)
    route=ChunkedReductionRoute{0,1,input_facts.count,ReductionOperation::sum,{{0,input_facts.count,0,{}}}};

  std::vector<size_t> boundaries;
  if (compact_sum && plan.specification.sum_publication_tasks) {
    const ops::ReductionShards stripes{bytes,platform::isolation().inter_numa,peers};
    if (stripes.partitions()) {
      boundaries.reserve(peers+1);
      for (size_t rank=0;rank<=peers;++rank) boundaries.push_back(stripes.boundary(rank));
    }
  }

  auto* pool=queue->executor;
  const auto capacity=pool && pool->max_parallelism ? pool->max_parallelism(pool->context) : 1;
  const auto lanes=std::max<uint32_t>(1,std::min(workers,capacity));
  auto executor=std::make_unique<ResidentReduction>(plan,std::move(queue),std::move(context),bytes,lanes,
      Artifact{},Artifact{},std::move(route),std::move(input_facts.packed),input_facts.dense,output_facts.dense,
      0,std::move(boundaries));
  return std::make_shared<EagerReduction>(EagerReduction{std::move(topology),std::move(executor)});
}

void run_eager_reduction(EagerReduction& plan,void* output,const void* input,int reserved_tag) {
  plan.implementation->run_eager(output,input,reserved_tag);
}

void register_reduction_resident(py::module_& module) {
  py::class_<ResidentReduction,std::shared_ptr<ResidentReduction>>(module,"PreparedReduction")
      .def_property_readonly("abi_address",[](ResidentReduction& plan){return reinterpret_cast<uint64_t>(&plan.abi);})
      .def_property_readonly("workspace_bytes",[](const ResidentReduction& plan) {
        return plan.host_fold ? plan.host_fold->workspace_bytes : 0;
      })
      .def_property_readonly("workspace_alignment",[](const ResidentReduction& plan){return plan.line;})
      .def("bind_workspace",&ResidentReduction::bind_workspace)
      .def("suspend_workspace",&ResidentReduction::suspend_workspace);
  module.def("reduction_workers",[](int64_t id,bool eligible) {
    const auto plan=prepared_reduction(id);
    if (!plan) return std::pair{uint32_t{0},false};
    auto queue=plan->queue.lock();
    auto context=plan->context.lock();
    TORCH_CHECK(queue && context,"expired resident reduction group");
    const auto& eager=*plan->reduction;
    const auto workers=worker_capacity(*queue,eager.implementation->execution.requested_threads);
    TORCH_CHECK(agree(*context,*queue,eligible && workers),
                "resident reduction needs supported CPU layouts and a resident caller team on every rank");
    TORCH_CHECK(!context->mixed() || agree(*context,*queue,qualified_transport(*context,*eager.topology)),
                "mixed resident reduction requires a qualified copy-free MPI owner or a caller-owned transport");
    return std::pair{workers,eager.topology->uses_float32_sum()};
  },py::call_guard<py::gil_scoped_release>());
  module.def("prepare_reduction",[](int64_t id,size_t bytes,uint32_t workers,uint32_t dtype,
                                     uint64_t copy,uint64_t sum) {
    auto plan=prepared_reduction(id);
    TORCH_CHECK(plan,"unsupported resident reduction");
    auto queue=plan->queue.lock();
    auto context=plan->context.lock();
    TORCH_CHECK(queue && context,"expired resident reduction group");
    const auto& eager=*plan->reduction;
    const auto& prepared=*eager.implementation;
    std::optional<ChunkedReductionRoute> route;
    Artifact copy_code{},sum_code{};
    bool bound=false;
    std::string details;
    try {
      copy_code=retain_artifact(copy,"vecops_graph_byte_copy_lane_v1");
      if (prepared.fp32_sum) sum_code=retain_artifact(sum,"vecops_graph_ordered_sum_float32_lane_v1");
      if (prepared.host_fold) route=prepared.host_fold->route;
      bound=bytes==prepared.bytes && workers && workers==worker_capacity(*queue,prepared.execution.requested_threads) &&
          qualified_transport(*context,*eager.topology);
    } catch (const std::exception& error) {
      details=error.what();
    }
    TORCH_CHECK(agree(*context,*queue,bound),"resident reduction artifacts or layout failed rank agreement",details);
    return std::shared_ptr<ResidentReduction>(new ResidentReduction(*plan,std::move(queue),std::move(context),
        bytes,workers,std::move(copy_code),std::move(sum_code),std::move(route),prepared.dense_strides,
        prepared.input_dense,prepared.output_dense,dtype,prepared.boundaries,&prepared),
        [](ResidentReduction* action){action->abi.destroy(action);});
  },py::call_guard<py::gil_scoped_release>());
}

} // namespace vecops::comm::torch_bridge
