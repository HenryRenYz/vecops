// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#include "DistributedPlan.h"

#include "vecops/comm/LocalTransfer.h"
#include "vecops/ops/ByteLayout.h"
#include "vecops/ops/ByteTransfer.h"
#include "vecops/platform/Isolation.h"

#include <ATen/ops/empty.h>
#include <ATen/ops/from_blob.h>
#include <ATen/MemoryOverlap.h>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <thread>
#include <tuple>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace vecops::comm::torch_bridge {

class ReadyVisit {
  using Clock=std::chrono::steady_clock;
  ReadyTiming* sink_;
  std::array<uint64_t,static_cast<unsigned>(ReadyPhase::count)> durations_;
  Clock::time_point previous_{};
  ReadyPhase phase_=ReadyPhase::scan;
public:
  explicit ReadyVisit(ReadyTiming* sink):sink_(sink) {
    if(sink_) {
      durations_.fill(0);
      previous_=Clock::now();
    }
  }
  ReadyPhase change(ReadyPhase next) {
    const auto prior=phase_;
    if(sink_) {
      const auto now=Clock::now();
      durations_[static_cast<unsigned>(prior)]+=std::chrono::duration_cast<std::chrono::nanoseconds>(now-previous_).count();
      phase_=next;
      previous_=now;
    }
    return prior;
  }
  void finish(bool progressed) {
    if(!sink_) return;
    change(ReadyPhase::scan);
    if(!progressed) {
      auto& scan=durations_[static_cast<unsigned>(ReadyPhase::scan)];
      durations_[static_cast<unsigned>(ReadyPhase::no_ready)]+=std::exchange(scan,0);
    }
    for(size_t i=0;i<durations_.size();++i)
      if(durations_[i]) (*sink_)[i].fetch_add(durations_[i],std::memory_order_relaxed);
  }
};

namespace {

struct VisitSlice {
  ReadyVisit& visit;
  ReadyPhase prior;
  VisitSlice(ReadyVisit& visit,ReadyPhase phase):visit(visit),prior(visit.change(phase)) {}
  ~VisitSlice() { visit.change(prior); }
};

struct PhaseTime {
  using Clock=std::chrono::steady_clock;
  std::atomic<uint64_t>* counter;
  Clock::time_point start;
  PhaseTime(bool enabled,std::atomic<uint64_t>& value)
      :counter(enabled ? &value : nullptr),start(enabled ? Clock::now() : Clock::time_point{}) {}
  ~PhaseTime() {
    if(counter) counter->fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(
        Clock::now()-start).count(),std::memory_order_relaxed);
  }
};

size_t layout_bytes(const Layout& layout) {
  size_t result = layout.element_bytes;
  for (const auto extent : layout.sizes) {
    TORCH_CHECK(extent >= 0 && (!extent || result <= SIZE_MAX / extent), "invalid communication extent");
    result *= static_cast<size_t>(extent);
  }
  TORCH_CHECK(result <= INT64_MAX, "communication operand is too large");
  return result;
}

bool compact(const Layout& layout) {
  size_t stride = 1;
  for (size_t d = layout.sizes.size(); d; --d) {
    const size_t extent = layout.sizes[d - 1];
    if (extent > 1 && static_cast<size_t>(layout.strides[d - 1]) != stride) return false;
    stride *= std::max<size_t>(extent, 1);
  }
  return true;
}

Layout byte_layout(size_t bytes) {
  TORCH_CHECK(bytes <= INT64_MAX, "communication range is too large");
  return {{static_cast<int64_t>(bytes)}, {1}, 1};
}

at::Tensor view_as(void* address, const Layout& layout, at::ScalarType dtype) {
  return at::from_blob(address, layout.sizes, layout.strides,
                       at::TensorOptions().dtype(dtype).device(at::kCPU));
}

struct Operand {
  Layout layout;
  at::ScalarType type;
  std::size_t bytes;
  bool is_contiguous;

  Operand(const Layout& value, at::ScalarType dtype)
      : layout(value), type(dtype), bytes(layout_bytes(value)), is_contiguous(compact(value)) {}

  at::Tensor pack(const void* pointer) const {
    return view_as(const_cast<void*>(pointer), layout, type).clone(at::MemoryFormat::Contiguous);
  }
  void unpack(void* destination, const at::Tensor& source) const {
    auto result = view_as(destination, layout, type);
    at::assert_no_internal_overlap(result);
    result.copy_(source);
  }
};

struct Slice {
  TransferAddress address;
  std::size_t bytes;
};

struct LocalExchange {
  std::shared_ptr<Plan> plan;
  std::vector<std::optional<Slice>> send;
  std::vector<std::optional<Slice>> receive;

  explicit LocalExchange(size_t size) : send(size),receive(size) {}

  void add(const PlannedTransfer& transfer, int in, int out) {
    if (in >= 0) {
      TORCH_CHECK(!send[in],"direct exchange has more than one send slice for a local peer");
      send[in]=Slice{transfer.source,transfer.bytes};
    }
    if (out >= 0) {
      TORCH_CHECK(!receive[out],"direct exchange has more than one receive slice for a local peer");
      receive[out]=Slice{transfer.destination,transfer.bytes};
    }
  }

  void prepare(Communicator& group) {
    Specification spec;
    spec.operation = Operation::AllToAll;
    for (const auto& slice:send) spec.inputs.push_back(byte_layout(slice ? slice->bytes : 0));
    for (const auto& slice:receive) spec.outputs.push_back(byte_layout(slice ? slice->bytes : 0));
    plan = group.prepare(std::move(spec));
  }
};

struct PeerSlice {
  int peer;
  Slice slice;
  bool sending;
};

using BroadcastKind = std::string_view;
bool is_gather(BroadcastKind kind) {
  return kind == "all_gather" || kind == "all_gatherv" || kind == "all_gather_into_tensor";
}

std::vector<TransferShard> gather_shards(const std::vector<std::size_t>& sizes,
    const std::vector<int>& readers,bool borrowed,
    std::span<const std::string> staging_pools={},unsigned read_passes=0) {
  std::vector<TransferShard> result;
  for (std::size_t src = 0; src < sizes.size(); ++src) {
    TransferShard shard{{static_cast<int>(src), 0, 0, false}, sizes[src], {}};
    if(!staging_pools.empty())shard.source.pool=staging_pools[src];
    auto add=[&](int rank) {
      TransferReader reader{{rank,src,0,true}};
      if(!staging_pools.empty())reader.address.pool=staging_pools[rank];
      reader.allow_readonly_view=borrowed;
      reader.allow_cpu_copy=true;
      reader.read_passes=read_passes;
      shard.readers.push_back(std::move(reader));
    };
    if (readers.empty()) {
      for (std::size_t peer=0;peer<sizes.size();++peer) add(static_cast<int>(peer));
    } else {
      for (auto peer:readers) add(peer);
    }
    result.push_back(std::move(shard));
  }
  return result;
}

std::size_t physical_span(const Layout& layout) {
  size_t end = layout.element_bytes;
  for (std::size_t i = 0; i < layout.sizes.size(); ++i) {
    if (!layout.sizes[i]) return 0;
    const auto stride = static_cast<size_t>(layout.strides[i]);
    const auto extent = static_cast<size_t>(layout.sizes[i] - 1);
    TORCH_CHECK(!extent || stride <= (SIZE_MAX - end) / extent / layout.element_bytes,
                "communication layout span overflow");
    end += stride * extent * layout.element_bytes;
  }
  return end;
}

} // namespace

std::shared_ptr<const TransferPlan> plan_native_gather(
    const DistributedContext& context,const Specification& specification,bool borrowed) {
  std::vector<size_t> sizes;
  sizes.reserve(specification.outputs.size());
  for (const auto& layout:specification.outputs) sizes.push_back(layout_bytes(layout));
  const auto* cost=context.native_cost.get();
  // A borrowed native gather stages publications and chosen replicas in
  // the communicator's own backing. A materialized gather may receive into
  // arbitrary caller tensors, so these pools cannot describe its outputs.
  std::span<const std::string> pools;
  if(borrowed && specification.gather_read_passes && cost &&
     cost->staging_pools.size()==context.locations.size())
    pools=cost->staging_pools;
  auto shards=gather_shards(sizes,specification.gather_receivers,borrowed,
                            pools,specification.gather_read_passes);
  return std::make_shared<const TransferPlan>(
      plan_transfers(context.locations,shards,cost));
}

int DistributedContext::local_peer(int peer) const noexcept {
  const auto it = std::lower_bound(local_members.begin(), local_members.end(), peer);
  return it != local_members.end() && *it == peer ? static_cast<int>(it - local_members.begin()) : -1;
}

int DistributedContext::reserve_tag() {
  std::lock_guard lock(tag_mutex);
  const auto tag = next_tag;
  TORCH_CHECK(active_tags.insert(tag).second, "VecOps collective reused a live matching slot");
  next_tag = tag == remote->tag_upper_bound() ? 0 : tag + 1;
  return tag;
}

void DistributedContext::release_tag(int tag) noexcept {
  std::lock_guard lock(tag_mutex);
  active_tags.erase(tag);
}

std::unique_lock<std::mutex> DistributedContext::acquire_for_compute() {
  PhaseTime acquisition(profile.enabled,profile.caller_acquire_ns);
  if (profile.enabled) profile.caller_attempts.fetch_add(1,std::memory_order_relaxed);
  std::unique_lock lock(progress_mutex,std::try_to_lock);
  if(!lock.owns_lock()) {
    struct Waiter {
      std::atomic<unsigned>& count;
      explicit Waiter(std::atomic<unsigned>& waiting):count(waiting) {
        count.fetch_add(1,std::memory_order_acq_rel);
      }
      ~Waiter() { count.fetch_sub(1,std::memory_order_release); }
    } waiter(waiting_compute_);
    if (profile.enabled) profile.caller_contentions.fetch_add(1,std::memory_order_relaxed);
    PhaseTime contention(profile.enabled,profile.caller_contended_acquire_ns);
    lock.lock();
  }
  return lock;
}

void DistributedContext::admit(const std::shared_ptr<ReadyAdvance>& task) {
  {
    auto lock=acquire_for_compute();
    PhaseTime held(profile.enabled,profile.caller_lock_held_ns);
    PhaseTime timing(profile.enabled,profile.caller[static_cast<unsigned>(ReadyPhase::scan)]);
    task->start_ready_edges();
    pending.push_back(task);
    if (progress->dedicated()) eager_change_epoch_.fetch_add(1,std::memory_order_release);
    eager_pending_.store(true,std::memory_order_release);
  }
  progress->notify();
}

ProgressResult DistributedContext::advance_admitted(std::size_t budget,std::shared_ptr<ReadyAdvance>* copy) {
  ProgressResult result;
  ReadyVisit visit(profile.enabled ? &(copy ? profile.caller : profile.owner) : nullptr);
  std::erase_if(pending, [&](const auto& entry) {
    auto task=entry.lock();
    if (!task) return true;
    const bool can_copy=copy && !compute_copy_reserved_ && !*copy;
    const auto step=task->advance_ready(copy!=nullptr,can_copy,budget,visit);
    if (can_copy && task->has_ready_copy()) *copy=std::move(task);
    result.progressed|=step.progressed;
    result.pending|=step.pending;
    return !step.pending;
  });
  if (copy && *copy) compute_copy_reserved_=true;
  if (pending.empty()) eager_pending_.store(false,std::memory_order_release);
  visit.finish(result.progressed);
  return result;
}

bool DistributedContext::advance() {
  bool progressed=false;
  const bool dedicated=progress->dedicated();
  if (!dedicated) {
    PhaseTime timing(profile.enabled,profile.caller_cooperative_ns);
    progressed=progress->progress_once().progressed;
  }
  std::shared_ptr<ReadyAdvance> copy;
  {
    auto lock=acquire_for_compute();
    PhaseTime held(profile.enabled,profile.caller_lock_held_ns);
    const auto result=advance_admitted(std::numeric_limits<std::size_t>::max(),&copy);
    if (dedicated && result.progressed) eager_change_epoch_.fetch_add(1,std::memory_order_release);
    progressed|=result.progressed;
  }
  if (!copy) return progressed;
  {
    PhaseTime timing(profile.enabled,profile.caller[static_cast<unsigned>(ReadyPhase::copy)]);
    if (profile.enabled) profile.cpu_copy_running.store(true,std::memory_order_release);
    try {
      copy->run_ready_copy();
    } catch (...) {
      // A partial CPU wave cannot retire its generation or release MPI leases.
      remote->abort();
    }
    if (profile.enabled) profile.cpu_copy_running.store(false,std::memory_order_release);
  }
  {
    auto lock=acquire_for_compute();
    PhaseTime held(profile.enabled,profile.caller_lock_held_ns);
    PhaseTime timing(profile.enabled,profile.caller[static_cast<unsigned>(ReadyPhase::scan)]);
    copy->commit_ready_copy();
    compute_copy_reserved_=false;
    if (dedicated) eager_change_epoch_.fetch_add(1,std::memory_order_release);
  }
  progress->notify();
  return true;
}

ProgressResult DistributedContext::advance(std::size_t budget) noexcept {
  const auto graph=advance_graph_effects(budget);
  if (!eager_pending_.load(std::memory_order_acquire)) return graph;
  const bool dedicated=progress->dedicated();
  const auto source_epoch=dedicated ? progress->source_progress_epoch() : 0;
  const auto eager_epoch=dedicated ? eager_change_epoch_.load(std::memory_order_acquire) : 0;
  const bool changed=source_epoch!=owner_source_epoch_ || eager_epoch!=owner_eager_epoch_;
  if (dedicated && !changed && owner_skip_turns_) {
    --owner_skip_turns_;
    if (profile.enabled) profile.owner_no_progress_skips.fetch_add(1,std::memory_order_relaxed);
    return {.progressed=graph.progressed,.pending=true};
  }
  const auto defer_to_compute=[&] {
    if (!waiting_compute_.load(std::memory_order_acquire)) return false;
    if (profile.enabled) profile.owner_deferrals.fetch_add(1,std::memory_order_relaxed);
    return true;
  };
  if (defer_to_compute()) return {.progressed=graph.progressed,.pending=true};
  if(profile.enabled) profile.owner_attempts.fetch_add(1,std::memory_order_relaxed);
  std::unique_lock lock(progress_mutex,std::try_to_lock);
  if (!lock.owns_lock()) {
    if(profile.enabled) {
      profile.owner_failures.fetch_add(1,std::memory_order_relaxed);
      if(owner_waiting_since_==std::chrono::steady_clock::time_point{})
        owner_waiting_since_=std::chrono::steady_clock::now();
    }
    return {.progressed=graph.progressed,.pending=true};
  }
  PhaseTime held(profile.enabled,profile.owner_lock_held_ns);
  if (profile.enabled) profile.owner_acquisitions.fetch_add(1,std::memory_order_relaxed);
  if(profile.enabled && owner_waiting_since_!=std::chrono::steady_clock::time_point{}) {
    const auto now=std::chrono::steady_clock::now();
    profile.owner_contention_ns.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(
        now-owner_waiting_since_).count(),std::memory_order_relaxed);
    owner_waiting_since_={};
  }
  // A waiter can arrive between the first check and try_lock. Do not begin
  // another DAG visit in that window. A visit already executing can finish.
  if (defer_to_compute()) return {.progressed=graph.progressed,.pending=true};
  if (profile.enabled && profile.cpu_copy_running.load(std::memory_order_acquire))
    profile.owner_visits_during_copy.fetch_add(1,std::memory_order_relaxed);
  try {
    const auto eager=advance_admitted(budget);
    if (dedicated) {
      // Providers still get every visit. A bounded retry covers peer SHM
      // publications, ACKs and transient admission failures with no local epoch.
      constexpr unsigned max_skip_turns=8;
      owner_source_epoch_=source_epoch;
      owner_eager_epoch_=eager_epoch;
      if (changed || eager.progressed || !eager.pending) owner_retry_interval_=0;
      if (!eager.progressed && eager.pending)
        owner_retry_interval_=std::clamp(2*owner_retry_interval_,1u,max_skip_turns);
      owner_skip_turns_=owner_retry_interval_;
    }
    return {.progressed=graph.progressed || eager.progressed,.pending=graph.pending || eager.pending};
  } catch (...) {
    remote->abort();
    std::abort();
  }
}

void DistributedContext::drain_ready_work() {
  for (;;) {
    {
      std::lock_guard lock(progress_mutex);
      if (pending.empty()) return;
    }
    if (!advance()) std::this_thread::yield();
  }
}

void DistributedContext::admit_graph() {
  auto value=graph_admission_.load(std::memory_order_acquire);
  do {
    TORCH_CHECK(value<admission_closed-1,"graph communication admission is closed or exhausted");
  } while (!graph_admission_.compare_exchange_weak(value,value+1,std::memory_order_acq_rel));
}

void DistributedContext::retire_graph() noexcept {
  graph_admission_.fetch_sub(1,std::memory_order_release);
}

void DistributedContext::stop_graph_admission() {
  TORCH_CHECK((graph_admission_.fetch_or(admission_closed,std::memory_order_acq_rel)
                  & ~admission_closed)==0,
              "cannot stop while graph transfers own transport receipts");
}

void DistributedContext::activate_graph_effects(const std::shared_ptr<GraphRemoteProgress>& effects) {
  {
    std::lock_guard lock(graph_effects_mutex_);
    graph_effects_.push_back(effects);
    graph_effects_epoch_.fetch_add(1,std::memory_order_release);
  }
  progress->notify();
}

void DistributedContext::deactivate_graph_effects(const GraphRemoteProgress& effects) noexcept {
  {
    std::lock_guard lock(graph_effects_mutex_);
    const auto erased=std::erase_if(graph_effects_,[&](const auto& entry) {return entry.get()==&effects;});
    if (!erased) return;
    graph_effects_epoch_.fetch_add(1,std::memory_order_release);
  }
  progress->notify();
}

ProgressResult DistributedContext::advance_graph_effects(std::size_t& budget) {
  if (graph_owner_epoch_!=graph_effects_epoch_.load(std::memory_order_acquire)) {
    std::unique_lock lock(graph_effects_mutex_,std::try_to_lock);
    if (!lock.owns_lock()) return {.pending=true};
    // The owner reuses this snapshot until a frame enters or retires. Idle
    // compiled graph sites never enter the registry or the polling loop.
    graph_visit_=graph_effects_;
    graph_owner_epoch_=graph_effects_epoch_.load(std::memory_order_relaxed);
  }
  const auto count=graph_visit_.size();
  if (!count) return {};
  if (profile.enabled) {
    const auto peak=profile.graph_owner_peak_active.load(std::memory_order_relaxed);
    profile.graph_owner_peak_active.store(std::max(peak,static_cast<uint64_t>(count)),std::memory_order_relaxed);
    profile.graph_owner_slots_visited.fetch_add(count,std::memory_order_relaxed);
  }
  ProgressResult result;
  auto index=graph_first_%count;
  for (size_t i=0;i<count;++i) {
    const auto step=graph_visit_[index]->advance(budget);
    result.progressed|=step.progressed;
    result.pending|=step.pending;
    if (++index==count) index=0;
  }
  graph_first_=index+1;
  return result;
}

void DistributedContext::attach_progress() {
  progress->attach(*this);
  attached_=true;
}

void DistributedContext::detach_progress() {
  if (attached_) {
    progress->detach(*this);
    attached_=false;
  }
}

DistributedContext::~DistributedContext() { detach_progress(); }

void DistributedContext::abort_transfer() noexcept {
  local->abort();
  if (remote) remote->abort();
}

struct DistributedPlan::State {
  std::shared_ptr<DistributedContext> context;
  std::optional<LocalExchange> local_exchange;
  std::vector<PeerSlice> remote_exchange;
  // Only edges touching this rank enter replay. Dependencies and receipt
  // indices below address this compact array; the public route stays global.
  std::vector<RankTransferEffect> ready_edges;
  std::vector<size_t> incoming;
  std::shared_ptr<LocalTransferSchedule> local_schedule;
  std::vector<size_t> direct_source_slots;
  bool has_local_source_reader = false;
  bool ready_mode = false;
  const bool borrowed;
  TransferPlan route{};
  std::vector<Operand> inputs;
  std::vector<Operand> outputs;
  std::shared_ptr<Plan> barrier;
  std::string kind;

  enum class RouteView { incident };
  enum class Preparation { ordinary, local_graph };

  State(const State& original,RouteView)
      :context(original.context),borrowed(false),route(original.route),
       inputs(original.inputs),outputs(original.outputs),kind(original.kind) {
    lower_ready(true);
  }

  bool can_negotiate_rank_ranges() const noexcept {
    return context->mixed() && (kind=="scatter" || kind=="all_to_all" || kind=="all_to_all_single");
  }

  void lower_ready(bool incident) {
    const auto rank=context->rank;
    const auto size=context->locations.size();
    ready_mode = true;
    std::map<std::tuple<int,size_t,size_t,bool>,size_t> publications;
    std::vector<LocalTransfer> local_edges;
    std::vector<std::optional<size_t>> local_indices(route.transfers.size());
    std::vector<std::optional<size_t>> last_send(size);
    std::string key;
    for (size_t i=0; i<route.transfers.size(); ++i) {
      const auto& transfer=route.transfers[i];
      if (!transfer.bytes) continue;
      RankTransferEffect edge{transfer,{},{},{}};
      const auto& source=transfer.source;
      const auto& destination=transfer.destination;
      if (transfer.kind==TransferKind::local) {
        const auto from=context->local_peer(source.rank);
        const auto to=context->local_peer(destination.rank);
        // Every member on this host prepares the snapshot slots in the
        // same global order, even when this rank has no access to a slot.
        if (from>=0 && to>=0 && from!=to) {
          if (incident)
            TORCH_CHECK(!source.output && !source.offset,
                        "rank-local exchange descriptors need one complete source slice");
          const auto publication=incident ? source.tensor : publications.try_emplace(
              std::tuple(from,source.tensor,source.offset,source.output),publications.size()).first->second;
          edge.local_slot=local_edges.size();
          if (!incident && is_gather(kind) && !source.output && !source.tensor && !source.offset) {
            direct_source_slots.push_back(*edge.local_slot);
            has_local_source_reader|=source.rank==rank;
          }
          local_edges.push_back({from,to,publication,transfer.bytes});
          if (!incident)
            key+=std::to_string(from)+":"+std::to_string(to)+":"+
                 std::to_string(publication)+":"+std::to_string(transfer.bytes)+";";
        }
      }
      if (source.rank!=rank && destination.rank!=rank) continue;
      const auto local_index=ready_edges.size();
      local_indices[i]=local_index;
      edge.transfer.dependency.reset();
      if (transfer.dependency && source.rank==rank) {
        TORCH_CHECK(*transfer.dependency<i,"non-topological communication dependency");
        const auto producer=local_indices[*transfer.dependency];
        TORCH_CHECK(producer,"outgoing relay dependency does not touch its rank");
        edge.transfer.dependency=producer;
        auto& input=ready_edges[*producer];
        if (edge.local_slot && input.transfer.kind==TransferKind::mpi &&
            input.transfer.destination==source && input.transfer.bytes==transfer.bytes)
          input.ingress_publication=edge.local_slot;
      }
      if (transfer.kind==TransferKind::mpi) {
        if (destination.rank==rank) incoming.push_back(local_index);
        else edge.preceding_send=std::exchange(last_send.at(destination.rank),local_index);
      }
      ready_edges.push_back(std::move(edge));
    }
    if (incident) {
      auto common=context->local->prepare_rank_local_transfers(local_edges);
      for (auto& edge:ready_edges)
        if (edge.local_slot) edge.local_slot=common.slots.at(*edge.local_slot);
      local_schedule=std::move(common.schedule);
    } else if (!local_edges.empty()) {
      auto& schedule=context->local_schedules[key];
      if (!schedule) schedule=context->local->prepare_local_transfers(local_edges);
      local_schedule=schedule;
    }
  }

  State(std::shared_ptr<DistributedContext> owner, const Specification& spec,
        std::string op, const std::vector<int64_t>& counts,bool borrow,
        Preparation preparation=Preparation::ordinary)
      : context(std::move(owner)), borrowed(borrow), kind(std::move(op)) {
    const auto rank = context->rank;
    const auto size = context->locations.size();
    const auto local_size = context->local_members.size();
    const auto dtype = spec.element_type != 0
        ? static_cast<at::ScalarType>(spec.element_type - 1) : at::kByte;
    for (const auto& input : spec.inputs) inputs.emplace_back(input, dtype);
    if (kind == "barrier") {
      barrier = context->local->prepare(Specification{.operation=Operation::Barrier});
      if (!context->mixed()) return;
      const auto& reps=context->representatives;
      const bool lead=std::binary_search(reps.begin(),reps.end(),rank);
      if (lead) for (auto peer : reps) if (peer != rank) {
        remote_exchange.push_back({peer, {{rank,0,0,true},0},false});
        remote_exchange.push_back({peer, {{rank,0,0,false},0},true});
      }
      return;
    }
    for (const auto& output : spec.outputs) outputs.emplace_back(output, dtype);

    std::vector<TransferShard> shards;
    if (is_gather(kind)) {
      TORCH_CHECK(inputs.size() == 1 && outputs.size() == size, "invalid planned gather operands");
      std::vector<std::size_t> bytes;
      if (counts.empty()) {
        for (const auto& output : outputs) bytes.push_back(output.bytes);
      } else {
        TORCH_CHECK(counts.size() == size, "invalid planned gather counts");
        for (auto n : counts) {
          TORCH_CHECK(n >= 0 && static_cast<size_t>(n) <= SIZE_MAX / inputs.front().layout.element_bytes,
                      "invalid planned gather count");
          bytes.push_back(static_cast<size_t>(n) * inputs.front().layout.element_bytes);
        }
      }
      TORCH_CHECK(inputs.front().bytes == bytes[rank], "AllGather input bytes disagree with the declared shard");
      shards = gather_shards(bytes, spec.gather_receivers,borrowed,{},spec.gather_read_passes);
    } else if (kind == "broadcast") {
      TORCH_CHECK(inputs.size() == 1 && outputs.size() == 1, "invalid planned broadcast operands");
      TransferShard shard{{spec.root, 0, 0, false}, inputs.front().bytes, {}};
      for (std::size_t peer = 0; peer < size; ++peer)
        shard.readers.push_back({{static_cast<int>(peer), 0, 0, true}});
      shards.push_back(std::move(shard));
    } else if (kind == "scatter") {
      TORCH_CHECK(outputs.size() == 1 && inputs.size() == (rank == spec.root ? size : 0),
                  "invalid planned scatter operands");
      for (size_t peer=0; peer<size; ++peer) {
        const auto bytes = rank == spec.root ? inputs.at(peer).bytes : outputs.front().bytes;
        if (rank == spec.root || rank == static_cast<int>(peer))
          shards.push_back({{spec.root,peer,0,false},bytes,{{{static_cast<int>(peer),0,0,true}}}});
      }
    } else {
      TORCH_CHECK(inputs.size() == size && outputs.size() == size, "invalid planned AllToAll operands");
      for (std::size_t peer = 0; peer < size; ++peer) {
        shards.push_back({{rank, peer, 0, false},inputs[peer].bytes,{{{static_cast<int>(peer),static_cast<size_t>(rank),0,true}}}});
        if (rank != static_cast<int>(peer))
          shards.push_back({{static_cast<int>(peer),static_cast<size_t>(rank),0,false},outputs[peer].bytes,{{{rank,peer,0,true}}}});
      }
    }

    const bool local_graph=preparation==Preparation::local_graph;
    route = local_graph && spec.gather_route ? *spec.gather_route :
        plan_transfers(context->locations, shards, context->transfer_cost.get());
    TORCH_CHECK(!borrowed || (context->mixed() && is_gather(kind)),
                "a distributed borrowed plan requires AllGather and a live remote transport");
    if (local_graph) {
      lower_ready(!is_gather(kind) && kind!="broadcast");
      return;
    }
    if ((is_gather(kind) || kind=="broadcast") && context->mixed()) {
      lower_ready(false);
      return;
    }
    // Scatter and AllToAll shards each have one reader, so the same route
    // needs no relay waves or per-peer pack buffer. The local native
    // exchange handles unknown/ragged sizes even with unequal plan caches.
    local_exchange.emplace(local_size);
    for (const auto& edge : route.transfers) {
      TORCH_CHECK(!edge.dependency,"direct exchange cannot have a relay dependency");
      if (!edge.bytes) continue;
      if (edge.kind == TransferKind::local) {
        const auto in = edge.source.rank == rank ? context->local_peer(edge.destination.rank) : -1;
        const auto out = edge.destination.rank == rank ? context->local_peer(edge.source.rank) : -1;
        local_exchange->add(edge, in, out);
      } else {
        if (edge.source.rank == rank)
          remote_exchange.push_back({edge.destination.rank,{edge.source,edge.bytes},true});
        if (edge.destination.rank == rank)
          remote_exchange.push_back({edge.source.rank,{edge.destination,edge.bytes},false});
      }
    }
    // Even a rank with no bytes joins the host's native exchange.
    local_exchange->prepare(*context->local);
  }
};

struct DistributedPlan::Invocation : ReadyAdvance {
  class RemoteEffects final : public GraphRemoteProgress {
    struct Effect {
      size_t edge;
      std::optional<size_t> preceding;
      RemoteTransfer transfer{};
      std::shared_ptr<RemoteRequest> request;
    };
    // The frame retains this plan through its active epoch. An idle effect
    // cached by the owner never accesses the plan after retire/cancel.
    const State& plan_;
    std::vector<Effect> effects_;
    std::unique_ptr<std::atomic<bool>[]> receipts_;
    std::mutex transition_;
    size_t remaining_=0;
    std::atomic<bool> active_{false};

  public:
    explicit RemoteEffects(const State& plan)
        :plan_(plan),receipts_(std::make_unique<std::atomic<bool>[]>(plan.ready_edges.size())) {
      std::vector<std::optional<size_t>> prior_receive(plan.context->locations.size());
      for (const auto i:plan.incoming) {
        const auto peer=plan.ready_edges[i].transfer.source.rank;
        const auto prior=std::exchange(prior_receive[peer],effects_.size());
        effects_.push_back({i,prior});
      }
      std::vector<std::optional<size_t>> by_edge(plan.ready_edges.size());
      for (size_t i=0;i<plan.ready_edges.size();++i) {
        const auto& action=plan.ready_edges[i];
        if (action.transfer.kind!=TransferKind::mpi || action.transfer.source.rank!=plan.context->rank)
          continue;
        const auto prior=action.preceding_send ? by_edge[*action.preceding_send] : std::nullopt;
        if (action.preceding_send) TORCH_CHECK(prior,"graph MPI sends are not in matching order");
        by_edge[i]=effects_.size();
        effects_.push_back({i,prior});
      }
    }

    template<class Describe> void begin(Describe describe) {
      std::lock_guard lock(transition_);
      TORCH_CHECK(!active_.load(std::memory_order_relaxed),"graph MPI effects are still active");
      for (size_t i=0;i<plan_.ready_edges.size();++i)
        receipts_[i].store(false,std::memory_order_relaxed);
      for (auto& effect:effects_) effect.transfer=describe(effect.edge);
      remaining_=effects_.size();
      active_.store(true,std::memory_order_release);
    }

    bool ready(size_t index) const noexcept {return receipts_[index].load(std::memory_order_acquire);}
    void ready_local(size_t index) noexcept {receipts_[index].store(true,std::memory_order_release);}

    bool caller_can_progress() const noexcept {
      const auto& owner=*plan_.context->progress;
      if (owner.dedicated() || !owner.on_owner() || !remaining_) return false;
      // In caller-driven mode only this thread can mutate the wave's requests.
      for (const auto& effect:effects_) {
        if (ready(effect.edge)) continue;
        if (effect.request) return true;
        const auto predecessor=plan_.ready_edges[effect.edge].transfer.dependency;
        if ((!predecessor || ready(*predecessor)) &&
            (!effect.preceding || effects_[*effect.preceding].request)) return true;
      }
      return false;
    }

    ProgressResult advance(size_t& budget) noexcept override {
      if (!active_.load(std::memory_order_acquire)) return {};
      std::unique_lock lock(transition_,std::try_to_lock);
      if (!lock.owns_lock()) return {.pending=true};
      if (!active_.load(std::memory_order_relaxed) || !remaining_) return {};
      auto& context=*plan_.context;
      bool progressed=false;
      try {
        for (auto& effect:effects_) {
          if (ready(effect.edge)) continue;
          if (!effect.request) {
            if (!budget) continue;
            const auto& compiled=plan_.ready_edges[effect.edge];
            if (compiled.transfer.dependency && !ready(*compiled.transfer.dependency)) continue;
            if (effect.preceding && !effects_[*effect.preceding].request) continue;
            PhaseTime timing(context.profile.enabled,context.profile.enqueue_ns);
            effect.request=context.remote->try_start(effect.transfer);
            if (!effect.request) continue;
            --budget;
            progressed=true;
          }
          if (effect.request->ready()) {
            ready_local(effect.edge);
            --remaining_;
            progressed=true;
          }
        }
      } catch (...) {
        context.remote->abort();
      }
      return {.progressed=progressed,.pending=remaining_!=0};
    }

    bool cancel() {
      std::lock_guard lock(transition_);
      active_.store(false,std::memory_order_release);
      return std::none_of(effects_.begin(),effects_.end(),[](const auto& effect) {
        return static_cast<bool>(effect.request);
      });
    }

    void retire() {
      std::lock_guard lock(transition_);
      TORCH_CHECK(!remaining_,"graph retired before its MPI requests");
      active_.store(false,std::memory_order_release);
      for (auto& effect:effects_) effect.request.reset();
    }
  };

  const std::shared_ptr<const State> plan_lifetime;
  const State& state;
  struct Staging {
    std::vector<at::Tensor> inputs, outputs;
    Staging(size_t in,size_t out):inputs(in),outputs(out) {}
  };
  std::optional<Staging> staging;
  struct GraphStorage {
    struct OperandScratch {
      std::size_t operand, offset;
      std::vector<int64_t> packed_strides;
    };
    std::vector<OperandScratch> pack,unpack;
    std::vector<const std::byte*> external_inputs;
    std::vector<std::optional<std::size_t>> input_offsets,output_offsets;
    std::vector<std::vector<int64_t>> direct_output_strides;
    std::byte* base=nullptr;
    std::size_t bytes=0;
    const std::size_t alignment=platform::isolation().line_bytes;

    explicit GraphStorage(const State& plan)
        :external_inputs(plan.inputs.size()),input_offsets(plan.inputs.size()),
         output_offsets(plan.outputs.size()),direct_output_strides(plan.outputs.size()) {
      const auto dense_strides=[](const Layout& layout) {
        std::vector<int64_t> strides(layout.sizes.size());
        size_t stride=1;
        for (size_t d=strides.size(); d; --d) {
          strides[d-1]=static_cast<int64_t>(stride);
          stride*=static_cast<size_t>(layout.sizes[d-1]);
        }
        return strides;
      };
      if (!plan.context->mixed()) {
        const int rank=plan.context->rank;
        const bool device=plan.context->local->statistics().sdma_device>=0;
        std::vector<unsigned> definitions(plan.outputs.size());
        std::vector<bool> direct(plan.outputs.size());
        std::vector<bool> relay(plan.outputs.size());
        for (const auto& action:plan.ready_edges) {
          const auto& edge=action.transfer;
          if (edge.source.rank==rank && edge.source.output) relay[edge.source.tensor]=true;
          if (edge.destination.rank!=rank) continue;
          const auto i=edge.destination.tensor;
          ++definitions[i];
          const bool cpu=edge.local_method==LocalTransferMethod::cpu_copy ||
              (edge.local_method==LocalTransferMethod::native && (!device || !action.local_slot));
          direct[i]=cpu && !edge.destination.offset && edge.bytes==plan.outputs[i].bytes;
        }
        // Relay producers still need a packed range; device-selected edges
        // retain the existing staging path and its prepared DMA alignment.
        for (size_t i=0; i<plan.outputs.size(); ++i)
          if (!plan.outputs[i].is_contiguous && definitions[i]==1 && direct[i] && !relay[i])
            direct_output_strides[i]=dense_strides(plan.outputs[i].layout);
      }
      const auto prepare=[&](const auto& operands,auto& offsets,auto& descriptions,bool output) {
        for (size_t i=0; i<operands.size(); ++i) {
          const auto& operand=operands[i];
          if (operand.is_contiguous || !operand.bytes) continue;
          if (output && !direct_output_strides[i].empty()) continue;
          const auto padding=(alignment-bytes%alignment)%alignment;
          TORCH_CHECK(bytes<=SIZE_MAX-padding && bytes+padding<=SIZE_MAX-operand.bytes,
                      "graph transfer workspace is too large");
          bytes+=padding;
          offsets[i]=bytes;
          descriptions.push_back({i,bytes,dense_strides(operand.layout)});
          bytes+=operand.bytes;
        }
      };
      prepare(plan.inputs,input_offsets,pack,false);
      prepare(plan.outputs,output_offsets,unpack,true);
      for (const auto& output:plan.outputs) {
        if (output.is_contiguous || !output.bytes) continue;
        const auto& layout=output.layout;
        (void)physical_span(layout);
        std::vector<std::pair<size_t,size_t>> dimensions;
        for (size_t axis=0; axis<layout.sizes.size(); ++axis) {
          if (layout.sizes[axis]>1)
            dimensions.emplace_back(layout.strides[axis],layout.sizes[axis]);
        }
        std::sort(dimensions.begin(),dimensions.end());
        size_t span=1;
        for (const auto& [stride,extent]:dimensions) {
          TORCH_CHECK(stride>=span && extent-1<=(SIZE_MAX-span)/stride,
                      "cannot prove disjoint strided communication output rows");
          span+=stride*(extent-1);
        }
      }
    }
  };
  struct DirectLayoutCopy { std::size_t operand; const void* source; };
  std::optional<GraphStorage> graph_storage;
  const bool resident_copy;
  const bool outputs_use_default_cpu_storage;
  std::vector<const std::byte*> inputs;
  std::vector<std::byte*> outputs;
  std::vector<std::byte*> ingress;
  std::vector<void*> destination;
  std::chrono::steady_clock::time_point deadline;
  std::shared_ptr<RemoteRequest> remote;
  int tag = -1;
  std::byte unused{};
  std::vector<std::shared_ptr<RemoteRequest>> requests;
  std::shared_ptr<RemoteEffects> remote_effects;
  std::shared_ptr<const LocalTransferSchedule::ProducerBindings> producers;
  void* direct_source = nullptr;
  enum class Edge : uint8_t { waiting, copying, done };
  std::vector<Edge> edge_state;
  LocalTransferSchedule::CopyWave copy_wave;
  std::vector<LocalTransferSchedule::CopyRange> direct_copies;
  std::vector<DirectLayoutCopy> layout_copies;
  std::vector<size_t> layout_readers;
  std::vector<size_t> copy_edges;
  std::vector<size_t> pending_ingress;
  bool copy_ingress = false;
  bool coalesce_ingress = false;
  size_t remaining = 0;
  uint64_t local_generation = 0;
  std::atomic<bool> ready_complete{false};

  explicit Invocation(std::shared_ptr<const State> plan,bool graph,bool default_cpu_storage=false)
      : plan_lifetime(std::move(plan)),state(*plan_lifetime),resident_copy(graph),
        outputs_use_default_cpu_storage(default_cpu_storage),
        inputs(state.inputs.size()),outputs(state.outputs.size()),ingress(state.outputs.size()),
        destination(state.outputs.size()),
        requests(state.ready_edges.size()),edge_state(state.ready_edges.size(),Edge::waiting) {
    if (resident_copy) {
      graph_storage.emplace(state);
      if (std::any_of(state.ready_edges.begin(),state.ready_edges.end(),[](const auto& action) {
            return action.transfer.kind==TransferKind::mpi;
          }))
        remote_effects=std::make_shared<RemoteEffects>(state);
    }
    else staging.emplace(inputs.size(),outputs.size());
    const auto edges=state.ready_edges.size();
    copy_edges.reserve(edges);
    pending_ingress.reserve(state.incoming.size());
    direct_copies.reserve(edges);
    layout_copies.reserve(edges);
    layout_readers.reserve(edges);
    copy_wave.reserve(edges);
  }

  Invocation(std::shared_ptr<const State> plan,void* const* out,const void* const* in,
             bool default_cpu_storage)
      :Invocation(std::move(plan),false,default_cpu_storage) {
    bind(out,in);
  }

  void bind(void* const* out,const void* const* in) {
    PhaseTime timing(state.context->profile.enabled,state.context->profile.bind_ns);
    TORCH_CHECK(tag<0 && !local_generation,"communication invocation still owns a generation");
    deadline=std::chrono::steady_clock::now()+state.context->timeout;
    remaining=edge_state.size();
    std::fill(edge_state.begin(),edge_state.end(),Edge::waiting);
    std::fill(ingress.begin(),ingress.end(),nullptr);
    ready_complete.store(false,std::memory_order_relaxed);
    if (!state.borrowed)
      for (size_t i = 0; i < destination.size(); ++i) destination[i] = out[i];
    for (size_t i = 0; i < state.outputs.size(); ++i) {
      auto& operand = state.outputs[i];
      if (resident_copy && operand.bytes)
        TORCH_CHECK(destination[i],"graph transfer has no output storage");
      const bool storage_required=!state.borrowed && !operand.is_contiguous &&
          (!resident_copy || graph_storage->output_offsets[i].has_value());
      if (operand.bytes && storage_required) {
        if (resident_copy) {
          TORCH_CHECK(graph_storage->base,"strided graph output has no planned buffer");
          outputs[i]=graph_storage->base+*graph_storage->output_offsets[i];
        } else {
          auto& scratch=staging->outputs[i];
          scratch=at::empty(operand.layout.sizes,at::TensorOptions().dtype(operand.type));
          outputs[i]=static_cast<std::byte*>(scratch.mutable_data_ptr());
        }
      } else {
        outputs[i] = operand.bytes && !state.borrowed ? static_cast<std::byte*>(destination[i]) : &unused;
      }
    }
    for (size_t i = 0; i < state.inputs.size(); ++i) {
      auto& operand = state.inputs[i];
      if (resident_copy && operand.bytes)
        TORCH_CHECK(in[i],"graph transfer has no input storage");
      const auto source = reinterpret_cast<std::uintptr_t>(in[i]);
      const auto span = physical_span(operand.layout);
      const auto overlaps = [&] {
        for (size_t k = 0; k < outputs.size(); ++k) {
          const auto dest = reinterpret_cast<std::uintptr_t>(outputs[k]);
          if (source <= dest ? dest - source < span : source - dest < state.outputs[k].bytes) return true;
        }
        return false;
      };
      if (resident_copy && operand.bytes && !operand.is_contiguous) {
        TORCH_CHECK(graph_storage->base,"strided graph input has no planned buffer");
        graph_storage->external_inputs[i]=static_cast<const std::byte*>(in[i]);
        inputs[i]=graph_storage->base+*graph_storage->input_offsets[i];
      } else if (operand.bytes && (!operand.is_contiguous || (!state.borrowed && overlaps()))) {
        TORCH_CHECK(staging,"graph communication input overlaps output");
        auto& scratch=staging->inputs[i];
        scratch=operand.pack(in[i]);
        inputs[i]=static_cast<const std::byte*>(scratch.const_data_ptr());
      } else {
        inputs[i] = operand.bytes ? static_cast<const std::byte*>(in[i]) : &unused;
      }
    }
    if (state.context->mixed())
      tag = state.context->reserve_tag();
  }

  std::unique_lock<std::mutex> lock_local_generation() const {
    return state.local_schedule ? state.local_schedule->lock_generation() : std::unique_lock<std::mutex>{};
  }

  void release_graph_epoch() {
    TORCH_CHECK(ready_complete.load(std::memory_order_acquire) && !local_generation && !has_ready_copy(),
                "graph transfer released before completion");
    if (remote_effects) {
      remote_effects->retire();
      state.context->deactivate_graph_effects(*remote_effects);
    }
    state.context->release_tag(std::exchange(tag,-1));
  }

  bool cancel_graph_epoch() {
    if (ready_complete.load(std::memory_order_acquire)) {
      release_graph_epoch();
      return true;
    }
    if (remote_effects) {
      const auto safe=remote_effects->cancel();
      state.context->deactivate_graph_effects(*remote_effects);
      if (!safe) return false;
    }
    auto lock=lock_local_generation();
    if (local_generation && !state.local_schedule->cancel_unpublished(local_generation))
      return false;
    local_generation=0;
    pending_ingress.clear();
    copy_ingress=false;
    copy_edges.clear();
    direct_copies.clear();
    layout_copies.clear();
    layout_readers.clear();
    copy_wave.discard();
    state.context->release_tag(std::exchange(tag,-1));
    return true;
  }

  ~Invocation() {
    if (remote && !remote->ready() && !remote->wait_until(deadline)) state.context->remote->abort();
    for (const auto& request:requests)
      if (request && !request->ready() && !request->wait_until(deadline)) state.context->remote->abort();
    if (local_generation) state.context->abort_transfer();
    if (tag >= 0) state.context->release_tag(tag);
  }

  const std::byte* source(const Slice& slice) const {
    const auto& a = slice.address;
    if (!slice.bytes) return &unused;
    if (!a.output) return inputs.at(a.tensor)+a.offset;
    auto* received=ingress.at(a.tensor);
    return (received ? received : outputs.at(a.tensor))+a.offset;
  }

  std::byte* target(const Slice& slice) {
    const auto& a = slice.address;
    return slice.bytes ? outputs.at(a.tensor) + a.offset : &unused;
  }

  void post_exchange() {
    if (state.remote_exchange.empty()) return;
    PhaseTime timing(state.context->profile.enabled,state.context->profile.enqueue_ns);
    std::vector<RemoteTransfer> transfers;
    transfers.reserve(state.remote_exchange.size());
    // Post all receives before sends to preserve wire ordering and ensure the
    // provider has credits for both sides of an exchange.
    for (bool sending : {false,true}) for (const auto& action : state.remote_exchange) {
      if (action.sending != sending) continue;
      transfers.push_back({action.peer, tag, action.slice.bytes,
                           sending ? source(action.slice) : nullptr,
                           sending ? nullptr : target(action.slice)});
    }
    remote = state.context->remote->start(transfers);
  }

  void allocate_borrowed_output(std::size_t tensor) {
    const auto& output=state.outputs.at(tensor);
    auto& backing=staging->outputs.at(tensor);
    if (!backing.defined()) backing=at::empty(output.layout.sizes,at::TensorOptions().dtype(output.type));
    outputs.at(tensor)=static_cast<std::byte*>(backing.mutable_data_ptr());
  }

  bool aliases_reader(const PlannedTransfer& edge) const {
    return state.borrowed && (edge.local_method==LocalTransferMethod::native ||
                             edge.local_method==LocalTransferMethod::readonly_view);
  }

  void prepare_receive(size_t i) {
    const auto& edge=state.ready_edges[i].transfer;
    const auto tensor=edge.destination.tensor;
    std::byte* shared=nullptr;
    if (const auto publication=state.ready_edges[i].ingress_publication;
        publication && !edge.destination.offset && edge.bytes==state.outputs[tensor].bytes &&
        (state.borrowed || resident_copy || state.outputs[tensor].is_contiguous)) {
      shared=static_cast<std::byte*>(state.local_schedule->receive_target(*publication,local_generation));
    }
    if (state.borrowed) {
      if (shared) outputs.at(tensor)=shared;
      else allocate_borrowed_output(tensor);
    } else if (shared) {
      ingress.at(tensor)=shared;
      pending_ingress.push_back(i);
    }
  }

  RemoteTransfer describe_remote(size_t i,bool sends) {
    const auto& edge=state.ready_edges[i].transfer;
    auto* received=!sends && state.ready_edges[i].ingress_publication ? ingress.at(edge.destination.tensor) : nullptr;
    return {sends ? edge.destination.rank : edge.source.rank,tag,edge.bytes,
        sends ? source({edge.source,edge.bytes}) : nullptr,
        sends ? nullptr : received ? received : target({edge.destination,edge.bytes})};
  }

  bool try_post(size_t i,bool sends,ReadyVisit& visit) {
    VisitSlice phase(visit,ReadyPhase::enqueue);
    PhaseTime timing(state.context->profile.enabled,state.context->profile.enqueue_ns);
    requests[i]=state.context->remote->try_start(describe_remote(i,sends));
    return static_cast<bool>(requests[i]);
  }

  bool has_disjoint_ordered_outputs() const {
    uintptr_t previous=0;
    size_t previous_bytes=0;
    for (size_t i=0; i<outputs.size(); ++i) {
      const auto bytes=state.outputs[i].bytes;
      if (!bytes) continue;
      const auto start=reinterpret_cast<uintptr_t>(outputs[i]);
      if (start<previous || start-previous<previous_bytes) return false;
      previous=start;
      previous_bytes=bytes;
    }
    return true;
  }

  void start_ready_edges() override {
    {
      auto lock=lock_local_generation();
      if (state.local_schedule) {
        state.local_schedule->check_running();
        local_generation=state.local_schedule->begin(producers);
      }
      for (const auto edge:state.incoming) prepare_receive(edge);
    }
    // Inspect the actual execution buffers. Joined outputs have ascending
    // slices, which makes the disjointness proof a single allocation-free pass.
    coalesce_ingress=resident_copy || (outputs_use_default_cpu_storage &&
        !pending_ingress.empty() && has_disjoint_ordered_outputs());
    if (remote_effects) {
      remote_effects->begin([&](size_t i) {
        return describe_remote(i,state.ready_edges[i].transfer.source.rank==state.context->rank);
      });
      state.context->activate_graph_effects(remote_effects);
    }
  }

  bool advance_ready_edges(bool compute_caller,bool can_copy,size_t& budget,ReadyVisit& visit) {
    bool advanced=false;
    auto* wave=can_copy ? &copy_wave : nullptr;
    const auto while_copying=[&](std::atomic<uint64_t>& counter) {
      auto& profile=state.context->profile;
      if (!compute_caller && profile.enabled && profile.cpu_copy_running.load(std::memory_order_acquire))
        counter.fetch_add(1,std::memory_order_relaxed);
    };
    using LocalStep=LocalTransferSchedule::Step;
    // Bind the receives in plan order before attempting eligible sends. No
    // owner visit pumps the executor recursively or waits for provider credits.
    if (!remote_effects) for (const auto i:state.incoming) {
      if (!budget) break;
      if (edge_state[i]==Edge::waiting && !requests[i]) {
        if (!try_post(i,false,visit)) break;
        --budget;
        advanced=true;
      }
    }
    for (size_t i=0; i<state.ready_edges.size(); ++i) {
      if (edge_state[i]!=Edge::waiting) continue;
      const auto& action=state.ready_edges[i];
      const auto& edge=action.transfer;
      const bool sends=edge.source.rank==state.context->rank;
      const bool ready=!edge.dependency || edge_state.at(*edge.dependency)==Edge::done;
      const bool layout=graph_storage && edge.destination.rank==state.context->rank &&
          !graph_storage->direct_output_strides[edge.destination.tensor].empty();
      bool complete=false;
      auto local_step=LocalStep::pending;
      if (edge.kind==TransferKind::mpi) {
        if (remote_effects) {
          complete=remote_effects->ready(i);
        } else if (budget && !requests[i] && sends && ready) {
          // MPI ordering is per peer and tag. Independent other peers can
          // advance while a preceding descriptor's producer is still live.
          const auto prior=action.preceding_send;
          if ((!prior || edge_state[*prior]==Edge::done || requests[*prior]) && try_post(i,true,visit)) {
            --budget;
            advanced=true;
          }
        }
        if (!remote_effects) complete=requests[i] && requests[i]->ready();
        if (complete) while_copying(state.context->profile.owner_mpi_ready_during_copy);
      } else if (action.local_slot) {
        if (sends && ready) {
          local_step=state.local_schedule->publish(*action.local_slot,local_generation,
              source({edge.source,edge.bytes}),wave);
          if (local_step==LocalStep::ready && !compute_caller)
            state.context->owner_publications.fetch_add(1,std::memory_order_relaxed);
        } else if (!sends) {
          if (aliases_reader(edge)) {
            const auto* address=state.local_schedule->borrow(*action.local_slot,local_generation);
            if (address) outputs.at(edge.destination.tensor)=static_cast<std::byte*>(const_cast<void*>(address));
            complete=address!=nullptr;
          } else if (layout) {
            if (!can_copy) continue;
            if (const auto* address=state.local_schedule->borrow(*action.local_slot,local_generation)) {
              layout_copies.push_back({edge.destination.tensor,address});
              layout_readers.push_back(*action.local_slot);
              local_step=LocalStep::compute;
            }
          } else if (!state.borrowed || can_copy) {
            if (state.borrowed) allocate_borrowed_output(edge.destination.tensor);
            local_step=state.local_schedule->receive(*action.local_slot,local_generation,
                target({edge.destination,edge.bytes}),edge.local_method,wave);
            if (local_step==LocalStep::ready)
              while_copying(state.context->profile.owner_sdma_ready_during_copy);
          }
        }
      } else if (ready) {
        // A source can also be one of the final readers. This is a local
        // pointer operation and requires no SHM publication.
        const auto* src=source({edge.source,edge.bytes});
        if (aliases_reader(edge)) outputs.at(edge.destination.tensor)=const_cast<std::byte*>(src);
        else if (can_copy) {
          if (state.borrowed) allocate_borrowed_output(edge.destination.tensor);
          if (layout) layout_copies.push_back({edge.destination.tensor,src});
          else direct_copies.push_back({target({edge.destination,edge.bytes}),src,edge.bytes});
          local_step=LocalStep::compute;
        } else continue;
        complete=local_step!=LocalStep::compute;
      }
      if (local_step==LocalStep::compute) {
        copy_edges.push_back(i);
        edge_state[i]=Edge::copying;
        advanced=true;
      }
      if (!complete && local_step!=LocalStep::ready) continue;
      edge_state[i]=Edge::done;
      if (remote_effects && edge.kind==TransferKind::local) remote_effects->ready_local(i);
      --remaining;
      advanced=true;
    }
    return advanced;
  }

  bool has_ready_copy() const noexcept override { return !copy_edges.empty() || copy_ingress; }

  void run_ready_copy() override {
    for (const auto& copy:direct_copies) ops::move_bytes(copy.destination,copy.source,copy.bytes);
    if (state.local_schedule) state.local_schedule->copy(copy_wave);
  }

  void commit_ready_copy() noexcept override {
    auto lock=lock_local_generation();
    if (state.local_schedule) state.local_schedule->commit(copy_wave);
    for (const auto slot:layout_readers)
      state.local_schedule->acknowledge(slot,local_generation,true);
    for (const auto i:copy_edges) {
      edge_state[i]=Edge::done;
      if (remote_effects) remote_effects->ready_local(i);
    }
    remaining-=copy_edges.size();
    copy_edges.clear();
    direct_copies.clear();
    layout_copies.clear();
    layout_readers.clear();
    copy_ingress=false;
  }

  ProgressResult advance_ready(bool compute_caller,bool can_copy,size_t& budget,ReadyVisit& visit) override {
    if (ready_complete.load(std::memory_order_acquire)) return {};
    auto lock=lock_local_generation();
    bool progressed=advance_ready_edges(compute_caller,can_copy,budget,visit);
    // Add a visible ingress to an existing compute wave for a disjoint
    // binding. Other readers still use the generation-held shared source.
    if (can_copy && !pending_ingress.empty() &&
        (!remaining || (coalesce_ingress && !copy_edges.empty()))) {
      const auto queued=std::erase_if(pending_ingress,[&](const auto i) {
        const auto& action=state.ready_edges[i];
        const auto& edge=action.transfer;
        return edge_state[i]==Edge::done &&
            state.local_schedule->materialize(*action.ingress_publication,local_generation,
                target({edge.destination,edge.bytes}),copy_wave);
      });
      copy_ingress|=queued!=0;
      progressed|=queued!=0;
    }
    if (!remaining) {
      if (state.borrowed) {
        ready_complete.store(true,std::memory_order_release);
        return {.progressed=true};
      }
      if (pending_ingress.empty() && !copy_ingress) {
        VisitSlice phase(visit,ReadyPhase::retire);
        if (!local_generation || state.local_schedule->retire(local_generation)) {
          local_generation=0;
          ready_complete.store(true,std::memory_order_release);
          return {.progressed=true};
        }
      }
    }
    if (!progressed && state.local_schedule) state.local_schedule->check_running();
    if (std::chrono::steady_clock::now()>=deadline) {
      state.context->abort_transfer();
      TORCH_CHECK(false,"host-local graph transfer timed out");
    }
    return {.progressed=progressed,.pending=true};
  }

  void finish_ready_edges() {
    PhaseTime timing(state.context->profile.enabled,state.context->profile.ready_wait_ns);
    while (!ready_complete.load(std::memory_order_acquire))
      if (!state.context->advance()) {
        auto& profile=state.context->profile;
        PhaseTime idle(profile.enabled,profile.caller[static_cast<unsigned>(ReadyPhase::no_ready)]);
        std::this_thread::yield();
      }
  }

  void retire_readers() {
    if (!local_generation) return;
    auto& profile=state.context->profile;
    {
      auto lock=state.context->acquire_for_compute();
      auto local_lock=lock_local_generation();
      PhaseTime held(profile.enabled,profile.caller_lock_held_ns);
      PhaseTime timing(profile.enabled,profile.caller[static_cast<unsigned>(ReadyPhase::retire)]);
      for (const auto& action:state.ready_edges)
        if (action.local_slot && action.transfer.destination.rank==state.context->rank &&
            aliases_reader(action.transfer))
          state.local_schedule->acknowledge(*action.local_slot,local_generation);
    }
    for (;;) {
      {
        auto lock=state.context->acquire_for_compute();
        auto local_lock=lock_local_generation();
        PhaseTime held(profile.enabled,profile.caller_lock_held_ns);
        PhaseTime timing(profile.enabled,profile.caller[static_cast<unsigned>(ReadyPhase::retire)]);
        if (state.local_schedule->retire(local_generation)) break;
      }
      if (std::chrono::steady_clock::now()>=deadline) state.context->remote->abort();
      if (!state.context->advance()) {
        PhaseTime idle(profile.enabled,profile.caller[static_cast<unsigned>(ReadyPhase::no_ready)]);
        std::this_thread::yield();
      }
    }
    local_generation=0;
  }

  void exchange_on_host(const LocalExchange& exchange) {
    PhaseTime timing(state.context->profile.enabled,state.context->profile.local_stage_ns);
    std::vector<const void*> sends(exchange.send.size());
    std::vector<void*> receives(exchange.receive.size());
    for (size_t i = 0; i < sends.size(); ++i) {
      if (const auto& slice=exchange.send[i]) sends[i]=source(*slice);
      if (const auto& slice=exchange.receive[i]) receives[i]=target(*slice);
    }
    exchange.plan->execute(receives.data(),sends.data());
  }

  void wait_remote() {
    if (!remote) return;
    PhaseTime timing(state.context->profile.enabled,state.context->profile.remote_wait_ns);
    if (!remote->wait_until(deadline)) state.context->remote->abort();
    remote.reset();
  }

  void publish_outputs() {
    PhaseTime timing(state.context->profile.enabled,state.context->profile.unpack_ns);
    for (size_t i = 0; i < outputs.size(); ++i)
      if (staging->outputs[i].defined()) state.outputs[i].unpack(destination[i],staging->outputs[i]);
  }
};

struct DistributedPlan::GraphTransfer::Binding {
  enum class Grid { none, pack, transfer, unpack };
  struct LayoutCopy {
    std::vector<int64_t> sizes, source, destination;
    std::vector<size_t> boundaries;
    size_t element_bytes=0;

    LayoutCopy() = default;
    LayoutCopy(const Operand& operand, const std::vector<int64_t>& from,
               const std::vector<int64_t>& to, size_t max_lanes, size_t chunk) {
      const auto& shape=operand.layout.sizes;
      const auto [outer,run]=ops::common_contiguous_suffix(shape.data(),from.data(),to.data(),shape.size());
      sizes.assign(shape.begin(),shape.begin()+outer);
      source.assign(from.begin(),from.begin()+outer);
      destination.assign(to.begin(),to.begin()+outer);
      if (outer<shape.size()) {
        sizes.push_back(static_cast<int64_t>(run));
        source.push_back(1);
        destination.push_back(1);
      }
      element_bytes=operand.layout.element_bytes;
      const auto elements=operand.bytes/element_bytes;
      if (!elements) return;
      // Assign entire runs to one lane when the layout has multiple runs.
      // A dense whole-buffer transfer is still divisible among workers.
      const auto grain=run<elements ? run : 1;
      const auto blocks=elements/grain;
      const auto lanes=std::min({max_lanes,blocks,1+(operand.bytes-1)/chunk});
      boundaries.reserve(lanes+1);
      for (size_t lane=0;lane<=lanes;++lane)
        boundaries.push_back((blocks/lanes*lane+std::min(lane,blocks%lanes))*grain);
    }

    void append(std::vector<VecopsByteLayoutCopyV1>& work,void* out,const void* in,size_t lane) const {
      if (lane+1>=boundaries.size()) return;
      work.push_back({out,in,sizes.data(),destination.data(),source.data(),
                      sizes.size(),element_bytes,boundaries[lane],boundaries[lane+1]});
    }
  };
  std::shared_ptr<Invocation> invocation;
  std::vector<VecopsByteCopyRangeV1> work;
  std::vector<VecopsByteLayoutCopyV1> layout_work;
  std::vector<size_t> lane_begin;
  std::vector<LayoutCopy> packs, unpacks, direct_outputs;
  const VecopsByteCopyLaneFnV1 copy;
  const VecopsByteLayoutCopyLaneFnV1 copy_layout;
  const uint32_t max_lanes;
  bool submitted=false;
  bool caller_progresses=false;
  mutable std::atomic<uint32_t> next_copy_lane{0};
  Grid grid_outstanding=Grid::none;

  Binding(std::shared_ptr<const State> plan,uint32_t lanes,VecopsByteCopyLaneFnV1 kernel,
          VecopsByteLayoutCopyLaneFnV1 layout_kernel)
      :invocation(std::make_shared<Invocation>(std::move(plan),true)),
       copy(kernel),copy_layout(layout_kernel),max_lanes(lanes) {
    const auto ranges=invocation->state.ready_edges.size();
    TORCH_CHECK(ranges<=work.max_size()/max_lanes,"oversized graph copy descriptor");
    work.reserve(ranges*max_lanes);
    const auto& storage=*invocation->graph_storage;
    const auto direct=std::count_if(storage.direct_output_strides.begin(),storage.direct_output_strides.end(),
                                    [](const auto& strides){return !strides.empty();});
    if (storage.bytes || direct) {
      const auto layouts=std::max({storage.pack.size(),storage.unpack.size(),size_t(direct)});
      TORCH_CHECK(copy_layout && layouts<=layout_work.max_size()/max_lanes,
                  "strided graph transfer needs a compatible byte layout kernel");
      layout_work.reserve(layouts*max_lanes);
      lane_begin.resize(max_lanes+1);
      const auto& state=invocation->state;
      const auto chunk=state.context->chunk_bytes;
      for (const auto& description:storage.pack) {
        const auto& operand=state.inputs[description.operand];
        packs.emplace_back(operand,operand.layout.strides,description.packed_strides,max_lanes,chunk);
      }
      for (const auto& description:storage.unpack) {
        const auto& operand=state.outputs[description.operand];
        unpacks.emplace_back(operand,description.packed_strides,operand.layout.strides,max_lanes,chunk);
      }
      direct_outputs.resize(state.outputs.size());
      for (size_t i=0;i<direct_outputs.size();++i) {
        const auto& dense=storage.direct_output_strides[i];
        if (!dense.empty()) {
          const auto& operand=state.outputs[i];
          direct_outputs[i]=LayoutCopy(operand,dense,operand.layout.strides,max_lanes,chunk);
        }
      }
    }
  }

  void build_layout_grid(Grid kind) {
    const auto packing=kind==Grid::pack;
    auto& operation=*invocation;
    const auto& storage=*operation.graph_storage;
    const auto& descriptions=packing ? storage.pack : storage.unpack;
    const auto& layouts=packing ? packs : unpacks;
    layout_work.clear();
    for (size_t lane=0; lane<max_lanes; ++lane) {
      lane_begin[lane]=layout_work.size();
      for (size_t part=0;part<descriptions.size();++part) {
        const auto& description=descriptions[part];
        const auto i=description.operand;
        auto* packed=storage.base+description.offset;
        layouts[part].append(layout_work,
            packing ? packed : operation.destination[i],
            packing ? storage.external_inputs[i] : packed,lane);
      }
    }
    lane_begin.back()=layout_work.size();
    grid_outstanding=kind;
  }

  void build_grid() {
    auto& operation=*invocation;
    const auto chunk=operation.state.context->chunk_bytes;
    const auto line=platform::isolation().line_bytes;
    const auto append=[&](const LocalTransferSchedule::CopyRange& range) {
      const auto tasks=std::min<size_t>(max_lanes,1+(range.bytes-1)/chunk);
      auto* output=static_cast<std::byte*>(range.destination);
      auto* input=static_cast<const std::byte*>(range.source);
      size_t begin=0;
      for (size_t t=1; t<=tasks; ++t) {
        auto end=range.bytes/tasks*t+std::min(t,range.bytes%tasks);
        if (t<tasks) {
          const auto position=reinterpret_cast<uintptr_t>(output)+end;
          end-=std::min(end,position%line);
        }
        if (end>begin) work.push_back({output+begin,input+begin,end-begin});
        begin=end;
      }
    };
    work.clear();
    for (const auto& range:operation.direct_copies) append(range);
    for (size_t i=0; i<operation.copy_wave.size(); ++i) append(operation.copy_wave.range(i));
    layout_work.clear();
    if (!operation.layout_copies.empty()) {
      for (size_t lane=0; lane<max_lanes; ++lane) {
        lane_begin[lane]=layout_work.size();
        for (const auto& range:operation.layout_copies) {
          const auto i=range.operand;
          direct_outputs[i].append(layout_work,operation.destination[i],range.source,lane);
        }
      }
      lane_begin.back()=layout_work.size();
    }
    // Keep the whole team on copies that make an input visible to host peers.
    // A direct producer publishes its receipt without reserving a copy edge.
    caller_progresses=layout_work.empty() && max_lanes>1 && !work.empty() && operation.remote_effects &&
        operation.remote_effects->caller_can_progress() &&
        std::none_of(operation.copy_edges.begin(),operation.copy_edges.end(),[&](size_t i) {
          const auto& action=operation.state.ready_edges[i];
          return action.local_slot && action.transfer.source.rank==operation.state.context->rank &&
              !action.transfer.source.output;
        });
    if (caller_progresses) next_copy_lane.store(0,std::memory_order_relaxed);
    grid_outstanding=Grid::transfer;
  }

  GraphTransfer::Step submit_ready() {
    auto& operation=*invocation;
    auto& context=*operation.state.context;
    operation.start_ready_edges();
    if (const auto& progress=context.progress; progress && !progress->dedicated())
      progress->poll_between_kernels();
    advance(false,true);
    if (!operation.has_ready_copy()) return GraphTransfer::Step::complete;
    build_grid();
    return GraphTransfer::Step::grid;
  }

  void advance(bool commit,bool reserve) {
    auto& operation=*invocation;
    auto& context=*operation.state.context;
    ReadyVisit visit(context.profile.enabled ? &context.profile.caller : nullptr);
    if (commit) operation.commit_ready_copy();
    auto budget=context.progress ? context.progress->submit_budget() : 0;
    const auto result=operation.advance_ready(true,reserve,budget,visit);
    visit.finish(result.progressed);
  }

  void retire() noexcept {
    submitted=false;
    invocation->state.context->retire_graph();
  }
};

DistributedPlan::GraphTransfer::GraphTransfer(std::shared_ptr<const State> state,uint32_t max_lanes,
    VecopsByteCopyLaneFnV1 kernel,VecopsByteLayoutCopyLaneFnV1 layout_kernel)
    :binding_(std::make_unique<Binding>(std::move(state),max_lanes,kernel,layout_kernel)) {}

DistributedPlan::GraphTransfer::~GraphTransfer() { close(); }

const std::vector<RankTransferEffect>& DistributedPlan::GraphTransfer::rank_effects() const noexcept {
  return binding_->invocation->state.ready_edges;
}

int DistributedPlan::GraphTransfer::rank() const noexcept {
  return binding_->invocation->state.context->rank;
}

std::size_t DistributedPlan::GraphTransfer::workspace_bytes() const noexcept {
  return binding_->invocation->graph_storage->bytes;
}

std::size_t DistributedPlan::GraphTransfer::workspace_alignment() const noexcept {
  return binding_->invocation->graph_storage->alignment;
}

void DistributedPlan::GraphTransfer::bind_workspace(void* memory,std::size_t bytes) {
  auto& storage=*binding_->invocation->graph_storage;
  TORCH_CHECK(!binding_->submitted &&
      ((!memory && !bytes) || (memory && bytes>=storage.bytes &&
       reinterpret_cast<uintptr_t>(memory)%storage.alignment==0)),
      "invalid strided graph transfer workspace");
  storage.base=static_cast<std::byte*>(memory);
}

bool DistributedPlan::GraphTransfer::supports_direct_source() const noexcept {
  const auto& state=binding_->invocation->state;
  return state.context->mixed() && is_gather(state.kind);
}

bool DistributedPlan::GraphTransfer::accepts_producer_pool(const std::string& pool) const {
  const auto& state=binding_->invocation->state;
  return state.local_schedule &&
      state.local_schedule->accepts_producer_pool(state.direct_source_slots,pool);
}

std::size_t DistributedPlan::GraphTransfer::direct_source_bytes() const noexcept {
  const auto& state=binding_->invocation->state;
  if (!supports_direct_source() || !state.has_local_source_reader || state.inputs.size()!=1 ||
      !state.inputs.front().is_contiguous || !state.local_schedule)
    return 0;
  return state.inputs.front().bytes;
}

void DistributedPlan::GraphTransfer::bind_direct_source(const SharedWorkspaceRange& range,void* address) {
  auto& operation=*binding_->invocation;
  const auto bytes=direct_source_bytes();
  TORCH_CHECK(bytes && !binding_->submitted && !operation.producers,
              "graph transfer does not admit a new shared producer");
  operation.producers=operation.state.local_schedule->bind_producers(
      operation.state.direct_source_slots,range,address,bytes);
  operation.direct_source=address;
}

bool DistributedPlan::GraphTransfer::has_direct_source() const noexcept {
  return binding_->invocation->direct_source!=nullptr;
}

bool DistributedPlan::GraphTransfer::stages_operand(bool output,std::size_t operand) const noexcept {
  const auto& operation=*binding_->invocation;
  const auto& storage=*operation.graph_storage;
  const auto& operands=output ? operation.state.outputs : operation.state.inputs;
  const auto& offsets=output ? storage.output_offsets : storage.input_offsets;
  return !operands[operand].bytes || offsets[operand].has_value();
}

bool DistributedPlan::GraphTransfer::direct_layout_output(std::size_t operand) const noexcept {
  const auto& strides=binding_->invocation->graph_storage->direct_output_strides;
  return operand<strides.size() && !strides[operand].empty();
}

std::vector<DistributedPlan::GraphTransfer::LayoutEffect>
DistributedPlan::GraphTransfer::layout_effects(bool pack) const {
  const auto& operation=*binding_->invocation;
  const auto& storage=*operation.graph_storage;
  const auto& operands=pack ? operation.state.inputs : operation.state.outputs;
  const auto& descriptions=pack ? storage.pack : storage.unpack;
  std::vector<LayoutEffect> result;
  result.reserve(descriptions.size());
  for (const auto& description:descriptions) {
    const auto& operand=operands[description.operand];
    const Layout dense{operand.layout.sizes,description.packed_strides,operand.layout.element_bytes};
    result.push_back({description.operand,description.offset,operand.bytes,
                      pack ? operand.layout : dense,pack ? dense : operand.layout});
  }
  return result;
}

DistributedPlan::GraphTransfer::Step DistributedPlan::GraphTransfer::submit(
    void* const* outputs,const void* const* inputs) {
  auto& binding=*binding_;
  auto& operation=*binding.invocation;
  auto& context=*operation.state.context;
  TORCH_CHECK(!binding.submitted && !context.closed.load(std::memory_order_acquire),
              "graph transfer admission is closed or already active");
  TORCH_CHECK(!context.mixed() || context.progress->dedicated() || context.progress->on_owner(),
              "cooperative graph submission must run on the MPI owner");
  TORCH_CHECK(!operation.direct_source || inputs[0]==operation.direct_source,
              "graph transfer input lost its bound shared producer");
  context.admit_graph();
  binding.submitted=true;
  operation.bind(outputs,inputs);
  if (operation.graph_storage->pack.empty()) return binding.submit_ready();
  binding.build_layout_grid(Binding::Grid::pack);
  return Step::grid;
}

DistributedPlan::GraphTransfer::Step DistributedPlan::GraphTransfer::publish_submit_grid() {
  auto& binding=*binding_;
  auto& operation=*binding.invocation;
  TORCH_CHECK(binding.submitted && binding.grid_outstanding!=Binding::Grid::none,
              "graph submission has no completed grid");
  const auto prior=std::exchange(binding.grid_outstanding,Binding::Grid::none);
  if (prior==Binding::Grid::pack) return binding.submit_ready();
  binding.advance(true,false);
  const auto& progress=operation.state.context->progress;
  if (progress && !progress->dedicated()) progress->poll_between_kernels();
  return Step::complete;
}

DistributedPlan::GraphTransfer::Step DistributedPlan::GraphTransfer::await() {
  auto& binding=*binding_;
  auto& operation=*binding.invocation;
  TORCH_CHECK(binding.submitted,"graph transfer await has no submission");
  const auto prior=std::exchange(binding.grid_outstanding,Binding::Grid::none);
  if (prior!=Binding::Grid::unpack)
    binding.advance(prior==Binding::Grid::transfer,true);
  if (operation.ready_complete.load(std::memory_order_acquire)) {
    if (prior!=Binding::Grid::unpack && !operation.graph_storage->unpack.empty()) {
      binding.build_layout_grid(Binding::Grid::unpack);
      return Step::grid;
    }
    operation.release_graph_epoch();
    binding.retire();
    return Step::complete;
  }
  if (!operation.has_ready_copy()) return Step::pending;
  binding.build_grid();
  return Step::grid;
}

int32_t DistributedPlan::GraphTransfer::copy_lane(const VecopsTeamContextV1& team,VecopsError* error) const noexcept {
  const auto& binding=*binding_;
  if (binding.grid_outstanding==Binding::Grid::none) return VECOPS_STATUS_INVALID_ARGUMENT;
  if (!binding.layout_work.empty() && team.worker_id<binding.max_lanes) {
    const auto first=binding.lane_begin[team.worker_id];
    const auto last=binding.lane_begin[team.worker_id+1];
    if (first!=last) {
      const auto status=binding.copy_layout(binding.layout_work.data()+first,last-first,&team,error);
      if (status!=VECOPS_STATUS_OK) return status;
    }
  }
  if (binding.grid_outstanding!=Binding::Grid::transfer) return VECOPS_STATUS_OK;
  auto worker=team.worker_id;
  auto width=team.worker_count;
  if (binding.caller_progresses && width>1) {
    // The existing resident wait loop polls on the physical caller. No grid
    // participant waits on that caller or assumes it has logical lane zero.
    if (binding.invocation->state.context->progress->on_owner()) return VECOPS_STATUS_OK;
    worker=binding.next_copy_lane.fetch_add(1,std::memory_order_relaxed);
    --width;
  }
  const auto lanes=std::min<size_t>(width,binding.work.size());
  if (worker>=lanes) return VECOPS_STATUS_OK;
  const auto first=binding.work.size()*worker/lanes;
  const auto last=binding.work.size()*(worker+1)/lanes;
  return binding.copy(binding.work.data()+first,last-first,&team,error);
}

void DistributedPlan::GraphTransfer::close() noexcept {
  auto& binding=*binding_;
  if (!binding.submitted) return;
  // Do not issue an unsubmitted transfer or publish a cancelled copy wave.
  // A posted provider request or visible SHM receipt can have observers on
  // other ranks. If ownership cannot be proven, abort before releasing slots.
  try {
    if (binding.invocation->cancel_graph_epoch()) {
      binding.grid_outstanding=Binding::Grid::none;
      binding.retire();
      return;
    }
  } catch (...) {
    // Treat an unproven retirement the same as a visible transfer.
  }
  auto& operation=*binding.invocation;
  operation.state.context->abort_transfer();
  if (operation.local_generation) {
    auto lock=operation.lock_local_generation();
    operation.state.local_schedule->stop_device_access(operation.local_generation);
  }
  binding.grid_outstanding=Binding::Grid::none;
  binding.retire();
}

std::unique_ptr<DistributedPlan::GraphTransfer> DistributedPlan::prepare_graph_transfer(
    uint32_t max_lanes,VecopsByteCopyLaneFnV1 kernel,VecopsByteLayoutCopyLaneFnV1 layout_kernel) const {
  if (!max_lanes || !kernel || !supports_graph_transfer()) return {};
  auto lowered=state_->ready_mode ? state_ : std::make_shared<State>(*state_,State::RouteView::incident);
  return std::unique_ptr<GraphTransfer>(new GraphTransfer(std::move(lowered),max_lanes,kernel,layout_kernel));
}

bool DistributedPlan::supports_graph_transfer() const noexcept {
  return !state_->borrowed && (state_->ready_mode || state_->can_negotiate_rank_ranges());
}

bool DistributedPlan::supports_local_graph_transfer(const Specification& spec) noexcept {
  return (spec.operation==Operation::AllGather && spec.gather_route) ||
      spec.operation==Operation::AllToAll || spec.operation==Operation::Broadcast;
}

std::unique_ptr<DistributedPlan::GraphTransfer> DistributedPlan::prepare_local_graph_transfer(
    std::shared_ptr<DistributedContext> context,const Specification& spec,uint32_t max_lanes,
    VecopsByteCopyLaneFnV1 kernel,VecopsByteLayoutCopyLaneFnV1 layout_kernel) {
  if (!max_lanes || !kernel || !context || context->mixed() || !supports_local_graph_transfer(spec)) return {};
  // An explicit native relay policy must still run through that native plan.
  std::string kind=spec.operation==Operation::AllGather ? "all_gather" :
      spec.operation==Operation::AllToAll ? "all_to_all" : "broadcast";
  auto state=std::make_shared<State>(std::move(context),spec,std::move(kind),std::vector<int64_t>{},false,
                                     State::Preparation::local_graph);
  return std::unique_ptr<GraphTransfer>(new GraphTransfer(std::move(state),max_lanes,kernel,layout_kernel));
}

DistributedPlan::DistributedPlan(std::shared_ptr<DistributedContext> context, const Specification& spec,
                                 std::string kind, std::vector<int64_t> counts,bool borrow)
    : state_(std::make_shared<State>(std::move(context), spec, std::move(kind), counts,borrow)) {}
DistributedPlan::~DistributedPlan() = default;

const TransferPlan& DistributedPlan::route() const noexcept {return state_->route;}

std::shared_ptr<DistributedPlan::Invocation> DistributedPlan::start(void* const* outputs,
    const void* const* inputs,bool outputs_use_default_cpu_storage) {
  TORCH_CHECK(!state_->context->closed.load(std::memory_order_acquire),
              "VecOps communication was already stopped");
  auto invocation = std::make_shared<Invocation>(state_,outputs,inputs,outputs_use_default_cpu_storage);
  if (state_->barrier) state_->barrier->execute(nullptr,nullptr);
  if (state_->ready_mode) {
    state_->context->admit(invocation);
    state_->context->advance();
  } else invocation->post_exchange();
  return invocation;
}

void DistributedPlan::finish(Invocation& invocation) {
  if (state_->barrier) {
    if (state_->context->mixed()) {
      invocation.wait_remote();
      state_->barrier->execute(nullptr,nullptr);
    }
    return;
  }
  if (state_->ready_mode) {
    invocation.finish_ready_edges();
  } else {
    invocation.exchange_on_host(*state_->local_exchange);
    invocation.wait_remote();
  }
  invocation.publish_outputs();
}

void DistributedPlan::execute(void* const* outputs, const void* const* inputs,
                             bool outputs_use_default_cpu_storage) {
  auto invocation = start(outputs,inputs,outputs_use_default_cpu_storage);
  finish(*invocation);
}

void DistributedPlan::consume(const void* const* inputs,
    const std::function<void(const void* const*,size_t)>& consumer) {
  TORCH_CHECK(state_->borrowed,"planned communication does not admit borrowed readers");
  auto invocation=start(nullptr,inputs);
  invocation->finish_ready_edges();
  std::vector<const void*> views(invocation->outputs.begin(),invocation->outputs.end());
  try {
    consumer(views.data(), views.size());
  } catch (...) {
    invocation->retire_readers();
    throw;
  }
  invocation->retire_readers();
}


} // namespace vecops::comm::torch_bridge
