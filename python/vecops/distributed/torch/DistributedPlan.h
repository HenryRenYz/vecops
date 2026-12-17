// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once

#include "Transport.h"
#include "vecops/comm/Communication.h"
#include "vecops/comm/Progress.h"
#include "vecops/comm/TransferPlan.h"
#include "vecops/ops/ByteTransferAbi.h"

#include <ATen/core/Tensor.h>
#include <array>
#include <atomic>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <set>

namespace vecops::comm::torch_bridge {


enum class ReadyPhase : unsigned { scan, enqueue, copy, retire, no_ready, count };
using ReadyTiming=std::array<std::atomic<uint64_t>,static_cast<unsigned>(ReadyPhase::count)>;
class ReadyVisit;

struct EagerOperandStorage {
  bool default_cpu_outputs = false;
  bool private_allocations = false;
};

class GraphRemoteProgress {
public:
  virtual ~GraphRemoteProgress() = default;
  virtual ProgressResult advance(std::size_t& submit_budget) noexcept = 0;
};

class ReadyAdvance {
public:
  virtual ~ReadyAdvance() = default;
  virtual void start_ready_edges() = 0;
  // Reserve copy work under the context lock. Only its compute caller runs
  // the prepared copy; readiness is committed after returning to the lock.
  virtual ProgressResult advance_ready(bool compute_caller, bool can_copy,
                                       std::size_t& budget, ReadyVisit&) = 0;
  virtual bool has_ready_copy() const noexcept = 0;
  virtual void run_ready_copy() = 0;
  virtual void commit_ready_copy() noexcept = 0;
};

struct DistributedContext final : ProgressSource {
  struct Profile {
    bool enabled = false;
    int owner_tid = -1;
    std::atomic<uint64_t> bind_ns{0}, enqueue_ns{0}, local_stage_ns{0};
    std::atomic<uint64_t> ingress_shared_receives{0}, ingress_spilled_receives{0};
    std::atomic<uint64_t> remote_wait_ns{0}, ready_wait_ns{0}, unpack_ns{0};
    ReadyTiming caller{}, owner{};
    std::atomic<uint64_t> caller_acquire_ns{0}, caller_cooperative_ns{0}, caller_lock_held_ns{0};
    std::atomic<uint64_t> caller_attempts{0}, caller_contentions{0}, caller_contended_acquire_ns{0};
    std::atomic<uint64_t> owner_attempts{0}, owner_failures{0}, owner_contention_ns{0};
    std::atomic<uint64_t> owner_acquisitions{0}, owner_deferrals{0}, owner_lock_held_ns{0};
    std::atomic<uint64_t> owner_no_progress_skips{0};
    std::atomic<bool> cpu_copy_running{false};
    std::atomic<uint64_t> owner_visits_during_copy{0}, owner_mpi_ready_during_copy{0};
    std::atomic<uint64_t> owner_sdma_ready_during_copy{0};
    std::atomic<uint64_t> graph_owner_slots_visited{0}, graph_owner_peak_active{0};
  } profile;

  struct EagerScratch {
    std::vector<at::Tensor> inputs, outputs;
  };

  ~DistributedContext() override;
  std::shared_ptr<Communicator> local;
  std::shared_ptr<RemoteTransport> remote;
  std::shared_ptr<ProgressExecutor> progress;
  // The local communicator retains this synchronous compute team. Transport
  // progress never dispatches its payload kernels.
  const VecopsThreadPoolV1* compute_executor = nullptr;
  uint32_t compute_lanes = 1;
  std::vector<RankLocation> locations;
  std::vector<int> local_members;
  std::vector<int> representatives;
  std::shared_ptr<const TransferCostModel> transfer_cost;
  std::shared_ptr<const TransferCostModel> native_cost;
  std::map<std::string,std::shared_ptr<LocalTransferSchedule>> local_schedules;
  std::size_t chunk_bytes = 256 << 10;
  int rank;
  std::chrono::milliseconds timeout;
  int next_tag = 0;
  std::atomic<bool> closed{false};
  std::atomic<uint64_t> point_to_point_generation{0};
  std::atomic<uint64_t> owner_publications{0};
  std::mutex tag_mutex;
  std::mutex progress_mutex;
  std::vector<std::weak_ptr<ReadyAdvance>> pending;
  std::set<int> active_tags;

  bool mixed() const noexcept { return static_cast<bool>(remote); }
  int local_peer(int rank) const noexcept;
  int reserve_tag();
  void release_tag(int tag) noexcept;
  bool agree_remote_preparation(int tag, bool local_success, uint64_t signature=0);
  std::unique_lock<std::mutex> acquire_for_compute();
  void admit(const std::shared_ptr<ReadyAdvance>&);
  bool advance();
  ProgressResult advance(std::size_t budget) noexcept override;
  void drain_ready_work();
  void admit_graph();
  void retire_graph() noexcept;
  void stop_graph_admission();
  void activate_graph_effects(const std::shared_ptr<GraphRemoteProgress>&);
  void deactivate_graph_effects(const GraphRemoteProgress&) noexcept;
  void attach_progress();
  void detach_progress();
  void abort_transfer() noexcept;
  // Only completed eager invocations return private scratch. Keep
  // one idle bundle per context, independent of the plan cache.
  std::unique_ptr<EagerScratch> take_eager_scratch();
  void cache_eager_scratch(std::unique_ptr<EagerScratch>);
  void mark_closed();

private:
  std::mutex eager_scratch_mutex_;
  std::unique_ptr<EagerScratch> idle_eager_scratch_;
  // Once a compute caller is waiting for the readiness lock, the owner yields
  // this DAG visit. Provider progress sources remain independently runnable.
  std::atomic<unsigned> waiting_compute_{0};
  std::atomic<bool> eager_pending_{false};
  std::atomic<uint64_t> eager_change_epoch_{0};
  uint64_t owner_eager_epoch_=0;
  uint64_t owner_source_epoch_=0;
  unsigned owner_retry_interval_=0;
  unsigned owner_skip_turns_=0;
  static constexpr unsigned admission_closed = 1u << (sizeof(unsigned) * 8 - 1);
  std::atomic<unsigned> graph_admission_{0};
  std::mutex graph_effects_mutex_;
  std::vector<std::shared_ptr<GraphRemoteProgress>> graph_effects_;
  std::atomic<uint64_t> graph_effects_epoch_{0};
  uint64_t graph_owner_epoch_=0;
  std::vector<std::shared_ptr<GraphRemoteProgress>> graph_visit_;
  std::size_t graph_first_=0;
  bool compute_copy_reserved_ = false;
  bool attached_ = false;
  std::chrono::steady_clock::time_point owner_waiting_since_{};
  ProgressResult advance_admitted(std::size_t budget, std::shared_ptr<ReadyAdvance>* copy = nullptr);
  ProgressResult advance_graph_effects(std::size_t&);
};

std::shared_ptr<const TransferPlan> plan_native_gather(
    const DistributedContext&,const Specification&,bool borrowed);

struct RankTransferEffect {
  PlannedTransfer transfer;
  std::optional<std::size_t> local_slot;
  std::optional<std::size_t> ingress_publication;
  std::optional<std::size_t> preceding_send;
};

// The same logical preparation is used by c10d and by a reused graph binding.
// The local steps lower into existing Communicator copy/SDMA plans.
class DistributedPlan {
public:
  struct State;
  struct Invocation;
  class GraphTransfer {
  public:
    enum class Step { pending, complete, grid };
    struct LayoutEffect {
      std::size_t operand,workspace_offset,bytes;
      Layout source;
      Layout target;
    };
    ~GraphTransfer();
    Step submit(void* const* outputs, const void* const* inputs);
    Step publish_submit_grid();
    Step await();
    int32_t copy_lane(const VecopsTeamContextV1&,VecopsError*) const noexcept;
    std::size_t workspace_bytes() const noexcept;
    std::size_t workspace_alignment() const noexcept;
    void bind_workspace(void*,std::size_t);
    bool supports_direct_source() const noexcept;
    std::vector<std::string> producer_pools(std::span<const std::string>) const;
    /** Size of a complete input shard that can publish from graph-owned
     * backing with the current local route and exact remote transport mode. */
    std::size_t direct_source_bytes() const noexcept;
    void bind_direct_source(const memory::model::BackingRange&,void*);
    bool has_direct_source() const noexcept;
    bool stages_operand(bool output,std::size_t operand) const noexcept;
    bool direct_layout_output(std::size_t operand) const noexcept;
    std::vector<LayoutEffect> layout_effects(bool pack) const;
    void close() noexcept;
    const std::vector<RankTransferEffect>& rank_effects() const noexcept;
    const PlannedTransfer& logical_edge(std::size_t effect) const noexcept;
    const TransferPlan& route() const noexcept;
    int rank() const noexcept;

  private:
    GraphTransfer(std::shared_ptr<const State>,uint32_t,VecopsByteCopyLaneFnV1,VecopsByteLayoutCopyLaneFnV1);
    struct Binding;
    std::unique_ptr<Binding> binding_;
    friend class DistributedPlan;
  };
  DistributedPlan(std::shared_ptr<DistributedContext>, const Specification&, std::string kind,
                  std::vector<int64_t> counts, bool borrow = false);
  ~DistributedPlan();
  std::shared_ptr<Invocation> start(void* const* outputs, const void* const* inputs,
                                    EagerOperandStorage storage = {});
  void finish(Invocation&);
  void execute(void* const* outputs, const void* const* inputs,
               EagerOperandStorage storage = {});
  bool can_attach_eager_copies() const noexcept;
  const TransferPlan& route() const noexcept;
  bool supports_graph_transfer() const noexcept;
  std::unique_ptr<GraphTransfer> prepare_graph_transfer(uint32_t,VecopsByteCopyLaneFnV1,
                                                       VecopsByteLayoutCopyLaneFnV1) const;
  /** Prepare a host-local transfer for the same graph executor as a mixed
   * operation. The communicator's eager/resident collective remains intact. */
  static bool supports_local_graph_transfer(const Specification&) noexcept;
  static std::unique_ptr<GraphTransfer> prepare_local_graph_transfer(
      std::shared_ptr<DistributedContext>,const Specification&,const std::vector<int64_t>&,uint32_t,
      VecopsByteCopyLaneFnV1,VecopsByteLayoutCopyLaneFnV1);
  void consume(const void* const* inputs,
               const std::function<void(const void* const*,size_t)>& consumer);

private:
  std::shared_ptr<State> state_;
};

} // namespace vecops::comm::torch_bridge
