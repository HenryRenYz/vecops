// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
//
//

#ifndef VECOPS_EXECUTION_WORKSPACE_CONTEXT_H
#define VECOPS_EXECUTION_WORKSPACE_CONTEXT_H

/**
 * @file vecops/execution/WorkspaceContext.h
 * @brief Kernel-call workspace authority with dynamic, trace, describe and replay modes.
 *
 * `WorkspaceContext` is the object intended to become the first argument of a
 * compiler-managed `__kernel__`. A default context services requests from an
 * optional caller-provided fast arena and spills preferred requests to aligned
 * host storage. Trace mode performs the same real allocations while recording
 * a pointer-free plan. Describe records the plan without obtaining any backing
 * storage. Replay resolves stable sites from a bound plan.
 *
 * The context is intentionally single-threaded. Parallel regions must fork one
 * logical worker context per worker; they must not race on this object.
 */

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <list>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "vecops/execution/details/LexicalScope.h"
#include "vecops/Assertion.h"
#include "vecops/execution/Parallel.h"
#include "vecops/execution/WorkspaceArena.h"
#include "vecops/execution/BufferPlan.h"
#include "vecops/execution/WorkspaceTensor.h"
#include "vecops/kernel/Workspace.h"
#include "vecops/runtime/CallAbi.h"

namespace vecops::execution {

namespace source_plan_details {
class WorkspaceState;
}

/** Non-owning ordered metadata for one synchronous workspace invocation.
 * The same observation sequence keys replay and describes the logical plan.
 */
struct WorkspaceAxes {
  std::span<const AxisContract> values;

  template <typename Sink>
  void operator()(Sink& sink) const {
    for (const auto& value : values)
      sink.observe_axis(value);
  }
};

struct TraceWorkspaceTag {};
inline constexpr TraceWorkspaceTag trace_workspace{};
struct DescribeWorkspaceTag {};
inline constexpr DescribeWorkspaceTag describe_workspace{};

class WorkspaceContext {
public:
  using Scope = details::LexicalScope<WorkspaceContext>;
  friend Scope;

  /**
   * Typed persistent-binding authority passed only to `serial_use()`.
   *
   * Its worker tensors retain dynamic spill ownership after the construction
   * scope closes. Arena-backed tensors remain non-owning views into the
   * planned slot, whose lexical lifetime is still recorded by that scope.
   */
  class SerialUseAuthority {
  public:
    SerialUseAuthority(const SerialUseAuthority&) = delete;
    SerialUseAuthority& operator=(const SerialUseAuthority&) = delete;

    /** Bind a statically replicated worker tensor with an explicit layout. */
    template <typename T, nint_t Replicas, ::vecops::tensor::LayoutLike Layout>
      requires(Replicas > 0)
    auto worker_tensor(std::string_view local_name, Layout&& layout, WorkspaceTensorOptions options = {}) {
      return owner_->template worker_tensor_impl<T>(local_name, meta::cint<Replicas>, std::forward<Layout>(layout),
                                                    options, true);
    }

    /** Bind a statically replicated contiguous worker tensor. */
    template <typename T, nint_t Replicas, typename Shape>
      requires(Replicas > 0 && ::vecops::tensor::is_shape_v<std::remove_cvref_t<Shape>>)
    auto worker_tensor(std::string_view local_name, Shape&& shape, WorkspaceTensorOptions options = {}) {
      return this->template worker_tensor<T, Replicas>(
        local_name, ::vecops::tensor::make_layout(std::forward<Shape>(shape)), options);
    }

    /** Bind a statically replicated worker tensor with explicit strides. */
    template <typename T, nint_t Replicas, typename Shape, typename Strides>
      requires(Replicas > 0 && ::vecops::tensor::is_shape_v<std::remove_cvref_t<Shape>> &&
               ::vecops::tensor::is_strides_v<std::remove_cvref_t<Strides>>)
    auto worker_tensor(std::string_view local_name, Shape&& shape, Strides&& strides,
                       WorkspaceTensorOptions options = {}) {
      return this->template worker_tensor<T, Replicas>(
        local_name, ::vecops::tensor::make_layout(std::forward<Shape>(shape), std::forward<Strides>(strides)), options);
    }

  private:
    friend class WorkspaceContext;
    explicit SerialUseAuthority(WorkspaceContext& owner)
      : owner_(&owner) {
    }

    WorkspaceContext* owner_;
  };

  /** Dynamic mode. Requests use the supplied fast/slow arenas while they fit. */
  explicit WorkspaceContext(std::string recipe = "kernel", void* fast_base = nullptr, nint_t fast_capacity = 0,
                            void* slow_base = nullptr, nint_t slow_capacity = 0,
                            const VecopsExecutionContext* execution_context = nullptr);

  /** Trace mode: execute dynamically and retain a logical allocation plan. */
  WorkspaceContext(TraceWorkspaceTag, std::string recipe, DecisionFingerprint fingerprint = {},
                   void* fast_base = nullptr, nint_t fast_capacity = 0, void* slow_base = nullptr,
                   nint_t slow_capacity = 0, const VecopsExecutionContext* execution_context = nullptr,
                   nint_t resolved_parallelism = 0);

  /** Metadata-only mode. Requests return size and stride with a null base. */
  WorkspaceContext(DescribeWorkspaceTag, std::string recipe, DecisionFingerprint fingerprint = {},
                   const VecopsExecutionContext* execution_context = nullptr, nint_t resolved_parallelism = 0);

  /** Replay mode over an already placed and bound plan. */
  WorkspaceContext(std::string recipe, const BoundBufferPlan& replay,
                   const VecopsExecutionContext* execution_context = nullptr, nint_t resolved_parallelism = 0);

  /** Release owned blocks, trace and scope state in the shared runtime. */
  ~WorkspaceContext();

  WorkspaceContext(const WorkspaceContext&) = delete;
  WorkspaceContext& operator=(const WorkspaceContext&) = delete;
  WorkspaceContext(WorkspaceContext&&) = delete;
  WorkspaceContext& operator=(WorkspaceContext&&) = delete;

  /** Rebind call-scoped execution services before a cached replay invocation. */
  void bind_execution_context(const VecopsExecutionContext* context, nint_t resolved_parallelism = 0) noexcept {
    parallelism_ = 1;
    thread_pool_ = nullptr;
    allocation_observer_ = nullptr;
    workspace_provider_ = nullptr;
    if (context == nullptr)
      return;
    if (context->struct_size >= offsetof(VecopsExecutionContext, workspace_provider)+sizeof(context->workspace_provider))
      workspace_provider_=context->workspace_provider;
    if (context->struct_size >= offsetof(VecopsExecutionContext, thread_pool) + sizeof(context->thread_pool))
      thread_pool_ = context->thread_pool;
    parallelism_ = resolved_parallelism > 0 ? resolved_parallelism : execution_parallelism(context);
    if (context->struct_size >=
        offsetof(VecopsExecutionContext, allocation_observer) + sizeof(context->allocation_observer))
      allocation_observer_ = context->allocation_observer;
  }

  /** Borrow the call-scoped allocation observer for instrumented scratch. */
  [[nodiscard]] const VecopsAllocationObserverV1* allocation_observer() const noexcept {
    return allocation_observer_;
  }

  /** Effective logical parallelism captured from this call's execution context. */
  [[nodiscard]] nint_t parallelism() const noexcept { return parallelism_; }

  [[nodiscard]] static nint_t execution_parallelism(const VecopsExecutionContext* context) noexcept {
    if (!context)
      return 1;
    const auto requested = context->struct_size >=
        offsetof(VecopsExecutionContext, requested_threads) + sizeof(context->requested_threads)
      ? static_cast<nint_t>(context->requested_threads) : 0;
    if (requested == 1)
      return 1;
    const auto* pool = context->struct_size >= offsetof(VecopsExecutionContext, thread_pool) + sizeof(context->thread_pool)
      ? context->thread_pool : nullptr;
    const auto available = execution::max_parallelism(pool);
    return requested > 0 ? std::min(requested, available) : available;
  }

  /** Borrow the call's executor; allocation authority remains single-threaded. */
  [[nodiscard]] const VecopsThreadPoolV1* thread_pool() const noexcept {
    return thread_pool_;
  }

  /**
   * Execute logical tasks through this call's embedding executor. Supplying a
   * positive template argument makes the task count part of kernel codegen;
   * omitting it uses the call's captured effective parallelism.
   */
  template <nint_t Parallelism = 0, typename Fn>
  void parallel_tasks(Fn&& body) const {
    if constexpr (Parallelism > 0) {
      execution::parallel_tasks<Parallelism>(thread_pool_, std::forward<Fn>(body));
    } else {
      execution::parallel_tasks(thread_pool_, parallelism(), std::forward<Fn>(body));
    }
  }

  /**
   * Execute exactly @p Parallelism logical lanes through this call's executor.
   *
   * A lane is a stable scratch-replica identity, not necessarily a physical
   * thread. Prefer this API over `parallel_tasks` in new kernels whose work is
   * naturally expressed as one invocation per logical lane.
   */
  template <nint_t Parallelism, typename Fn>
  void parallel_lanes(Fn&& body) const {
    execution::parallel_lanes<Parallelism>(thread_pool_, std::forward<Fn>(body));
  }

  /**
   * Execute `[begin, end)` as fixed-size range programs on static logical
   * lanes. The callback receives `(TaskContext<Parallelism>, RangeWorkItem)`;
   * one lane may execute several range programs while retaining its worker
   * tensor replica. The common task-partition planner balances programs and
   * omits empty lanes while preserving Meta information from the range.
   */
  template <nint_t Parallelism, meta::ValueInput Begin, meta::ValueInput End, meta::ValueInput Chunk, typename Fn>
  void parallel_for(Begin&& begin, End&& end, Chunk&& chunk, Fn&& body) const {
    execution::parallel_for<Parallelism>(thread_pool_, std::forward<Begin>(begin), std::forward<End>(end),
                                         std::forward<Chunk>(chunk), std::forward<Fn>(body));
  }

  Scope serial_scope(std::string_view name) {
    VECOPS_ASSERT(!finished_, "cannot enter a finished workspace context");
    VECOPS_ASSERT(!name.empty(), "workspace scope name must not be empty");
    auto path_hash = buffer_plan_details::hash("/", frames_.back().path_hash);
    path_hash = buffer_plan_details::hash(name, path_hash);
    std::optional<BufferTrace::Scope> trace_scope;
    if (trace_ != nullptr)
      trace_scope.emplace(trace_->serial_scope(name));
    frames_.push_back(Frame{path_hash, fast_.mark(), slow_.mark(), owned_.size(), std::move(trace_scope)});
    return Scope{this, frames_.size() - 1};
  }

  /**
   * Construct one globally serial phase whose scratch may share placement.
   *
   * The factory receives a typed binding authority. Scratch allocated through
   * it is persistent enough for the returned prepared object to execute after
   * this construction scope closes, while trace/replay placement observes the
   * short lexical lifetime and may color sequential phase sites together.
   * Every logical lane must leave one such phase before any lane enters a
   * sibling phase (normally by a team barrier). Per-lane pipelines must use
   * ordinary independent `worker_tensor` sites because differently-sized
   * colored sites can have different replica strides.
   */
  template <typename Factory>
  VECOPS_INLINE auto serial_use(std::string_view name, Factory&& factory) {
    auto scope = serial_scope(name);
    SerialUseAuthority authority{*this};
    return std::invoke(std::forward<Factory>(factory), authority);
  }

  /** Allocate one stable semantic site in the active lexical scope. */
  BoundBufferSlot request(std::string_view local_name, BufferAllocationRequest request) {
    return allocate_site(local_name, request, false);
  }

  /** Allocate a typed writable tensor with an explicit layout. */
  template <typename T, ::vecops::tensor::LayoutLike Layout>
  auto tensor(std::string_view local_name, Layout&& layout, WorkspaceTensorOptions options = {}) {
    using L = std::remove_cvref_t<Layout>;
    L stable_layout = std::forward<Layout>(layout);
    const nint_t bytes = workspace_tensor_details::storage_bytes<T>(stable_layout);
    const nint_t alignment = workspace_tensor_details::allocation_alignment<T>(options);
    const auto slot = request(local_name, BufferAllocationRequest{
                                            .bytes = bytes,
                                            .alignment = alignment,
                                            .domain = BufferDomain::Global,
                                            .replicas = 1,
                                            .placement = options.placement,
                                            .estimated_traffic_bytes = options.estimated_traffic_bytes,
                                          });
    return ::vecops::tensor::make_tensor(static_cast<T*>(slot.replica()), std::move(stable_layout));
  }

  /** Allocate a contiguous typed writable tensor. */
  template <typename T, typename Shape>
    requires(::vecops::tensor::is_shape_v<std::remove_cvref_t<Shape>>)
  auto tensor(std::string_view local_name, Shape&& shape, WorkspaceTensorOptions options = {}) {
    return this->template tensor<T>(local_name, ::vecops::tensor::make_layout(std::forward<Shape>(shape)), options);
  }

  /** Allocate a typed writable tensor with explicit element strides. */
  template <typename T, typename Shape, typename Strides>
    requires(::vecops::tensor::is_shape_v<std::remove_cvref_t<Shape>> &&
             ::vecops::tensor::is_strides_v<std::remove_cvref_t<Strides>>)
  auto tensor(std::string_view local_name, Shape&& shape, Strides&& strides, WorkspaceTensorOptions options = {}) {
    return this->template tensor<T>(
      local_name, ::vecops::tensor::make_layout(std::forward<Shape>(shape), std::forward<Strides>(strides)), options);
  }

  /**
   * Allocate a worker-local tensor. The returned logical leading dimension is
   * the replica axis; its element stride includes at least 64-byte padding.
   */
  template <typename T, meta::ValueInput Replicas, ::vecops::tensor::LayoutLike Layout>
  auto worker_tensor(std::string_view local_name, Replicas&& replicas, Layout&& layout,
                     WorkspaceTensorOptions options = {}) {
    return this->template worker_tensor_impl<T>(local_name, std::forward<Replicas>(replicas),
                                                std::forward<Layout>(layout), options, false);
  }

  /** Allocate a contiguous runtime-replicated worker tensor. */
  template <typename T, meta::ValueInput Replicas, typename Shape>
    requires(::vecops::tensor::is_shape_v<std::remove_cvref_t<Shape>>)
  auto worker_tensor(std::string_view local_name, Replicas&& replicas, Shape&& shape,
                     WorkspaceTensorOptions options = {}) {
    return this->template worker_tensor<T>(local_name, std::forward<Replicas>(replicas),
                                           ::vecops::tensor::make_layout(std::forward<Shape>(shape)), options);
  }

  /** Allocate a runtime-replicated worker tensor with explicit strides. */
  template <typename T, meta::ValueInput Replicas, typename Shape, typename Strides>
    requires(::vecops::tensor::is_shape_v<std::remove_cvref_t<Shape>> &&
             ::vecops::tensor::is_strides_v<std::remove_cvref_t<Strides>>)
  auto worker_tensor(std::string_view local_name, Replicas&& replicas, Shape&& shape, Strides&& strides,
                     WorkspaceTensorOptions options = {}) {
    return this->template worker_tensor<T>(
      local_name, std::forward<Replicas>(replicas),
      ::vecops::tensor::make_layout(std::forward<Shape>(shape), std::forward<Strides>(strides)), options);
  }

  /** Allocate a statically replicated worker tensor from an explicit layout. */
  template <typename T, nint_t Replicas, ::vecops::tensor::LayoutLike Layout>
    requires(Replicas > 0)
  auto worker_tensor(std::string_view local_name, Layout&& layout, WorkspaceTensorOptions options = {}) {
    return this->template worker_tensor<T>(local_name, meta::cint<Replicas>, std::forward<Layout>(layout), options);
  }

  /** Allocate a statically replicated contiguous worker tensor. */
  template <typename T, nint_t Replicas, typename Shape>
    requires(Replicas > 0 && ::vecops::tensor::is_shape_v<std::remove_cvref_t<Shape>>)
  auto worker_tensor(std::string_view local_name, Shape&& shape, WorkspaceTensorOptions options = {}) {
    return this->template worker_tensor<T, Replicas>(
      local_name, ::vecops::tensor::make_layout(std::forward<Shape>(shape)), options);
  }

  /** Allocate a statically replicated worker tensor with explicit strides. */
  template <typename T, nint_t Replicas, typename Shape, typename Strides>
    requires(Replicas > 0 && ::vecops::tensor::is_shape_v<std::remove_cvref_t<Shape>> &&
             ::vecops::tensor::is_strides_v<std::remove_cvref_t<Strides>>)
  auto worker_tensor(std::string_view local_name, Shape&& shape, Strides&& strides,
                     WorkspaceTensorOptions options = {}) {
    return this->template worker_tensor<T, Replicas>(
      local_name, ::vecops::tensor::make_layout(std::forward<Shape>(shape), std::forward<Strides>(strides)), options);
  }

  /**
   * Bind scratch retained by a prepared operator.
   *
   * Trace and replay retain the same lexical lifetime used for placement. In
   * dynamic mode a spilled block is owned until the context dies, because the
   * prepared object may outlive the construction scope that selected it.
   */
  BoundBufferSlot bind(std::string_view local_name, BufferAllocationRequest request) {
    return allocate_site(local_name, request, true);
  }

  /** Convenience binding for operators using the default scratch contract. */
  BoundBufferSlot bind(std::string_view local_name, nint_t bytes) {
    return bind(local_name, BufferAllocationRequest{.bytes = bytes});
  }

  /** Add one Meta axis contract to a trace before publishing it. */
  void add_axis(AxisContract contract) {
    VECOPS_ASSERT(trace_ != nullptr, "axis contracts require trace mode");
    trace_->add_axis(contract);
  }

  /**
   * Observe a Meta axis on every execution mode. Trace records it, replay
   * validates it in order, and unplanned dynamic execution has no bookkeeping.
   */
  void observe_axis(AxisContract contract) {
    VECOPS_ASSERT(!finished_, "cannot observe an axis on a finished workspace context");
    if (trace_) {
      trace_->add_axis(contract);
    } else if (mode_ == Mode::Replay) {
      VECOPS_ASSERT(replay_->accepts_axis(observed_axes_, contract),
                    "workspace replay axis differs from the recorded Meta contract");
      ++observed_axes_;
    }
  }

  /** Finish and take the pointer-free trace. No later request is permitted. */
  LogicalBufferPlan finish_trace() {
    VECOPS_ASSERT(trace_ != nullptr, "workspace context is not tracing");
    VECOPS_ASSERT(frames_.size() == 1, "workspace context still has an open scope");
    finished_ = true;
    return trace_->finish();
  }

  /** Finish one replay region and verify that every recorded axis was seen. */
  void finish_replay() {
    VECOPS_ASSERT(mode_ == Mode::Replay, "workspace context is not replaying");
    VECOPS_ASSERT(frames_.size() == 1, "workspace context still has an open scope");
    VECOPS_ASSERT(observed_axes_ == replay_->axis_count(), "workspace replay did not observe every recorded Meta axis");
    finished_ = true;
  }

  /** Begin a pristine replay or reset a completed one while retaining storage. */
  void restart_replay() {
    VECOPS_ASSERT(mode_ == Mode::Replay, "only replay contexts can be restarted");
    VECOPS_ASSERT(frames_.size() == 1, "workspace replay can restart only at its root scope");
    VECOPS_ASSERT(finished_ || observed_axes_ == 0, "an incomplete workspace replay cannot be restarted");
    observed_axes_ = 0;
    next_site_ = 0;
    finished_ = false;
  }

  /** Restart a prepared frame whose complete ordered axis list was
   * frozen at binding. Preserve the same per-axis debug checks. */
  void restart_replay_with_axes(const std::vector<AxisContract>& axes) {
    restart_replay();
    for (std::size_t i = 0; i < axes.size(); ++i)
      VECOPS_ASSERT(replay_->accepts_axis(i, axes[i]), "prepared axis differs from the recorded Meta contract");
    observed_axes_ = axes.size();
  }

  [[nodiscard]] bool is_tracing() const {
    return mode_ == Mode::Trace;
  }
  [[nodiscard]] bool is_replaying() const {
    return mode_ == Mode::Replay;
  }

private:
  enum class Mode : std::uint8_t { Dynamic, Trace, Describe, Replay };

  template <typename T, meta::ValueInput Replicas, ::vecops::tensor::LayoutLike Layout>
  auto worker_tensor_impl(std::string_view local_name, Replicas&& replicas, Layout&& layout,
                          WorkspaceTensorOptions options, bool persistent) {
    using L = std::remove_cvref_t<Layout>;
    L stable_layout = std::forward<Layout>(layout);
    auto replica_value = meta::to_value(std::forward<Replicas>(replicas));
    const nint_t replica_count = static_cast<nint_t>(replica_value);
    VECOPS_CHECK(replica_count > 0, "workspace tensor replica count must be positive");
    const nint_t bytes = workspace_tensor_details::storage_bytes<T>(stable_layout);
    const nint_t alignment = workspace_tensor_details::allocation_alignment<T>(options);
    const auto slot = allocate_site(local_name,
                                    BufferAllocationRequest{
                                      .bytes = bytes,
                                      .alignment = alignment,
                                      .domain = BufferDomain::WorkerLocal,
                                      .replicas = replica_count,
                                      .placement = options.placement,
                                      .estimated_traffic_bytes = options.estimated_traffic_bytes,
                                    },
                                    persistent);
    VECOPS_CHECK(slot.replica_stride % static_cast<nint_t>(sizeof(T)) == 0,
                 "workspace replica stride is not representable in tensor elements");
    auto worker_layout = workspace_tensor_details::prepend_worker_layout(
      replica_value, stable_layout, slot.replica_stride / static_cast<nint_t>(sizeof(T)));
    return ::vecops::tensor::make_tensor(static_cast<T*>(slot.replica()), std::move(worker_layout));
  }

  BoundBufferSlot allocate_site(std::string_view local_name, BufferAllocationRequest request, bool persistent);

  /** Record a trace request and check its site against the execution path. */
  void trace_request(std::string_view local_name, const BufferAllocationRequest& request, BufferSiteId site);

  /** Place a non-replay request or describe its geometry without allocating. */
  BoundBufferSlot allocate_dynamic_site(std::string_view local_name, const BufferAllocationRequest& request,
                                        bool persistent);

  /** Report one dynamic allocation to the attached observer, if any. */
  void notify_allocation(std::string_view local_name, const BufferAllocationRequest& request,
                         std::int32_t tier) const noexcept {
    if (allocation_observer_ == nullptr || allocation_observer_->on_workspace_allocation == nullptr)
      return;
    char site_buffer[64];
    const std::size_t site_length = std::min<std::size_t>(local_name.size(), sizeof(site_buffer) - 1);
    std::memcpy(site_buffer, local_name.data(), site_length);
    site_buffer[site_length] = '\0';
    VecopsWorkspaceAllocationV1 record{};
    record.struct_size = sizeof(record);
    record.recipe = recipe_.c_str();
    record.site = site_buffer;
    record.scope_hash = frames_.back().path_hash;
    record.bytes = static_cast<std::uint64_t>(request.bytes);
    record.alignment = static_cast<std::uint64_t>(request.alignment);
    record.replicas = static_cast<std::uint64_t>(request.replicas);
    record.domain = static_cast<std::int32_t>(request.domain);
    record.placement = static_cast<std::int32_t>(request.placement);
    record.tier = tier;
    record.estimated_traffic_bytes = request.estimated_traffic_bytes;
    allocation_observer_->on_workspace_allocation(allocation_observer_->user_context, &record);
  }

  struct OwnedBlock {
    explicit OwnedBlock(WorkspaceArena allocation) : allocation(std::move(allocation)) {}
    OwnedBlock(const OwnedBlock&) = delete;
    OwnedBlock& operator=(const OwnedBlock&) = delete;
    OwnedBlock(OwnedBlock&&) noexcept = default;
    OwnedBlock& operator=(OwnedBlock&&) = delete;
    WorkspaceArena allocation;
  };

  struct Frame {
    std::uint64_t path_hash;
    kernel::WorkspaceView::Mark fast_mark;
    kernel::WorkspaceView::Mark slow_mark;
    std::size_t owned_mark;
    std::optional<BufferTrace::Scope> trace_scope;
  };

  /** Establish the root frame once during construction. */
  void initialize_root();

  static void validate_request(std::string_view local_name, const BufferAllocationRequest& request) {
    VECOPS_ASSERT(!local_name.empty(), "workspace allocation name must not be empty");
    VECOPS_ASSERT(request.bytes >= 0, "workspace allocation size must be non-negative");
    VECOPS_ASSERT(request.alignment > 0 && (request.alignment & (request.alignment - 1)) == 0,
                  "workspace allocation alignment must be a positive power of two");
    VECOPS_ASSERT(request.replicas > 0, "workspace replica count must be positive");
    VECOPS_ASSERT(request.estimated_traffic_bytes >= 0.0, "workspace estimated traffic must be non-negative");
    if (request.domain == BufferDomain::Global) {
      VECOPS_ASSERT(request.replicas == 1, "global workspace request cannot have replicas");
    }
  }

  void close_scope(std::size_t depth) {
    VECOPS_ASSERT(depth + 1 == frames_.size() && depth != 0, "workspace scopes must close in LIFO order");
    auto& frame = frames_.back();
    if (frame.trace_scope.has_value())
      frame.trace_scope->close();
    fast_.rewind(frame.fast_mark);
    slow_.rewind(frame.slow_mark);
    while (owned_.size() > frame.owned_mark)
      owned_.pop_back();
    frames_.pop_back();
  }

  friend class WorkspaceReplayCache;
  friend class source_plan_details::WorkspaceState;

  // Only the owners of immutable bindings may build this table. Lane
  // contexts borrow the root's storage and are torn down before the root.
  struct RootSite {
    std::string name;
    BufferAllocationRequest request;
    BoundBufferSlot slot;
  };
  void index_root_sites(const LogicalBufferPlan& logical);
  std::vector<RootSite> root_sites_;
  std::span<const RootSite> indexed_sites_;
  std::size_t next_site_ = 0;

  Mode mode_;
  std::string recipe_;
  kernel::WorkspaceView fast_;
  kernel::WorkspaceView slow_;
  const BoundBufferPlan* replay_ = nullptr;
  std::unique_ptr<BufferTrace> trace_;
  std::vector<OwnedBlock> owned_;
  std::vector<OwnedBlock> persistent_owned_;
  std::vector<Frame> frames_;
  std::size_t observed_axes_ = 0;
  bool finished_ = false;
  const VecopsThreadPoolV1* thread_pool_ = nullptr;
  nint_t parallelism_ = 1;
  const VecopsAllocationObserverV1* allocation_observer_ = nullptr;
  const VecopsWorkspaceArenaProvider* workspace_provider_ = nullptr;
};

/** Own the backing of a placed workspace and keep its binding stable. */
class OwnedWorkspaceBinding {
public:
  OwnedWorkspaceBinding(const LogicalBufferPlan& logical, WorkspaceArenaProvider& provider)
    : placement_(provider.place(logical)) {
    try {
      reserve(provider);
    } catch (const WorkspaceArenaUnavailable&) {
      fallback_to_slow(logical, provider);
    } catch (const std::bad_alloc&) {
      fallback_to_slow(logical, provider);
    }
  }

  OwnedWorkspaceBinding(const OwnedWorkspaceBinding&) = delete;
  OwnedWorkspaceBinding& operator=(const OwnedWorkspaceBinding&) = delete;
  [[nodiscard]] const BoundBufferPlan& bound() const noexcept { return *bound_; }

private:
  [[nodiscard]] nint_t tier_alignment(BufferTier tier) const {
    nint_t result = arena_min_align;
    for (const auto& entry : placement_.entries)
      if (entry.tier == tier)
        result = std::max(result, entry.alignment);
    return result;
  }

  void reserve(WorkspaceArenaProvider& provider) {
    fast_ = provider.allocate(BufferTier::Fast, placement_.fast_bytes, tier_alignment(BufferTier::Fast));
    slow_ = provider.allocate(BufferTier::Slow, placement_.slow_bytes, tier_alignment(BufferTier::Slow));
    bound_.emplace(placement_, fast_.data, fast_.capacity, slow_.data, slow_.capacity);
  }

  void fallback_to_slow(const LogicalBufferPlan& logical, WorkspaceArenaProvider& provider) {
    if (std::any_of(logical.allocations.begin(), logical.allocations.end(), [](const auto& allocation) {
          return allocation.request.placement == BufferPlacementPolicy::FastRequired;
        }))
      throw;
    placement_ = place_buffers(logical, 0, provider.capacity(BufferTier::Slow));
    fast_ = {};
    slow_ = {};
    reserve(provider);
  }

  BufferPlacement placement_;
  WorkspaceArena fast_, slow_;
  std::optional<BoundBufferPlan> bound_;
};

/**
 * @brief Small per-calling-thread cache for default source-kernel replay.
 *
 * Framework bridges commonly invoke a kernel without an explicit workspace
 * authority. Reconstructing a Dynamic WorkspaceContext in that path would
 * allocate and free every spilled site on every call. This cache executes a
 * new Meta/decision shape once in trace mode, owns the resulting placed
 * arenas, and uses replay for later identical calls. It is intentionally an
 * execution-thread object: callers that need cross-thread ownership, HBM
 * placement, or model-wide lifetime coloring should pass their own context.
 * The ambient maximum parallelism is folded into every decision fingerprint
 * so worker-local replica counts remain valid when a framework changes its
 * thread setting between calls.
 *
 * `Setup` must accept an object exposing `observe_axis(AxisContract)` and
 * `Invoke` must synchronously accept `WorkspaceContext&`. Allocation topology
 * may depend only on the observed axes and supplied decision fingerprint.
 */
class WorkspaceReplayCache {
public:
  explicit WorkspaceReplayCache(std::size_t capacity = 4, std::shared_ptr<WorkspaceArenaProvider> arena_provider =
                                                            default_workspace_arena_provider())
    : capacity_(capacity)
    , arena_provider_(std::move(arena_provider)) {
    VECOPS_ASSERT(capacity_ > 0, "workspace replay cache capacity must be positive");
    VECOPS_ASSERT(arena_provider_ != nullptr, "workspace replay cache arena provider is null");
  }

  ~WorkspaceReplayCache();

  WorkspaceReplayCache(const WorkspaceReplayCache&) = delete;
  WorkspaceReplayCache& operator=(const WorkspaceReplayCache&) = delete;

  template <typename Setup, typename Invoke, typename Describe = std::nullptr_t>
  void invoke(std::string_view recipe, DecisionFingerprint fingerprint, Setup&& setup, Invoke&& invoke,
              const VecopsExecutionContext* execution_context = nullptr, Describe describe = nullptr) {
    // Worker-local allocation counts commonly depend on the ambient OpenMP
    // team size. Tensor metadata alone therefore cannot identify a safe
    // replay plan when a framework changes its thread count between calls.
    const auto parallelism = WorkspaceContext::execution_parallelism(execution_context);
    fingerprint.decision = buffer_plan_details::mix(fingerprint.decision, static_cast<std::uint64_t>(parallelism));
    // Generated programs already supply a contiguous observation. Avoid
    // rebuilding a collector and copying every axis on a replay hit.
    constexpr bool supplied = std::is_same_v<std::remove_cvref_t<Setup>, WorkspaceAxes>;
    std::conditional_t<supplied, std::span<const AxisContract>, AxisCollector> observed;
    if constexpr (supplied)
      observed = setup.values;
    else
      setup(observed);
    auto found = std::find_if(entries_.begin(), entries_.end(), [&](const Entry& entry) {
      return entry.fingerprint == fingerprint && entry.replay.recipe_ == recipe && same_axes(entry.axes, observed);
    });
    if (found != entries_.end()) {
      if (found != entries_.begin())
        entries_.splice(entries_.begin(), entries_, found);
      execute_front(setup, invoke, execution_context, parallelism);
      return;
    }

    evict_if_full();
    if constexpr (!std::is_same_v<Describe, std::nullptr_t>) {
      // Observation and description must agree before publishing the plan.
      auto layout = [&](WorkspaceContext& workspace) {
        setup(workspace);
        describe(workspace);
      };
      auto logical = describe_plan(recipe, fingerprint, execution_context, parallelism, &layout,
                                   [](void* p, WorkspaceContext& w) { (*static_cast<decltype(layout)*>(p))(w); });
      VECOPS_CHECK(same_axes(logical.axes, observed), "workspace description differs from the replay cache key");
      admit(recipe, logical);
      execute_front(setup, invoke, execution_context, parallelism);
      return;
    }
    LogicalBufferPlan logical;
    {
      WorkspaceArena trace_fast;
      WorkspaceArena trace_slow;
      if (arena_provider_->shares_arenas_between_plans()) {
        trace_fast = arena_provider_->allocate(BufferTier::Fast, arena_provider_->capacity(BufferTier::Fast),
                                               arena_min_align);
        trace_slow = arena_provider_->allocate(BufferTier::Slow, arena_provider_->capacity(BufferTier::Slow),
                                               arena_min_align);
      }
      WorkspaceContext tracing{trace_workspace, std::string(recipe), fingerprint, trace_fast.data, trace_fast.capacity,
                               trace_slow.data, trace_slow.capacity, execution_context, parallelism};
      setup(tracing);
      invoke(tracing);
      logical = tracing.finish_trace();
      VECOPS_ASSERT(logical.fingerprint == fingerprint && same_axes(logical.axes, observed),
                    "workspace trace observations differ from the replay cache key");
    } // Release trace payloads before admitting the reusable cache arenas.
    // Cache construction is an optimization performed after the real kernel
    // has completed. Failure must not turn a successful, output-mutating call
    // into an error. A later call may trace again and retry.
    try {
      admit(recipe, logical);
    } catch (...) {
    }
  }

  template <typename Setup, typename Invoke>
  void invoke(std::string_view recipe, Setup&& setup, Invoke&& invoke,
              const VecopsExecutionContext* execution_context = nullptr) {
    this->invoke(recipe, {}, std::forward<Setup>(setup), std::forward<Invoke>(invoke), execution_context);
  }

private:
  // Keep list allocation and physical plan binding out of each kernel instantiation.
  void admit(std::string_view recipe, const LogicalBufferPlan& logical);
  void discard_front();
  void evict_if_full();

  template <typename Setup, typename Invoke>
  void execute_front(Setup& setup, Invoke& invoke, const VecopsExecutionContext* execution_context, nint_t parallelism) {
    auto& replay = entries_.front().replay;
    replay.bind_execution_context(execution_context, parallelism);
    try {
      replay.restart_replay();
      setup(replay);
      invoke(replay);
      replay.finish_replay();
    } catch (...) {
      discard_front();
      throw;
    }
    replay.bind_execution_context(nullptr);
  }

  struct AxisCollector {
    static constexpr std::size_t InlineCapacity = 16;

    void observe_axis(AxisContract contract) {
      if (size_ < InlineCapacity) {
        inline_axes[size_].emplace(contract);
      } else {
        overflow.push_back(contract);
      }
      ++size_;
    }

    [[nodiscard]] std::size_t size() const {
      return size_;
    }

    [[nodiscard]] const AxisContract& operator[](std::size_t index) const {
      return index < InlineCapacity ? *inline_axes[index] : overflow[index - InlineCapacity];
    }

    // Construct only the observed prefix. The remaining contracts would
    // otherwise initialize all seven fields on every replay cache hit.
    std::array<std::optional<AxisContract>, InlineCapacity> inline_axes;
    std::vector<AxisContract> overflow;
    std::size_t size_ = 0;
  };

  static LogicalBufferPlan describe_plan(std::string_view recipe, DecisionFingerprint fingerprint,
                                         const VecopsExecutionContext* execution_context, nint_t parallelism,
                                         void* payload, void (*layout)(void*, WorkspaceContext&));

  struct Entry {
    Entry(std::string_view recipe, const LogicalBufferPlan& logical,
          const std::shared_ptr<WorkspaceArenaProvider>& arena_provider)
      : fingerprint(logical.fingerprint)
      , axes(logical.axes)
      , binding(logical, *arena_provider)
      , replay(std::string(recipe), binding.bound()) {
      replay.index_root_sites(logical);
    }

    DecisionFingerprint fingerprint;
    std::vector<AxisContract> axes;
    OwnedWorkspaceBinding binding;
    WorkspaceContext replay;
  };

  template <typename Axes>
  static bool same_axes(const std::vector<AxisContract>& left, const Axes& right) {
    if (left.size() != right.size())
      return false;
    for (std::size_t index = 0; index < left.size(); ++index) {
      const auto& a = left[index];
      const auto& b = right[index];
      if (a.kind != b.kind || a.exact != b.exact || a.alignment != b.alignment || a.lower != b.lower ||
          a.upper != b.upper || a.recorded != b.recorded || a.bucket_upper != b.bucket_upper)
        return false;
    }
    return true;
  }

  std::size_t capacity_;
  std::shared_ptr<WorkspaceArenaProvider> arena_provider_;
  std::list<Entry> entries_;
};

/** Use a caller-owned replay cache when the invocation supplies one. The
 * synchronous kernel is executed exactly once, including first-use tracing.
 * Nested calls and shared physical arenas use ordinary invocation storage. */
template <typename Setup, typename Invoke, typename Describe = std::nullptr_t>
bool try_workspace_replay(const VecopsExecutionContext* context, std::string_view recipe, Setup&& setup,
                          Invoke&& invoke, Describe describe = nullptr) {
  if (!context || context->struct_size <
                    offsetof(VecopsExecutionContext, workspace_replay) + sizeof(context->workspace_replay))
    return false;
  auto* slot = context->workspace_replay;
  if (!slot || slot->struct_size < sizeof(*slot))
    return false;
  struct State {
    explicit State(std::shared_ptr<WorkspaceArenaProvider> provider)
      : cache(1, std::move(provider)) {}
    WorkspaceReplayCache cache;
    bool active = false;
  };
  if (!slot->state) {
    auto provider = default_workspace_arena_provider();
    if (provider->shares_arenas_between_plans())
      return false;
    slot->state = new State(std::move(provider));
    slot->destroy = [](void* state) { delete static_cast<State*>(state); };
  }
  auto& state = *static_cast<State*>(slot->state);
  if (state.active)
    return false;
  struct Active {
    bool& active;
    ~Active() { active = false; }
  } active{state.active};
  state.active = true;
  state.cache.invoke(recipe, {}, std::forward<Setup>(setup), std::forward<Invoke>(invoke), context, std::move(describe));
  return true;
}

} // namespace vecops::execution

#endif // VECOPS_EXECUTION_WORKSPACE_CONTEXT_H
