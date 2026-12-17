// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
/** @file SourceWorkspacePlan.h
 * @brief Metadata-only preparation for source kernels that own their submission.
 * The declaration and execution entry points request identical workspace sites.
 * Serial source kernels can replay on the team leader. A source program
 * with independent grid programs can also borrow the resident team directly.
 * A generated author-audited inplace pair comes from the source artifact.
 * Preparation validates its call-value geometry and exports the same ABI
 * contract as the recordable builder. Workspace replay does not rebind it
 * unless the caller proved ownership, aliasing and last-use conditions.
 */
#ifndef VECOPS_EXECUTION_SOURCE_WORKSPACE_PLAN_H
#define VECOPS_EXECUTION_SOURCE_WORKSPACE_PLAN_H

#include <array>
#include <atomic>
#include <span>

#include "vecops/execution/Grid.h"
#include "vecops/execution/SourceKernelPlan.h"
#include "vecops/execution/WorkspaceContext.h"

namespace vecops::execution::source_plan_details {

inline void validate_inplace_contracts(const VecopsCall& call,
                                       std::span<const VecopsKernelInplaceV1> contracts) {
  for (const auto& pair : contracts) {
    if (pair.input >= call.num_values || pair.output >= call.num_values || pair.input == pair.output ||
        call.values[pair.input].kind != VECOPS_VALUE_TENSOR ||
        call.values[pair.output].kind != VECOPS_VALUE_TENSOR)
      throw std::invalid_argument("inplace contract requires distinct tensor arguments");
    const auto& input = call.values[pair.input].value.tensor;
    const auto& output = call.values[pair.output].value.tensor;
    if (input.dtype != output.dtype || input.device_type != output.device_type ||
        input.device_index != output.device_index || input.rank != output.rank ||
        (input.rank && (!std::equal(input.sizes, input.sizes + input.rank, output.sizes) ||
                         !std::equal(input.strides, input.strides + input.rank, output.strides))))
      throw std::invalid_argument("inplace contract requires identical tensor layouts");
  }
}

template <typename T>
T rebind_source_argument(const T& pattern, const VecopsValue& item) {
  if constexpr (tensor::TensorLike<T>) {
    const auto& value = item.value.tensor;
    auto* base = static_cast<std::byte*>(value.data);
    return T{reinterpret_cast<typename T::ElementType*>(value.byte_offset ? base + value.byte_offset : base),
             pattern.layout()};
  } else if constexpr (std::is_same_v<T, tensor::nullopt_t>) {
    return pattern;
  } else if constexpr (std::is_same_v<T, bool>) {
    return item.value.scalar.value.u64 != 0;
  } else if constexpr (std::is_unsigned_v<T>) {
    return static_cast<T>(item.value.scalar.value.u64);
  } else if constexpr (std::is_integral_v<T>) {
    return static_cast<T>(item.value.scalar.value.i64);
  } else {
    return static_cast<T>(item.value.scalar.value.f64);
  }
}

template <typename Execute, typename Arguments, bool LeaderOnly, typename ExecuteLane = std::nullptr_t,
          typename Preflight = std::nullptr_t, std::size_t CursorCount = 0, bool JoinedPhases = false>
class PreparedWorkspace {
  static constexpr bool parallel_grid = !std::is_same_v<ExecuteLane, std::nullptr_t>;

public:
  PreparedWorkspace(const VecopsCall& call, std::string_view recipe, LogicalBufferPlan logical, Arguments arguments,
                    nint_t resident_workers, std::span<const VecopsKernelInplaceV1> inplace)
    : guard_(call), recipe_(recipe), logical_(std::move(logical)), arguments_(std::move(arguments)),
      vector_lengths_(current_thread_vector_lengths()), inplace_(inplace), resident_workers_(resident_workers) {
    validate_inplace_contracts(call, inplace_);
    if (call.context)
      std::memcpy(&context_, call.context, std::min<std::size_t>(sizeof(context_), call.context->struct_size));
    context_.struct_size = sizeof(context_);
    context_.thread_pool = execution_pool(call.context);
    context_.workspace_replay = nullptr;
    if (const auto* pool = context_.thread_pool;
        pool && pool->struct_size >= offsetof(VecopsThreadPoolV1, release) + sizeof(pool->release) &&
        pool->retain && pool->release) {
      pool->retain(pool->context);
      pool_owner_ = std::shared_ptr<void>(pool->context, pool->release);
    }
    workers_ = effective_workers();
    const auto& allocations = logical_.allocations;
    if (allocations.size() > UINT32_MAX)
      throw std::overflow_error("workspace plan has too many sites");
    lifetimes_.resize(allocations.size());
    requirements_.reserve(allocations.size());
    for (std::size_t i = 0; i < allocations.size(); ++i) {
      const auto& allocation = allocations[i];
      auto& lifetimes = lifetimes_[i];
      for (const auto& interval : allocation.lifetimes)
        lifetimes.push_back({interval.begin, interval.end});
      const auto geometry = buffer_plan_details::candidate(logical_, i);
      const auto& request = allocation.request;
      requirements_.push_back({allocation.canonical_path.c_str(), static_cast<uint64_t>(request.bytes),
        static_cast<uint64_t>(geometry.alignment), static_cast<uint64_t>(request.replicas),
        static_cast<uint64_t>(geometry.stride), static_cast<uint32_t>(request.domain),
        0, request.estimated_traffic_bytes, lifetimes.data(), lifetimes.size()});
    }
    if (!context_.defer_buffer_binding)
      activate_owned();
    context_.workspace_provider = nullptr;
  }

  VecopsPreparedKernelV1 abi() {
    VecopsPreparedKernelV1 result{
      .struct_size = sizeof(VecopsPreparedKernelV1), .abi_major = 1, .context = this,
      .workers = static_cast<uint32_t>(workers_),
      .bind = [](void* p, const VecopsCall* call, VecopsError* e) {
        const auto* context = call ? call->context : nullptr;
        auto& self = *static_cast<PreparedWorkspace*>(p);
        if (!call || !self.guard_.matches(*call) || execution_pool(context) != self.context_.thread_pool ||
            self.effective_workers() != self.workers_) {
          error(e, "prepared workspace metadata or execution context changed", VECOPS_STATUS_INVALID_ARGUMENT);
          return int32_t{VECOPS_STATUS_INVALID_ARGUMENT};
        }
        return guarded(e, [&] { self.bind_call(call); });
      },
      .bind_prevalidated = [](void* p, const VecopsCall* call, VecopsError* e) {
        return guarded(e, [&] { static_cast<PreparedWorkspace*>(p)->bind_call(call); });
      },
      .replay = [](void* p, VecopsError* e) {
        return guarded(e, [&] { static_cast<PreparedWorkspace*>(p)->replay(); });
      },
      .destroy = [](void* p) { delete static_cast<PreparedWorkspace*>(p); },
      .execution_context = &context_,
      .inplace_count = static_cast<uint32_t>(inplace_.size()), .inplace = inplace_.data(),
      .buffer_count = static_cast<uint32_t>(requirements_.size()), .buffers = requirements_.data(),
      .activate_buffers = [](void* p, const VecopsKernelBufferBindingV1* buffers, size_t count,
                             const VecopsBufferOwnerV1* owner, VecopsError* e) {
        return guarded(e, [&] { static_cast<PreparedWorkspace*>(p)->activate(buffers, count, owner); });
      },
      .suspend_buffers = [](void* p, VecopsError* e) {
        return guarded(e, [&] { static_cast<PreparedWorkspace*>(p)->suspend(); });
      },
    };
    if constexpr (LeaderOnly || parallel_grid) {
      if (const auto* pool = resident_pool(); supports_grid_team(pool)) {
        result.workers = static_cast<uint32_t>(resident_workers_);
        result.thread_pool = pool;
        result.enter = [](void* p, VecopsError* e) {
          return guarded(e, [&] { static_cast<PreparedWorkspace*>(p)->enter(); });
        };
        result.run_lane = resident_lane<false>;
        result.leave = [](void* p, uint32_t) { static_cast<PreparedWorkspace*>(p)->running_ = false; };
        result.ends_with_team_join = 1;
        result.run_lane_after_team_join = resident_lane<true>;
      }
    }
    return result;
  }

private:
  template <bool PredecessorJoined>
  static int32_t resident_lane(void* p, const VecopsTeamContextV1* team, VecopsError* e) noexcept {
    return guarded(e, [&] {
      if (!team || team->struct_size < sizeof(VecopsTeamContextV1) ||
          team->worker_count == 0 || team->worker_id >= team->worker_count)
        throw std::invalid_argument("invalid resident team for a source workspace plan");
      const GridTeam grid{*team};
      auto& self = *static_cast<PreparedWorkspace*>(p);
      if constexpr (!PredecessorJoined)
        grid.barrier();
      if constexpr (parallel_grid) {
        // An island enters all plans before it submits any work. Validate
        // here in the original operator order, before allowing a lane to
        // execute any of this operator's programs.
        if constexpr (!std::is_same_v<Preflight, std::nullptr_t>) {
          if (grid.worker_id() == 0)
            std::apply(Preflight{}, self.arguments_);
          grid.barrier();
        }
        if (JoinedPhases || grid.worker_id() < self.resident_workers_) {
          apply_process_flush_subnormals();
          const GridInvocation invocation(grid, self.grid_cursors_);
          self.execute_frame(*self.lane_workspaces_.at(grid.worker_id()), [&](auto& workspace, const auto&... args) {
            ExecuteLane{}(workspace, invocation, args...);
          });
        }
      } else if (grid.worker_id() == 0) {
        apply_process_flush_subnormals();
        self.execute_frame(*self.replay_, Execute{});
      }
      grid.barrier();
    });
  }

  [[nodiscard]] static const VecopsThreadPoolV1* execution_pool(const VecopsExecutionContext* context) noexcept {
    return context && context->struct_size >= offsetof(VecopsExecutionContext, thread_pool) + sizeof(context->thread_pool)
      ? context->thread_pool : nullptr;
  }

  [[nodiscard]] const VecopsThreadPoolV1* resident_pool() const noexcept {
    return CallGuard::pool(VecopsCall{.struct_size = sizeof(VecopsCall), .context = &context_});
  }

  [[nodiscard]] nint_t effective_workers() const {
    const auto available = execution::max_parallelism(context_.thread_pool);
    return context_.requested_threads ? std::min<nint_t>(available, context_.requested_threads) : available;
  }

  void bind_call(const VecopsCall* call) {
    if (running_ || !call || call->struct_size < sizeof(VecopsCall) || !call->values ||
        call->num_values != std::tuple_size_v<Arguments>)
      throw std::invalid_argument("invalid call frame for prepared workspace");
    [&]<std::size_t... I>(std::index_sequence<I...>) {
      arguments_ = Arguments{rebind_source_argument(std::get<I>(arguments_), call->values[I])...};
    }(std::make_index_sequence<std::tuple_size_v<Arguments>>{});
    const auto* context = call->context;
    if (context != &context_) {
      context_.allocation_observer = context && context->struct_size >=
        offsetof(VecopsExecutionContext, allocation_observer) + sizeof(context->allocation_observer)
        ? context->allocation_observer : nullptr;
      if (replay_)
        replay_->bind_execution_context(&context_, workers_);
      for (auto& workspace : lane_workspaces_)
        workspace->bind_execution_context(&context_, workers_);
    }
  }

  void activate(const VecopsKernelBufferBindingV1* buffers, size_t count, const VecopsBufferOwnerV1* owner) {
    if (replay_ || count != requirements_.size() || (count && (!buffers || !owner || !owner->context ||
                                                             !owner->retain || !owner->release)))
      throw std::invalid_argument("workspace plan is active or its bindings are incomplete");
    std::vector<ExternalBufferBinding> mappings;
    mappings.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
      const auto& buffer = buffers[i];
      if (!buffer.name)
        throw std::invalid_argument("workspace binding name is null");
      mappings.push_back({buffer.name, buffer.address, buffer.bytes, buffer.replica_stride});
    }
    std::shared_ptr<void> retained;
    if (count) {
      owner->retain(owner->context);
      retained = std::shared_ptr<void>(owner->context, owner->release);
    }
    bound_.emplace(logical_, mappings);
    activate_replay(*bound_);
    owner_ = std::move(retained);
  }

  void activate_owned() {
    auto provider = default_workspace_arena_provider();
    owned_.emplace(logical_, *provider);
    activate_replay(owned_->bound());
  }

  void activate_replay(const BoundBufferPlan& plan) {
    auto workspace = std::make_unique<WorkspaceContext>(recipe_, plan, &context_, workers_);
    if constexpr (parallel_grid) {
      if (supports_grid_team(resident_pool())) {
        std::vector<std::unique_ptr<WorkspaceContext>> lanes;
        // Even a lane outside this plan's task budget must reach each
        // inter-phase barrier when a neighboring plan uses the wider team.
        const auto capacity = JoinedPhases ? execution::max_parallelism(resident_pool()) : resident_workers_;
        lanes.reserve(capacity);
        for (nint_t worker = 0; worker < capacity; ++worker)
          lanes.push_back(std::make_unique<WorkspaceContext>(recipe_, plan, &context_, workers_));
        lane_workspaces_ = std::move(lanes);
      }
    }
    replay_ = std::move(workspace);
  }

  void suspend() {
    if (running_)
      throw std::logic_error("prepared workspace is running");
    lane_workspaces_.clear();
    replay_.reset();
    bound_.reset();
    owner_.reset();
    owned_.reset();
  }

  void enter() {
    if (running_ || !replay_ || effective_workers() != workers_)
      throw std::logic_error("prepared workspace is inactive or the execution budget changed");
    for (auto& cursor : grid_cursors_)
      cursor.store(0, std::memory_order_relaxed);
    running_ = true;
  }

  void replay() {
    enter();
    struct RunningCall {
      bool& flag;
      ~RunningCall() { flag = false; }
    } call{running_};
    execute_frame(*replay_, Execute{});
  }

  template <typename Invoke>
  void execute_frame(WorkspaceContext& workspace, Invoke&& invoke) {
    const ScopedArmVectorLengths lengths(vector_lengths_);
    const PlannedWorkspaceScope forbid_unplanned;
    workspace.restart_replay();
    try {
      for (const auto& axis : logical_.axes)
        workspace.observe_axis(axis);
      std::apply([&](const auto&... args) { invoke(workspace, args...); }, arguments_);
      workspace.finish_replay();
    } catch (...) {
      workspace.finish_replay();
      throw;
    }
  }

  CallGuard guard_;
  std::string recipe_;
  LogicalBufferPlan logical_;
  Arguments arguments_;
  ArmVectorLengths vector_lengths_;
  VecopsExecutionContext context_{};
  nint_t workers_ = 1;
  std::vector<std::vector<VecopsBufferLifetimeV1>> lifetimes_;
  std::vector<VecopsKernelBufferRequirementV1> requirements_;
  std::shared_ptr<void> pool_owner_, owner_;
  std::optional<OwnedWorkspaceBinding> owned_;
  std::optional<BoundBufferPlan> bound_;
  std::unique_ptr<WorkspaceContext> replay_;
  std::vector<std::unique_ptr<WorkspaceContext>> lane_workspaces_;
  std::array<std::atomic<nint_t>, CursorCount> grid_cursors_{};
  std::span<const VecopsKernelInplaceV1> inplace_;
  nint_t resident_workers_;
  bool running_ = false;
};

template <typename Setup, typename Describe, typename Execute, typename... Args>
void launch_workspace(const VecopsCall* call, VecopsPreparedKernelV1* output, std::string_view recipe,
                      std::span<const VecopsKernelInplaceV1> inplace, Setup setup, Describe describe, Execute execute,
                      const Args&... args) {
  static_assert(std::is_empty_v<Describe> && std::is_empty_v<Execute>);
  auto layout = [&](WorkspaceContext& workspace) { describe(workspace, args...); };
  if (output) {
    WorkspaceContext workspace{describe_workspace, std::string(recipe), {}, call->context};
    setup(workspace);
    layout(workspace);
#if defined(VECOPS_DSL_LEADER_PLAN)
    constexpr bool leader_only = true;
#else
    constexpr bool leader_only = false;
#endif
#if defined(VECOPS_DSL_RESIDENT_GRID_PLAN)
    auto lane = [](auto& workspace, const GridInvocation& invocation, const auto&... inputs) {
      __vecops_dsl_resident_lane__(workspace, invocation, inputs...);
    };
    using Lane = decltype(lane);
    const auto resident_workers = __vecops_dsl_resident_capacity__(workspace, args...);
    constexpr std::size_t cursor_count = VECOPS_DSL_RESIDENT_GRID_CURSORS;
    constexpr bool joined_phases = VECOPS_DSL_RESIDENT_GRID_JOINED;
#else
    using Lane = std::nullptr_t;
    constexpr nint_t resident_workers = 1;
    constexpr std::size_t cursor_count = 0;
    constexpr bool joined_phases = false;
#endif
#if defined(VECOPS_DSL_RESIDENT_GRID_PREFLIGHT)
    auto preflight = [](const auto&... inputs) { __vecops_dsl_resident_preflight__(inputs...); };
    using Preflight = decltype(preflight);
#else
    using Preflight = std::nullptr_t;
#endif
    auto instance = std::make_unique<PreparedWorkspace<Execute, std::tuple<Args...>, leader_only, Lane, Preflight,
                                                       cursor_count, joined_phases>>(
      *call, recipe, workspace.finish_trace(), std::tuple{args...}, resident_workers, inplace);
    auto abi = instance->abi();
    abi.struct_size = std::min<uint32_t>(output->struct_size, sizeof(abi));
    std::memcpy(output, &abi, abi.struct_size);
    instance.release();
    return;
  }
  if (call->workspace || call->workspace_size)
    throw std::invalid_argument("planned source workspace requires a provider or named buffer bindings");
  auto run = [&](WorkspaceContext& workspace) {
    const PlannedWorkspaceScope forbid_unplanned;
    execute(workspace, args...);
  };
  if (!try_workspace_replay(call->context, recipe, setup, run, layout)) {
    WorkspaceReplayCache invocation(1);
    invocation.invoke(recipe, {}, setup, run, call->context, layout);
  }
}

} // namespace vecops::execution::source_plan_details
#endif
