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

#include "vecops/execution/SourceWorkspaceState.h"

namespace vecops::execution::source_plan_details {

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
class PreparedWorkspace : private WorkspaceState {
  static constexpr bool parallel_grid = !std::is_same_v<ExecuteLane, std::nullptr_t>;

public:
  PreparedWorkspace(const VecopsCall& call, std::string_view recipe, LogicalBufferPlan logical, Arguments arguments,
                    nint_t resident_workers, std::span<const VecopsKernelInplaceV1> inplace)
    : WorkspaceState(call, recipe, std::move(logical), resident_workers, inplace, parallel_grid, JoinedPhases),
      arguments_(std::move(arguments)), vector_lengths_(current_thread_vector_lengths()) {}

  VecopsPreparedKernelV1 abi() {
    VecopsPreparedKernelV1 typed{};
    typed.bind_prevalidated = bind_arguments;
    typed.bind = [](void* p, const VecopsCall* call, VecopsError* e) {
      return checked_bind(p, call, e, bind_arguments);
    };
    typed.replay = [](void* p, VecopsError* e) {
      return guarded(e, [&] { self(p).replay(); });
    };
    typed.destroy = [](void* p) { delete &self(p); };
    if constexpr (LeaderOnly || parallel_grid) {
      typed.enter = [](void* p, VecopsError* e) {
        return guarded(e, [&] { self(p).enter(); });
      };
      typed.run_lane = resident_lane<false>;
      typed.run_lane_after_team_join = resident_lane<true>;
    }
    return workspace_abi(typed);
  }

private:
  static int32_t bind_arguments(void* p, const VecopsCall* call, VecopsError* e) {
    return guarded(e, [&] { self(p).bind_call(call); });
  }

  static PreparedWorkspace& self(void* p) {
    return *static_cast<PreparedWorkspace*>(static_cast<WorkspaceState*>(p));
  }

  template <bool PredecessorJoined>
  static int32_t resident_lane(void* p, const VecopsTeamContextV1* team, VecopsError* e) noexcept {
    return guarded(e, [&] {
      if (!team || team->struct_size < sizeof(VecopsTeamContextV1) ||
          team->worker_count == 0 || team->worker_id >= team->worker_count)
        throw std::invalid_argument("invalid resident team for a source workspace plan");
      const GridTeam grid{*team};
      auto& self = PreparedWorkspace::self(p);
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

  void bind_call(const VecopsCall* call) {
    if (running_ || !call || call->struct_size < sizeof(VecopsCall) || !call->values ||
        call->num_values != std::tuple_size_v<Arguments>)
      throw std::invalid_argument("invalid call frame for prepared workspace");
    [&]<std::size_t... I>(std::index_sequence<I...>) {
      arguments_ = Arguments{rebind_source_argument(std::get<I>(arguments_), call->values[I])...};
    }(std::make_index_sequence<std::tuple_size_v<Arguments>>{});
    rebind_context(call->context);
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
    workspace.restart_replay_with_axes(logical_.axes);
    try {
      std::apply([&](const auto&... args) { invoke(workspace, args...); }, arguments_);
      workspace.finish_replay();
    } catch (...) {
      workspace.finish_replay();
      throw;
    }
  }

  Arguments arguments_;
  ArmVectorLengths vector_lengths_;
  std::array<std::atomic<nint_t>, CursorCount> grid_cursors_{};
};

template <typename Describe, typename Execute, typename... Args>
void launch_workspace(const VecopsCall* call, VecopsPreparedKernelV1* output, std::string_view recipe,
                      std::span<const VecopsKernelInplaceV1> inplace, WorkspaceAxes axes, Describe describe, Execute execute,
                      const Args&... args) {
  static_assert(std::is_empty_v<Describe> && std::is_empty_v<Execute>);
  auto layout = [&](WorkspaceContext& workspace) { describe(workspace, args...); };
  auto prepare = [&](WorkspaceContext& workspace) {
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
  };
  auto run = [&](WorkspaceContext& workspace) { execute(workspace, args...); };
  launch_source_workspace(*call, output != nullptr, recipe, axes, WorkspaceAction(layout), WorkspaceAction(prepare),
                          WorkspaceAction(run));
}

} // namespace vecops::execution::source_plan_details
#endif
