// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
/** @file SourceWorkspaceState.h
 * @brief Storage and lifecycle shared by typed source workspace plans.
 */
#pragma once

#include <span>

#include "vecops/execution/Grid.h"
#include "vecops/execution/SourceKernelPlan.h"
#include "vecops/execution/WorkspaceContext.h"

namespace vecops::execution::source_plan_details {

/** Borrow a typed operation only for the duration of launch_source_workspace.
 * No closure, tensor address or stack-backed axis span enters the replay cache.
 */
struct WorkspaceAction {
  template <typename Fn>
  explicit WorkspaceAction(Fn& fn) noexcept
    : object(&fn), invoke([](void* p, WorkspaceContext& workspace) { (*static_cast<Fn*>(p))(workspace); }) {}

  void operator()(WorkspaceContext& workspace) const { invoke(object, workspace); }

private:
  void* object;
  void (*invoke)(void*, WorkspaceContext&);
};

/** Execute once or prepare a plan. Description cannot run the computation.
 * The prepare action consumes the trace and publishes an owning typed plan.
 */
void launch_source_workspace(const VecopsCall& call, bool preparing, std::string_view recipe, WorkspaceAxes axes,
                             WorkspaceAction describe, WorkspaceAction prepare, WorkspaceAction execute);

/** Owns the backing plans, stable ABI views and per-lane replay workspaces.
 * The typed adapter retains execution, argument rebinding and grid barriers.
 * Instances cannot move: the context and exported buffer views point inside.
 */
class WorkspaceState {
protected:
  WorkspaceState(const VecopsCall& call, std::string_view recipe, LogicalBufferPlan logical,
                 nint_t resident_workers, std::span<const VecopsKernelInplaceV1> inplace,
                 bool parallel_grid, bool joined_phases);
  ~WorkspaceState();
  WorkspaceState(const WorkspaceState&) = delete;
  WorkspaceState& operator=(const WorkspaceState&) = delete;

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

  /** Complete the ABI around typed bind/replay/lane callbacks. The ABI
   * context always points at this base, including in the derived thunks. */
  VecopsPreparedKernelV1 workspace_abi(VecopsPreparedKernelV1 typed);
  // Keep the type-specific callback out of each plan's replay data.
  static int32_t checked_bind(void* p, const VecopsCall* call, VecopsError* e,
                              decltype(VecopsPreparedKernelV1::bind_prevalidated) bind_arguments);
  void rebind_context(const VecopsExecutionContext* context);

  void activate(const VecopsKernelBufferBindingV1* buffers, size_t count, const VecopsBufferOwnerV1* owner);
  void suspend();

  CallGuard guard_;
  std::string recipe_;
  LogicalBufferPlan logical_;
  VecopsExecutionContext context_{};
  nint_t workers_ = 1;
  std::vector<std::vector<VecopsBufferLifetimeV1>> lifetimes_;
  std::vector<VecopsKernelBufferRequirementV1> requirements_;
  std::shared_ptr<void> pool_owner_, owner_;
  std::optional<OwnedWorkspaceBinding> owned_;
  std::optional<BoundBufferPlan> bound_;
  std::unique_ptr<WorkspaceContext> replay_;
  std::vector<std::unique_ptr<WorkspaceContext>> lane_workspaces_;
  std::span<const VecopsKernelInplaceV1> inplace_;
  nint_t resident_workers_;
  bool running_ = false;

private:
  void activate_owned();
  void activate_replay(const BoundBufferPlan& plan);

  bool parallel_grid_, joined_phases_;
};

} // namespace vecops::execution::source_plan_details
