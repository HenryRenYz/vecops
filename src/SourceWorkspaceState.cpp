// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
/** @file SourceWorkspaceState.cpp
 * @brief Prepare, activate and suspend source workspace storage once per plan.
 */
#include "vecops/execution/SourceWorkspaceState.h"

namespace vecops::execution::source_plan_details {
namespace {

void validate_inplace_contracts(const VecopsCall& call,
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

} // namespace

void launch_source_workspace(const VecopsCall& call, bool preparing, std::string_view recipe, WorkspaceAxes axes,
                             WorkspaceAction describe, WorkspaceAction prepare, WorkspaceAction execute) {
  if (preparing) {
    WorkspaceContext workspace{describe_workspace, std::string(recipe), {}, call.context};
    axes(workspace);
    describe(workspace);
    prepare(workspace);
    return;
  }
  if (call.workspace || call.workspace_size)
    throw std::invalid_argument("planned source workspace requires a provider or named buffer bindings");
  auto run = [&](WorkspaceContext& workspace) {
    const PlannedWorkspaceScope forbid_unplanned;
    execute(workspace);
  };
  if (!try_workspace_replay(call.context, recipe, axes, run, describe)) {
    WorkspaceReplayCache invocation(1);
    invocation.invoke(recipe, {}, axes, run, call.context, describe);
  }
}

WorkspaceState::WorkspaceState(const VecopsCall& call, std::string_view recipe, LogicalBufferPlan logical,
                               nint_t resident_workers, std::span<const VecopsKernelInplaceV1> inplace,
                               bool parallel_grid, bool joined_phases)
  : guard_(call), recipe_(recipe), logical_(std::move(logical)), inplace_(inplace),
    resident_workers_(resident_workers), parallel_grid_(parallel_grid), joined_phases_(joined_phases) {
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

int32_t WorkspaceState::checked_bind(void* p, const VecopsCall* call, VecopsError* e,
                                     decltype(VecopsPreparedKernelV1::bind_prevalidated) bind_arguments) {
  auto& self = *static_cast<WorkspaceState*>(p);
  if (!call || !self.guard_.matches(*call) || execution_pool(call->context) != self.context_.thread_pool ||
      self.effective_workers() != self.workers_) {
    error(e, "prepared workspace metadata or execution context changed", VECOPS_STATUS_INVALID_ARGUMENT);
    return VECOPS_STATUS_INVALID_ARGUMENT;
  }
  return bind_arguments(p, call, e);
}

VecopsPreparedKernelV1 WorkspaceState::workspace_abi(VecopsPreparedKernelV1 typed) {
  typed.struct_size = sizeof(typed);
  typed.abi_major = 1;
  typed.context = this;
  typed.workers = static_cast<uint32_t>(workers_);
  typed.execution_context = &context_;
  typed.inplace_count = static_cast<uint32_t>(inplace_.size());
  typed.inplace = inplace_.data();
  typed.buffer_count = static_cast<uint32_t>(requirements_.size());
  typed.buffers = requirements_.data();
  typed.activate_buffers = [](void* p, const VecopsKernelBufferBindingV1* buffers, size_t count,
                              const VecopsBufferOwnerV1* owner, VecopsError* e) {
    return guarded(e, [&] { static_cast<WorkspaceState*>(p)->activate(buffers, count, owner); });
  };
  typed.suspend_buffers = [](void* p, VecopsError* e) {
    return guarded(e, [&] { static_cast<WorkspaceState*>(p)->suspend(); });
  };
  if (typed.run_lane) {
    if (const auto* pool = resident_pool(); supports_grid_team(pool)) {
      typed.workers = static_cast<uint32_t>(resident_workers_);
      typed.thread_pool = pool;
      typed.leave = [](void* p, uint32_t) { static_cast<WorkspaceState*>(p)->running_ = false; };
      typed.ends_with_team_join = 1;
    } else {
      typed.enter = nullptr;
      typed.run_lane = typed.run_lane_after_team_join = nullptr;
    }
  }
  return typed;
}

void WorkspaceState::rebind_context(const VecopsExecutionContext* context) {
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

WorkspaceState::~WorkspaceState() = default;

void WorkspaceState::activate(const VecopsKernelBufferBindingV1* buffers, size_t count, const VecopsBufferOwnerV1* owner) {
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

void WorkspaceState::activate_owned() {
  auto provider = default_workspace_arena_provider();
  owned_.emplace(logical_, *provider);
  activate_replay(owned_->bound());
}

void WorkspaceState::activate_replay(const BoundBufferPlan& plan) {
  auto workspace = std::make_unique<WorkspaceContext>(recipe_, plan, &context_, workers_);
  workspace->index_root_sites(logical_);
  if (parallel_grid_) {
    if (supports_grid_team(resident_pool())) {
      std::vector<std::unique_ptr<WorkspaceContext>> lanes;
      // Even a lane outside this plan's task budget must reach each
      // inter-phase barrier when a neighboring plan uses the wider team.
      const auto capacity = joined_phases_ ? execution::max_parallelism(resident_pool()) : resident_workers_;
      lanes.reserve(capacity);
      for (nint_t worker = 0; worker < capacity; ++worker) {
        lanes.push_back(std::make_unique<WorkspaceContext>(recipe_, plan, &context_, workers_));
        lanes.back()->indexed_sites_ = workspace->indexed_sites_;
      }
      lane_workspaces_ = std::move(lanes);
    }
  }
  replay_ = std::move(workspace);
}

void WorkspaceState::suspend() {
  if (running_)
    throw std::logic_error("prepared workspace is running");
  lane_workspaces_.clear();
  replay_.reset();
  bound_.reset();
  owner_.reset();
  owned_.reset();
}

} // namespace vecops::execution::source_plan_details
