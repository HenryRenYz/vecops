// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
/** @file SourceWorkspacePlan.h
 * @brief Metadata-only preparation for source kernels that own their submission.
 * The declaration and execution entry points request identical workspace sites.
 */
#ifndef VECOPS_EXECUTION_SOURCE_WORKSPACE_PLAN_H
#define VECOPS_EXECUTION_SOURCE_WORKSPACE_PLAN_H

#include "vecops/execution/SourceKernelPlan.h"
#include "vecops/execution/WorkspaceContext.h"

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

template <typename Execute, typename Arguments>
class PreparedWorkspace {
public:
  PreparedWorkspace(const VecopsCall& call, std::string_view recipe, LogicalBufferPlan logical, Arguments arguments)
    : guard_(call), recipe_(recipe), logical_(std::move(logical)), arguments_(std::move(arguments)),
      vector_lengths_(current_thread_vector_lengths()) {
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
    return {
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
      .buffer_count = static_cast<uint32_t>(requirements_.size()), .buffers = requirements_.data(),
      .activate_buffers = [](void* p, const VecopsKernelBufferBindingV1* buffers, size_t count,
                             const VecopsBufferOwnerV1* owner, VecopsError* e) {
        return guarded(e, [&] { static_cast<PreparedWorkspace*>(p)->activate(buffers, count, owner); });
      },
      .suspend_buffers = [](void* p, VecopsError* e) {
        return guarded(e, [&] { static_cast<PreparedWorkspace*>(p)->suspend(); });
      },
    };
  }

private:
  [[nodiscard]] static const VecopsThreadPoolV1* execution_pool(const VecopsExecutionContext* context) noexcept {
    return context && context->struct_size >= offsetof(VecopsExecutionContext, thread_pool) + sizeof(context->thread_pool)
      ? context->thread_pool : nullptr;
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
    replay_ = std::make_unique<WorkspaceContext>(recipe_, *bound_, &context_, workers_);
    owner_ = std::move(retained);
  }

  void activate_owned() {
    auto provider = default_workspace_arena_provider();
    owned_.emplace(logical_, *provider);
    replay_ = std::make_unique<WorkspaceContext>(recipe_, owned_->bound(), &context_, workers_);
  }

  void suspend() {
    if (running_)
      throw std::logic_error("prepared workspace is running");
    replay_.reset();
    bound_.reset();
    owner_.reset();
    owned_.reset();
  }

  void replay() {
    if (running_ || !replay_ || effective_workers() != workers_)
      throw std::logic_error("prepared workspace is inactive or the execution budget changed");
    const ScopedArmVectorLengths lengths(vector_lengths_);
    const PlannedWorkspaceScope forbid_unplanned;
    struct RunningCall {
      bool& flag;
      ~RunningCall() { flag = false; }
    } call{running_};
    running_ = true;
    replay_->restart_replay();
    try {
      for (const auto& axis : logical_.axes)
        replay_->observe_axis(axis);
      std::apply([&](const auto&... args) { Execute{}(*replay_, args...); }, arguments_);
      replay_->finish_replay();
    } catch (...) {
      replay_->finish_replay();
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
  bool running_ = false;
};

template <typename Setup, typename Describe, typename Execute, typename... Args>
void launch_workspace(const VecopsCall* call, VecopsPreparedKernelV1* output, std::string_view recipe,
                      Setup setup, Describe describe, Execute execute, const Args&... args) {
  static_assert(std::is_empty_v<Describe> && std::is_empty_v<Execute>);
  auto layout = [&](WorkspaceContext& workspace) { describe(workspace, args...); };
  if (output) {
    WorkspaceContext workspace{describe_workspace, std::string(recipe), {}, call->context};
    setup(workspace);
    layout(workspace);
    auto instance = std::make_unique<PreparedWorkspace<Execute, std::tuple<Args...>>>(
      *call, recipe, workspace.finish_trace(), std::tuple{args...});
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
