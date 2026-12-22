// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
/** @file WorkspaceContext.cpp
 * @brief Shared placement and tracing implementation for workspace allocation sites.
 */
#include "vecops/execution/WorkspaceContext.h"

namespace vecops::execution {

WorkspaceContext::WorkspaceContext(std::string recipe, void* fast_base, nint_t fast_capacity, void* slow_base,
                                   nint_t slow_capacity, const VecopsExecutionContext* execution_context)
  : mode_(Mode::Dynamic)
  , recipe_(std::move(recipe))
  , fast_(fast_base, fast_capacity)
  , slow_(slow_base, slow_capacity) {
  bind_execution_context(execution_context);
  initialize_root();
}

WorkspaceContext::WorkspaceContext(TraceWorkspaceTag, std::string recipe, DecisionFingerprint fingerprint,
                                   void* fast_base, nint_t fast_capacity, void* slow_base, nint_t slow_capacity,
                                   const VecopsExecutionContext* execution_context, nint_t resolved_parallelism)
  : mode_(Mode::Trace)
  , recipe_(std::move(recipe))
  , fast_(fast_base, fast_capacity)
  , slow_(slow_base, slow_capacity)
  , trace_(std::make_unique<BufferTrace>(recipe_, fingerprint)) {
  bind_execution_context(execution_context, resolved_parallelism);
  initialize_root();
}

WorkspaceContext::WorkspaceContext(DescribeWorkspaceTag, std::string recipe, DecisionFingerprint fingerprint,
                                   const VecopsExecutionContext* execution_context, nint_t resolved_parallelism)
  : mode_(Mode::Describe)
  , recipe_(std::move(recipe))
  , trace_(std::make_unique<BufferTrace>(recipe_, fingerprint)) {
  bind_execution_context(execution_context, resolved_parallelism);
  initialize_root();
}

WorkspaceContext::WorkspaceContext(std::string recipe, const BoundBufferPlan& replay,
                                   const VecopsExecutionContext* execution_context, nint_t resolved_parallelism)
  : mode_(Mode::Replay)
  , recipe_(std::move(recipe))
  , replay_(&replay) {
  bind_execution_context(execution_context, resolved_parallelism);
  initialize_root();
}

void WorkspaceContext::initialize_root() {
  VECOPS_ASSERT(!recipe_.empty(), "workspace recipe name must not be empty");
  VECOPS_ASSERT(mode_ != Mode::Replay || replay_ != nullptr, "workspace replay plan is null");
  frames_.push_back(Frame{buffer_plan_details::hash(recipe_), fast_.mark(), slow_.mark(), 0, std::nullopt});
}

WorkspaceContext::~WorkspaceContext() = default;

void WorkspaceContext::index_root_sites(const LogicalBufferPlan& logical) {
  // Eagerly resolve once, outside execution. Keep lookup costs bounded
  // even on very large traces whose placement uses a linear site search.
  constexpr std::size_t max_sites = 128;
  if (logical.allocations.empty() || logical.allocations.size() > max_sites)
    return;
  root_sites_.reserve(logical.allocations.size());
  for (const auto& allocation : logical.allocations) {
    std::string_view name = allocation.canonical_path;
    if (!name.starts_with(recipe_) || name.size() <= recipe_.size() || name[recipe_.size()] != '/')
      break;
    name.remove_prefix(recipe_.size() + 1);
    const auto& request = allocation.request;
    if (name.find('/') != name.npos || buffer_site_id(recipe_, name, request.domain) != allocation.site)
      break;
    root_sites_.push_back({std::string(name), request, replay_->find(allocation.site, request)});
  }
  indexed_sites_ = root_sites_;
}

BoundBufferSlot WorkspaceContext::allocate_site(std::string_view local_name, BufferAllocationRequest request,
                                                bool persistent) {
  VECOPS_ASSERT(!finished_, "cannot allocate from a finished workspace context");
  validate_request(local_name, request);
  // An ordinal is only a hint. A changed order, lexical scope or
  // allocation contract must still go through the full checked lookup.
  if (next_site_ < indexed_sites_.size() && frames_.size() == 1) {
    const auto& entry = indexed_sites_[next_site_++];
    const auto& expected = entry.request;
    if (entry.name == local_name && request.bytes == expected.bytes && request.alignment == expected.alignment &&
        request.replicas == expected.replicas && request.domain == expected.domain &&
        request.placement == expected.placement) {
      notify_allocation(local_name, request, 3);
      return entry.slot;
    }
  }
  const auto site = buffer_site_id(frames_.back().path_hash, local_name, request.domain);
  if (trace_ != nullptr) {
    trace_request(local_name, request, site);
  }
  if (mode_ == Mode::Replay) {
    const auto slot = replay_->find(site, request);
    notify_allocation(local_name, request, 3); // pre-placed replay site
    return slot;
  }

  return allocate_dynamic_site(local_name, request, persistent);
}

void WorkspaceContext::trace_request(std::string_view local_name, const BufferAllocationRequest& request,
                                     BufferSiteId site) {
  const auto traced = trace_->request(local_name, request);
  VECOPS_ASSERT(traced == site, "workspace trace and execution site IDs differ");
}

BoundBufferSlot WorkspaceContext::allocate_dynamic_site(std::string_view local_name,
                                                        const BufferAllocationRequest& request, bool persistent) {
  const auto geometry = buffer_plan_details::candidate(request);
  const auto total = geometry.bytes, stride = geometry.stride;
  const auto allocation_alignment = geometry.alignment;
  if (mode_ == Mode::Describe || total == 0)
    return {nullptr, request.bytes, stride, request.replicas};

  if (request.placement != BufferPlacementPolicy::SlowAllowed && fast_.can_allocate(total, allocation_alignment)) {
    auto* data = static_cast<std::byte*>(fast_.allocate(total, allocation_alignment));
    notify_allocation(local_name, request, 0);
    return {data, request.bytes, stride, request.replicas};
  }
  VECOPS_ASSERT(request.placement != BufferPlacementPolicy::FastRequired,
                "required-fast workspace request does not fit in the fast arena");
  if (slow_.can_allocate(total, allocation_alignment)) {
    auto* data = static_cast<std::byte*>(slow_.allocate(total, allocation_alignment));
    notify_allocation(local_name, request, 1);
    return {data, request.bytes, stride, request.replicas};
  }
  const nint_t owned_alignment = std::max(allocation_alignment, static_cast<nint_t>(alignof(std::max_align_t)));
  VECOPS_ASSERT(static_cast<std::uint64_t>(total) <=
                  static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()),
                "workspace request exceeds the host address space");
  auto provider=workspace_provider_ ? workspace_arena_provider_from_abi(*workspace_provider_) :
    default_workspace_arena_provider();
  auto allocation = provider->allocate(BufferTier::Slow, total, owned_alignment);
  auto* data = allocation.data;
  auto& owner = persistent ? persistent_owned_ : owned_;
  owner.emplace_back(std::move(allocation));
  notify_allocation(local_name, request, 2);
  return {static_cast<std::byte*>(data), request.bytes, stride, request.replicas};
}

LogicalBufferPlan WorkspaceReplayCache::describe_plan(std::string_view recipe, DecisionFingerprint fingerprint,
                                                        const VecopsExecutionContext* execution_context,
                                                        nint_t parallelism, void* payload,
                                                        void (*layout)(void*, WorkspaceContext&)) {
  WorkspaceContext description{describe_workspace, std::string(recipe), fingerprint, execution_context, parallelism};
  layout(payload, description);
  return description.finish_trace();
}

WorkspaceReplayCache::~WorkspaceReplayCache() = default;

void WorkspaceReplayCache::admit(std::string_view recipe, const LogicalBufferPlan& logical) {
  entries_.emplace_front(recipe, logical, arena_provider_);
}

void WorkspaceReplayCache::discard_front() {
  entries_.pop_front();
}

void WorkspaceReplayCache::evict_if_full() {
  if (entries_.size() == capacity_)
    entries_.pop_back();
}

} // namespace vecops::execution
