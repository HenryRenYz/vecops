// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
/** @file BufferPlacement.cpp
 * @brief Shared workspace placement and external binding checks for source kernels.
 */
#include "vecops/execution/WorkspaceArena.h"

namespace vecops::execution {
BufferPlacement place_buffers(const LogicalBufferPlan& logical, nint_t fast_capacity, nint_t slow_capacity,
                              const std::vector<BufferReservation>& reserved) {
  VECOPS_CHECK(fast_capacity >= 0 && slow_capacity >= 0, "workspace capacities must be non-negative");
  std::vector<buffer_plan_details::PlacementCandidate> candidates;
  candidates.reserve(logical.allocations.size());
  for (std::size_t index = 0; index < logical.allocations.size(); ++index)
    candidates.push_back(buffer_plan_details::candidate(logical, index));
  std::stable_sort(candidates.begin(), candidates.end(), [&](const auto& left, const auto& right) {
    const auto& l = logical.allocations[left.logical_index].request;
    const auto& r = logical.allocations[right.logical_index].request;
    if (l.placement != r.placement)
      return l.placement < r.placement;
    const double l_traffic = l.estimated_traffic_bytes == 0.0 ? double(left.bytes) : l.estimated_traffic_bytes;
    const double r_traffic = r.estimated_traffic_bytes == 0.0 ? double(right.bytes) : r.estimated_traffic_bytes;
    const double ld = left.bytes == 0 ? l_traffic : l_traffic / double(left.bytes);
    const double rd = right.bytes == 0 ? r_traffic : r_traffic / double(right.bytes);
    if (ld != rd)
      return ld > rd;
    return logical.allocations[left.logical_index].canonical_path <
           logical.allocations[right.logical_index].canonical_path;
  });

  BufferPlacement result{logical.fingerprint, logical.axes, {}, 0, 0};
  result.entries.reserve(candidates.size());
  std::vector<std::size_t> placed_logical;
  placed_logical.reserve(candidates.size());
  for (const auto& candidate : candidates) {
    const auto& allocation = logical.allocations[candidate.logical_index];
    const bool may_use_fast = allocation.request.placement != BufferPlacementPolicy::SlowAllowed;
    nint_t offset = may_use_fast
                      ? buffer_plan_details::place_in_tier(logical, candidate, BufferTier::Fast, result.entries,
                                                           placed_logical, fast_capacity, reserved)
                      : -1;
    BufferTier tier = BufferTier::Fast;
    if (offset < 0) {
      VECOPS_CHECK(allocation.request.placement != BufferPlacementPolicy::FastRequired,
                   "required-fast workspace does not fit in the fast arena");
      tier = BufferTier::Slow;
      offset = buffer_plan_details::place_in_tier(logical, candidate, tier, result.entries, placed_logical,
                                                  slow_capacity, reserved);
      VECOPS_CHECK(offset >= 0, "workspace plan does not fit in either arena");
    }
    result.entries.push_back(BufferPlacementEntry{
      allocation.site, tier, offset, allocation.request.bytes, candidate.stride, allocation.request.replicas,
      candidate.alignment, allocation.request.domain, allocation.request.alignment, allocation.request.placement});
    placed_logical.push_back(candidate.logical_index);
    const nint_t end = buffer_plan_details::checked_add(offset, candidate.bytes);
    if (tier == BufferTier::Fast)
      result.fast_bytes = std::max(result.fast_bytes, end);
    else
      result.slow_bytes = std::max(result.slow_bytes, end);
  }
  return result;
}
BoundBufferPlan::BoundBufferPlan(const LogicalBufferPlan& logical, std::span<const ExternalBufferBinding> bindings)
  : logical_(&logical) {
  const auto& allocations = logical.allocations;
  VECOPS_CHECK(bindings.size() == allocations.size(), "workspace binding count differs from requirements");
  external_.reserve(allocations.size());
  std::vector<std::pair<std::uintptr_t, std::uintptr_t>> ranges;
  ranges.reserve(allocations.size());
  std::vector<bool> matched(bindings.size(), false);
  for (std::size_t i = 0; i < allocations.size(); ++i) {
    const auto& allocation = allocations[i];
    const auto found = std::find_if(bindings.begin(), bindings.end(),
                                    [&](const auto& item) { return item.name == allocation.canonical_path; });
    VECOPS_CHECK(found != bindings.end(), "workspace binding name is missing");
    const auto index = static_cast<std::size_t>(found - bindings.begin());
    VECOPS_CHECK(!matched[index], "workspace binding name is repeated");
    matched[index] = true;
    const auto geometry = buffer_plan_details::candidate(logical, i);
    const auto required = buffer_plan_details::checked_add(
      buffer_plan_details::checked_mul(geometry.stride, allocation.request.replicas - 1), allocation.request.bytes);
    const auto begin = reinterpret_cast<std::uintptr_t>(found->address);
    VECOPS_CHECK(found->replica_stride == static_cast<std::uint64_t>(geometry.stride) &&
                   found->bytes >= static_cast<std::uint64_t>(required) && (!required || found->address) &&
                   begin % static_cast<std::uintptr_t>(geometry.alignment) == 0 &&
                   found->bytes <= static_cast<std::uint64_t>(std::numeric_limits<nint_t>::max()) &&
                   found->bytes <= std::numeric_limits<std::uintptr_t>::max() - begin,
                 "workspace binding violates capacity, alignment or replica stride");
    const auto end = begin + static_cast<std::uintptr_t>(required);
    for (std::size_t j = 0; j < ranges.size(); ++j) {
      const auto [other_begin, other_end] = ranges[j];
      VECOPS_CHECK(begin == end || other_begin == other_end || begin >= other_end || other_begin >= end ||
                     !buffer_plan_details::overlaps(allocation, allocations[j]),
                   "live workspace buffer mappings overlap");
    }
    ranges.emplace_back(begin, end);
    external_.push_back({static_cast<std::byte*>(found->address), allocation.request.bytes, geometry.stride,
                         allocation.request.replicas});
  }
}
BufferPlacement AbiWorkspaceArenaProvider::place(const LogicalBufferPlan& logical) {
  if (provider_.struct_size < offsetof(VecopsWorkspaceArenaProvider, place_buffers) + sizeof(provider_.place_buffers) ||
      provider_.place_buffers == nullptr)
    return WorkspaceArenaProvider::place(logical);
  std::vector<VecopsBufferRequirementV1> requests;
  std::vector<std::vector<VecopsBufferLifetimeV1>> lifetimes;
  lifetimes.reserve(logical.allocations.size());
  requests.reserve(logical.allocations.size());
  for (const auto& allocation : logical.allocations) {
    auto& times = lifetimes.emplace_back();
    for (const auto& t : allocation.lifetimes)
      times.push_back({t.begin, t.end});
    const auto& r = allocation.request;
    requests.push_back({allocation.canonical_path.c_str(), static_cast<std::uint64_t>(r.bytes),
                        static_cast<std::uint64_t>(r.alignment), static_cast<std::uint64_t>(r.replicas),
                        static_cast<std::uint32_t>(r.domain), static_cast<std::uint32_t>(r.placement),
                        r.estimated_traffic_bytes, times.data(), times.size()});
  }
  std::vector<VecopsBufferPlacementV1> placements(requests.size());
  std::array<char, 512> message{};
  VecopsError error{sizeof(error), 0, message.data(), message.size(), 0};
  const auto status =
    provider_.place_buffers(provider_.context, requests.data(), requests.size(), placements.data(), &error);
  if (status != VECOPS_STATUS_OK)
    throw WorkspaceArenaUnavailable(message.data());
  BufferPlacement result{logical.fingerprint, logical.axes, {}, 0, 0};
  for (std::size_t i = 0; i < placements.size(); ++i) {
    const auto& p = placements[i];
    const auto& a = logical.allocations[i];
    const auto candidate = buffer_plan_details::candidate(logical, i);
    if (p.tier != VECOPS_WORKSPACE_TIER_FAST && p.tier != VECOPS_WORKSPACE_TIER_SLOW)
      throw WorkspaceArenaUnavailable("buffer provider returned an invalid tier");
    const auto tier = p.tier == VECOPS_WORKSPACE_TIER_FAST ? BufferTier::Fast : BufferTier::Slow;
    if (p.offset > static_cast<std::uint64_t>(capacity(tier)) ||
        static_cast<std::uint64_t>(candidate.bytes) > static_cast<std::uint64_t>(capacity(tier)) - p.offset ||
        p.offset % candidate.alignment ||
        (a.request.placement == BufferPlacementPolicy::FastRequired && tier != BufferTier::Fast) ||
        (a.request.placement == BufferPlacementPolicy::SlowAllowed && tier != BufferTier::Slow))
      throw WorkspaceArenaUnavailable("buffer provider violated the allocation contract");
    result.entries.push_back({a.site, tier, static_cast<nint_t>(p.offset), a.request.bytes, candidate.stride,
                              a.request.replicas, candidate.alignment, a.request.domain, a.request.alignment,
                              a.request.placement});
    auto& size = tier == BufferTier::Fast ? result.fast_bytes : result.slow_bytes;
    size = std::max(size, buffer_plan_details::checked_add(p.offset, candidate.bytes));
  }
  return result;
}
} // namespace vecops::execution
