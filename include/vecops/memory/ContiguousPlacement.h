// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once

#include "vecops/memory/ResourceModel.h"
#include <stdexcept>

namespace vecops::memory::model {
/** A view-scoped single-pool geometry. This is never admission authority.
 * Compile once per immutable view, policy, mode and access set. Size changes
 * only the page charge. A single segment of a striped plan is NOT proof. */
class ContiguousPlacement final {
public:
  static Result<ContiguousPlacement> prepare(const MemoryQueries& queries, const ResourceView& view,
                                             const PlacementPlan& plan, BackingMode mode,
                                             std::span<const AccessMode> access) {
    return from_query(plan, queries.resolve_placement(view, plan, 1, mode, access));
  }

  static Result<ContiguousPlacement> prepare(const ResourceModel& model, const ResourceView& view,
                                             const PlacementPlan& plan) {
    return from_query(plan, model.resolve_placement(view, plan, 1));
  }

private:
  static Result<ContiguousPlacement> from_query(const PlacementPlan& plan, Result<ResolvedPlacement> result) {
    if (plan.weights.size() != 1)
      return {Error{"placement", "expected a single-pool policy"}};
    if (!result)
      return {std::get<Error>(result.state)};
    const auto& p = result.value();
    if (p.segments.size() != 1 || p.segments.front().offset_bytes ||
        p.segments.front().pool != plan.weights.begin()->first || p.segments.front().size_bytes != p.page_bytes)
      return {Error{"placement", "backend did not provide contiguous page geometry"}};
    return {ContiguousPlacement(std::move(result).value())};
  }

public:
  ResolvedPlacement resolve(std::uint64_t bytes) const {
    auto placement = prototype_;
    placement.segments.front().size_bytes = page_charge(bytes, placement.page_bytes);
    return placement;
  }

  std::vector<ResolvedPlacement> resolve_all(std::span<const std::uint64_t> sizes) const {
    std::vector<ResolvedPlacement> result;
    result.reserve(sizes.size());
    for (const auto bytes : sizes)
      result.push_back(resolve(bytes));
    return result;
  }

private:
  explicit ContiguousPlacement(ResolvedPlacement prototype) : prototype_(std::move(prototype)) {}
  ResolvedPlacement prototype_;
};
} // namespace vecops::memory::model
