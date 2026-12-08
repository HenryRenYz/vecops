// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once

#include "vecops/memory/Model.h"

#include <algorithm>
#include <iterator>
#include <utility>

namespace vecops::memory::model {

/// Only a known capacity rejection permits retrying a different placement.
inline bool placement_capacity_rejected(const Error& error) {
  return error.code == "capacity_exhausted" || error.code == "shared_capacity.exhausted" ||
         error.code == "shared_capacity.physical_free";
}

/// Attempt already validated candidates in policy order. A failed candidate
/// must release its reservations before returning a recoverable error.
template<class Allocate>
Result<Allocation> allocate_placement(std::span<const std::string> pools, Allocate&& allocate) {
  Error failure{"capacity_exhausted", "no placement candidate can satisfy allocation"};
  for (const auto& pool : pools) {
    auto result = allocate(pool);
    if (result)
      return result;
    failure = std::get<Error>(std::move(result.state));
    if (!placement_capacity_rejected(failure))
      break;
  }
  return {std::move(failure)};
}

/// Sum the modeled read/write service for a synthetic host access. Unknown
/// paths sort after complete estimates; the caller supplies its tie order.
inline std::pair<bool, double> host_placement_cost(const MemoryCostModel& model, const ResourceView& view,
    const TransferEndpoint& endpoint, std::uint64_t bytes, std::span<const std::string> consumers) {
  const CostContext context{view.epoch, {}, view.execution_slots, false};
  bool unknown = consumers.empty();
  double total = 0;
  for (const auto& agent : consumers)
    for (auto access : {AccessMode::read, AccessMode::write}) {
      auto result = model.estimate_access(view, {agent, endpoint, access, bytes, {}}, context);
      if (!result) {
        unknown = true;
        continue;
      }
      const auto& estimate = result.value();
      unknown |= estimate.quality == CostQuality::incomplete || !estimate.missing_facts.empty();
      total += estimate.total_us;
    }
  return {unknown, total};
}

/// Apply ordered candidates and an optional preference inside a storage grant.
inline Result<std::vector<std::string>> order_placement_pools(std::span<const std::string> grant,
    std::span<const std::string> requested, const std::optional<std::string>& preferred, bool fallback = true) {
  std::vector<std::string> result;
  if (requested.empty()) {
    result.assign(grant.begin(), grant.end());
  } else {
    result.reserve(requested.size());
    for (const auto& pool : requested) {
      if (std::find(grant.begin(), grant.end(), pool) == grant.end())
        return {Error{"invalid_argument", "requested pool is outside allocation grant"}};
      if (std::find(result.begin(), result.end(), pool) != result.end())
        return {Error{"invalid_argument", "duplicate requested pool"}};
      result.push_back(pool);
    }
  }
  if (preferred) {
    auto choice = std::find(result.begin(), result.end(), *preferred);
    if (choice == result.end())
      return {Error{"invalid_argument", "preferred pool not allowed"}};
    std::rotate(result.begin(), choice, std::next(choice));
  }
  if (!fallback && result.size() > 1)
    result.resize(1);
  return {std::move(result)};
}

} // namespace vecops::memory::model
