// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <vector>

namespace vecops::graph {
// Dense immutable input tables. Event zero denotes state present on entry.
using Index = std::size_t;
using Value = std::array<Index, 5>; // storage, producer, retained through, persistent, escapes
using Access = std::array<Index, 2>; // event, value
using Scan = std::array<Index, 2>; // begin, end (exclusive body bounds)
using Interval = std::array<Index, 3>; // first, last, persistent

struct Lifetimes {
  std::vector<Interval> values;
  std::vector<Interval> storage;
};

/** Union alias lifetimes after extending scan invariants and retained values.
 * Scan markers and explicit row operands are ordinary accesses at scan end.
 * An output is a definition, not an incoming scan invariant. */
inline Lifetimes analyze_liveness(Index end, std::span<const Index> allocations, std::span<const Value> values,
                                  std::span<const Access> reads, std::span<const Access> writes,
                                  std::span<const Scan> scans) {
  Lifetimes out;
  out.storage.resize(allocations.size(), {end, 0, 0});
  out.values.reserve(values.size());
  for (auto [begin, stop] : scans)
    if (begin >= stop || stop > end)
      throw std::invalid_argument("invalid scan bounds");
  for (auto [storage, first, retain, persistent, escapes] : values) {
    if (storage >= allocations.size() || allocations[storage] > end || first > end || retain > end)
      throw std::invalid_argument("invalid value lifetime");
    out.values.push_back({first, persistent || escapes ? end : std::max(first, retain), persistent});
  }
  auto visit = [&](std::span<const Access> accesses, bool input) {
    for (auto [event, value] : accesses) {
      if (event > end || value >= values.size())
        throw std::invalid_argument("invalid graph access");
      auto& last = out.values[value][1];
      last = std::max(last, event);
      if (input)
        for (auto [begin, stop] : scans)
          if (event > begin && event < stop && allocations[values[value][0]] < begin)
            last = std::max(last, stop);
    }
  };
  visit(reads, true);
  visit(writes, false);
  for (Index i = 0; i < values.size(); ++i) {
    auto& group = out.storage[values[i][0]];
    auto [first, last, persistent] = out.values[i];
    group[0] = std::min(group[0], first);
    group[1] = std::max(group[1], last);
    group[2] |= persistent;
  }
  return out;
}
} // namespace vecops::graph
