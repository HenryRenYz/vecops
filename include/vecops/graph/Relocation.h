// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once
#include <cstdint>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace vecops::graph {

// The executable image names logical sites only. Each binding owns fresh
// operands and ordering constraints, and consumes every site exactly once.
class Relocations {
public:
  using Site = std::int64_t;
  struct Binding {
    Site value;
    std::vector<Site> predecessors;
  };

  void add(Site site, Binding binding) {
    if (site < 0 || !entries_.emplace(site, std::move(binding)).second)
      throw std::invalid_argument("invalid or duplicate graph operand site");
  }

  Binding take(Site site) {
    auto entry = entries_.extract(site);
    if (!entry)
      throw std::invalid_argument("missing or repeated graph operand site");
    return std::move(entry.mapped());
  }

  void finish() const {
    if (!entries_.empty())
      throw std::invalid_argument("unconsumed graph operands");
  }

private:
  std::unordered_map<Site, Binding> entries_;
};

} // namespace vecops::graph
