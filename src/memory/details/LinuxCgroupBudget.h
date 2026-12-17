// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <vector>

namespace vecops::memory::model::details {
/** Finite Linux memory-controller limits in the current process hierarchy.
 * Unknown controllers and unlimited domains supply no bound. The observation
 * counts current usage exactly once, together with ordinary unbacked credit
 * belonging to the same domain. HugeTLB has a separate kernel controller.
 */
class LinuxCgroupBudget {
public:
  explicit LinuxCgroupBudget(std::filesystem::path proc_root = "/proc");

  bool observed() const noexcept { return !domains_.empty(); }

  std::optional<std::uint64_t> remaining(
      const std::map<std::uint64_t, std::uint64_t>& pending_by_pid) const;

private:
  struct Domain {
    std::filesystem::path controller;
    std::filesystem::path membership;
    bool unified;
  };
  std::filesystem::path proc_;
  std::vector<Domain> domains_;
};
} // namespace vecops::memory::model::details
