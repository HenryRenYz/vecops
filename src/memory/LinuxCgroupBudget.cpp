// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#include "details/LinuxCgroupBudget.h"

#include <algorithm>
#include <charconv>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <unistd.h>

namespace vecops::memory::model::details {
namespace {
using U = std::uint64_t;
using Path = std::filesystem::path;

bool member(std::string_view text, std::string_view wanted) {
  while (!text.empty()) {
    const auto end = text.find(',');
    if (text.substr(0, end) == wanted) return true;
    if (end == text.npos) break;
    text.remove_prefix(end + 1);
  }
  return false;
}

Path membership(const Path& file, bool unified) {
  std::ifstream memberships(file);
  std::string row;
  while (std::getline(memberships, row)) {
    const auto first = row.find(':');
    const auto second = first == row.npos ? row.npos : row.find(':', first + 1);
    if (second == row.npos) continue;
    const std::string_view controllers(row.data() + first + 1, second - first - 1);
    const bool matches = unified ? controllers.empty() && row.substr(0, first) == "0"
                                 : member(controllers, "memory");
    if (matches) {
      Path result(row.substr(second + 1));
      if (result.is_absolute() && result == result.lexically_normal()) return result;
    }
  }
  return {};
}

Path unescape_mount(std::string_view token) {
  std::string result;
  for (std::size_t i = 0; i < token.size(); ++i) {
    if (token[i] == '\\' && i + 3 < token.size() && token[i+1] >= '0' && token[i+1] <= '7'
        && token[i+2] >= '0' && token[i+2] <= '7' && token[i+3] >= '0' && token[i+3] <= '7') {
      result += static_cast<char>((token[i+1] - '0') * 64 + (token[i+2] - '0') * 8 + token[i+3] - '0');
      i += 3;
    } else {
      result += token[i];
    }
  }
  return result;
}

bool within(const Path& value, const Path& parent) {
  const auto relative = value.lexically_relative(parent);
  return !relative.empty() && *relative.begin() != "..";
}

std::optional<U> number(const Path& file) {
  std::ifstream stream(file);
  std::string text;
  if (!(stream >> text)) return std::nullopt;
  U value{};
  const auto end = text.data() + text.size();
  if (const auto parsed = std::from_chars(text.data(), end, value);
      parsed.ec == std::errc{} && parsed.ptr == end) return value;
  return std::nullopt;
}

std::optional<U> hard_limit(const Path& root, bool unified) {
  auto value = number(root / (unified ? "memory.max" : "memory.limit_in_bytes"));
  if (!unified && value) {
    const auto page_bytes = ::sysconf(_SC_PAGESIZE);
    if (page_bytes <= 0) return std::nullopt;
    const U sentinel = static_cast<U>(std::numeric_limits<long>::max()) / page_bytes * page_bytes;
    if (*value >= sentinel) value.reset();
  }
  return value;
}
} // namespace

LinuxCgroupBudget::LinuxCgroupBudget(Path proc) : proc_(std::move(proc)) {
  const auto self = proc_ / "self/cgroup";
  const auto combined = membership(self, true);
  const auto separate = membership(self, false);
  std::ifstream mounts(proc_ / "self/mountinfo");
  std::string row;
  while (std::getline(mounts, row)) {
    const auto separator = row.find(" - ");
    if (separator == row.npos) continue;
    std::istringstream before(row.substr(0, separator)), after(row.substr(separator + 3));
    std::string filesystem, device, options, id, parent, numbers, root, mount;
    if (!(after >> filesystem >> device >> options) || !(before >> id >> parent >> numbers >> root >> mount))
      continue;
    const bool unified = filesystem == "cgroup2";
    if (!unified && (filesystem != "cgroup" || !member(options, "memory"))) continue;
    const auto& leaf = unified ? combined : separate;
    const auto origin = unescape_mount(root);
    const auto location = unescape_mount(mount);
    if (leaf.empty() || !origin.is_absolute() || !location.is_absolute() || !within(leaf, origin)) continue;
    for (auto group = leaf; within(group, origin); group = group.parent_path()) {
      auto directory = (location / group.lexically_relative(origin)).lexically_normal();
      if ((group == leaf || unified || number(directory / "memory.use_hierarchy") == 1)
          && hard_limit(directory, unified).has_value())
        domains_.push_back({std::move(directory), group, unified});
      if (group == origin) break;
    }
  }
}

std::optional<U> LinuxCgroupBudget::remaining(const std::map<U, U>& pending_by_pid) const {
  std::optional<U> result;
  for (const auto& domain : domains_) {
    const auto limit = hard_limit(domain.controller, domain.unified);
    if (!limit) continue;
    const auto usage = number(domain.controller / (domain.unified ? "memory.current" : "memory.usage_in_bytes"));
    if (!usage) continue; // Only a complete kernel observation supplies a bound.
    auto free = *limit > *usage ? *limit - *usage : 0;
    const auto current = membership(proc_ / "self/cgroup", domain.unified);
    if (!within(current, domain.membership))
      throw std::invalid_argument("process moved outside its finite Linux memory controller");
    for (const auto& [pid, pending] : pending_by_pid) {
      const auto path = pid == static_cast<U>(::getpid()) ? current
        : membership(proc_ / std::to_string(pid) / "cgroup", domain.unified);
      // Missing peer membership cannot establish that it belongs elsewhere.
      if (path.empty() || within(path, domain.membership)) free = free > pending ? free - pending : 0;
    }
    result = result ? std::min(*result, free) : free;
  }
  return result;
}
} // namespace vecops::memory::model::details
