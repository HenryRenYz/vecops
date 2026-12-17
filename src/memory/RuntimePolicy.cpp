// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#include "vecops/memory/RuntimePolicy.h"
#include "details/RuntimeInternal.h"
#include "../../third_party/tomlplusplus/toml.hpp"
#include <limits>
#include <cmath>
#include <fstream>
#include <regex>
#include <sstream>

namespace vecops::memory::model {
namespace {
using namespace details;
void check(bool yes, const std::string& message) {
  if (!yes)
    throw Failure{Error{"policy.schema", message}};
}
template <class F>
auto checked(F&& fn) -> Result<decltype(fn())> {
  return protect([&]() -> decltype(fn()) {
    try {
      return fn();
    } catch (const toml::parse_error& e) {
      std::ostringstream message;
      message << e;
      throw Failure{Error{"policy.toml", message.str()}};
    }
  });
}
const toml::node& required(const toml::table& t, std::string_view key) {
  const auto* n = t.get(key);
  check(n != nullptr, "missing field: " + std::string(key));
  return *n;
}
const toml::table& table(const toml::node& n) {
  check(n.is_table(), "expected table");
  return *n.as_table();
}
std::string string(const toml::node& n) {
  check(n.is_string(), "expected string");
  return n.as_string()->get();
}
void fields(const toml::table& t, std::initializer_list<std::string_view> allowed) {
  for (const auto& [key, value] : t) {
    (void)value;
    check(std::find(allowed.begin(), allowed.end(), key.str()) != allowed.end(),
          "unknown field: " + std::string(key.str()));
  }
}
U size(const toml::node& n, bool zero = true) {
  const auto text = string(n);
  static const std::regex zeros(R"(^0+(?:\.0+)?\s*(GiB|MiB|KiB|B)$)");
  if (zero && std::regex_match(text, zeros))
    return 0;
  return take(parse_memory_size(text));
}
double fraction(const toml::node& n) {
  check(n.is_floating_point() || n.is_integer(), "expected numeric fraction");
  const double x = n.is_integer() ? static_cast<double>(n.as_integer()->get()) : n.as_floating_point()->get();
  check(std::isfinite(x) && x >= 0 && x <= 1, "fraction must be finite and in [0, 1]");
  return x;
}
std::variant<U, double> pair(const toml::table& t, const char* bytes, const char* ratio) {
  const auto* b = t.get(bytes);
  const auto* r = t.get(ratio);
  check(bool(b) != bool(r), "exactly one of " + std::string(bytes) + " / " + ratio + " is required");
  return b ? std::variant<U, double>{size(*b)} : std::variant<U, double>{fraction(*r)};
}
U resolve(const std::variant<U, double>& v, U base) {
  if (const auto* n = std::get_if<U>(&v))
    return *n;
  const double f = std::get<double>(v);
  check(std::isfinite(f) && f >= 0 && f <= 1, "fraction must be finite and in [0, 1]");
  // Limit values at one explicitly: rounding UINT64_MAX through a floating-point
  // type must not produce an out-of-range uint64 conversion on other platforms.
  if (f == 1)
    return base;
  return static_cast<U>(static_cast<long double>(base) * f);
}
std::string read_file(const std::string& path) {
  std::ifstream stream(path);
  check(bool(stream), "cannot open TOML file: " + path);
  std::stringstream content;
  content << stream.rdbuf();
  check(!stream.bad(), "cannot read TOML file: " + path);
  return content.str();
}
RuntimeCounts local_counts(std::string_view hardware, RuntimeCounts explicit_counts) {
  const auto t = toml::parse(hardware);
  const auto* groups = t.get_as<toml::table>("groups");
  if (groups)
    for (const auto& [name, value] : *groups)
      if (const auto* group = value.as_table())
        if (!group->contains("per")) {
          const auto* count = group->get("count");
          if (count && count->is_string() && count->as_string()->get() == "runtime")
            explicit_counts.try_emplace(std::string(name.str()), 1);
        }
  return explicit_counts;
}
void restrict_linux_allocation(LinuxDiscovery& discovery, const LinuxRuntimeOptions& options) {
  if (!options.home_numa) {
    check(options.region_numa.empty() && options.borrow_numa.empty(),
          "NUMA allocation region requires a home node");
    return;
  }
  const auto home=*options.home_numa;
  const std::set<unsigned> region(options.region_numa.begin(),options.region_numa.end());
  const std::set<unsigned> borrow(options.borrow_numa.begin(),options.borrow_numa.end());
  check(region.contains(home) && region.size()==options.region_numa.size() &&
        borrow.size()==options.borrow_numa.size(),"invalid NUMA allocation region");
  auto& scope=discovery.scope;
  std::set<std::string> home_services;
  std::set<std::optional<std::string>> home_localities;
  std::set<unsigned> ordinary_grant;
  for (const auto& [id, placement] : discovery.placements) {
    if (!placement.ordinary || !has(scope.allocatable_pools, id)) continue;
    ordinary_grant.insert(placement.os_numa);
    if (placement.os_numa != home) continue;
    home_localities.insert(placement.locality_group);
    if (const auto& service = find(discovery.graph.pools, id).read_service)
      home_services.insert(*service);
  }
  check(ordinary_grant.contains(home), "memory target is outside the Linux ordinary allocation grant");
  check(std::includes(ordinary_grant.begin(), ordinary_grant.end(), region.begin(), region.end()),
        "memory region contains a node outside the Linux ordinary allocation grant");
  unsigned last_ordinary = 0;
  std::map<std::string,double> outside;
  std::set<unsigned> resolved_borrow;
  for (const auto& id : scope.allocatable_pools) {
    const auto entry = discovery.placements.find(id);
    if (entry == discovery.placements.end()) continue;
    const auto& placement = entry->second;
    const auto node = placement.os_numa;
    const auto& pool = find(discovery.graph.pools, id);
    if ((placement.ordinary && node == home) || placement.cpu_numa == home) {
      check(placement.priority <= std::numeric_limits<unsigned>::max(), "allocation priority exceeds tier range");
      const auto tier = static_cast<unsigned>(placement.priority);
      scope.allocation_tiers.emplace(id, tier);
      last_ordinary = std::max(last_ordinary, tier);
      continue;
    }
    if (region.contains(node)) {
      const bool same_service = pool.read_service && home_services.contains(*pool.read_service);
      if (home_localities.contains(placement.locality_group)) {
        check(placement.priority <= std::numeric_limits<unsigned>::max() - !same_service,
              "allocation priority exceeds tier range");
        const auto tier = static_cast<unsigned>(placement.priority + !same_service);
        scope.allocation_tiers.emplace(id, tier);
        last_ordinary = std::max(last_ordinary, tier);
      }
      continue;
    }
    if (!borrow.contains(node) || !placement.borrowable) continue;
    scope.borrow_pools.push_back(id);
    resolved_borrow.insert(node);
    // Rank explicit borrowing by read paths from the actual compute grant.
    // A memory-only target is not an execution agent. Unknown path costs
    // remain eligible and follow known paths.
    std::optional<double> bandwidth;
    for (const auto& agent : discovery.graph.agents) {
      if (!has(scope.executable_agents,agent.id) || !has(agent.capabilities,std::string("host_load_store")))
        continue;
      double best = 0;
      for (const auto& access : discovery.graph.access) {
        if (access.agent != agent.id || access.pool != id || access.read_fabric.empty()) continue;
        double rate = std::numeric_limits<double>::infinity();
        for (const auto& link : access.read_fabric)
          rate = std::min(rate,find(discovery.graph.resources,link).bandwidth.value_or(0));
        best = std::max(best,rate);
      }
      bandwidth = bandwidth ? std::min(*bandwidth,best) : best;
    }
    outside.emplace(id,bandwidth.value_or(0));
  }
  for (const auto node : borrow)
    check(region.contains(node) || resolved_borrow.contains(node),
          "requested borrowed memory node is outside the Linux borrowable allocation grant");
  std::set<double,std::greater<>> levels;
  for (const auto& [id, bandwidth] : outside) levels.insert(bandwidth);
  check(levels.size() <= std::numeric_limits<unsigned>::max() - last_ordinary,
        "borrowing priority exceeds tier range");
  for (const auto& [id, bandwidth] : outside) {
    const auto rank = static_cast<unsigned>(std::distance(levels.begin(), levels.find(bandwidth)));
    scope.allocation_tiers.emplace(id, last_ordinary + 1 + rank);
  }
  std::erase_if(scope.allocatable_pools, [&](const auto& id) { return !scope.allocation_tiers.contains(id); });
  const auto rank_pool = [&](const auto& id) {
    const auto& placement = discovery.placements.at(id);
    return std::pair{!(placement.ordinary && placement.os_numa == home), scope.allocation_tiers.at(id)};
  };
  std::stable_sort(scope.allocatable_pools.begin(), scope.allocatable_pools.end(),
                   [&](const auto& lhs, const auto& rhs) { return rank_pool(lhs) < rank_pool(rhs); });
}

LinuxDiscovery discover(const std::optional<std::string>& file, LinuxRuntimeOptions& options,
                        const std::optional<std::string>& calibration = std::nullopt) {
  std::optional<HardwareExpansion> expansion;
  if (file) {
    const auto text = take(read_hardware_template(*file));
    if (calibration) {
      check(!options.calibration, "calibration supplied both as file and compiled options");
      auto compiled = take(expand_calibrated_hardware_template(text, *calibration,
                                                              local_counts(text, options.runtime_counts)));
      expansion = std::move(compiled.hardware);
      options.calibration = std::move(compiled.calibration);
    } else
      expansion = take(expand_hardware_template(text, local_counts(text, options.runtime_counts)));
  } else
    check(options.runtime_counts.empty(), "runtime counts require a hardware template");
  auto result = take(discover_linux_cpu(take(probe_linux_topology()), expansion ? &*expansion : nullptr));
  // These names are Linux backend bindings, independent of the hardware template
  // parser. An arbitrary requester-executed method may be a network method and
  // must never be inferred to mean memcpy.
  if (options.cpu_copy_methods.empty())
    if (std::any_of(result.graph.methods.begin(), result.graph.methods.end(),
                    [](const auto& m) { return m.id == "cpu_copy"; }))
      options.cpu_copy_methods.push_back("cpu_copy");
  if (options.cpu_queues.empty())
    for (const auto& agent : result.graph.agents)
      if (has(result.scope.executable_agents, agent.id) && has(agent.capabilities, std::string("host_load_store")))
        options.cpu_queues.emplace(agent.id, agent.id);
  return result;
}
} // namespace
void details::configure_numa_allocation(LinuxDiscovery& discovery, const LinuxRuntimeOptions& options) {
  auto& granted = discovery.scope.allocatable_pools;
  if (options.allowed_numa) {
    const std::set<unsigned> allowed(options.allowed_numa->begin(), options.allowed_numa->end());
    check(allowed.size() == options.allowed_numa->size(), "repeated NUMA node in allocation grant");
    const auto in_grant = [&](const auto& id) {
      const auto entry = discovery.placements.find(id);
      return entry == discovery.placements.end() || allowed.contains(entry->second.os_numa);
    };
    std::erase_if(granted, [&](const auto& id) { return !in_grant(id); });
    std::erase_if(discovery.scope.allocation_tiers, [&](const auto& pair) { return !in_grant(pair.first); });
    std::erase_if(discovery.scope.borrow_pools, [&](const auto& id) { return !in_grant(id); });
  }
  if (discovery.scope.allocation_tiers.empty())
    restrict_linux_allocation(discovery, options);
}
Result<LinuxDiscovery> inspect_linux_runtime(const std::optional<std::string>& hardware_file,
                                            LinuxRuntimeOptions options) {
  return checked([&] {
    auto result = discover(hardware_file, options);
    details::configure_numa_allocation(result, options);
    return result;
  });
}
Result<RuntimePolicy> parse_runtime_policy(std::string_view text) {
  return checked([&] {
    const auto root = toml::parse(text);
    fields(root, {"schema", "arena"});
    check(string(required(root, "schema")) == "memory-runtime/0.1", "unsupported runtime policy schema");
    const auto& a = table(required(root, "arena"));
    fields(a, {"domain_rule", "hard_limit_bytes", "hard_limit_fraction", "preallocate_bytes",
               "preallocate_fraction", "grow_by", "retain_idle", "page_size", "backing", "allow_growth",
               "group_min_free_fraction", "allow_domain_fallback"});
    RuntimeArenaPolicy p;
    p.domain_rule = string(required(a, "domain_rule"));
    check(!p.domain_rule.empty(), "domain_rule cannot be empty");
    p.hard_limit = {pair(a, "hard_limit_bytes", "hard_limit_fraction")};
    p.initial = {pair(a, "preallocate_bytes", "preallocate_fraction")};
    p.grow_by_bytes = size(required(a, "grow_by"));
    p.retain_idle_bytes = size(required(a, "retain_idle"));
    p.page_bytes = size(required(a, "page_size"), false);
    check(power2(p.page_bytes), "page_size must be a power of two");
    const auto mode = string(required(a, "backing"));
    check(mode == "private_memory" || mode == "shareable_remappable" || mode == "private_movable", "unknown backing mode");
    p.backing = mode == "private_memory" ? BackingMode::private_memory : mode == "private_movable" ? BackingMode::private_movable : BackingMode::shareable_remappable;
    const auto& grow = required(a, "allow_growth");
    check(grow.is_boolean(), "allow_growth must be boolean");
    p.allow_growth = grow.as_boolean()->get();
    if (const auto* minimum = a.get("group_min_free_fraction"))
      p.group_min_free_fraction = fraction(*minimum);
    if (const auto* fallback = a.get("allow_domain_fallback")) {
      check(fallback->is_boolean(), "allow_domain_fallback must be boolean");
      p.allow_domain_fallback = fallback->as_boolean()->get();
    }
    return RuntimePolicy{std::move(p)};
  });
}
Result<std::vector<ArenaOptions>> apply_runtime_policy(const LinuxDiscovery& discovery, LinuxRuntimeOptions& options,
                                                       const RuntimePolicy& policy) {
  return checked([&] {
    const auto& rule = policy.arena;
    check(!rule.domain_rule.empty(), "domain_rule cannot be empty");
    check(power2(rule.page_bytes), "page_size must be a power of two");
    check(rule.backing == BackingMode::private_memory || rule.backing == BackingMode::shareable_remappable || rule.backing == BackingMode::private_movable,
          "unknown backing mode");
    std::vector<ArenaOptions> arenas;
    auto constraints = options.shared_limits;
    auto minimum_free = options.group_min_free_bytes;
    std::set<std::string> ids;
    for (const auto& c : constraints)
      check(ids.insert(c.id).second, "duplicate existing budget constraint");
    for (const auto& domain : discovery.graph.domains) {
      if (domain.rule != rule.domain_rule)
        continue;
      std::vector<std::string> pools, groups, local_groups;
      U capacity = 0, local_capacity = 0;
      // The physical domain cap is independent of a participant's scope. A
      // restricted process sees fewer allocation candidates, not another copy
      // of the shared domain budget or a different authority configuration.
      for (const auto& id : domain.members) {
        const auto& p = find(discovery.graph.pools, id);
        if (!has(groups, p.capacity_group)) {
          const auto& group = find(discovery.graph.capacity_groups, p.capacity_group);
          check(group.capacity_bytes.has_value(), "policy needs discovered unique capacity");
          capacity = add(capacity, *group.capacity_bytes);
          groups.push_back(group.id);
          const U floor = resolve(rule.group_min_free_fraction, *group.capacity_bytes);
          if (floor)
            minimum_free[group.id] = std::max(minimum_free[group.id], floor);
        }
        if (has(discovery.scope.allocatable_pools, id)) {
          check(rule.page_bytes >= quantum(p), "policy page size below pool quantum");
          pools.push_back(id);
          if (!has(local_groups,p.capacity_group)) {
            local_capacity=add(local_capacity,*find(discovery.graph.capacity_groups,p.capacity_group).capacity_bytes);
            local_groups.push_back(p.capacity_group);
          }
        }
      }
      const U hard = resolve(rule.hard_limit.bytes_or_capacity_fraction, capacity);
      check(hard <= capacity, "domain hard limit exceeds managed capacity");
      const U domain_hard = hard / rule.page_bytes * rule.page_bytes;
      const auto id = "runtime-policy/" + domain.id;
      check(ids.insert(id).second, "policy budget constraint identity collision");
      constraints.push_back({id, groups, domain_hard});
      if (pools.empty()) continue;
      const U rounded_hard = std::min(domain_hard,local_capacity / rule.page_bytes * rule.page_bytes);
      U initial = resolve(rule.initial.bytes_or_limit_fraction, rounded_hard);
      check(initial <= rounded_hard, "preallocation exceeds domain hard limit");
      if (initial) initial = page_charge(initial,rule.page_bytes);
      check(initial <= rounded_hard,"rounded preallocation exceeds domain hard limit");
      arenas.push_back({domain.id, std::move(pools), Limit{rounded_hard}, Preallocate{initial}, rule.grow_by_bytes,
                        rule.retain_idle_bytes, rule.page_bytes, rule.backing, rule.allow_growth, rule.allow_domain_fallback});
    }
    check(!arenas.empty(), "domain_rule matches no allocatable domains");
    options.shared_limits = std::move(constraints);
    options.group_min_free_bytes = std::move(minimum_free);
    return arenas;
  });
}
Result<std::unique_ptr<MemoryRuntime>> make_policy_linux_runtime(LinuxDiscovery discovery, const RuntimePolicy& policy,
                                                                 LinuxRuntimeOptions options) {
  return checked([&] {
    details::configure_numa_allocation(discovery,options);
    auto arenas = take(apply_runtime_policy(discovery, options, policy));
    auto runtime = take(make_linux_runtime(std::move(discovery), std::move(options)));
    auto view = take(runtime->view(take(runtime->current_scope())));
    for (const auto& arena : arenas)
      take(runtime->create_arena(view, arena));
    return runtime;
  });
}
Result<std::unique_ptr<MemoryRuntime>> discover_linux_runtime(const std::optional<std::string>& hardware_file,
                                                              LinuxRuntimeOptions options) {
  return checked([&] {
    auto d = discover(hardware_file, options);
    return take(make_linux_runtime(std::move(d), std::move(options)));
  });
}
Result<std::unique_ptr<MemoryRuntime>> open_runtime(const std::string& hardware_file,
                                                    const std::optional<std::string>& policy_file,
                                                    const std::optional<std::string>& calibration_file) {
  return open_linux_runtime(hardware_file,policy_file,calibration_file,{});
}
Result<std::unique_ptr<MemoryRuntime>> open_linux_runtime(const std::string& hardware_file,
  const std::optional<std::string>& policy_file, const std::optional<std::string>& calibration_file,
  LinuxRuntimeOptions options) {
  return checked([&] {
    check(!hardware_file.empty(), "hardware TOML file path cannot be empty");
    std::optional<RuntimePolicy> policy;
    if (policy_file)
      policy = take(parse_runtime_policy(read_file(*policy_file)));
    const auto calibration = calibration_file ? std::optional<std::string>{read_file(*calibration_file)} : std::nullopt;
    auto d = discover(hardware_file, options, calibration);
    return policy ? take(make_policy_linux_runtime(std::move(d), *policy, std::move(options)))
                  : take(make_linux_runtime(std::move(d), std::move(options)));
  });
}
} // namespace vecops::memory::model
