// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#include "vecops/memory/LinuxDiscovery.h"
#include "details/LinuxFreeCapacity.h"
#include <algorithm>
#include <cerrno>
#include <charconv>
#include <filesystem>
#include <fstream>
#include <fcntl.h>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>
#include <sched.h>

namespace vecops::memory::model {
namespace {
using U = std::uint64_t;
void check(bool ok, const std::string& message) {
  if (!ok)
    throw std::invalid_argument(message);
}
template <class F>
auto checked(F&& fn) -> Result<decltype(fn())> {
  try {
    return {fn()};
  } catch (const std::invalid_argument& e) {
    return {Error{"linux.discovery", e.what()}};
  } catch (const std::runtime_error& e) {
    return {Error{"linux.probe", e.what()}};
  }
}
std::string trim(std::string_view text) {
  const auto begin = text.find_first_not_of(" \t\n\r");
  if (begin == std::string_view::npos)
    return {};
  return std::string(text.substr(begin, text.find_last_not_of(" \t\n\r") - begin + 1));
}
U decimal(std::string_view text) {
  U value{};
  const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
  check(!text.empty() && parsed.ec == std::errc{} && parsed.ptr == text.data() + text.size(), "invalid Linux integer");
  return value;
}
std::vector<unsigned> ids(std::string_view input) {
  std::set<unsigned> result;
  const auto text = trim(input);
  if (text.empty())
    return {};
  std::size_t begin = 0;
  while (begin < text.size()) {
    const auto comma = text.find(',', begin);
    const auto token =
      std::string_view(text).substr(begin, comma == std::string::npos ? text.size() - begin : comma - begin);
    const auto dash = token.find('-');
    const U low = decimal(token.substr(0, dash));
    const U high = dash == std::string_view::npos ? low : decimal(token.substr(dash + 1));
    check(low <= high && high <= std::numeric_limits<unsigned>::max() && high - low < 1000000,
          "invalid/oversized Linux ID range");
    for (U value = low; value <= high; ++value)
      check(result.insert(static_cast<unsigned>(value)).second, "duplicate/overlapping Linux ID range");
    check(result.size() <= 1000000, "Linux ID set exceeds 1000000 entries");
    if (comma == std::string::npos)
      break;
    begin = comma + 1;
    check(begin < text.size(), "trailing comma in Linux ID list");
  }
  return {result.begin(), result.end()};
}
std::string read(const std::filesystem::path& path) {
  std::ifstream file(path);
  if (!file)
    throw std::runtime_error("cannot read " + path.string());
  std::ostringstream content;
  content << file.rdbuf();
  if (file.bad())
    throw std::runtime_error("failed reading " + path.string());
  return content.str();
}
std::vector<unsigned> affinity() {
  for (std::size_t bytes = 128; bytes <= 131072; bytes *= 2) {
    std::vector<unsigned long> mask((bytes + sizeof(unsigned long) - 1) / sizeof(unsigned long), 0);
    if (::sched_getaffinity(0, mask.size() * sizeof(unsigned long), reinterpret_cast<cpu_set_t*>(mask.data())) == 0) {
      std::vector<unsigned> result;
      for (std::size_t word = 0; word < mask.size(); ++word)
        for (unsigned bit = 0; bit < sizeof(unsigned long) * 8; ++bit)
          if (mask[word] & (1UL << bit))
            result.push_back(static_cast<unsigned>(word * sizeof(unsigned long) * 8 + bit));
      return result;
    }
    if (errno != EINVAL)
      throw std::runtime_error("sched_getaffinity failed, errno=" + std::to_string(errno));
  }
  throw std::runtime_error("affinity mask exceeds supported CPU count");
}
std::map<std::string, std::string> colon_fields(std::string_view source) {
  std::istringstream lines{std::string(source)};
  std::map<std::string, std::string> result;
  std::string line;
  while (std::getline(lines, line)) {
    const auto at = line.find(':');
    if (at != std::string::npos)
      result.emplace(trim(std::string_view(line).substr(0, at)), trim(std::string_view(line).substr(at + 1)));
  }
  return result;
}
U node_memory(std::string_view content, std::string_view field) {
  std::istringstream lines{std::string(content)};
  std::string line;
  while (std::getline(lines, line)) {
    const auto at = line.find(std::string(field) + ":");
    if (at == std::string::npos)
      continue;
    std::istringstream value(line.substr(at + field.size() + 1));
    std::string count, unit, extra;
    value >> count >> unit;
    check(!count.empty() && unit == "kB" && !(value >> extra), "invalid node memory quantity");
    const U kib = decimal(count);
    check(kib <= std::numeric_limits<U>::max() / 1024, "node memory overflow");
    return kib * 1024;
  }
  throw std::runtime_error("missing node memory field: " + std::string(field));
}
std::filesystem::path node_path(unsigned node) {
  return std::filesystem::path("/sys/devices/system/node") / ("node" + std::to_string(node));
}
std::optional<unsigned> topology_value(const std::vector<unsigned>& cpus, std::string_view name) {
  std::optional<unsigned> result;
  for (unsigned cpu : cpus) {
    const auto path = std::filesystem::path("/sys/devices/system/cpu") /
      ("cpu" + std::to_string(cpu)) / "topology" / name;
    if (!std::filesystem::exists(path))
      return std::nullopt;
    const auto value = trim(read(path));
    if (value == "-1")
      return std::nullopt;
    const U id = decimal(value);
    check(id <= std::numeric_limits<unsigned>::max(), "CPU topology ID is too large");
    if (result && *result != id)
      return std::nullopt;
    result = id;
  }
  return result;
}
std::map<unsigned, unsigned> distances(const std::filesystem::path& path, const std::vector<unsigned>& online) {
  if (!std::filesystem::exists(path))
    return {};
  std::map<unsigned, unsigned> result;
  std::istringstream row(read(path));
  std::string value;
  for (const auto peer : online) {
    check(bool(row >> value), "incomplete NUMA distance matrix: " + path.string());
    const U cost = decimal(value);
    check(cost <= std::numeric_limits<unsigned>::max(), "NUMA distance exceeds Linux range");
    result.emplace(peer, static_cast<unsigned>(cost));
  }
  check(!(row >> value), "inconsistent NUMA distance matrix: " + path.string());
  return result;
}
U node_free_capacity(std::string_view meminfo, unsigned node, U page_bytes,
                     const std::map<unsigned, U>& zone_pages) {
  const auto zone = zone_pages.find(node);
  check(zone != zone_pages.end() || node_memory(meminfo, "MemTotal") == 0,
        "missing NUMA kernel free-capacity source");
  const U pages = zone == zone_pages.end() ? 0 : zone->second;
  check(pages <= std::numeric_limits<U>::max() / page_bytes, "zone free capacity overflow");
  // The kernel samples are independent. Use the lower ordinary-page estimate.
  return std::min(node_memory(meminfo, "MemFree"), pages * page_bytes);
}
bool intersects(const std::vector<unsigned>& a, const std::set<unsigned>& b) {
  return std::any_of(a.begin(), a.end(), [&](unsigned id) { return b.contains(id); });
}
std::string list(const std::vector<unsigned>& values) {
  std::string result;
  for (auto value : values) {
    if (!result.empty())
      result += ',';
    result += std::to_string(value);
  }
  return result;
}
struct Physical {
  std::vector<const LinuxNumaNode*> cpu, memory;
  std::map<unsigned, const LinuxNumaNode*> nodes;
  std::set<unsigned> allowed_cpus, allowed_memory;
  std::map<unsigned, const LinuxDmaDevice*> dma;
};
Physical validate(const LinuxTopologySnapshot& input) {
  check(input.base_page_bytes && !(input.base_page_bytes & (input.base_page_bytes - 1)), "invalid base page size");
  Physical p;
  std::set<unsigned> all_cpus, present_cpus;
  for (const auto& node : input.nodes) {
    check(p.nodes.emplace(node.os_numa, &node).second, "duplicate OS NUMA node");
    check(node.available_bytes <= node.capacity_bytes, "node available bytes exceed capacity");
    for (auto cpu : node.cpus)
      check(all_cpus.insert(cpu).second, "duplicate CPU within/across NUMA nodes");
    const auto& present = node.present_cpus.empty() ? node.cpus : node.present_cpus;
    check(node.present || (!node.online && present.empty() && node.capacity_bytes == 0),
          "a possible node without physical evidence has CPUs, memory, or online status");
    for (auto cpu : present)
      check(present_cpus.insert(cpu).second, "duplicate present CPU within/across NUMA nodes");
    for (auto cpu : node.cpus)
      check(node.online && std::find(present.begin(), present.end(), cpu) != present.end(),
            "online CPU is absent from its physical node");
    if (!present.empty())
      p.cpu.push_back(&node);
    if (node.online && node.capacity_bytes)
      p.memory.push_back(&node);
  }
  check(!p.cpu.empty() && !p.memory.empty(), "missing physical CPU or memory nodes");
  std::sort(p.cpu.begin(), p.cpu.end(), [](const auto* a, const auto* b) { return a->os_numa < b->os_numa; });
  std::sort(p.memory.begin(), p.memory.end(), [](const auto* a, const auto* b) { return a->os_numa < b->os_numa; });
  for (auto cpu : input.allowed_cpus)
    check(all_cpus.contains(cpu) && p.allowed_cpus.insert(cpu).second, "unknown/duplicate affinity CPU");
  for (auto node : input.allowed_memory_nodes)
    check(p.nodes.contains(node) && p.allowed_memory.insert(node).second, "unknown/duplicate memory grant");
  check(!p.allowed_cpus.empty() && !p.allowed_memory.empty(), "empty process CPU/memory grant");
  for (const auto& device : input.dma_devices) {
    check(!device.path.empty() && p.dma.emplace(device.role, &device).second, "duplicate/invalid DMA role");
  }
  return p;
}
std::vector<std::string> cpu_capabilities() {
  return {"execute", "copy", "host_load_store"};
}
BackendDescriptor cpu_descriptor(const std::string& id, const LinuxNumaNode& node,
                                 const LinuxTopologySnapshot& snapshot, const Physical& p) {
  std::vector<unsigned> active;
  for (auto cpu : node.cpus)
    if (p.allowed_cpus.contains(cpu))
      active.push_back(cpu);
  std::sort(active.begin(), active.end());
  auto cpus = node.cpus;
  std::sort(cpus.begin(), cpus.end());
  BackendDescriptor result{id,
          "linux_cpu",
          {{"os_numa", std::to_string(node.os_numa)},
           {"cpus", list(cpus)},
           {"allowed_cpus", list(active)},
           {"raw_cpu_model", snapshot.raw_cpu_model}}};
  if (node.package)
    result.labels.emplace("physical_package", std::to_string(*node.package));
  if (node.die)
    result.labels.emplace("physical_die", std::to_string(*node.die));
  return result;
}
void bind_pool(LinuxDiscovery& output, const std::string& id, const LinuxNumaNode& node,
               const LinuxTopologySnapshot& snapshot, const Physical& p,
               LinuxPoolPlacement placement, const std::string& memory_type) {
  output.pool_bindings.push_back({id, {node.os_numa}, "host"});
  output.pool_available_bytes.emplace(id, node.available_bytes);
  output.scope.accessible_pools.push_back(id);
  const bool grant = p.allowed_memory.contains(node.os_numa);
  if (grant)
    output.scope.allocatable_pools.push_back(id);
  output.descriptors.push_back({id,
                                "linux_numa",
                                {{"os_numa", std::to_string(node.os_numa)},
                                 {"allocation_granted", grant ? "true" : "false"},
                                 {"available_source", "Linux zone headroom (no reclaim)"}}});
  output.descriptors.back().labels.emplace("ordinary_allocation", placement.ordinary ? "true" : "false");
  if (placement.cpu_numa)
    output.descriptors.back().labels.emplace("cpu_home_numa", std::to_string(*placement.cpu_numa));
  if (placement.locality_group)
    output.descriptors.back().labels.emplace("socket", *placement.locality_group);
  if (!memory_type.empty())
    output.descriptors.back().labels.emplace("memory_type", memory_type);
  output.placements.emplace(id, std::move(placement));
  HardwareBinding binding;
  binding.capacity_bytes = node.capacity_bytes;
  binding.address_space = "host";
  binding.granularity_bytes = snapshot.base_page_bytes;
  binding.page_sizes_bytes = {snapshot.base_page_bytes};
  output.inventory.bindings.emplace(id, std::move(binding));
}
LinuxDiscovery generic(const LinuxTopologySnapshot& snapshot, const Physical& p) {
  LinuxDiscovery result;
  for (std::size_t i = 0; i < p.cpu.size(); ++i) {
    const auto& n = *p.cpu[i];
    const auto id = "linux/cpu[" + std::to_string(i) + "]";
    result.graph.agents.push_back({id, cpu_capabilities(), "host"});
    result.descriptors.push_back(cpu_descriptor(id, n, snapshot, p));
    if (intersects(n.cpus, p.allowed_cpus))
      result.scope.executable_agents.push_back(id);
  }
  for (std::size_t i = 0; i < p.memory.size(); ++i) {
    const auto& n = *p.memory[i];
    const auto id = "linux/pool[" + std::to_string(i) + "]", service = id + "/service";
    result.graph.pools.push_back(
      {id, n.capacity_bytes, "host", snapshot.base_page_bytes, {snapshot.base_page_bytes}, service, service, id});
    result.graph.capacity_groups.push_back({id, n.capacity_bytes});
    result.graph.resources.push_back(
      {service, "linux_memory", {}, {}, {}, SharingMode::shared, ResourceKind::bandwidth, {}});
    const bool attached = !n.cpus.empty() || !n.present_cpus.empty();
    bind_pool(result, id, n, snapshot, p,
              {n.os_numa, attached ? std::optional{n.os_numa} : std::nullopt,
               n.package ? std::optional{"package[" + std::to_string(*n.package) + "]"} : std::nullopt,
               attached, true, 0}, "host");
  }
  for (const auto& a : result.graph.agents)
    for (const auto& pool : result.graph.pools)
      result.graph.access.push_back({a.id + "->" + pool.id,
                                     "linux_host_access",
                                     a.id,
                                     pool.id,
                                     {AccessMode::read, AccessMode::write},
                                     {},
                                     {},
                                     MappingMode::direct,
                                     {},
                                     pool.read_service,
                                     pool.write_service,
                                     {},
                                     {}});
  Method copy{"cpu_copy", true, {}, {}, {}, {}};
  for (const auto& source : result.graph.pools)
    for (const auto& target : result.graph.pools)
      copy.routes.push_back(
        {"$request:" + source.id + "->" + target.id,
         {},
         {},
         source.id,
         target.id,
         {{*source.read_service, DemandKind::read, 1, 0}, {*target.write_service, DemandKind::write, 1, 0}}});
  result.graph.methods.push_back(std::move(copy));
  // No template was bound, so this is not a complete HardwareInventory contract.
  result.inventory.bindings.clear();
  return result;
}
bool has_physical_cpus(const LinuxNumaNode& node) {
  return !node.present_cpus.empty() || !node.cpus.empty();
}
unsigned physical_id(U id) {
  check(id <= std::numeric_limits<unsigned>::max(), "physical ID exceeds Linux range");
  return static_cast<unsigned>(id);
}
std::optional<unsigned> distance(const LinuxNumaNode& source, unsigned target) {
  const auto found = source.distances.find(target);
  return found != source.distances.end() && found->second > 0 && found->second < 255
    ? std::optional{found->second} : std::nullopt;
}
const LinuxNumaNode& select_node(const std::vector<const LinuxNumaNode*>& candidates,
                                std::optional<U> id, const std::string& purpose) {
  std::vector<unsigned> matches;
  const LinuxNumaNode* selected = nullptr;
  for (const auto* node : candidates) {
    matches.push_back(node->os_numa);
    if ((!id && candidates.size() == 1) || (id && node->os_numa == *id))
      selected = node;
  }
  check(selected, purpose + ": no unique binding for " + (id ? std::to_string(*id) : "unspecified node") +
                    "; candidates are [" + list(matches) + "]");
  return *selected;
}
const LinuxNumaNode& near_node(const Physical& physical, const LinuxNumaNode& owner,
                               const HardwareBindingRule& rule, const std::string& pool) {
  std::set<U> declared;
  for (const auto& [cpu, memory] : rule.owner_to_instance) {
    (void)cpu;
    declared.insert(memory);
  }
  std::vector<const LinuxNumaNode*> candidates;
  for (const auto* node : physical.memory)
    if (!has_physical_cpus(*node) && (declared.empty() || declared.contains(node->os_numa)))
      candidates.push_back(node);
  const LinuxNumaNode* nearest = nullptr;
  unsigned minimum = std::numeric_limits<unsigned>::max();
  for (const auto* node : candidates) {
    const auto measured = distance(owner, node->os_numa);
    if (!measured) {
      nearest = nullptr;
      break;
    }
    if (*measured < minimum) {
      minimum = *measured;
      nearest = node;
    } else if (*measured == minimum) {
      nearest = nullptr;
    }
  }
  if (!rule.owner_to_instance.empty()) {
    const auto found = rule.owner_to_instance.find(owner.os_numa);
    check(found != rule.owner_to_instance.end(), pool + ": no configured memory node for CPU NUMA " +
                                                   std::to_string(owner.os_numa));
    const auto& bound = select_node(candidates, found->second, pool);
    check(!nearest || nearest == &bound, pool + ": configured node " + std::to_string(bound.os_numa) +
                  " conflicts with unique nearest node " + (nearest ? std::to_string(nearest->os_numa) : ""));
    return bound;
  }
  if (!nearest) {
    std::vector<unsigned> nodes;
    for (const auto* node : candidates)
      nodes.push_back(node->os_numa);
    throw std::invalid_argument(pool + ": Linux distances do not identify a unique addressable memory-only node; "
                                "configure owner_to_instance for candidates [" + list(nodes) + "]");
  }
  return *nearest;
}
struct CpuBinding {
  const LinuxNumaNode& node;
  std::optional<std::string> package, die;
};
using Ancestors = std::map<std::string, std::string>;
std::pair<std::optional<std::string>, std::optional<std::string>>
group_location(const HardwareExpansion& graph, const Ancestors& ancestors, const std::string& id) {
  std::pair<std::optional<std::string>, std::optional<std::string>> binding;
  for (const auto& [axis, group] : ancestors) {
    (void)axis;
    const auto selected = graph.group_bindings.find(group);
    if (selected == graph.group_bindings.end())
      continue;
    const auto& role = selected->second;
    check(role == "linux-package" || role == "linux-die", "unknown Linux group binding: " + role);
    auto& slot = role == "linux-package" ? binding.first : binding.second;
    check(!slot, "multiple " + role + " ancestors for CPU agent " + id);
    slot = group;
  }
  return binding;
}
void verify_groups(const std::map<std::string, CpuBinding>& cpus) {
  for (const auto& [id, left] : cpus) {
    std::optional<unsigned> farthest_inside, nearest_outside;
    for (const auto& [peer_id, right] : cpus) {
      if (id == peer_id)
        continue;
      if (left.package && right.package && left.node.package && right.node.package)
        check((left.package == right.package) == (left.node.package == right.node.package),
              "configured package membership conflicts with Linux topology for " + id + " and " + peer_id);
      if (!left.die || !right.die || left.package != right.package)
        continue;
      if (left.node.die && right.node.die) {
        check((left.die == right.die) == (left.node.die == right.node.die),
              "configured die membership conflicts with Linux topology for " + id + " and " + peer_id);
      } else if (auto sample = distance(left.node, right.node.os_numa)) {
        if (left.die == right.die)
          farthest_inside = std::max(farthest_inside.value_or(*sample), *sample);
        else
          nearest_outside = std::min(nearest_outside.value_or(*sample), *sample);
      }
    }
    check(!farthest_inside || !nearest_outside || *farthest_inside < *nearest_outside,
          "configured die membership conflicts with Linux NUMA distances for " + id);
  }
}
HardwareFacts physical_facts(const LinuxTopologySnapshot& snapshot, const Physical& physical) {
  const auto cpu_count = [](const LinuxNumaNode& node) -> U {
    return node.present_cpus.empty() ? node.cpus.size() : node.present_cpus.size();
  };
  const auto memory_only = std::count_if(physical.memory.begin(), physical.memory.end(),
    [](const auto* node) { return !has_physical_cpus(*node); });
  HardwareFacts result{{"cpu_model", snapshot.raw_cpu_model},
                       {"cpu_groups", static_cast<U>(physical.cpu.size())},
                       {"memory_only_nodes", static_cast<U>(memory_only)},
                       {"addressable_memory_nodes", static_cast<U>(physical.memory.size())}};
  const U count = cpu_count(*physical.cpu.front());
  if (std::all_of(physical.cpu.begin(), physical.cpu.end(), [&](const auto* node) { return cpu_count(*node) == count; }))
    result.emplace("cores_per_group", count);
  return result;
}
void publish_transfer_topology(LinuxDiscovery& result, const HardwareExpansion& expanded,
                               const std::map<std::string, CpuBinding>& cpus) {
  std::map<std::string, unsigned> packages, dies;
  for (auto& descriptor : result.descriptors) {
    const auto cpu = cpus.find(descriptor.object);
    if (cpu == cpus.end())
      continue;
    const auto& binding = cpu->second;
    if (binding.package) {
      const auto location = packages.try_emplace(*binding.package, packages.size()).first->second;
      descriptor.labels.emplace("topology_package", std::to_string(location));
    }
    if (binding.die) {
      const auto location = dies.try_emplace(*binding.die, dies.size()).first->second;
      descriptor.labels.emplace("topology_die", std::to_string(location));
    }
  }
  for (const auto& [id, port] : expanded.network_ports) {
    auto [package, die] = group_location(expanded, port.ancestors, id);
    check(package && die && packages.contains(*package) && dies.contains(*die),
          "network endpoint requires a bound CPU package and die: " + id);
    BackendDescriptor descriptor{id, "linux_network_template",
                                 {{"topology_package", std::to_string(packages.at(*package))},
                                  {"topology_die", std::to_string(dies.at(*die))}}};
    for (const auto& [name, rate] : {std::pair{"tx", port.tx_bandwidth}, std::pair{"rx", port.rx_bandwidth}})
      if (rate) {
        char text[64];
        const auto [end, status] = std::to_chars(text, text + sizeof(text), *rate);
        check(status == std::errc{}, "could not encode network bandwidth: " + id);
        descriptor.labels.emplace(name, std::string(text, end));
      }
    result.descriptors.push_back(std::move(descriptor));
  }
}
LinuxDiscovery from_template(const LinuxTopologySnapshot& snapshot, const Physical& physical,
                             const HardwareExpansion& expanded) {
  LinuxDiscovery result;
  result.inventory.facts = physical_facts(snapshot, physical);
  check(expanded.binding_rules.size() == expanded.binding_requests.size(),
        "Linux hardware selection requires memory-model/0.4 bindings");
  for (const auto& [key, value] : expanded.requirements) {
    const auto found = result.inventory.facts.find(key);
    check(found != result.inventory.facts.end() && found->second == value,
          "incompatible or unavailable Linux hardware fact: " + key);
  }
  check(expanded.binding_rules.size() == expanded.graph.agents.size() + expanded.graph.pools.size(),
        "template bindings do not cover declared agents and pools");
  for (const auto& [id, role] : expanded.binding_requests) {
    (void)role;
    check(expanded.binding_rules.contains(id), "missing Linux binding rule: " + id);
  }
  std::map<std::string, CpuBinding> cpu_agents;
  std::set<unsigned> cpu_nodes, dma_roles, memory_nodes;
  for (const auto& agent : expanded.graph.agents) {
    const auto& role = expanded.binding_requests.at(agent.id);
    const auto& rule = expanded.binding_rules.at(agent.id);
    HardwareBinding binding;
    binding.address_space = "host";
    if (role == "cpu-numa") {
      check(!rule.transfer_min_bytes, "CPU topology binding does not select an SDMA transfer");
      const auto& node = select_node(physical.cpu, rule.physical_id, agent.id);
      check(cpu_nodes.insert(node.os_numa).second, "multiple CPU agents claim NUMA " + std::to_string(node.os_numa));
      const auto ancestors = expanded.agent_ancestors.find(agent.id);
      check(ancestors != expanded.agent_ancestors.end(), "missing CPU ancestry: " + agent.id);
      auto [package, die] = group_location(expanded, ancestors->second, agent.id);
      cpu_agents.emplace(agent.id, CpuBinding{node, std::move(package), std::move(die)});
      binding.capabilities = cpu_capabilities();
      result.descriptors.push_back(cpu_descriptor(agent.id, node, snapshot, physical));
      if (intersects(node.cpus, physical.allowed_cpus))
        result.scope.executable_agents.push_back(agent.id);
    } else if (role == "linux-sdma") {
      check(rule.physical_id.has_value(), "SDMA binding needs a physical device ID");
      const unsigned engine = physical_id(*rule.physical_id);
      check(dma_roles.insert(engine).second, "multiple agents claim Linux SDMA device " + std::to_string(engine));
      const auto device = physical.dma.find(engine);
      const bool present = device != physical.dma.end();
      const bool allowed = present && device->second->accessible;
      binding.capabilities = present ? std::vector<std::string>{"copy", "dma"} : std::vector<std::string>{};
      result.descriptors.push_back({agent.id, "linux_sdma",
                                   {{"role", std::to_string(engine)},
                                    {"device", present ? device->second->path : ""},
                                    {"accessible", allowed ? "true" : "false"}}});
      if (allowed)
        result.scope.executable_agents.push_back(agent.id);
    } else {
      throw std::invalid_argument("unsupported Linux CPU agent binding role: " + role);
    }
    result.inventory.bindings.emplace(agent.id, std::move(binding));
  }
  check(cpu_nodes.size() == physical.cpu.size(), "template CPU bindings do not cover the physical CPU topology");
  verify_groups(cpu_agents);
  publish_transfer_topology(result, expanded, cpu_agents);
  for (const auto& pool : expanded.graph.pools) {
    const auto& role = expanded.binding_requests.at(pool.id);
    const auto& rule = expanded.binding_rules.at(pool.id);
    const LinuxNumaNode* owner = nullptr;
    if (rule.owner) {
      const auto found = cpu_agents.find(*rule.owner);
      check(found != cpu_agents.end(), "memory binding owner must be a Linux CPU agent: " + pool.id);
      owner = &found->second.node;
    }
    const LinuxNumaNode* node = nullptr;
    if (role == "cpu-attached") {
      check(owner && !rule.physical_id && rule.owner_to_instance.empty(),
            "CPU-attached memory needs only an owner: " + pool.id);
      node = owner;
    } else if (role == "memory-near-cpu") {
      check(owner && !rule.physical_id, "near memory needs a CPU owner and optional owner_to_instance: " + pool.id);
      node = &near_node(physical, *owner, rule, pool.id);
    } else if (role == "numa-node") {
      check(rule.owner_to_instance.empty(), "direct NUMA selection cannot use owner_to_instance: " + pool.id);
      node = &select_node(physical.memory, rule.physical_id, pool.id);
    } else {
      throw std::invalid_argument("unsupported Linux pool binding role: " + role);
    }
    check(node->online && node->capacity_bytes, "selected node has no addressable memory: " + pool.id);
    check(memory_nodes.insert(node->os_numa).second,
          "multiple pools claim Linux physical memory of node " + std::to_string(node->os_numa));
    bind_pool(result, pool.id, *node, snapshot, physical,
              {node->os_numa, owner ? std::optional{owner->os_numa} : std::nullopt, rule.locality_group,
               rule.ordinary, rule.borrowable, rule.priority}, rule.memory_type);
  }
  for (auto& descriptor : result.descriptors) {
    if (descriptor.backend != "linux_sdma")
      continue;
    const auto& rule = expanded.binding_rules.at(descriptor.object);
    if (rule.transfer_min_bytes) {
      std::vector<unsigned> nodes;
      for (const auto& pool : rule.transfer_pools)
        nodes.push_back(result.placements.at(pool).os_numa);
      std::sort(nodes.begin(), nodes.end());
      descriptor.labels.emplace("collective_min_bytes", std::to_string(*rule.transfer_min_bytes));
      descriptor.labels.emplace("collective_numa_nodes", list(nodes));
    }
  }
  for (const auto& access : expanded.graph.access)
    result.inventory.access.emplace(access.id, AccessDiscovery{MappingMode::direct, std::vector<std::string>{}});
  auto graph = bind_hardware_inventory(expanded, result.inventory);
  if (!graph)
    throw std::invalid_argument(std::get<Error>(graph.state).message);
  result.graph = std::move(graph).value();
  for (const auto& pool : result.graph.pools)
    result.pool_available_bytes[pool.id] = std::min(result.pool_available_bytes.at(pool.id), *pool.capacity_bytes);
  return result;
}
} // namespace
Result<std::vector<unsigned>> parse_linux_id_list(std::string_view text) {
  return checked([&] { return ids(text); });
}
Result<std::map<unsigned, U>> details::probe_linux_free_capacity(const std::set<unsigned>& nodes) {
  return checked([&] {
    const auto page = ::sysconf(_SC_PAGESIZE);
    check(page > 0, "cannot determine Linux base page size");
    const auto zone_pages = linux_zone_free_pages(read("/proc/zoneinfo"));
    std::map<unsigned, U> result;
    for (auto node : nodes)
      result.emplace(node, node_free_capacity(read(node_path(node) / "meminfo"), node, page, zone_pages));
    return result;
  });
}
Result<LinuxTopologySnapshot> probe_linux_topology() {
  return checked([] {
    LinuxTopologySnapshot result;
    const long page = ::sysconf(_SC_PAGESIZE);
    check(page > 0, "cannot determine Linux base page size");
    result.base_page_bytes = static_cast<U>(page);
    result.allowed_cpus = affinity();
    const auto status = colon_fields(read("/proc/self/status"));
    const auto mems = status.find("Mems_allowed_list");
    check(mems != status.end(), "missing process Mems_allowed_list");
    result.allowed_memory_nodes = ids(mems->second);
    const auto possible = ids(read("/sys/devices/system/node/possible"));
    const auto online = ids(read("/sys/devices/system/node/online"));
    const auto online_cpu_list = ids(read("/sys/devices/system/cpu/online"));
    const std::set<unsigned> online_cpus(online_cpu_list.begin(), online_cpu_list.end());
    const auto zone_pages = details::linux_zone_free_pages(read("/proc/zoneinfo"));
    for (auto node : possible) {
      const auto root = node_path(node);
      const bool present = std::filesystem::exists(root);
      const bool active = std::binary_search(online.begin(), online.end(), node);
      const auto seen = std::filesystem::exists(root / "cpulist") ? ids(read(root / "cpulist")) : std::vector<unsigned>{};
      auto cpus = active ? seen : std::vector<unsigned>{};
      std::erase_if(cpus, [&](unsigned cpu) { return !online_cpus.contains(cpu); });
      const auto meminfo = active || std::filesystem::exists(root / "meminfo") ? read(root / "meminfo") : std::string{};
      const U capacity = meminfo.empty() ? 0 : node_memory(meminfo, "MemTotal");
      const U headroom = active ? node_free_capacity(meminfo, node, result.base_page_bytes, zone_pages) : 0;
      const auto package = topology_value(cpus, "physical_package_id");
      const auto die = topology_value(cpus, "die_id");
      result.nodes.push_back({node, std::move(cpus), capacity, headroom, active, seen, package, die,
                              active ? distances(root / "distance", online) : std::map<unsigned, unsigned>{}, present});
    }
    const auto cpuinfo = colon_fields(read("/proc/cpuinfo"));
    for (const auto* key : {"model name", "Hardware", "CPU implementer", "CPU part", "CPU variant", "CPU revision"})
      if (const auto found = cpuinfo.find(key); found != cpuinfo.end()) {
        if (!result.raw_cpu_model.empty())
          result.raw_cpu_model += "; ";
        result.raw_cpu_model += std::string(key) + "=" + found->second;
      }
    for (const auto& device : std::filesystem::directory_iterator("/dev")) {
      const auto name = device.path().filename().string();
      const auto suffix = std::string_view(name).substr(std::min(name.size(), std::string_view("sdma").size()));
      if (!name.starts_with("sdma") || suffix.empty() || suffix.find_first_not_of("0123456789") != std::string_view::npos)
        continue;
      const unsigned role = physical_id(decimal(suffix));
      const std::string path = device.path().string();
      struct stat info {};
      if (::stat(path.c_str(), &info) == 0 && S_ISCHR(info.st_mode)) {
        // Opening verifies device-cgroup/LSM permissions as well as DAC mode.
        // No channel initialization, registration or DMA operation is issued.
        const int fd = ::open(path.c_str(), O_RDWR | O_CLOEXEC);
        const bool accessible = fd >= 0;
        if (fd >= 0)
          ::close(fd);
        result.dma_devices.push_back({role, path, accessible});
      }
    }
    (void)validate(result);
    return result;
  });
}
Result<LinuxDiscovery> discover_linux_cpu(const LinuxTopologySnapshot& snapshot, const HardwareExpansion* expansion) {
  return checked([&] {
    const auto physical = validate(snapshot);
    if (!expansion)
      return generic(snapshot, physical);
    return from_template(snapshot, physical, *expansion);
  });
}
} // namespace vecops::memory::model
