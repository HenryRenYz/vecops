// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once
#include "vecops/memory/Model.h"
#include <filesystem>

namespace vecops::memory::model {
/** Hardware requirements are opaque facts. They never drive topology parsing. */
using HardwareFact = std::variant<std::string, std::uint64_t, bool>;
using HardwareFacts = std::map<std::string, HardwareFact>;
using RuntimeCounts = std::map<std::string, std::uint64_t>;
/** Selection and placement for one expanded object. Physical IDs and mapping
 * keys are interpreted by the selected backend. All logical references have
 * already been resolved to instance IDs.
 */
struct HardwareBindingRule {
  std::optional<std::uint64_t> physical_id;
  std::optional<std::string> owner;
  std::map<std::uint64_t, std::uint64_t> owner_to_instance;
  std::optional<std::string> locality_group;
  std::string memory_type;
  bool ordinary = false;
  bool borrowable = false;
  std::uint64_t priority = 0;
  std::optional<std::uint64_t> transfer_min_bytes;
  std::vector<std::string> transfer_pools;
};
struct HardwareNetworkPort {
  std::map<std::string, std::string> ancestors;
  std::optional<double> tx_bandwidth, rx_bandwidth;
};
struct HardwareExpansion {
  std::string name;
  ResourceGraph graph;
  BindingRequests binding_requests; // generated agent/pool ID -> opaque discovery role
  HardwareFacts requirements;
  // Fully qualified group IDs, before any backend-specific interpretation.
  std::map<std::string, std::map<std::string, std::string>> pool_ancestors;
  std::map<std::string, std::map<std::string, std::string>> agent_ancestors;
  std::map<std::string, std::string> group_bindings;
  std::map<std::string, HardwareBindingRule> binding_rules;
  std::map<std::string, HardwareNetworkPort> network_ports;
};
/** Metadata returned by discovery for one generated agent/pool ID.
 * No OS pointers, file descriptors or device handles cross this interface.
 * A discovered capacity may exceed the template's explicit usable capacity.
 */
struct HardwareBinding {
  std::optional<std::uint64_t> capacity_bytes;
  std::optional<std::string> address_space;
  std::optional<std::uint64_t> granularity_bytes;
  std::vector<std::uint64_t> page_sizes_bytes;
  std::optional<std::vector<std::string>> capabilities;
  std::optional<std::string> capacity_group;
  std::optional<std::uint64_t> capacity_group_bytes;
};
struct AccessDiscovery {
  std::optional<MappingMode> mapping;
  std::optional<std::vector<std::string>> prerequisites;
};
struct HardwareInventory {
  HardwareFacts facts;
  std::map<std::string, HardwareBinding> bindings;
  std::map<std::string, AccessDiscovery> access; // optional generated AccessConnection IDs
};
/** Load a machine file and its optional same-directory schema fragment.
 * Nested fragments stay in the same directory. The returned TOML is the input to
 * template digests, expansion and calibration. Fragments may add definitions
 * but cannot replace fields from the selecting file.
 */
Result<std::string> read_hardware_template(const std::filesystem::path&);
/** Expand memory-model/0.4, with no hardware-name interpretation.
 * Every count="runtime" needs an explicit RuntimeCounts entry. Unknown entries
 * are errors. Unresolved discovered properties remain absent in the result;
 * call bind_hardware_inventory before using the graph for actual allocation.
 */
Result<HardwareExpansion> expand_hardware_template(std::string_view toml, const RuntimeCounts& counts = {});
/** Verify opaque require facts and exact discovery-role coverage, then resolve
 * pool capacities, shared-capacity aliases, pages, capabilities and mappings.
 * Pools require a discovered address space and allocation/page granularity.
 */
Result<ResourceGraph> bind_hardware_inventory(const HardwareExpansion&, const HardwareInventory&);
Result<ResourceGraph> compile_hardware_template(std::string_view toml, const RuntimeCounts&, const HardwareInventory&);
/** Parse an explicit positive whole-byte quantity, e.g. 1.5 GiB, 64 KiB, 4096 B.
 * Uses exact decimal arithmetic, accepts the full uint64 range, and rejects
 * fractional bytes, unitless numbers, unknown units and overflow.
 */
Result<std::uint64_t> parse_memory_size(std::string_view);
} // namespace vecops::memory::model
