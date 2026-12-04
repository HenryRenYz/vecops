// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once

#include "vecops/memory/Model.h"

#include <array>
#include <cstddef>
#include <functional>
#include <limits>
#include <optional>
#include <span>
#include <vector>

namespace vecops::comm {

/** Locations are in logical group order. Socket, die, and NUMA IDs are
 * scoped to their parent. Unknown subdomains are -1; host IDs are required. */
struct RankLocation {
  int host;
  int socket = -1;
  int die = -1;
  int numa = -1;
};

struct TransferAddress {
  int rank;
  std::size_t tensor;
  std::size_t offset;
  bool output;
  // A certified, single-pool placement, empty for unknown/mixed placement.
  std::string pool;

  bool operator==(const TransferAddress&) const = default;
};

struct TransferReader {
  TransferAddress address;
  // These are provider/binding capabilities, not planner-inferred grants.
  bool allow_readonly_view = false;
  bool allow_cpu_copy = false;
  bool allow_sdma = false;
  unsigned read_passes = 0; // zero means access count is unknown
};

/** The operation expands its inputs to exact ranges and logical readers.
 * Each output range is written once. Source ranges may have many readers. */
struct TransferShard {
  TransferAddress source;
  std::size_t bytes;
  std::vector<TransferReader> readers;
};

enum class TransferKind { local, mpi };
enum class LocalTransferMethod { native, readonly_view, cpu_copy, sdma };

struct PlannedTransfer {
  TransferKind kind;
  TransferAddress source;
  TransferAddress destination;
  std::size_t bytes;
  std::optional<std::size_t> dependency;
  LocalTransferMethod local_method = LocalTransferMethod::native;
  unsigned read_passes = 0;

  bool operator==(const PlannedTransfer&) const = default;
};

struct TransferCost {
  double startup_us;
  std::vector<memory::model::ResourceDemand> demands;
};

/** A missing estimate does not make a reachable peer illegal. A provider
 * may also give an explicit reachability predicate when facts are available.
 * The callback must use only facts common to every participant. */
struct TransferCostModel {
  static constexpr std::size_t disabled_fanout_threshold = std::numeric_limits<std::size_t>::max();

  memory::model::ResourceGraph graph;
  std::function<bool(int, int)> remote_reachable;
  std::function<std::optional<TransferCost>(const PlannedTransfer&)> estimate;
  double minimum_gain = .05;
  // Consider relays when the direct plan reaches this many bytes entering or
  // leaving any topology domain at its peer boundary. Zero always compares.
  // The disabled threshold keeps the direct plan whenever it is reachable.
  std::size_t minimum_domain_traffic_bytes = 0;
  // Native resident collectives run relay levels as host-wide waves. Mixed
  // plans use per-edge readiness instead and leave this disabled.
  bool native_barriers = false;
  std::optional<double> native_stage_us;
  // Per-rank authoritative staging pools, used when an operation can prove
  // that both the publication and the alternative local copy use staging.
  std::vector<std::string> staging_pools;
};

struct TransferPlan {
  std::vector<PlannedTransfer> transfers;
  std::optional<double> service_us;
  std::array<unsigned, 5> receive_depths;
};

/** The dependency is the producer of a relay's final output slice, in this
 * same plan. Executors post matching receives before consuming sends and may
 * issue any ready transfers without waiting for a whole layer. Same-host
 * obligations are never forwarded through another host. Without comparable
 * cost data the executable direct plan is used. */
TransferPlan plan_transfers(std::span<const RankLocation> ranks,
                            std::span<const TransferShard> shards,
                            const TransferCostModel* cost = nullptr);

/** Resolve a native materialization after the provider has confirmed the active
 * DMA engine and the exact compact range's authorized placement. No device
 * choice is returned for an uncalibrated controller/pool path. Submission
 * still validates alignment, queue capacity, mapping, and safe fallback. */
LocalTransferMethod calibrated_materialization(
    const memory::model::MemoryCostModel&, const memory::model::PerformanceDatabase&,
    const memory::model::ResourceView&, const std::string& source_pool,
    const std::string& destination_pool, const std::string& device_agent,
    std::size_t bytes, double minimum_gain);

} // namespace vecops::comm
