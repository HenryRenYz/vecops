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
#include <string>
#include <string_view>
#include <vector>

namespace vecops::comm {

/** Locations are in logical group order. Socket, die, and NUMA IDs are
 * scoped to their parent. Unknown subdomains are -1; host IDs are required. */
struct RankLocation {
  int host;
  int socket = -1;
  int die = -1;
  int numa = -1;
  // Socket of the provider's initial snapshot pool, certified separately
  // from CPU affinity. -1 means the backing's locality is unknown.
  int snapshot_socket = -1;
  // Scope of the consumer's compute affinity. The transport owner may run
  // on another socket. -1 means compute spans sockets or is unknown.
  int compute_socket = -1;
  std::string snapshot_pool;
};

struct TransferAddress {
  int rank;
  std::size_t tensor;
  std::size_t offset;
  bool output;
  // A certified, single-pool placement, empty for unknown/mixed placement.
  std::string pool;
  // A planned intermediate instead of a caller operand. Its rank names
  // the writer. Its backing may belong to another local rank.
  std::optional<std::size_t> domain_ingress;

  bool operator==(const TransferAddress&) const = default;
};

enum class TransferReaderBinding {
  materialized,
  scoped_copy,
  scoped_readonly,
};

struct TransferReader {
  TransferAddress address;
  // The provider of a scoped binding keeps the consumer's storage alive until
  // it joins all of its readers. scoped_readonly additionally guarantees that
  // the initial source can be exposed as an immutable snapshot for that scope.
  // Either scoped binding requires a CPU materialization fallback.
  TransferReaderBinding binding = TransferReaderBinding::materialized;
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

/** An immutable, generation-scoped range published by one writer. Readers
 * join its retirement before the owner can reuse the backing. The executor
 * reserves its payload bytes in this pool, independently of caller outputs. */
struct DomainIngress {
  int writer;
  int backing_owner;
  std::size_t bytes;
  std::string pool;

  bool operator==(const DomainIngress&) const = default;
};

struct TransferCapabilities {
  // The executor can lower a transport receive, a publication, and an
  // explicit materialization from one domain ingress with shared receipts.
  bool domain_ingress = false;
};

/** A missing estimate does not make a reachable peer illegal. A provider
 * may also give an explicit reachability predicate when facts are available.
 * The callback must use only facts common to every participant. */
struct TransferCostModel {
  static constexpr std::size_t disabled_fanout_threshold = std::numeric_limits<std::size_t>::max();

  memory::model::ResourceGraph graph;
  std::function<bool(int, int)> remote_reachable;
  std::function<std::optional<TransferCost>(const PlannedTransfer&)> estimate;
  // Optional provider estimate for ranking route shapes when a chosen
  // implementation has no exact cost. This cannot authorize an access mode.
  std::function<std::optional<TransferCost>(const PlannedTransfer&)> topology_proxy;
  // Rank-common placement/access fact for an arena owned by one local rank.
  // The executor must also check its actual allocation and mapping grants.
  std::function<bool(int owner,int reader,std::string_view pool)> ingress_access;
  double minimum_gain = .05;
  // Consider relays when the direct plan reaches this many bytes entering or
  // leaving any topology domain at its peer boundary. Zero always compares.
  // The disabled threshold keeps the direct plan whenever it is reachable.
  std::size_t minimum_domain_traffic_bytes = 0;
  // Native resident collectives run relay levels as host-wide waves. Mixed
  // plans use per-edge readiness instead and leave this disabled.
  bool native_barriers = false;
  std::optional<double> native_stage_us;
};

struct TransferPlan {
  std::vector<PlannedTransfer> transfers;
  std::vector<DomainIngress> ingresses;
  std::optional<double> service_us;
  std::array<unsigned, 5> receive_depths;

  /** A scoped consumer accepts explicit storage or a planner-certified view
   * of the initial snapshot. A provider must still implement the binding's
   * immutability and retirement protocol. Validate once during lowering. */
  bool supports_scoped_consumers() const;

private:
  // Keep the certified edge identity with the grant so a modified or manually
  // supplied DAG cannot make a different edge borrow this source.
  std::vector<PlannedTransfer> readonly_grants_;
  friend TransferPlan plan_transfers(std::span<const RankLocation>,
                                    std::span<const TransferShard>, const TransferCostModel*,TransferCapabilities);
};

/** The dependency is the earlier writer of the source slice, which can be
 * an independent domain ingress. Executors post matching receives before consuming sends and may
 * issue any ready transfers without waiting for a whole layer. Same-host
 * obligations are never forwarded through another host. Without comparable
 * cost data the executable direct plan is used. */
TransferPlan plan_transfers(std::span<const RankLocation> ranks,
                            std::span<const TransferShard> shards,
                            const TransferCostModel* cost = nullptr,
                            TransferCapabilities capabilities = {});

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
