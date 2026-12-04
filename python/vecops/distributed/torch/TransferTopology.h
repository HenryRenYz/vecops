// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once

#include "vecops/comm/TransferPlan.h"

#include <pybind11/stl.h>

#include <map>
#include <tuple>

namespace vecops::comm::torch_bridge {
using RankLocations = std::vector<std::array<int, 4>>;
using TransferResources = std::vector<std::tuple<std::string, std::optional<double>,
    std::optional<double>, std::optional<double>, std::string>>;
using WireDemands = std::vector<std::tuple<std::string, std::string, double>>;
using TransferPaths = std::vector<std::tuple<int, int, double, WireDemands,
    std::string, std::string, WireDemands, WireDemands>>;

inline std::vector<RankLocation> read_rank_locations(const RankLocations& locations) {
  std::vector<RankLocation> result;
  result.reserve(locations.size());
  for (const auto& [host, socket, die, numa] : locations)
    result.push_back({host, socket, die, numa});
  return result;
}

inline TransferCostModel read_transfer_cost(const TransferResources& resources,
    const TransferPaths& paths, std::size_t rank_count, double minimum_gain,
    std::size_t minimum_domain_traffic_bytes) {
  namespace mm = memory::model;
  TransferCostModel result;
  result.minimum_gain = minimum_gain;
  result.minimum_domain_traffic_bytes = minimum_domain_traffic_bytes;
  for (const auto& [id, bandwidth, read, write, sharing] : resources) {
    if (sharing != "shared" && sharing != "read_write")
      throw std::invalid_argument("invalid communication resource sharing");
    result.graph.resources.push_back({id, {}, bandwidth, read, write,
        sharing == "shared" ? mm::SharingMode::shared : mm::SharingMode::read_write,
        mm::ResourceKind::bandwidth, std::nullopt});
  }
  if (paths.empty())
    return result;
  result.staging_pools.resize(rank_count);
  const auto convert = [](const WireDemands& demands) {
    std::vector<mm::ResourceDemand> result;
    for (const auto& [resource, service, amount] : demands) {
      if (service != "read" && service != "write" && service != "traffic")
        throw std::invalid_argument("invalid communication resource demand");
      const auto kind = service == "read" ? mm::DemandKind::read
          : service == "write" ? mm::DemandKind::write : mm::DemandKind::traffic;
      result.push_back({resource, kind, amount, 0});
    }
    return result;
  };
  struct Path {
    TransferCost transfer;
    std::string source_pool, target_pool;
    std::vector<mm::ResourceDemand> view_reads, copied_reads;
  };
  std::map<std::pair<int, int>, Path> estimates;
  for (const auto& [source, target, startup, demands, source_pool, target_pool,
                   view_reads, copied_reads] : paths) {
    if (source < 0 || target < 0 || std::size_t(source) >= rank_count ||
        std::size_t(target) >= rank_count)
      throw std::invalid_argument("communication cost references an unknown rank");
    const auto register_pool=[&](int rank,const std::string& pool) {
      if(pool.empty())return;
      auto& current=result.staging_pools[rank];
      if(!current.empty() && current!=pool)
        throw std::invalid_argument("conflicting communication staging pools");
      current=pool;
    };
    register_pool(source,source_pool);
    register_pool(target,target_pool);
    Path path{{startup, convert(demands)}, source_pool, target_pool,
              convert(view_reads), convert(copied_reads)};
    if (!estimates.emplace(std::pair{source, target}, std::move(path)).second)
      throw std::invalid_argument("duplicate communication cost path");
  }
  result.estimate = [estimates = std::move(estimates)]
      (const PlannedTransfer& transfer) -> std::optional<TransferCost> {
    const auto found = estimates.find({transfer.source.rank, transfer.destination.rank});
    if (found == estimates.end())
      return std::nullopt;
    const auto& path = found->second;
    const bool certified = !path.source_pool.empty() && !path.target_pool.empty() &&
        transfer.source.pool == path.source_pool && transfer.destination.pool == path.target_pool;
    if (transfer.local_method != LocalTransferMethod::native && !certified)
      return std::nullopt;
    // A block advertised by the communicator is shareable only when the
    // range binding permits it. Dynamic device limits need their own exact
    // evidence. Missing method data never converts to an estimated DMA rate.
    if (transfer.local_method == LocalTransferMethod::sdma)
      return std::nullopt;
    auto result = path.transfer;
    const std::vector<mm::ResourceDemand>* reads = nullptr;
    if (transfer.local_method == LocalTransferMethod::readonly_view) {
      if (!transfer.read_passes || path.view_reads.empty() || path.copied_reads.empty())
        return std::nullopt;
      result.demands.clear();
      reads = &path.view_reads;
    } else if (certified && transfer.read_passes && !path.copied_reads.empty()) {
      reads = &path.copied_reads;
    }
    if (reads)
      for (auto demand : *reads) {
        demand.amount *= transfer.read_passes;
        result.demands.push_back(std::move(demand));
      }
    return result;
  };
  return result;
}
} // namespace vecops::comm::torch_bridge
