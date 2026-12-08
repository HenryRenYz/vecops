// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once

#include "vecops/comm/TransferPlan.h"

#include <pybind11/stl.h>

#include <map>
#include <memory>
#include <tuple>

namespace vecops::comm::torch_bridge {
using RankLocations = std::vector<std::tuple<int, int, int, int, int, int, std::string>>;
using TransferResources = std::vector<std::tuple<std::string, std::optional<double>,
    std::optional<double>, std::optional<double>, std::string>>;
using WireDemands = std::vector<std::tuple<std::string, std::string, double>>;
using TransferPaths = std::vector<std::tuple<int, int, double, WireDemands,
    std::string, std::string, WireDemands, WireDemands>>;

inline std::vector<RankLocation> read_rank_locations(const RankLocations& locations) {
  std::vector<RankLocation> result;
  result.reserve(locations.size());
  for (const auto& [host, socket, die, numa, snapshot_socket, compute_socket, snapshot_pool] : locations)
    result.push_back({host, socket, die, numa, snapshot_socket, compute_socket, snapshot_pool});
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
    Path path{{startup, convert(demands)}, source_pool, target_pool,
              convert(view_reads), convert(copied_reads)};
    if (!estimates.emplace(std::pair{source, target}, std::move(path)).second)
      throw std::invalid_argument("duplicate communication cost path");
  }
  const auto shared = std::make_shared<const decltype(estimates)>(std::move(estimates));
  result.ingress_access = [shared](int owner,int reader,std::string_view pool) {
    // Local paths were projected only for agents with access to both pools.
    // The separately observed placement still has to authorize this reader.
    const auto found=shared->find({owner,reader});
    return found!=shared->end() && found->second.source_pool==pool && !found->second.view_reads.empty();
  };
  result.topology_proxy = [shared](const PlannedTransfer& transfer) -> std::optional<TransferCost> {
    // This is the resource projection of a placement-independent route
    // choice. Never use it to authorize a view or choose a local method.
    const auto found = shared->find({transfer.source.rank, transfer.destination.rank});
    return found == shared->end() ? std::nullopt : std::optional{found->second.transfer};
  };
  result.estimate = [shared]
      (const PlannedTransfer& transfer) -> std::optional<TransferCost> {
    const auto found = shared->find({transfer.source.rank, transfer.destination.rank});
    if (found == shared->end())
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
