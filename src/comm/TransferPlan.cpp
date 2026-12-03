// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#include "vecops/comm/TransferPlan.h"

#include "vecops/memory/ResourceModel.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>
#include <utility>

namespace vecops::comm {
namespace {
namespace mm = memory::model;

using Domain = std::array<int, 5>;
using Cuts = std::array<unsigned, 5>;
constexpr unsigned rank_depth = 4;
constexpr Cuts direct_cuts{4, 4, 4, 4, 4};

Domain prefix(Domain domain, unsigned depth) {
  std::fill(domain.begin() + depth + 1, domain.end(), -1);
  return domain;
}

std::vector<Domain> validate(std::span<const RankLocation> ranks,
                             std::span<const TransferShard> shards) {
  if (ranks.empty() || ranks.size() > std::numeric_limits<int>::max())
    throw std::invalid_argument("communication plan needs a representable group");
  std::vector<Domain> domains;
  for (const auto& rank : ranks) {
    if (rank.host < 0 || rank.socket < -1 || rank.die < -1 || rank.numa < -1)
      throw std::invalid_argument("communication plan has invalid domain membership");
    const auto id = int(domains.size());
    // Unknown subdomains cannot certify two ranks are in one socket or die.
    const auto known = [id](int domain) { return domain >= 0 ? domain : -id - 2; };
    domains.push_back({rank.host, known(rank.socket), known(rank.die), known(rank.numa), id});
  }

  using Extents = std::vector<std::pair<std::size_t, std::size_t>>;
  std::map<std::pair<int, std::size_t>, Extents> outputs;
  const auto extent = [&](const TransferAddress& address, std::size_t bytes) {
    if (address.rank < 0 || std::size_t(address.rank) >= ranks.size())
      throw std::invalid_argument("communication plan references a rank outside the group");
    if (address.offset > std::numeric_limits<std::size_t>::max() - bytes)
      throw std::overflow_error("communication range exceeds size_t");
    return std::pair{address.offset, address.offset + bytes};
  };
  for (const auto& shard : shards) {
    if (shard.source.output)
      throw std::invalid_argument("communication shards must start from an input slice");
    extent(shard.source, shard.bytes);
    for (const auto& reader : shard.readers) {
      if (!reader.address.output)
        throw std::invalid_argument("communication reader must name an output slice");
      const auto bounds = extent(reader.address, shard.bytes);
      if (shard.bytes)
        outputs[{reader.address.rank, reader.address.tensor}].push_back(bounds);
    }
  }
  for (auto& [key, ranges] : outputs) {
    (void)key;
    std::sort(ranges.begin(), ranges.end());
    for (std::size_t i = 1; i < ranges.size(); ++i)
      if (ranges[i - 1].second > ranges[i].first)
        throw std::invalid_argument("communication plan has overlapping output ranges");
  }
  return domains;
}

std::vector<Cuts> candidate_cuts() {
  std::vector<Cuts> result{direct_cuts};
  for (unsigned depth = 0; depth < rank_depth; ++depth) {
    for (unsigned target = depth; target < rank_depth; ++target) {
      auto cuts = direct_cuts;
      cuts[depth] = target;
      result.push_back(cuts);
    }
  }
  // Also consider hierarchical fanout across multiple boundaries together.
  for (unsigned fanout = 0; fanout < rank_depth - 1; ++fanout) {
    Cuts cuts{};
    for (unsigned depth = 0; depth <= rank_depth; ++depth)
      cuts[depth] = std::min(depth + fanout, rank_depth);
    result.push_back(cuts);
  }
  return result;
}

bool qualifies_fanout(const TransferPlan& direct, std::span<const Domain> domains,
                      std::size_t threshold) {
  if (!threshold) return true;
  if (threshold == TransferCostModel::disabled_fanout_threshold) return false;

  struct Traffic { std::size_t outgoing = 0, incoming = 0; };
  std::map<Domain, Traffic> traffic;
  const auto add = [threshold](std::size_t& count, std::size_t bytes) {
    if (bytes >= threshold - count) return true;
    count += bytes;
    return false;
  };
  for (const auto& edge : direct.transfers) {
    if (edge.source.rank == edge.destination.rank) continue;
    const auto& source = domains[edge.source.rank];
    const auto& target = domains[edge.destination.rank];
    const auto depth = std::mismatch(source.begin(), source.end(), target.begin()).first - source.begin();
    if (add(traffic[prefix(source, depth)].outgoing, edge.bytes) ||
        add(traffic[prefix(target, depth)].incoming, edge.bytes))
      return true;
  }
  return false;
}

class Fanout {
  using Readers = std::vector<const TransferReader*>;

public:
  Fanout(const std::vector<Domain>& domains, const Cuts& depths, const TransferCostModel* model)
    : domains_(domains), depths_(depths), model_(model) {
    for (auto& loads : incoming_)
      loads.resize(domains.size());
    if (model_)
      for (const auto& resource : model_->graph.resources)
        resources_.emplace(resource.id, &resource);
    plan_.receive_depths = depths_;
  }

  std::optional<TransferPlan> plan(std::span<const TransferShard> shards) {
    for (const auto& shard : shards) {
      if (!shard.bytes || shard.readers.empty())
        continue;
      Readers readers;
      readers.reserve(shard.readers.size());
      for (const auto& reader : shard.readers)
        readers.push_back(&reader);
      if (!distribute(shard.source, std::nullopt, 0, readers, shard.bytes))
        return std::nullopt;
    }
    return std::move(plan_);
  }

private:
  const std::vector<Domain>& domains_;
  const Cuts& depths_;
  const TransferCostModel* model_;
  std::array<std::vector<long double>, rank_depth + 1> incoming_;
  std::map<std::string_view, const mm::Resource*> resources_;
  std::map<std::string_view, long double> allocated_work_;
  TransferPlan plan_;

  bool reachable(int source, int destination) const {
    return domains_[source][0] == domains_[destination][0] ||
           !model_ || !model_->remote_reachable ||
           model_->remote_reachable(source, destination);
  }

  PlannedTransfer edge(TransferAddress source, const TransferReader& target,
                       std::optional<std::size_t> dependency, std::size_t bytes,
                       bool relay = false) const {
    const bool local = domains_[source.rank][0] == domains_[target.address.rank][0];
    PlannedTransfer transfer{local ? TransferKind::local : TransferKind::mpi, source, target.address,
                             bytes, dependency, LocalTransferMethod::native, target.read_passes};
    if (!local || !model_ || !model_->estimate || source.pool.empty() || target.address.pool.empty())
      return transfer;
    const std::array alternatives{
      std::pair{LocalTransferMethod::cpu_copy, target.allow_cpu_copy},
      std::pair{LocalTransferMethod::sdma, target.allow_sdma},
      std::pair{LocalTransferMethod::readonly_view, !relay && target.allow_readonly_view && target.read_passes}};
    auto baseline = transfer;
    std::optional<std::pair<long double, long double>> baseline_score;
    unsigned comparable = 0;
    for (const auto& [method, eligible] : alternatives) {
      if (!eligible) continue;
      auto candidate = transfer;
      candidate.local_method = method;
      if (!model_->estimate(candidate))
        return transfer;
      const auto score = resource_load(candidate);
      if (!baseline_score || score.first < baseline_score->first * (1 - model_->minimum_gain)) {
        baseline = std::move(candidate);
        baseline_score = score;
      }
      ++comparable;
    }
    // A single validated path cannot certify that changing the existing
    // native mechanism is faster. The native fallback remains its own rule.
    return comparable >= 2 ? baseline : transfer;
  }

  struct Work {
    double startup_us = 0;
    std::map<std::string_view, long double> resources;
  };
  Work work(const PlannedTransfer& transfer) const {
    Work result;
    if (!model_ || !model_->estimate)
      return result;
    const auto path = model_->estimate(transfer);
    if (!path)
      return result;
    result.startup_us = path->startup_us;
    for (const auto& demand : path->demands) {
      const auto position = resources_.find(demand.resource);
      if (position == resources_.end() || demand.service == mm::DemandKind::occupancy)
        continue;
      const auto& resource = *position->second;
      auto rate = resource.bandwidth;
      if (resource.sharing == mm::SharingMode::read_write) {
        if (demand.service == mm::DemandKind::read)
          rate = resource.read;
        if (demand.service == mm::DemandKind::write)
          rate = resource.write;
      }
      if (rate && *rate > 0)
        result.resources[position->first] +=
            (static_cast<long double>(transfer.bytes) * demand.amount + demand.per_invocation_bytes) /
            (*rate * (1ULL << 30) / 1e6);
    }
    return result;
  }

  std::pair<long double, long double> resource_load(const PlannedTransfer& transfer) const {
    const auto path = work(transfer);
    long double peak = 0, sum = 0;
    for (const auto& [resource, additional_work] : path.resources) {
      const auto existing = allocated_work_.find(resource);
      const auto after = additional_work + (existing == allocated_work_.end() ? 0 : existing->second);
      peak = std::max(peak, after);
      sum += after;
    }
    return {peak + path.startup_us, sum};
  }

  std::size_t append(TransferAddress source, const TransferReader& destination,
                     std::optional<std::size_t> dependency, std::size_t bytes,
                     bool relay = false) {
    const auto index = plan_.transfers.size();
    const auto transfer = edge(source, destination, dependency, bytes, relay);
    for (const auto& [resource, demand] : work(transfer).resources)
      allocated_work_[resource] += demand;
    plan_.transfers.push_back(transfer);
    return index;
  }

  bool distribute(TransferAddress source, std::optional<std::size_t> dependency,
                  unsigned depth, const Readers& readers, std::size_t bytes) {
    if (depth > rank_depth) {
      for (auto* reader : readers)
        if (reader->address != source)
          append(source, *reader, dependency, bytes);
      return true;
    }
    const auto home = prefix(domains_[source.rank], depth);
    std::map<Domain, Readers> groups;
    for (auto* reader : readers)
      groups[prefix(domains_[reader->address.rank], depth)].push_back(reader);
    for (const auto& [domain, group] : groups) {
      if (domain == home) {
        if (!distribute(source, dependency, depth + 1, group, bytes))
          return false;
        continue;
      }
      const auto cut = depths_[depth];
      std::map<Domain, Readers> buckets;
      for (auto* reader : group)
        buckets[prefix(domains_[reader->address.rank], cut)].push_back(reader);
      for (auto& [bucket, targets] : buckets) {
        (void)bucket;
        if (cut == rank_depth) {
          for (auto* target : targets) {
            if (!reachable(source.rank, target->address.rank))
              return false;
            append(source, *target, dependency, bytes);
          }
          continue;
        }
        // The final destination slice is also a usable ingress buffer. No
        // staging allocation or all-reader rendezvous is implied by fanout.
        auto ingress = targets.end();
        auto& loads = incoming_[depth];
        std::pair<long double, long double> ingress_load;
        for (auto it = targets.begin(); it != targets.end(); ++it) {
          const auto rank = (*it)->address.rank;
          if (!reachable(source.rank, rank))
            continue;
          const auto score = resource_load(edge(source, **it, dependency, bytes, true));
          if (ingress == targets.end() ||
              std::pair{score, std::pair{loads[rank], rank}} <
                std::pair{ingress_load, std::pair{loads[(*ingress)->address.rank], (*ingress)->address.rank}}) {
            ingress = it;
            ingress_load = score;
          }
        }
        if (ingress == targets.end())
          return false;
        const auto* site = *ingress;
        loads[site->address.rank] += bytes;
        const auto receipt = append(source, *site, dependency, bytes, true);
        targets.erase(ingress);
        if (!distribute(site->address, receipt, cut + 1, targets, bytes))
          return false;
      }
    }
    return true;
  }
};

std::optional<double> estimate(const TransferPlan& plan, const TransferCostModel& cost,
                              const mm::ResourceModel& model, const mm::ResourceView& view) {
  mm::CostPlan schedule;
  schedule.activities.reserve(plan.transfers.size());
  for (const auto& transfer : plan.transfers) {
    auto path = cost.estimate(transfer);
    if (!path)
      return std::nullopt;
    std::vector<std::string> dependencies;
    if (transfer.dependency)
      dependencies.push_back(std::to_string(*transfer.dependency));
    schedule.activities.push_back({.id = std::to_string(schedule.activities.size()),
        .method = {}, .route = std::nullopt, .payload_bytes = transfer.bytes,
        .dependencies = std::move(dependencies), .demands = std::move(path->demands),
        .fixed_us = path->startup_us, .executor = std::nullopt});
  }
  if (cost.native_barriers) {
    std::vector<bool> relay(plan.transfers.size());
    std::vector<std::size_t> depth(plan.transfers.size());
    for (std::size_t i = 0; i < plan.transfers.size(); ++i)
      if (const auto dependency = plan.transfers[i].dependency) {
        relay[*dependency] = true;
        depth[i] = depth[*dependency] + 1;
      }
    std::vector<std::vector<std::string>> waves;
    for (std::size_t i = 0; i < relay.size(); ++i) {
      if (!relay[i]) continue;
      if (waves.size() <= depth[i]) waves.resize(depth[i] + 1);
      waves[depth[i]].push_back(std::to_string(i));
    }
    if (!waves.empty()) {
      if (!cost.native_stage_us) return std::nullopt;
      const auto barrier = [](std::size_t wave) { return "native-level/" + std::to_string(wave); };
      for (std::size_t i = 0; i < relay.size(); ++i) {
        if (!relay[i])
          schedule.activities[i].dependencies.push_back(barrier(waves.size() - 1));
        else if (depth[i])
          schedule.activities[i].dependencies.push_back(barrier(depth[i] - 1));
      }
      for (std::size_t i = 0; i < waves.size(); ++i)
        schedule.activities.push_back({.id = barrier(i), .dependencies = std::move(waves[i]),
                                       .fixed_us = *cost.native_stage_us});
    }
  }
  const auto result = model.estimate_schedule(view, schedule, {.view_epoch = view.epoch});
  if (!result)
    throw std::invalid_argument(std::get<mm::Error>(result.state).message);
  auto score = std::get<mm::CostEstimate>(result.state);
  if (!score.missing_facts.empty())
    return std::nullopt;
  return score.total_us;
}

} // namespace

TransferPlan plan_transfers(std::span<const RankLocation> ranks,
                            std::span<const TransferShard> shards,
                            const TransferCostModel* cost) {
  const auto domains = validate(ranks, shards);
  if (cost && (!std::isfinite(cost->minimum_gain) || cost->minimum_gain < 0 || cost->minimum_gain >= 1))
    throw std::invalid_argument("communication minimum gain must be in [0, 1)");
  if (cost && cost->native_stage_us &&
      (!std::isfinite(*cost->native_stage_us) || *cost->native_stage_us < 0))
    throw std::invalid_argument("communication native barrier cost must be nonnegative");
  auto direct = Fanout(domains, direct_cuts, cost).plan(shards);
  if (!cost || (!cost->estimate && direct))
    return std::move(*direct);
  if (direct && !qualifies_fanout(*direct, domains, cost->minimum_domain_traffic_bytes))
    return std::move(*direct);
  const auto cuts = candidate_cuts();
  const mm::ResourceModel model(cost->graph);
  const mm::ResourceView view{.graph = cost->graph, .epoch = 0};
  if (direct && cost->estimate) {
    direct->service_us = estimate(*direct, *cost, model, view);
    if (!direct->service_us)
      return std::move(*direct);
  }
  std::optional<TransferPlan> best;
  for (std::size_t index = 1; index < cuts.size(); ++index) {
    auto candidate = Fanout(domains, cuts[index], cost).plan(shards);
    if (!candidate || (direct && candidate->transfers == direct->transfers) ||
        (best && candidate->transfers == best->transfers))
      continue;
    if (cost->estimate)
      candidate->service_us = estimate(*candidate, *cost, model, view);
    if (candidate->service_us && direct &&
        *candidate->service_us >= *direct->service_us * (1 - cost->minimum_gain))
      continue;
    if (!best || (candidate->service_us &&
                  (!best->service_us || *candidate->service_us < *best->service_us)))
      best = std::move(candidate);
  }
  if (best && (best->service_us || !direct))
    return std::move(*best);
  if (direct)
    return std::move(*direct);
  throw std::invalid_argument("communication plan has no reachable transfer schedule");
}

LocalTransferMethod calibrated_materialization(
    const mm::MemoryCostModel& model, const mm::PerformanceDatabase& performance,
    const mm::ResourceView& view, const std::string& source_pool,
    const std::string& destination_pool, const std::string& device_agent,
    std::size_t bytes, double minimum_gain) {
  constexpr auto native = LocalTransferMethod::native;
  if (!bytes || source_pool.empty() || destination_pool.empty() || device_agent.empty() ||
      std::find(view.executable_agents.begin(), view.executable_agents.end(), device_agent) ==
          view.executable_agents.end())
    return native;
  const auto endpoint = [&](const std::string& id) -> std::optional<mm::TransferEndpoint> {
    const auto pool = std::find_if(view.graph.pools.begin(), view.graph.pools.end(),
        [&](const auto& pool) { return pool.id == id; });
    if (pool == view.graph.pools.end() || !pool->address_space ||
        std::find(view.accessible_pools.begin(), view.accessible_pools.end(), id) ==
            view.accessible_pools.end())
      return std::nullopt;
    return mm::TransferEndpoint{*pool->address_space, {{0, bytes, id}}};
  };
  const auto source = endpoint(source_pool), destination = endpoint(destination_pool);
  if (!source || !destination)
    return native;
  std::vector<std::string> cpus;
  for (const auto& agent : view.graph.agents)
    if (std::find(agent.capabilities.begin(), agent.capabilities.end(), "host_load_store") !=
          agent.capabilities.end() &&
        std::find(view.executable_agents.begin(), view.executable_agents.end(), agent.id) !=
          view.executable_agents.end())
      cpus.push_back(agent.id);
  if (cpus.size() != 1)
    return native;
  const auto estimate_method = [&](const mm::Method& method, const std::string& agent,
                                   bool require_device_sample) -> std::optional<double> {
    const auto cost = model.estimate(view, {*source, *destination, method.id, agent, bytes, {}},
                                     {.view_epoch = view.epoch, .include_preparation = true});
    if (!cost)
      return std::nullopt;
    const auto& estimate = std::get<mm::CostEstimate>(cost.state);
    if (!estimate.missing_facts.empty() || !std::isfinite(estimate.total_us) ||
        estimate.total_us <= 0)
      return std::nullopt;
    // A named sample can describe a bounded size region. The native
    // calibrated cost engine emits its cap only when the query is in it.
    if (require_device_sample &&
        std::none_of(estimate.demands.begin(), estimate.demands.end(), [](const auto& demand) {
          return demand.resource.starts_with("calibration-cap/");
        }))
      return std::nullopt;
    return estimate.total_us;
  };
  std::optional<double> cpu, sdma;
  for (const auto& method : view.graph.methods) {
    if (method.request_executor && method.id == "cpu_copy") {
      cpu = estimate_method(method, cpus.front(), false);
      continue;
    }
    const auto route = std::find_if(method.routes.begin(), method.routes.end(), [&](const auto& path) {
      return !method.request_executor && path.agent == device_agent &&
             path.source == source_pool && path.target == destination_pool;
    });
    if (route == method.routes.end())
      continue;
    const auto exact = std::any_of(performance.cases.begin(), performance.cases.end(), [&](const auto& sample) {
      return sample.operation == "copy" && sample.method == method.id && sample.route == route->id &&
             (!sample.executor || sample.executor == route->controller || sample.executor == route->agent);
    });
    if (exact) {
      const auto cost = estimate_method(method, device_agent, true);
      if (cost)
        sdma = std::min(sdma.value_or(*cost), *cost);
    }
  }
  if (!cpu || !sdma)
    return native;
  if (*sdma < *cpu * (1 - minimum_gain))
    return LocalTransferMethod::sdma;
  if (*cpu < *sdma * (1 - minimum_gain))
    return LocalTransferMethod::cpu_copy;
  return native;
}

} // namespace vecops::comm
