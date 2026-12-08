// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#include "vecops/comm/TransferPlan.h"

#include "vecops/memory/ResourceModel.h"

#include <algorithm>
#include <cmath>
#include <iterator>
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

std::optional<TransferCost> topology_cost(const TransferCostModel& model, const PlannedTransfer& edge) {
  if (auto exact = model.estimate(edge)) return exact;
  return model.topology_proxy ? model.topology_proxy(edge) : std::nullopt;
}

std::vector<Domain> validate(std::span<const RankLocation> ranks,
                             std::span<const TransferShard> shards) {
  if (ranks.empty() || ranks.size() > std::numeric_limits<int>::max())
    throw std::invalid_argument("communication plan needs a representable group");
  std::vector<Domain> domains;
  for (const auto& rank : ranks) {
    if (rank.host < 0 || rank.socket < -1 || rank.die < -1 || rank.numa < -1 ||
        rank.snapshot_socket < -1 || rank.compute_socket < -1)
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
    if (address.domain_ingress)
      throw std::invalid_argument("caller operands cannot name a planned domain ingress");
    return std::pair{address.offset, address.offset + bytes};
  };
  for (const auto& shard : shards) {
    if (shard.source.output)
      throw std::invalid_argument("communication shards must start from an input slice");
    extent(shard.source, shard.bytes);
    for (const auto& reader : shard.readers) {
      if (!reader.address.output)
        throw std::invalid_argument("communication reader must name an output slice");
      if (reader.binding != TransferReaderBinding::materialized && !reader.allow_cpu_copy)
        throw std::invalid_argument("scoped communication reader needs a CPU copy fallback");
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
  Fanout(const std::vector<Domain>& domains, std::span<const RankLocation> ranks,
         const Cuts& depths, const TransferCostModel* model)
    : domains_(domains), ranks_(ranks), depths_(depths), model_(model) {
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
      foreign_readers_ = 0;
      const auto& source = ranks_[shard.source.rank];
      for (const auto& reader : shard.readers) {
        readers.push_back(&reader);
        const auto& destination = ranks_[reader.address.rank];
        if (source.host == destination.host && source.snapshot_socket != destination.compute_socket)
          ++foreign_readers_;
      }
      if (!distribute(shard.source, std::nullopt, 0, readers, shard.bytes))
        return std::nullopt;
    }
    return std::move(plan_);
  }

private:
  const std::vector<Domain>& domains_;
  const std::span<const RankLocation> ranks_;
  const Cuts& depths_;
  const TransferCostModel* model_;
  std::array<std::vector<long double>, rank_depth + 1> incoming_;
  std::map<std::string_view, const mm::Resource*> resources_;
  std::map<std::string_view, long double> allocated_work_;
  TransferPlan plan_;
  std::size_t foreign_readers_ = 0;

  bool reachable(int source, int destination) const {
    return domains_[source][0] == domains_[destination][0] ||
           !model_ || !model_->remote_reachable ||
           model_->remote_reachable(source, destination);
  }

  PlannedTransfer edge(TransferAddress source, const TransferReader& target,
                       std::optional<std::size_t> dependency, std::size_t bytes,
                       bool relay = false) const {
    const auto& origin = ranks_[source.rank];
    const auto& destination = ranks_[target.address.rank];
    const bool local = origin.host == destination.host;
    const bool scoped = local && target.binding != TransferReaderBinding::materialized;
    const bool can_view = scoped && target.binding == TransferReaderBinding::scoped_readonly &&
                          !relay && !source.output && !dependency &&
                          !source.pool.empty() && source.pool == origin.snapshot_pool &&
                          origin.snapshot_socket >= 0 && destination.compute_socket >= 0;
    const bool nearby_view = can_view && origin.snapshot_socket == destination.compute_socket;
    const bool priced_foreign_view = foreign_readers_ == 1;
    const auto fallback = !scoped ? LocalTransferMethod::native :
        nearby_view ? LocalTransferMethod::readonly_view : LocalTransferMethod::cpu_copy;
    PlannedTransfer transfer{local ? TransferKind::local : TransferKind::mpi, source, target.address,
                             bytes, dependency, fallback, target.read_passes};
    if (!local || !model_ || !model_->estimate || source.pool.empty() || target.address.pool.empty())
      return transfer;
    const std::array alternatives{
      std::pair{LocalTransferMethod::cpu_copy, target.allow_cpu_copy},
      std::pair{LocalTransferMethod::sdma, target.allow_sdma},
      std::pair{LocalTransferMethod::readonly_view,
                can_view && target.read_passes && (nearby_view || priced_foreign_view)}};
    auto baseline = transfer;
    std::optional<std::pair<long double, long double>> baseline_score;
    bool copy_comparable = false;
    unsigned comparable = 0;
    for (const auto& [method, eligible] : alternatives) {
      if (!eligible) continue;
      auto candidate = transfer;
      candidate.local_method = method;
      const auto path = work(candidate);
      if (!path.estimated || (scoped && !path.comparable))
        continue;
      if (method == LocalTransferMethod::cpu_copy) copy_comparable = true;
      // A cross-socket view must beat a measured materialization, even when
      // another candidate has a rate and the CPU copy estimate is missing.
      if (method == LocalTransferMethod::readonly_view && !nearby_view && !copy_comparable)
        continue;
      const auto score = resource_load(path);
      if (!baseline_score || score.first < baseline_score->first * (1 - model_->minimum_gain)) {
        baseline = std::move(candidate);
        baseline_score = score;
      }
      ++comparable;
    }
    // A single path cannot certify a change from the binding's fallback.
    return comparable >= 2 ? baseline : transfer;
  }

  struct Work {
    double startup_us = 0;
    std::map<std::string_view, long double> resources;
    bool estimated = false;
    bool comparable = false;
  };
  Work work(const PlannedTransfer& transfer, bool for_topology = false) const {
    Work result;
    if (!model_ || !model_->estimate)
      return result;
    const auto path = for_topology ? topology_cost(*model_, transfer) : model_->estimate(transfer);
    if (!path)
      return result;
    result.estimated = true;
    result.startup_us = path->startup_us;
    result.comparable = std::isfinite(path->startup_us) && path->startup_us >= 0;
    for (const auto& demand : path->demands) {
      const auto position = resources_.find(demand.resource);
      if (position == resources_.end() || demand.service == mm::DemandKind::occupancy) {
        result.comparable = false;
        continue;
      }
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
      if (!rate || !std::isfinite(*rate) || *rate <= 0 ||
          !std::isfinite(demand.amount) || demand.amount < 0)
        result.comparable = false;
    }
    result.comparable &= std::ranges::any_of(result.resources, [](const auto& entry) { return entry.second > 0; });
    return result;
  }

  std::pair<long double, long double> resource_load(const Work& path) const {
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
    for (const auto& [resource, demand] : work(transfer, true).resources)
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
          const auto score = resource_load(work(edge(source, **it, dependency, bytes, true), true));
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

std::optional<TransferPlan> bind_domain_ingresses(const TransferPlan& plan,
    std::span<const RankLocation> ranks,const TransferCostModel& cost) {
  if (!cost.ingress_access) return std::nullopt;
  const auto& transfers=plan.transfers;
  std::vector<bool> has_local_reader(transfers.size()), uncertified(transfers.size());
  for (const auto& edge:transfers) {
    if (!edge.dependency) continue;
    const auto i=*edge.dependency;
    const auto& producer=transfers[i];
    if (producer.kind!=TransferKind::mpi) continue;
    const auto owner=producer.destination.rank;
    const auto& placement=ranks[owner];
    const auto& reader=ranks[edge.destination.rank];
    if (edge.kind!=TransferKind::local || edge.destination.rank==owner || placement.snapshot_pool.empty() ||
        placement.snapshot_socket<0 ||
        placement.snapshot_socket!=placement.compute_socket || placement.snapshot_socket!=reader.compute_socket ||
        edge.local_method==LocalTransferMethod::readonly_view || edge.source!=producer.destination ||
        !cost.ingress_access(owner,edge.destination.rank,placement.snapshot_pool)) {
      uncertified[i]=true;
      continue;
    }
    has_local_reader[i]=true;
  }
  if (std::none_of(has_local_reader.begin(),has_local_reader.end(),[](bool found){return found;}))
    return std::nullopt;
  TransferPlan result;
  result.receive_depths=plan.receive_depths;
  result.transfers.reserve(transfers.size());
  std::vector<std::size_t> definitions(transfers.size());
  for (std::size_t i=0;i<transfers.size();++i) {
    auto edge=transfers[i];
    if (edge.dependency) {
      edge.dependency=definitions[*edge.dependency];
      edge.source=result.transfers[*edge.dependency].destination;
    }
    definitions[i]=result.transfers.size();
    if (!has_local_reader[i] || uncertified[i] || edge.destination.offset) {
      result.transfers.push_back(std::move(edge));
      continue;
    }
    auto output=edge.destination;
    const auto writer=output.rank;
    const auto& pool=ranks[writer].snapshot_pool;
    edge.destination={writer,0,0,true,pool,result.ingresses.size()};
    result.ingresses.push_back({writer,writer,edge.bytes,pool});
    result.transfers.push_back(std::move(edge));
    const auto& producer=result.transfers.back();
    result.transfers.push_back({TransferKind::local,producer.destination,std::move(output),
                                producer.bytes,definitions[i],LocalTransferMethod::cpu_copy});
  }
  if (result.ingresses.empty()) return std::nullopt;
  return result;
}

std::optional<double> estimate(const TransferPlan& plan, const TransferCostModel& cost,
                              const mm::ResourceModel& model, const mm::ResourceView& view) {
  mm::CostPlan schedule;
  schedule.activities.reserve(plan.transfers.size());
  for (const auto& transfer : plan.transfers) {
    auto path = topology_cost(cost, transfer);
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

bool TransferPlan::supports_scoped_consumers() const {
  auto grant = readonly_grants_.begin();
  for (const auto& edge : transfers) {
    if (!edge.bytes) continue;
    if (edge.dependency && (*edge.dependency >= transfers.size() ||
        transfers[*edge.dependency].local_method == LocalTransferMethod::readonly_view))
      return false;
    if (edge.kind == TransferKind::mpi || edge.local_method == LocalTransferMethod::cpu_copy ||
        edge.local_method == LocalTransferMethod::sdma)
      continue;
    if (edge.local_method != LocalTransferMethod::readonly_view ||
        grant == readonly_grants_.end() || *grant != edge)
      return false;
    ++grant;
  }
  return grant == readonly_grants_.end();
}

TransferPlan plan_transfers(std::span<const RankLocation> ranks,
                            std::span<const TransferShard> shards,
                            const TransferCostModel* cost,TransferCapabilities capabilities) {
  const auto certify = [](TransferPlan plan) {
    std::ranges::copy_if(plan.transfers, std::back_inserter(plan.readonly_grants_),
                         [](const PlannedTransfer& edge) {
      return edge.local_method == LocalTransferMethod::readonly_view;
    });
    return plan;
  };
  const auto domains = validate(ranks, shards);
  if (cost && (!std::isfinite(cost->minimum_gain) || cost->minimum_gain < 0 || cost->minimum_gain >= 1))
    throw std::invalid_argument("communication minimum gain must be in [0, 1)");
  if (cost && cost->native_stage_us &&
      (!std::isfinite(*cost->native_stage_us) || *cost->native_stage_us < 0))
    throw std::invalid_argument("communication native barrier cost must be nonnegative");
  auto direct = Fanout(domains, ranks, direct_cuts, cost).plan(shards);
  if (!cost || (!cost->estimate && direct))
    return certify(std::move(*direct));
  if (direct && !qualifies_fanout(*direct, domains, cost->minimum_domain_traffic_bytes))
    return certify(std::move(*direct));
  const auto cuts = candidate_cuts();
  const mm::ResourceModel model(cost->graph);
  const mm::ResourceView view{.graph = cost->graph, .epoch = 0};
  if (direct && cost->estimate) {
    direct->service_us = estimate(*direct, *cost, model, view);
    if (!direct->service_us)
      return certify(std::move(*direct));
  }
  std::optional<TransferPlan> best;
  for (std::size_t index = 1; index < cuts.size(); ++index) {
    auto candidate = Fanout(domains, ranks, cuts[index], cost).plan(shards);
    if (!candidate || (direct && candidate->transfers == direct->transfers) ||
        (best && candidate->transfers == best->transfers))
      continue;
    if (cost->estimate && capabilities.domain_ingress && !cost->native_barriers) {
      if (auto bound=bind_domain_ingresses(*candidate,ranks,*cost)) {
        bound->service_us=estimate(*bound,*cost,model,view);
        if (bound->service_us) candidate=std::move(bound);
      }
    }
    if (cost->estimate && !candidate->service_us)
      candidate->service_us = estimate(*candidate, *cost, model, view);
    if (candidate->service_us && direct &&
        *candidate->service_us >= *direct->service_us * (1 - cost->minimum_gain))
      continue;
    if (!best || (candidate->service_us &&
                  (!best->service_us || *candidate->service_us < *best->service_us)))
      best = std::move(candidate);
  }
  if (best && (best->service_us || !direct))
    return certify(std::move(*best));
  if (direct)
    return certify(std::move(*direct));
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
