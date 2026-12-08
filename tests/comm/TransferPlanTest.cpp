// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#include "vecops/comm/TransferPlan.h"
#include "vecops/memory/Calibration.h"

#include <algorithm>
#include <iostream>
#include <map>
#include <stdexcept>
#include <tuple>

namespace {
using namespace vecops::comm;
namespace mm = vecops::memory::model;

void check(bool result, const char* label) {
  if (!result) throw std::runtime_error(label);
}

std::vector<TransferShard> gather(std::span<const std::size_t> sizes, std::size_t readers) {
  std::vector<TransferShard> shards;
  std::size_t offset = 0;
  for (std::size_t source = 0; source < sizes.size(); ++source) {
    TransferShard shard{{int(source), 0, 0, false}, sizes[source], {}};
    for (std::size_t dest = 0; dest < readers; ++dest)
      shard.readers.push_back({{int(dest), 0, offset, true}});
    shards.push_back(std::move(shard));
    offset += sizes[source];
  }
  return shards;
}

void verify(const TransferPlan& plan, std::span<const RankLocation> ranks,
            std::span<const TransferShard> shards) {
  auto key = [](TransferAddress address) {
    return std::tuple{address.rank, address.tensor, address.offset, address.output,address.domain_ingress};
  };
  std::map<decltype(key({})), std::size_t> owners;
  for (std::size_t i = 0; i < shards.size(); ++i)
    if (shards[i].bytes) owners.emplace(key(shards[i].source), i);
  for (std::size_t i = 0; i < plan.transfers.size(); ++i) {
    const auto& transfer = plan.transfers[i];
    const auto source_host = ranks[transfer.source.rank].host;
    const auto dest_host = ranks[transfer.destination.rank].host;
    check((transfer.kind == TransferKind::mpi) == (source_host != dest_host),
          "transfer crossed the wrong host boundary");
    const auto producer = owners.at(key(transfer.source));
    check(shards[producer].bytes == transfer.bytes, "transfer changed source shard size");
    if (transfer.dependency) {
      check(*transfer.dependency < i &&
            plan.transfers[*transfer.dependency].destination == transfer.source,
            "wrong dependency for an output relay");
    }
    check(owners.emplace(key(transfer.destination), producer).second,
          "overlapping output writer");
  }
  for (std::size_t i = 0; i < shards.size(); ++i)
    if (shards[i].bytes)
      for (const auto& reader : shards[i].readers)
        check(owners.at(key(reader.address)) == i, "missing or incorrect output shard");
}

mm::Resource shared(std::string id, double bandwidth) {
  return {std::move(id), {}, bandwidth, {}, {}, mm::SharingMode::shared,
          mm::ResourceKind::bandwidth, {}};
}

mm::ResourceDemand traffic(std::string id) {
  return {std::move(id), mm::DemandKind::traffic, 1, 0};
}

void candidate_costs() {
  std::array<RankLocation, 16> ranks;
  std::array<std::size_t, 16> sizes;
  for (int rank = 0; rank < 16; ++rank) {
    ranks[rank] = {rank / 8, rank % 8 / 4, 0, rank % 4};
    sizes[rank] = 1 << 20;
  }
  const auto shards = gather(sizes, ranks.size());
  const auto run = [&](double network, double fanout, double socket, std::size_t remote) {
    TransferCostModel cost;
    cost.graph.resources = {shared("TX0", network), shared("TX1", network),
      shared("RX0", network), shared("RX1", network), shared("copy", 1000),
      shared("fanout", fanout), shared("socket", socket)};
    cost.estimate = [&](const PlannedTransfer& transfer) {
      const auto src = ranks[transfer.source.rank], dst = ranks[transfer.destination.rank];
      if (transfer.kind == TransferKind::mpi)
        return TransferCost{1, {traffic("TX" + std::to_string(src.host)),
                                traffic("RX" + std::to_string(dst.host))}};
      if (transfer.source.output)
        return TransferCost{0, {traffic(src.socket == dst.socket ? "fanout" : "socket")}};
      return TransferCost{0, {traffic("copy")}};
    };
    const auto plan = plan_transfers(ranks, shards, &cost);
    verify(plan, ranks, shards);
    check(plan.service_us.has_value(), "complete candidate has no estimated cost");
    check(std::count_if(plan.transfers.begin(), plan.transfers.end(), [](const auto& transfer) {
            return transfer.kind == TransferKind::mpi;
          }) == remote,
          "resource model selected the wrong AllGather fanout");
  };
  run(1, 1000, 1000, 16); // one ingress per shard per host
  run(16, 1000, .1, 32); // one ingress per socket
  run(16, .1, .1, 128); // direct fanout
}

void executable_domain_ingress() {
  std::array ranks{RankLocation{0,0,0,0,0,0,"p0"}, RankLocation{0,1,0,8,1,1,"p1"},
                   RankLocation{1,0,0,0,0,0,"p2"}, RankLocation{1,0,3,7,0,0,"p3"},
                   RankLocation{1,1,1,12,1,1,"p4"}};
  TransferShard shard{{0,0,0,false},1<<20,
      {{{0,0,0,true}},{{2,0,0,true}},{{3,0,0,true}}}};
  auto shards=std::span(&shard,1);
  TransferCostModel cost;
  cost.graph.resources={shared("network",1),shared("copy",1000)};
  cost.estimate=[](const PlannedTransfer& edge) {
    return TransferCost{0,{traffic(edge.kind==TransferKind::mpi?"network":"copy")}};
  };
  bool accessible=true;
  cost.ingress_access=[&](int owner,int reader,std::string_view pool) {
    return accessible && owner!=reader && ranks[owner].snapshot_pool==pool;
  };
  const auto run=[&](TransferCapabilities capabilities) {
    auto result=plan_transfers(ranks,shards,&cost,capabilities);
    verify(result,ranks,shards);
    return result;
  };
  const auto old=run({});
  auto plan=run({.domain_ingress=true});
  check(old.ingresses.empty() && plan.ingresses.size()==1 && old.transfers.size()+1==plan.transfers.size(),
        "certified receive fanout did not allocate one independent ingress");
  check(plan.service_us && old.service_us && *plan.service_us>*old.service_us,
        "ingress materialization was not included in the cost");
  const auto& value=plan.ingresses.front();
  check(value.writer==value.backing_owner && value.bytes==shard.bytes && value.pool==ranks[value.writer].snapshot_pool,
        "ingress lost its writer or physical placement");
  const auto def=std::ranges::find_if(plan.transfers,[](const auto& edge){return edge.destination.domain_ingress.has_value();});
  check(def!=plan.transfers.end() && def->kind==TransferKind::mpi,"ingress has no transport writer");
  check(std::ranges::count_if(plan.transfers,[&](const auto& edge){return edge.source==def->destination;})==2,
        "ingress did not feed both the owner output and its local reader");
  accessible=false;
  check(run({.domain_ingress=true}).transfers==old.transfers,"inaccessible pool changed the ordinary route");
  accessible=true;
  ranks[3].compute_socket=-1;
  check(run({.domain_ingress=true}).transfers==old.transfers,"unknown reader execution domain granted an ingress");
  ranks[3].compute_socket=0;
  shard.readers.push_back({{4,0,0,true}});
  plan=run({.domain_ingress=true});
  for (const auto& edge:plan.transfers)
    if (edge.source.domain_ingress)
      check(ranks[edge.destination.rank].compute_socket==ranks[edge.source.rank].snapshot_socket,
            "ingress granted a cross-socket reader");
}

void domain_traffic_threshold() {
  std::array<RankLocation, 16> ranks;
  for (int rank = 0; rank < 16; ++rank)
    ranks[rank] = {rank / 8, rank % 8 / 4, rank % 4, 0};
  TransferCostModel cost;
  cost.minimum_domain_traffic_bytes = 1 << 20;
  const auto run = [&](std::size_t bytes, double network, double relay) {
    cost.graph.resources = {shared("TX0", network), shared("TX1", network),
      shared("RX0", network), shared("RX1", network), shared("copy", 1000),
      shared("relay", relay)};
    cost.estimate = [&](const PlannedTransfer& transfer) {
      const auto src = ranks[transfer.source.rank], dst = ranks[transfer.destination.rank];
      if (transfer.kind == TransferKind::mpi)
        return TransferCost{1, {traffic("TX" + std::to_string(src.host)),
                                traffic("RX" + std::to_string(dst.host))}};
      return TransferCost{0, {traffic(transfer.source.output ? "relay" : "copy")}};
    };
    std::array<std::size_t, ranks.size()> sizes;
    sizes.fill(bytes);
    const auto shards = gather(sizes, ranks.size());
    const auto plan = plan_transfers(ranks, shards, &cost);
    verify(plan, ranks, shards);
    const auto remote = std::count_if(plan.transfers.begin(), plan.transfers.end(),
                                     [](const auto& edge) { return edge.kind == TransferKind::mpi; });
    return std::pair{remote, plan.service_us.has_value()};
  };
  check(run(96 << 10, 1, 1000) == std::pair<std::ptrdiff_t, bool>{16, true},
        "concurrent sub-threshold shards did not enter costed fanout selection");
  check(run(96 << 10, 1000, .1) == std::pair<std::ptrdiff_t, bool>{128, true},
        "fast network and slow relay did not retain direct fanout");
  check(run(12 << 10, 1, 1000) == std::pair<std::ptrdiff_t, bool>{128, false},
        "disjoint sub-threshold directions were combined into a high-load cut");
  cost.minimum_domain_traffic_bytes = TransferCostModel::disabled_fanout_threshold;
  const auto large = TransferCostModel::disabled_fanout_threshold / ranks.size();
  check(run(large, 1, 1000) == std::pair<std::ptrdiff_t, bool>{128, false},
        "explicit flat policy used fanout despite a reachable direct plan");
}

void balance_ports() {
  const std::array ranks{RankLocation{0}, RankLocation{0}, RankLocation{0}, RankLocation{0},
                         RankLocation{1}, RankLocation{1}, RankLocation{1}, RankLocation{1}};
  auto shards = gather(std::array<std::size_t, 4>{1 << 20, 1 << 20, 1 << 20, 1 << 20}, ranks.size());
  for (auto& shard : shards)
    std::erase_if(shard.readers, [](auto reader) { return reader.address.rank < 4; });
  TransferCostModel cost;
  cost.graph.resources = {shared("source", 1), shared("port-A", 1), shared("port-B", 1),
                          shared("local", 1000)};
  cost.estimate = [](const PlannedTransfer& transfer) {
    if (transfer.kind == TransferKind::local)
      return TransferCost{0, {traffic("local")}};
    return TransferCost{0, {traffic("source"),
      traffic(transfer.destination.rank == 7 ? "port-B" : "port-A")}};
  };
  const auto plan = plan_transfers(ranks, shards, &cost);
  verify(plan, ranks, shards);
  check(std::count_if(plan.transfers.begin(), plan.transfers.end(), [](const auto& transfer) {
          return transfer.kind == TransferKind::mpi && transfer.destination.rank == 7;
        }) == 2, "ingress assignment ignored shared NIC pressure");
}

void native_barrier_costs() {
  std::array<RankLocation, 8> ranks;
  std::array<std::size_t, 8> sizes;
  for (int i = 0; i < 8; ++i) {
    ranks[i] = {0, i / 4, 0, i % 4};
    sizes[i] = 1 << 20;
  }
  const auto shards = gather(sizes, ranks.size());
  TransferCostModel cost;
  cost.graph.resources = {shared("in-socket", 1000), shared("inter-socket", .25)};
  cost.estimate = [&](const auto& edge) {
    const int from = ranks[edge.source.rank].socket;
    const int to = ranks[edge.destination.rank].socket;
    return TransferCost{0, {traffic(from == to ? "in-socket" : "inter-socket")}};
  };
  const auto count_relays = [&](const auto& model) {
    const auto plan = plan_transfers(ranks, shards, &model);
    verify(plan, ranks, shards);
    return std::count_if(plan.transfers.begin(), plan.transfers.end(),
                         [](const auto& edge) { return edge.dependency.has_value(); });
  };
  check(count_relays(cost) > 0, "inter-socket load did not choose useful fanout");
  cost.native_barriers = true;
  check(count_relays(cost) == 0, "unknown native barrier expense was guessed");
  cost.native_stage_us = 0;
  check(count_relays(cost) > 0, "fast native barrier disqualified relay plan");
  cost.native_stage_us = 1e6;
  check(count_relays(cost) == 0, "expensive native barrier did not restore direct");
}

void local_method_costs() {
  const std::array ranks{RankLocation{0, 0, 0, 0, 0, 0, "source"},
                         RankLocation{0, 1, 0, 1, 1, 1, "destination"}};
  TransferShard shard{{0, 0, 0, false, "source"}, 1 << 20,
                      {{{1, 0, 0, true, "destination"}, TransferReaderBinding::scoped_readonly, true, true, 3}}};
  TransferCostModel cost;
  bool device_calibrated=true;
  cost.estimate = [&](const PlannedTransfer& edge) -> std::optional<TransferCost> {
    check(edge.kind == TransferKind::local, "local method was applied to MPI");
    switch (edge.local_method) {
    case LocalTransferMethod::native: return TransferCost{0, {traffic("cpu")}};
    case LocalTransferMethod::cpu_copy: return TransferCost{0, {traffic("cpu")}};
    case LocalTransferMethod::sdma:
      if(!device_calibrated)return std::nullopt;
      return TransferCost{1, {traffic("dma")}};
    case LocalTransferMethod::readonly_view:
      return TransferCost{0, {{"read", mm::DemandKind::traffic, double(edge.read_passes), 0}}};
    }
    throw std::runtime_error("invalid test transfer method");
  };
  const auto run = [&](double cpu, double dma, double read, LocalTransferMethod expected) {
    cost.graph.resources = {shared("cpu", cpu), shared("dma", dma), shared("read", read)};
    const auto plan = plan_transfers(ranks, std::span(&shard, 1), &cost);
    check(plan.transfers.size() == 1 && plan.transfers.front().local_method == expected,
          "local method selection did not follow safe complete rates");
  };
  run(1, 4, 100, LocalTransferMethod::readonly_view);
  run(1, 4, 2, LocalTransferMethod::sdma);
  run(100, 4, 2, LocalTransferMethod::cpu_copy);
  device_calibrated=false;
  run(1, 4, 100, LocalTransferMethod::readonly_view);
  run(100, 4, 2, LocalTransferMethod::cpu_copy);
  device_calibrated=true;
  shard.readers.front().binding = TransferReaderBinding::materialized;
  run(100, 4, 3000, LocalTransferMethod::cpu_copy);
  shard.source.pool.clear();
  run(100, 4, 3000, LocalTransferMethod::native);
}

void scoped_reader_binding() {
  constexpr auto view = LocalTransferMethod::readonly_view;
  constexpr auto copy = LocalTransferMethod::cpu_copy;
  constexpr auto scoped = TransferReaderBinding::scoped_readonly;
  std::array ranks{RankLocation{0, 0, 0, 0, 1, 0, "owner"},
                   RankLocation{0, 0, 0, 1, 0, 0, "local"},
                   RankLocation{0, 1, 0, 2, 1, 1, "remote"},
                   RankLocation{0, 0, 0, 3, 0, 0, "reader"}};
  TransferShard shard{{0, 0, 0, false, "owner"}, 4096,
                      {{{1, 0, 0, true, "local"}, scoped, true},
                       {{2, 0, 0, true, "remote"}, scoped, true},
                       {{3, 0, 0, true, "reader"}, scoped, true}}};
  const auto run = [&](const TransferCostModel* cost = nullptr) {
    auto plan = plan_transfers(ranks, std::span(&shard, 1), cost);
    check(plan.supports_scoped_consumers(), "planned reader lost its explicit storage contract");
    return plan;
  };
  const auto method = [](const TransferPlan& plan, int reader) {
    return std::ranges::find_if(plan.transfers, [reader](const auto& edge) {
      return edge.destination.rank == reader;
    })->local_method;
  };
  auto plan = run();
  check(method(plan, 1) == copy && method(plan, 2) == view && method(plan, 3) == copy,
        "view used publisher affinity instead of the snapshot pool's socket");
  ranks[1].compute_socket = 1;
  check(method(run(), 1) == view, "same-socket snapshots from another NUMA needed cost data");
  ranks[0].snapshot_socket = -1;
  check(method(run(), 1) == copy, "unknown physical placement granted a view");
  ranks[0].snapshot_socket = 1;
  ranks[1].compute_socket = 0;
  shard.source.pool = "unproved";
  check(method(run(), 2) == copy, "uncertified snapshot pool granted a view");
  shard.source.pool = "owner";
  plan = run();
  auto altered = std::ranges::find_if(plan.transfers, [](const auto& edge) { return edge.local_method == view; });
  altered->source.offset = 64;
  check(!plan.supports_scoped_consumers(), "changed endpoint reused the planner's view grant");

  TransferCostModel cost;
  cost.graph.resources = {shared("copy", 1), shared("view", 100)};
  cost.estimate = [](const PlannedTransfer& edge) -> std::optional<TransferCost> {
    if (edge.local_method == view) return TransferCost{0, {traffic("view")}};
    return std::nullopt;
  };
  cost.topology_proxy = [](const PlannedTransfer&) { return TransferCost{0, {traffic("copy")}}; };
  for (auto& reader : shard.readers) reader.read_passes = 2;
  check(method(run(&cost), 1) == copy, "topology proxy granted a view without an exact copy baseline");
  cost.estimate = [](const PlannedTransfer& edge) -> std::optional<TransferCost> {
    return TransferCost{0, {traffic(edge.local_method == view ? "view" : "copy")}};
  };
  check(method(run(&cost), 1) == copy && method(run(&cost), 3) == copy,
        "multiple remote readers were granted a view of one source");
  shard.readers.back().allow_cpu_copy = false;
  try {
    (void)run();
  } catch (const std::invalid_argument&) {
    return;
  }
  throw std::runtime_error("scoped reader had no CPU copy fallback");
}

void scoped_relay_uses_topology_proxy() {
  constexpr auto scoped = TransferReaderBinding::scoped_readonly;
  const std::array ranks{RankLocation{0,0,0,0}, RankLocation{0,0,0,1},
                         RankLocation{1,0,0,0}, RankLocation{1,0,0,1}};
  TransferShard shard{{0,0,0,false}, 1 << 20,
                      {{{1,0,0,true},scoped,true}, {{2,0,0,true},scoped,true},
                       {{3,0,0,true},scoped,true}}};
  TransferCostModel cost;
  cost.graph.resources = {shared("port", 1), shared("copy", 100)};
  cost.estimate = [](const PlannedTransfer& edge) -> std::optional<TransferCost> {
    if (edge.kind == TransferKind::mpi) return TransferCost{0, {traffic("port")}};
    return std::nullopt;
  };
  cost.topology_proxy = [](const PlannedTransfer& edge) -> std::optional<TransferCost> {
    if (edge.kind == TransferKind::local) return TransferCost{0, {traffic("copy")}};
    return std::nullopt;
  };
  const auto plan = plan_transfers(ranks, std::span(&shard, 1), &cost);
  verify(plan, ranks, std::span(&shard, 1));
  check(plan.supports_scoped_consumers() && plan.service_us.has_value(), "proxy unavailable for route scoring");
  check(std::ranges::count_if(plan.transfers, [](const auto& edge) { return edge.kind == TransferKind::mpi; }) == 1,
        "explicit local copies disabled network fanout");
  check(std::ranges::any_of(plan.transfers, [](const auto& edge) {
    return edge.dependency && edge.local_method == LocalTransferMethod::cpu_copy;
  }), "MPI relay output escaped local materialization");
}

void calibrated_materialization_costs() {
  const auto hardware = R"(
schema = "memory-model/0.3"
name = "calibration route fixture"
[units]
bandwidth = "GiB/s"
[groups]
node = { count = 1 }
[agents]
cpu = { per = "node", count = 1, bind = "cpu", capabilities = ["host_load_store"] }
dma = { per = "node", count = 1, bind = "dma", capabilities = ["dma"] }
[pools]
bank = { per = "cpu", capacity = "1 GiB", bind = "memory", service = "dram", page_sizes = ["4 KiB"], granularity = "4 KiB" }
[resources]
dram = { per = "cpu", read = 1000, write = 1000, sharing = "read_write" }
[paths]
access = { agent = "cpu", pool = "bank", where = "any", bandwidth = { read = 8, write = 8 } }
[transfers]
cpu_copy = { from = "bank", to = "bank", by = "request.agent", within = "node" }
move = { from = "bank", to = "bank", by = "dma", controller = "cpu[0]", within = "node" }
)";
  const auto compile = [&](double bandwidth) {
    std::string calibration = R"(
schema = "memory-calibration/0.4"
name = "measured route fixture"
[units]
bandwidth = "GiB/s"
[models]
"transfer:move" = "route"
[profiles.route]
samples = [{ method = "move", executor = "cpu[0]", source = "bank:any", target = "bank:any", operation = "copy", bandwidth = )";
    calibration += std::to_string(bandwidth);
    calibration += "}]";
    auto expansion = mm::expand_calibrated_hardware_template(hardware, calibration);
    if (!expansion) throw std::runtime_error(std::get<mm::Error>(expansion.state).message);
    return std::move(expansion).value();
  };
  const auto run = [&](double bandwidth, LocalTransferMethod expected) {
    auto expansion = compile(bandwidth);
    auto& graph = expansion.hardware.graph;
    const auto pool = graph.pools.front().id;
    graph.pools.front().address_space = "host";
    const auto cpu = graph.agents[0].id;
    const auto dma = graph.agents[1].id;
    mm::ResourceModel base(graph);
    mm::ResourceView view{.graph = graph, .executable_agents = {cpu, dma},
                          .allocatable_pools = {pool}, .accessible_pools = {pool}, .epoch = 0};
    mm::CalibratedCostModel model(base, expansion.calibration);
    const auto& profile = mm::calibration_database(*expansion.calibration);
    check(calibrated_materialization(model, profile, view, pool, pool, dma, 1 << 20, .05) == expected,
          "exact MemoryRuntime device calibration was not selected");
    check(calibrated_materialization(model, profile, view, pool, pool, "not-granted", 1 << 20, .05) ==
          LocalTransferMethod::native, "unknown device used calibrated selection");
    check(calibrated_materialization(base, profile, view, pool, pool, dma, 1 << 20, .05) ==
          LocalTransferMethod::native, "inactive calibration was treated as a measured route");
  };
  run(40.0, LocalTransferMethod::sdma);
  run(2.0, LocalTransferMethod::cpu_copy);
}

void ragged_reachability() {
  const std::array hosts{8, 3, 7, 3, 8, 7, 3, 3, 7, 3}; // 2 + 5 + 3, interleaved
  std::array<RankLocation, hosts.size()> ranks{};
  for (std::size_t i = 0; i < hosts.size(); ++i)
    ranks[i].host = hosts[i];
  const auto shards = gather(std::array<std::size_t, 10>{0, 77, 528, 23, 9, 841, 0, 12, 15, 78},
                             ranks.size());
  verify(plan_transfers(ranks, shards), ranks, shards);
  TransferCostModel cost;
  cost.minimum_domain_traffic_bytes = TransferCostModel::disabled_fanout_threshold;
  cost.remote_reachable = [](int, int to) { return to == 0 || to == 1 || to == 2; };
  const auto plan = plan_transfers(ranks, shards, &cost);
  verify(plan, ranks, shards);
  for (const auto& transfer : plan.transfers)
    if (transfer.kind == TransferKind::mpi)
      check(transfer.destination.rank <= 2, "used denied remote peer");
  cost.remote_reachable = [](int, int) { return false; };
  try {
    (void)plan_transfers(ranks, shards, &cost);
  } catch (const std::invalid_argument&) {
    return;
  }
  throw std::runtime_error("unreachable collective was accepted");
}

} // namespace

int main() {
  try {
    candidate_costs();
    executable_domain_ingress();
    domain_traffic_threshold();
    balance_ports();
    native_barrier_costs();
    local_method_costs();
    scoped_reader_binding();
    scoped_relay_uses_topology_proxy();
    calibrated_materialization_costs();
    ragged_reachability();
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
