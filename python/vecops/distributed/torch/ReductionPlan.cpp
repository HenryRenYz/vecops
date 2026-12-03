// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#include "ReductionPlan.h"

#include <ATen/ops/add.h>
#include <ATen/ops/maximum.h>
#include <ATen/ops/minimum.h>
#include <ATen/ops/mul.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <map>
#include <utility>

namespace vecops::comm::torch_bridge {
namespace {

ReductionOperation operation(std::string_view kind) {
  if (kind == "sum") return ReductionOperation::sum;
  if (kind == "product") return ReductionOperation::product;
  if (kind == "min") return ReductionOperation::minimum;
  if (kind == "max") return ReductionOperation::maximum;
  TORCH_CHECK(false, "unknown VecOps reduction operation: ", kind);
}

at::ScalarType reduction_type(const Specification& specification) {
  TORCH_CHECK(specification.element_type, "VecOps reduction requires a numeric dtype");
  auto dtype = static_cast<at::ScalarType>(specification.element_type - 1);
  switch (dtype) {
  case at::kByte:
  case at::kChar:
  case at::kShort:
  case at::kInt:
  case at::kLong:
  case at::kFloat:
  case at::kDouble:
    return dtype;
  default:
    TORCH_CHECK(false, "unsupported numeric VecOps reduction dtype: ", dtype);
  }
}

int64_t elements(const Layout& layout) {
  int64_t count = 1;
  for (auto extent : layout.sizes) {
    TORCH_CHECK(extent >= 0 && (!extent || count <= INT64_MAX / extent),
                "invalid VecOps reduction extent");
    count *= extent;
  }
  return count;
}

} // namespace

void accumulate_reduction(ReductionOperation reduction, at::Tensor& output, const at::Tensor& input) {
  switch (reduction) {
  case ReductionOperation::sum: at::add_out(output, output, input); return;
  case ReductionOperation::product: at::mul_out(output, output, input); return;
  case ReductionOperation::minimum: at::minimum_out(output, output, input); return;
  case ReductionOperation::maximum: at::maximum_out(output, output, input); return;
  }
}

struct ReductionPlan::State {
  std::shared_ptr<DistributedContext> context;
  ReductionOperation reduction;
  at::ScalarType dtype;
  std::size_t item_bytes;
  int64_t count = 0;
  int64_t chunk_elements = 0;
  int64_t chunks = 0;
  const bool fp32_sum;
  std::vector<std::vector<int>> hosts;
  std::size_t local_host = 0;
  int local_rank = -1;
  std::map<int64_t, std::vector<ReductionPeerTransfer>> transfers;
  std::vector<std::vector<std::size_t>> owners;

  State(std::shared_ptr<DistributedContext> ctx, const Specification& spec, const std::string& kind)
      : context(std::move(ctx)), reduction(operation(kind)), dtype(reduction_type(spec)),
        item_bytes(c10::elementSize(dtype)),
        fp32_sum(reduction == ReductionOperation::sum && dtype == at::kFloat) {
    TORCH_CHECK(spec.inputs.size() == 1 && spec.outputs.size() == 1 &&
                spec.inputs[0].element_bytes == item_bytes && spec.outputs[0].element_bytes == item_bytes,
                "VecOps reduction requires a single matching tensor");
    const auto& input = spec.inputs[0];
    const auto& output = spec.outputs[0];
    TORCH_CHECK(input.sizes == output.sizes, "VecOps reduction requires matching shapes");
    local_rank = context->local_peer(context->rank);
    TORCH_CHECK(local_rank >= 0, "reduction rank is missing from local scope");
    count = elements(input);
    TORCH_CHECK(static_cast<std::uint64_t>(count) <= SIZE_MAX / item_bytes,
                "VecOps reduction byte count exceeds addressable storage");
    if (!count) return;

    std::map<int, std::vector<int>> membership;
    for (std::size_t i = 0; i < context->locations.size(); ++i)
      membership[context->locations[i].host].push_back(static_cast<int>(i));
    for (auto& [host, members] : membership) {
      if (host == context->locations[context->rank].host)
        local_host = hosts.size();
      hosts.push_back(std::move(members));
    }
    TORCH_CHECK(local_host < hosts.size() && hosts[local_host] == context->local_members,
                "reduction host membership differs from the local communicator");
    const auto bytes = std::min<std::size_t>(context->chunk_bytes, INT_MAX);
    chunk_elements = std::min<int64_t>(count, std::max<std::size_t>(1, bytes / item_bytes));
    chunks = 1 + (count - 1) / chunk_elements;
    // Every full chunk and the tail reuse these plans. Preparing per chunk
    // would grow the shared descriptor count with tensor size.
    if (context->mixed()) {
      auto cost = context->transfer_cost;
      // Owner selection compares the whole collective before tiling. The
      // tile is the size of each transfer stage, not a reason to opt out.
      std::optional<TransferCostModel> comparable;
      if (cost) {
        const auto threshold = cost->minimum_domain_traffic_bytes;
        const bool compare = cost->estimate && threshold != TransferCostModel::disabled_fanout_threshold &&
            std::uint64_t(count) * item_bytes >= threshold;
        if (cost->remote_reachable || compare) {
          comparable = *cost;
          comparable->minimum_domain_traffic_bytes = 0;
          if (!compare && threshold == TransferCostModel::disabled_fanout_threshold)
            comparable->estimate = {};
        }
      }
      for (int64_t chunk = 0; chunk < chunks; ++chunk)
        owners.push_back(choose_owners(chunk, comparable ? &*comparable : nullptr));
    }
    for (int64_t chunk = 0; chunk < chunks; ++chunk) {
      const auto owner = owner_at(local_host, chunk);
      if (context->mixed() && owner == static_cast<std::size_t>(local_rank))
        prepare_transfers(chunk);
    }
  }

  std::size_t owner_at(std::size_t host, int64_t chunk) const {
    if (!owners.empty()) return owners[chunk][host];
    return static_cast<std::size_t>(chunk) % hosts[host].size();
  }

  std::vector<std::size_t> choose_owners(int64_t chunk, const TransferCostModel* cost) const {
    std::vector<std::size_t> selected;
    for (const auto& members : hosts)
      selected.push_back(static_cast<std::size_t>(chunk) % members.size());
    if (!cost) return selected;
    const auto bytes = static_cast<std::size_t>(
        std::min(chunk_elements, count - chunk * chunk_elements)) * item_bytes;
    struct Candidate { bool reachable; std::optional<double> time; };
    const auto measure = [&](const std::vector<std::size_t>& sites) -> Candidate {
      std::vector<TransferShard> shards;
      for (std::size_t source = 0; source < hosts.size(); ++source) {
        TransferShard shard{{hosts[source][sites[source]], 0, 0, false}, bytes, {}};
        for (std::size_t target = 0; target < hosts.size(); ++target) {
          if (target == source) continue;
          const auto peer = hosts[target][sites[target]];
          if (cost->remote_reachable && !cost->remote_reachable(shard.source.rank, peer))
            return {false, {}};
          shard.readers.push_back({{peer, source, 0, true}});
        }
        shards.push_back(std::move(shard));
      }
      return {true, plan_transfers(context->locations, shards, cost).service_us};
    };
    auto baseline = measure(selected);
    if (baseline.reachable && !baseline.time) return selected;
    // Probe a bounded number of distinct phased rotations. Equivalent
    // selections preserve the balanced round-robin schedule.
    for (std::size_t shift = 1; shift <= 3; ++shift) {
      auto candidate = selected;
      for (std::size_t host = 0; host < hosts.size(); ++host)
        candidate[host] = (static_cast<std::size_t>(chunk) + shift * (host + 1)) % hosts[host].size();
      if (candidate == selected) continue;
      auto score = measure(candidate);
      if (score.reachable && (!baseline.reachable ||
          (score.time && (!baseline.time || *score.time < *baseline.time * (1 - cost->minimum_gain))))) {
        selected = std::move(candidate);
        baseline = score;
      }
    }
    TORCH_CHECK(baseline.reachable, "reduction cannot connect its host partial owners");
    return selected;
  }

  void prepare_transfers(int64_t chunk) {
    const auto bytes = static_cast<std::size_t>(
        std::min(chunk_elements, count - chunk * chunk_elements)) * item_bytes;
    std::vector<TransferShard> shards;
    const auto peer = [&](std::size_t host) { return hosts[host][owner_at(host, chunk)]; };
    TransferShard outgoing{{context->rank, local_host, 0, false}, bytes, {}};
    for (std::size_t host = 0; host < hosts.size(); ++host) {
      if (host == local_host) continue;
      // Each host computes one partial and every other host consumes it.
      // There is one reader per target domain, so fanout yields direct
      // transfers between the chunk owners with no intermediate relay.
      outgoing.readers.push_back({{peer(host), local_host, 0, true}});
      shards.push_back({{peer(host), host, 0, false}, bytes,
                        {{{context->rank, host, 0, true}}}});
    }
    shards.push_back(std::move(outgoing));
    auto& result = transfers[chunk];
    auto plan = plan_transfers(context->locations, shards, context->transfer_cost.get());
    for (const auto& edge : plan.transfers) {
      TORCH_CHECK(edge.kind == TransferKind::mpi && !edge.dependency,
                  "reduction partial must travel directly between hosts");
      const bool sending = edge.source.rank == context->rank;
      result.push_back({sending ? edge.destination.rank : edge.source.rank,
                        edge.source.tensor, sending});
    }
    std::stable_partition(result.begin(), result.end(), [](const auto& action) {
      return !action.send;
    });
  }

};

ReductionPlan::ReductionPlan(std::shared_ptr<DistributedContext> context,
                             const Specification& spec, std::string kind)
    : state_(std::make_unique<State>(std::move(context), spec, kind)) {}
ReductionPlan::~ReductionPlan() = default;

bool ReductionPlan::has_data() const noexcept { return state_->count != 0; }
bool ReductionPlan::uses_float32_sum() const noexcept { return state_->fp32_sum; }

bool ReductionPlan::owner_payload_qualified() const noexcept {
  const auto& state=*state_;
  const auto& context=*state.context;
  if (!context.remote || !context.progress->dedicated()) return true;
  for (const auto& [chunk,actions]:state.transfers) {
    const auto count=std::min(state.chunk_elements,state.count-chunk*state.chunk_elements);
    for (const auto& action:actions)
      if (!context.remote->graph_payload_qualified({action.peer,static_cast<size_t>(count)*state.item_bytes,
            action.send ? PayloadDirection::send : PayloadDirection::receive,PayloadBacking::compute_staging}))
        return false;
  }
  return true;
}

std::optional<ChunkedReductionRoute> ReductionPlan::resident_route() const {
  if (!has_data()) return {};
  const auto& state=*state_;
  ChunkedReductionRoute route{state.local_host,state.hosts.size(),static_cast<std::size_t>(state.chunk_elements),
                              state.reduction,{}};
  route.chunks.reserve(state.chunks);
  for (int64_t chunk=0;chunk<state.chunks;++chunk) {
    const auto first=chunk*state.chunk_elements;
    const auto count=std::min(state.chunk_elements,state.count-first);
    const auto owner=state.owner_at(state.local_host,chunk);
    auto& row=route.chunks.emplace_back(static_cast<std::size_t>(first),static_cast<std::size_t>(count),owner,
                                       std::vector<ReductionPeerTransfer>{});
    if (state.context->mixed() && owner==static_cast<std::size_t>(state.local_rank))
      row.peers=state.transfers.at(chunk);
  }
  return route;
}

} // namespace vecops::comm::torch_bridge
