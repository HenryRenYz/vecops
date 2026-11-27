// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT

#include "vecops/comm/HostTransfers.h"

#include <algorithm>
#include <climits>
#include <limits>
#include <stdexcept>
#include <unordered_set>

namespace vecops::comm {
namespace {

void validate_ranks(std::span<const int> agents) {
  if (agents.empty() || agents.size() > INT_MAX ||
      std::any_of(agents.begin(), agents.end(), [](int agent) { return agent < 0; }))
    throw std::invalid_argument("invalid vecops host membership");
}

size_t offset_after(size_t offset, size_t bytes) {
  if (bytes > std::numeric_limits<size_t>::max() - offset)
    throw std::overflow_error("vecops host transfer layout exceeds size_t");
  return offset + bytes;
}

void append(HostTransfers& plan, HostTransfer transfer) {
  if (!transfer.bytes) return;
  auto& edges = transfer.source_agent == transfer.destination_agent ? plan.local : plan.remote;
  edges.push_back(transfer);
}

} // namespace

HostTransfers plan_host_gather(std::span<const int> rank_agents,
                               std::span<const size_t> source_bytes,
                               std::span<const int> receivers) {
  validate_ranks(rank_agents);
  if (rank_agents.size() != source_bytes.size())
    throw std::invalid_argument("vecops gather requires one size per logical rank");
  const std::unordered_set<int> members(rank_agents.begin(), rank_agents.end());
  std::unordered_set<int> seen;
  for (int agent : receivers) {
    if (!members.contains(agent) || !seen.insert(agent).second)
      throw std::invalid_argument("invalid or duplicate vecops gather agent");
  }

  HostTransfers plan;
  size_t offset = 0;
  for (size_t source = 0; source < rank_agents.size(); ++source) {
    const size_t bytes = source_bytes[source];
    const auto next = offset_after(offset, bytes);
    for (int agent : receivers)
      append(plan, {rank_agents[source], agent, int(source), -1, 0, offset, bytes});
    offset = next;
  }
  return plan;
}

HostTransfers plan_host_all_to_all(std::span<const int> rank_agents,
                                   std::span<const size_t> bytes) {
  validate_ranks(rank_agents);
  const size_t ranks = rank_agents.size();
  if (bytes.size() / ranks != ranks || bytes.size() % ranks)
    throw std::invalid_argument("vecops AllToAll requires a square rank byte matrix");
  HostTransfers plan;
  std::vector<size_t> receive_offsets(ranks);
  for (size_t source = 0; source < ranks; ++source) {
    size_t send_offset = 0;
    for (size_t destination = 0; destination < ranks; ++destination) {
      const size_t count = bytes[source * ranks + destination];
      const auto next_send = offset_after(send_offset, count);
      const auto next_receive = offset_after(receive_offsets[destination], count);
      append(plan, {rank_agents[source], rank_agents[destination], int(source), int(destination),
                    send_offset, receive_offsets[destination], count});
      send_offset = next_send;
      receive_offsets[destination] = next_receive;
    }
  }
  return plan;
}

} // namespace vecops::comm
