// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <span>
#include <vector>

namespace vecops::comm {

/** A copy between logical rank buffers. Agent IDs identify physical hosts.
 * In a gather, destination_rank is -1: the destination is one common
 * rank-ordered output per receiving host.
 */
struct HostTransfer {
  int source_agent;
  int destination_agent;
  int source_rank;
  int destination_rank;
  size_t source_offset;
  size_t destination_offset;
  size_t bytes;
};

/** Split a collective into local copies and network transfers. Local gather
 * readers share the same result, including the parts received over MPI. */
struct HostTransfers {
  std::vector<HostTransfer> local;
  std::vector<HostTransfer> remote;
};

/** source_bytes and rank_agents follow the logical group order.
 * receivers contains unique agent IDs that need the complete result.
 * Empty source shards occupy no space. An empty receiver list transfers nothing.
 */
HostTransfers plan_host_gather(std::span<const int> rank_agents,
                               std::span<const size_t> source_bytes,
                               std::span<const int> receivers);

/** bytes uses [source rank][destination rank] ordering. Source buffers are
 * destination-major and destination buffers are source-major, with the
 * original logical rank order within each. Same-host edges remain local.
 */
HostTransfers plan_host_all_to_all(std::span<const int> rank_agents,
                                   std::span<const size_t> bytes);

} // namespace vecops::comm
