// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once

#include "DistributedPlan.h"

namespace vecops::comm::torch_bridge {

enum class ReductionOperation { sum, product, minimum, maximum };

/** The ordinary Torch leaf shared by eager and recorded compute lanes. */
void accumulate_reduction(ReductionOperation, at::Tensor& output, const at::Tensor& input);

struct ReductionPeerTransfer {
  int peer;
  std::size_t row;
  bool send;
};

struct ReductionChunk {
  std::size_t element_offset, elements, local_owner;
  std::vector<ReductionPeerTransfer> peers;
};

struct ChunkedReductionRoute {
  std::size_t local_host, hosts, chunk_elements;
  ReductionOperation operation;
  std::vector<ReductionChunk> chunks;
};

/** Reduce bounded chunks in each host before exchanging partials over the
 * remote transport. Each chunk has an owner in each host, the owner rotates
 * with the chunk, and final dissemination uses the local Communicator. */
class ReductionPlan {
public:
  ReductionPlan(std::shared_ptr<DistributedContext>, const Specification&, std::string kind);
  ~ReductionPlan();
  bool owner_payload_qualified() const noexcept;
  bool has_data() const noexcept;
  bool uses_float32_sum() const noexcept;
  std::optional<ChunkedReductionRoute> resident_route() const;

private:
  struct State;
  std::unique_ptr<State> state_;
};

} // namespace vecops::comm::torch_bridge
