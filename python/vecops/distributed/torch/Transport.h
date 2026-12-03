// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

namespace vecops::comm::torch_bridge {

enum class PayloadDirection { send, receive };
enum class PayloadBacking { external, compute_staging, shared_staging };

// An obligation names the contiguous wire range after any compute-side
// packing or reduction. A null address asks for coverage of every compatible
// binding of the backing class. An address asks for coverage of that precise
// range and its current registration, including any transport fragments.
struct GraphPayload {
  int peer;
  std::size_t bytes;
  PayloadDirection direction;
  PayloadBacking backing;
  const void* address = nullptr;
};

// A transfer describes a physical edge, in logical group rank order. One
// address is set on this process. The plan owns the backing until completion.
struct RemoteTransfer {
  int peer;
  int tag;
  std::size_t bytes;
  const void* source;
  void* destination;
  PayloadBacking backing = PayloadBacking::external;

  GraphPayload payload() const noexcept {
    return {peer, bytes, source ? PayloadDirection::send : PayloadDirection::receive,
            backing, source ? source : destination};
  }
};

class RemoteRequest {
public:
  virtual ~RemoteRequest() = default;
  virtual bool ready() const noexcept = 0;
  virtual bool wait_until(std::chrono::steady_clock::time_point deadline) noexcept = 0;
};

class RemoteTransport {
public:
  struct Profile {
    uint64_t post_calls, post_ns, poll_calls, poll_ns, completions;
  };
  virtual ~RemoteTransport() = default;
  virtual int tag_upper_bound() const noexcept = 0;
  virtual Profile profile() const noexcept = 0;
  // True requires provider-backed transfer-only execution for this direction,
  // including an enforceable prohibition on CPU fallback.
  virtual bool graph_payload_qualified(const GraphPayload&) const noexcept = 0;
  // Small control messages have their own entry point so data cannot reach
  // the owner by being relabeled as control, even when it is a single byte.
  virtual bool agree(std::span<const int> representatives, int tag, bool value) = 0;
  virtual std::shared_ptr<RemoteRequest> start(std::span<const RemoteTransfer>,
                                               std::shared_ptr<void> lifetime = {},
                                               bool user_message = false) = 0;
  // Owner-side DAG admission may fail transiently when its ingress is full.
  // It must not pump the executor or wait for the calling thread.
  virtual std::shared_ptr<RemoteRequest> try_start(const RemoteTransfer&) = 0;
  virtual void drain() = 0;
  [[noreturn]] virtual void abort() = 0;
};

} // namespace vecops::comm::torch_bridge
