// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

namespace vecops::comm::torch_bridge {

// A transfer describes a physical edge, in logical group rank order. One
// address names a contiguous wire range. The plan owns it until completion.
struct RemoteTransfer {
  int peer;
  int tag;
  std::size_t bytes;
  const void* source;
  void* destination;
};

// Point-to-point operates on an ordered contiguous sequence of elements.
// Shape is local metadata; byte count and scalar type must match at the peer.
struct UserEndpoint {
  int peer;
  int tag;
  std::size_t bytes;
  std::uint64_t scalar_type;
  bool sending;
};

class RemoteRequest {
public:
  virtual ~RemoteRequest() = default;
  virtual bool ready() const noexcept = 0;
  virtual bool wait_until(std::chrono::steady_clock::time_point deadline) noexcept = 0;
  // Called by the compute caller after transport completion. A rejected
  // endpoint may need to drain wire data before an error is observable.
  virtual void check() const {}
};

// The caller provides distinct empty receipt slots. Admission updates only
// the accepted prefix and does not retain references to the slots.
struct RemoteAdmission {
  RemoteTransfer transfer;
  std::shared_ptr<RemoteRequest>& receipt;
};

class RemoteTransport {
public:
  struct Profile {
    uint64_t post_calls, post_ns, poll_calls, poll_ns, completions;
  };
  virtual ~RemoteTransport() = default;
  virtual int tag_upper_bound() const noexcept = 0;
  virtual Profile profile() const noexcept = 0;
  // Cold, group-wide agreement for preparation metadata.
  virtual bool agree(std::span<const int> representatives, int tag, bool value,
                     uint64_t signature) = 0;
  virtual std::shared_ptr<RemoteRequest> start(std::span<const RemoteTransfer>,
                                               std::shared_ptr<void> lifetime = {}) = 0;
  // Cold, group-wide setup pairs the complete typed endpoint roster. Once
  // agreed, an edge can use the prepared payload path on either frontend.
  virtual bool agree_user_endpoints(std::span<const UserEndpoint>, int control_tag,
                                    bool graph_payloads) = 0;
  virtual std::shared_ptr<RemoteRequest> start_user(const RemoteTransfer&,
      std::uint64_t scalar_type, std::shared_ptr<void> lifetime) = 0;
  virtual std::shared_ptr<RemoteRequest> start_prepared_user(
      const RemoteTransfer&, std::shared_ptr<void> lifetime) = 0;
  // Owner-side DAG admission may fail transiently when its ingress is full.
  // It must not pump the executor or wait for the calling thread.
  virtual std::shared_ptr<RemoteRequest> try_start(const RemoteTransfer&) = 0;
  // Publish an ordered ready prefix with one independent receipt per edge.
  virtual std::size_t try_start_many(std::span<const RemoteAdmission>) = 0;
  virtual void drain() = 0;
  [[noreturn]] virtual void abort() = 0;
};

} // namespace vecops::comm::torch_bridge
