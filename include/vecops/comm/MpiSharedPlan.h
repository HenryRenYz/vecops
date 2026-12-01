// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "vecops/comm/MpiProgress.h"
#include "vecops/platform/Isolation.h"

#include <algorithm>
#include <chrono>
#include <cstdint>

namespace vecops::comm {

struct HostTransfers;

/** Shared control word for one producer, one MPI agent, and one in-flight
 * batch. Construct it at a storage_bytes() boundary in a shared mapping,
 * reserving the entire slot before placing payload or another control.
 * The producer holds the lease on all local readers until retire(). */
struct MpiSharedSlot {
  /** Runtime storage quantum, distinct from the atomic's natural alignment. */
  static std::size_t storage_bytes() {
    return std::max(alignof(MpiSharedSlot), platform::isolation().inter_numa);
  }
  [[nodiscard]] bool start() noexcept;
  /** True once receive buffers are readable. Sends may still be outstanding. */
  [[nodiscard]] bool receive_ready() const noexcept;
  [[nodiscard]] bool wait_receive_for(std::chrono::nanoseconds timeout) noexcept;
  /** Wait for the entire batch before releasing sends or retiring the slot. */
  [[nodiscard]] bool ready() const noexcept;
  [[nodiscard]] bool wait_for(std::chrono::nanoseconds timeout) noexcept;
  [[nodiscard]] bool retire() noexcept;

private:
  friend class MpiSharedPlan;
  enum Phase : uint32_t {
    Idle = 0, Submitted = 1, Received = 2, Complete = 4, ReceiveWaiter = 8, CompleteWaiter = 16
  };
  bool wait_until(uint32_t target, uint32_t waiter, std::chrono::nanoseconds timeout) noexcept;
  alignas(std::atomic_ref<uint32_t>::required_alignment) uint32_t phase_ = 0;
};

struct MpiSharedTransfer {
  int peer;
  int tag;
  size_t offset;
  size_t bytes;
  bool receive;
};

/** Agent-owned batch for buffers already mapped into both processes.
 * Only offsets are needed to bind the plan. Mapping addresses can differ.
 * Each receive must be disjoint from other buffers written or sent in the
 * same wave, including aliases through different mappings. Mappings must
 * outlive the plan and the slot must be idle at destruction.
 * poll() and engine.progress() belong to the bound MPI agent thread. */
class MpiSharedPlan {
public:
  MpiSharedPlan(MpiProgress& engine, MpiSharedSlot& slot, std::span<std::byte> payload,
                std::span<const MpiSharedTransfer> messages);
  /** Bind this agent's remote edges directly to mapped rank storage. The
   * rank arrays use the same logical order as the host transfer plan. Only
   * local ranks' source/destination regions need to be mapped. A gather uses
   * one common gather_destination shared by readers on this host.
   * Both agents must present matching edge order and tag for each peer. */
  MpiSharedPlan(MpiProgress& engine, MpiSharedSlot& slot, const HostTransfers& plan,
                std::span<const std::span<std::byte>> rank_sources,
                std::span<const std::span<std::byte>> rank_destinations,
                std::span<std::byte> gather_destination, int tag);
  /** Use one separate slot per local producer/reader of the wave. The wave
   * starts once every producer publishes its slot. Each reader must retire
   * its slot after its last receive use. The next wave waits for all starts,
   * which also protects shared receive buffers from early reuse. */
  MpiSharedPlan(MpiProgress& engine, std::span<MpiSharedSlot* const> slots,
                const HostTransfers& plan, std::span<const std::span<std::byte>> rank_sources,
                std::span<const std::span<std::byte>> rank_destinations,
                std::span<std::byte> gather_destination, int tag);
  ~MpiSharedPlan();
  MpiSharedPlan(const MpiSharedPlan&) = delete;
  MpiSharedPlan& operator=(const MpiSharedPlan&) = delete;

  bool poll() noexcept;

private:
  MpiProgress& engine_;
  std::vector<MpiSharedSlot*> slots_;
  std::unique_ptr<MpiBatch> batch_;
  bool in_flight_ = false;
  bool received_ = false;
};

} // namespace vecops::comm
