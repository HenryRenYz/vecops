// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT

#include "vecops/comm/MpiSharedPlan.h"

#include "vecops/comm/HostTransfers.h"

#include <linux/futex.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <stdexcept>

namespace vecops::comm {
namespace {

std::byte* address_of(std::span<std::byte> region, size_t offset, size_t bytes) {
  if (offset >= region.size() || bytes > region.size() - offset)
    throw std::invalid_argument("vecops MPI transfer is outside its shared region");
  return region.data() + offset;
}

std::span<std::byte> rank_region(std::span<const std::span<std::byte>> regions, int rank) {
  if (rank < 0 || size_t(rank) >= regions.size())
    throw std::invalid_argument("vecops MPI transfer has no mapped rank region");
  return regions[rank];
}

} // namespace

MpiSharedPlan::MpiSharedPlan(MpiProgress& engine, MpiSharedSlot& slot,
                             std::span<std::byte> payload,
                             std::span<const MpiSharedTransfer> messages)
    : engine_(engine), slots_{&slot} {
  std::vector<MpiTransfer> transfers;
  transfers.reserve(messages.size());
  for (const auto& m : messages) {
    auto* address = address_of(payload, m.offset, m.bytes);
    transfers.push_back({m.peer, m.tag, m.bytes, m.receive ? nullptr : address,
                         m.receive ? address : nullptr});
  }
  batch_ = engine_.prepare(transfers);
}

MpiSharedPlan::MpiSharedPlan(MpiProgress& engine, MpiSharedSlot& slot, const HostTransfers& plan,
                             std::span<const std::span<std::byte>> rank_sources,
                             std::span<const std::span<std::byte>> rank_destinations,
                             std::span<std::byte> gather_destination, int tag)
    : MpiSharedPlan(engine, std::array{&slot}, plan, rank_sources, rank_destinations,
                    gather_destination, tag) {}

MpiSharedPlan::MpiSharedPlan(MpiProgress& engine, std::span<MpiSharedSlot* const> slots,
                             const HostTransfers& plan, std::span<const std::span<std::byte>> rank_sources,
                             std::span<const std::span<std::byte>> rank_destinations,
                             std::span<std::byte> gather_destination, int tag)
    : engine_(engine), slots_(slots.begin(), slots.end()) {
  if (slots_.empty() || std::find(slots_.begin(), slots_.end(), nullptr) != slots_.end())
    throw std::invalid_argument("vecops MPI wave requires a slot for each local participant");
  for (auto it = slots_.begin(); it != slots_.end(); ++it)
    if (std::find(slots_.begin(), it, *it) != it)
      throw std::invalid_argument("vecops MPI wave repeats a local slot");

  std::vector<MpiTransfer> transfers;
  for (const auto& edge : plan.remote) {
    if (edge.source_agent == engine.rank()) {
      const auto source = rank_region(rank_sources, edge.source_rank);
      transfers.push_back({edge.destination_agent, tag, edge.bytes,
                           address_of(source, edge.source_offset, edge.bytes)});
    } else if (edge.destination_agent == engine.rank()) {
      const auto destination = edge.destination_rank == -1
          ? gather_destination : rank_region(rank_destinations, edge.destination_rank);
      transfers.push_back({edge.source_agent, tag, edge.bytes, nullptr,
                           address_of(destination, edge.destination_offset, edge.bytes)});
    }
  }
  batch_ = engine_.prepare(transfers);
}

MpiSharedPlan::~MpiSharedPlan() {
  if (in_flight_) std::abort();
  for (auto* slot : slots_)
    if (std::atomic_ref(slot->phase_).load(std::memory_order_acquire) != MpiSharedSlot::Idle)
      std::abort();
}

bool MpiSharedPlan::poll() noexcept {
  using enum MpiSharedSlot::Phase;
  if (in_flight_) {
    const bool done = batch_->ready();
    if (!done && (received_ || !batch_->receive_ready())) return false;
    received_ = true;
    in_flight_ = !done;
    const uint32_t event = done ? Received | Complete : Received;
    const uint32_t waiters = done ? ReceiveWaiter | CompleteWaiter : ReceiveWaiter;
    for (auto* slot : slots_) {
      auto phase = std::atomic_ref(slot->phase_);
      if (phase.fetch_or(event, std::memory_order_release) & waiters)
        syscall(SYS_futex, &slot->phase_, FUTEX_WAKE, 1, nullptr, nullptr, 0);
    }
    return true;
  }
  for (auto* slot : slots_) {
    const auto phase = std::atomic_ref(slot->phase_).load(std::memory_order_acquire);
    if ((phase & (Submitted | Complete)) != Submitted) return false;
  }
  in_flight_ = engine_.try_start_on_owner(*batch_);
  received_ = false;
  return in_flight_;
}

} // namespace vecops::comm
