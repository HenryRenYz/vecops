// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once

#include "vecops/comm/Progress.h"

#include <mpi.h>

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <span>
#include <vector>

namespace vecops::comm {

// All ranks submit in the same order on a private matching context. A slot
// completes its receives and sends before its tag is reused. Every receive
// names its source, including when successive slots have different relays.
class MpiRelay {
  struct Slot {
    int parent = -1;
    std::vector<int> children;
    MPI_Request receive = MPI_REQUEST_NULL;
    std::vector<MPI_Request> sends;
    bool forwarded = false;
    bool done = false;
  };

public:
  MpiRelay(std::byte* payload, std::size_t bytes, int root, int rank,
           std::span<const int> domains, std::size_t segment, std::size_t window)
      : payload_(payload), bytes_(bytes), segment_bytes_(segment),
        count_((bytes - 1) / segment + 1), root_(root), rank_(rank),
        slots_(std::min(count_, window)) {
    std::vector<int> labels{domains[root]};
    std::vector<std::vector<int>> hosts(1);
    for (std::size_t peer = 0; peer < domains.size(); ++peer) {
      auto label = std::find(labels.begin(), labels.end(), domains[peer]);
      auto host = static_cast<std::size_t>(label - labels.begin());
      if (label == labels.end()) {
        labels.push_back(domains[peer]);
        hosts.emplace_back();
      }
      hosts[host].push_back(static_cast<int>(peer));
    }
    auto my_host = static_cast<std::size_t>(std::find(labels.begin(), labels.end(), domains[rank]) - labels.begin());
    local_ = std::move(hosts[my_host]);
    if (my_host) previous_ = std::move(hosts[my_host - 1]);
    if (my_host + 1 < hosts.size()) next_ = std::move(hosts[my_host + 1]);
    order_.reserve(local_.size());
    for (auto& slot : slots_) {
      slot.children.reserve(local_.size() + 1);
      slot.sends.resize(local_.size() + 1, MPI_REQUEST_NULL);
    }
  }

  template<class Check>
  ProgressResult advance(MPI_Comm comm, std::size_t budget, Check&& check) noexcept {
    bool advanced = false;
    for (std::size_t index = head_; index < active_; ++index) {
      auto& slot = at(index);
      if (slot.done) continue;
      if (!slot.forwarded) {
        int received = 0;
        check(MPI_Test(&slot.receive, &received, MPI_STATUS_IGNORE), comm);
        if (!received || (!slot.children.empty() && !budget)) continue;
        dispatch(index, comm, check);
        budget -= std::min(budget, slot.children.size());
        advanced = true;
      }
      int sent = slot.children.empty();
      if (!sent) check(MPI_Testall(static_cast<int>(slot.children.size()), slot.sends.data(),
                                    &sent, MPI_STATUSES_IGNORE), comm);
      if (sent) slot.done = advanced = true;
    }
    while (head_ < active_ && at(head_).done) ++head_;
    while (budget && active_ < count_ && active_ - head_ < slots_.size()) {
      auto& slot = at(active_);
      configure(slot, active_);
      if (slot.parent >= 0) {
        const auto offset = active_ * segment_bytes_;
        const int size = static_cast<int>(std::min(segment_bytes_, bytes_ - offset));
        check(MPI_Irecv(payload_ + offset, size, MPI_BYTE, slot.parent,
                        tag(active_), comm, &slot.receive), comm);
        --budget;
      } else {
        dispatch(active_, comm, check);
        budget -= std::min(budget, slot.children.size());
      }
      ++active_;
      advanced = true;
    }
    return {advanced, head_ < count_};
  }

  void reset() noexcept { head_ = active_ = 0; }

private:
  Slot& at(std::size_t index) noexcept { return slots_[index % slots_.size()]; }

  int tag(std::size_t index) const noexcept { return static_cast<int>(index % slots_.size()); }

  void configure(Slot& slot, std::size_t index) noexcept {
    slot.parent = -1;
    slot.children.clear();
    slot.done = slot.forwarded = false;
    const int relay = local_[index % local_.size()];
    const auto link = [&](int source, int destination) {
      if (rank_ == destination) slot.parent = source;
      if (rank_ == source) slot.children.push_back(destination);
    };
    if (!previous_.empty()) link(previous_[index % previous_.size()], relay);
    else if (relay != root_) link(root_, relay);
    if (!next_.empty()) link(relay, next_[index % next_.size()]);
    order_.clear();
    order_.push_back(relay);
    for (int peer : local_) if (peer != relay && peer != root_) order_.push_back(peer);
    for (std::size_t i = 1; i < order_.size(); ++i) link(order_[i & (i - 1)], order_[i]);
    assert((slot.parent < 0) == (rank_ == root_));
  }

  template<class Check>
  void dispatch(std::size_t index, MPI_Comm comm, Check& check) noexcept {
    auto& slot = at(index);
    const auto offset = index * segment_bytes_;
    const int size = static_cast<int>(std::min(segment_bytes_, bytes_ - offset));
    for (std::size_t i = 0; i < slot.children.size(); ++i)
      check(MPI_Isend(payload_ + offset, size, MPI_BYTE, slot.children[i],
                      tag(index), comm, &slot.sends[i]), comm);
    slot.forwarded = true;
  }

  std::byte* payload_;
  std::size_t bytes_, segment_bytes_, count_;
  int root_, rank_;
  std::vector<Slot> slots_;
  std::vector<int> local_, previous_, next_, order_;
  std::size_t head_ = 0, active_ = 0;
};

} // namespace vecops::comm
