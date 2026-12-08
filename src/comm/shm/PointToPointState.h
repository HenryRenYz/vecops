// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once

#include "Mapping.h"
#include "vecops/comm/Communication.h"

#include <list>
#include <map>
#include <tuple>

namespace vecops::comm {
namespace [[gnu::visibility("hidden")]] shm {

struct PointToPointState {
  Mailbox mailbox;
  struct Slot {
    char* address;
    size_t capacity;
  };
  struct Source {
    std::unique_ptr<PayloadWindow> window;
    std::vector<Slot> slots;
  };
  Root eager_root;
  std::vector<Source> eager_sources;
  struct Overflow {
    Root root;
    std::string acknowledgment;
  };
  std::list<Overflow> dynamic_message_roots;
  std::optional<size_t> max_message_payload;
  std::map<std::tuple<bool,int,int>,uint64_t> message_sequences;
  struct PairedMessage;
  struct PendingMessage {
    int peer, tag;
    uint64_t sequence, type;
    size_t bytes;
    const void* source;
    void* destination;
    bool sending;
    PairedMessage* paired=nullptr;
    std::shared_ptr<const detail::CpuAffineCopy> copy;
    bool complete=false;
    std::exception_ptr error;
  };
  std::list<std::shared_ptr<PendingMessage>> pending;
  size_t messages_pending=0;
  struct PairedMessage {
    Root root;
    std::unique_ptr<PayloadWindow> window;
    std::unique_ptr<PayloadWindow> read_window;
    char* address=nullptr;
    size_t bytes=0;
    uint64_t type=0;
    uint64_t sent=0, received=0;
    bool busy=false;
    enum class Lease { idle, writing, published, posted, waiting, reading };
    Lease lease=Lease::idle;
  };
  std::vector<PointToPointEdge> paired_edges;
  std::map<std::tuple<int,int,int>,PairedMessage> paired_messages;
  bool paired_graph_payloads=false;
  uint64_t paired_generation=0;
};

} // namespace shm
} // namespace vecops::comm
