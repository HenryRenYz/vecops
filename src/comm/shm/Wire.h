// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once

#include "vecops/runtime/detail/Barrier.h"

#include <chrono>
#include <cstring>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>

namespace vecops::comm {
namespace [[gnu::visibility("hidden")]] shm {

namespace barriers=vecops::runtime::detail::barrier;

inline constexpr size_t max_ranks = 256;
inline constexpr size_t max_plans = 1024;
/** Shared control window. Same-writer epochs fit in one cache line.
 * Independently accessed termination, descriptors and relay stages own slots.
 */
struct Header {
  char* base = nullptr;
  size_t stride = 0;

  struct Epochs { uint64_t arrived, done; };
  struct Termination { uint64_t aborted, stopped, close_failed; };
  struct Publication {
    uint64_t capacity, payload_generation, descriptor, logical_site;
    uint64_t workspace_generation, workspace_site;
  };
  struct PointToPoint { uint64_t overflow_pending; };
  static constexpr size_t slot_count = 4;

  Epochs& epochs() const { return *reinterpret_cast<Epochs*>(base); }
  Termination& termination() const { return *reinterpret_cast<Termination*>(base + stride); }
  Publication& publication() const { return *reinterpret_cast<Publication*>(base + 2 * stride); }
  PointToPoint& point_to_point() const { return *reinterpret_cast<PointToPoint*>(base + 3 * stride); }
};
struct Descriptor {
  uint64_t operation = 0, root = 0, element_type = 0, route = 0, push_waves = 0;
  uint64_t sends[max_ranks]{}, receives[max_ranks]{};
};
inline void validate_descriptor(const Descriptor& local,const Descriptor& remote,int rank,int peer) {
  if(remote.operation!=local.operation || remote.root!=local.root ||
     remote.element_type!=local.element_type || remote.route!=local.route ||
     remote.sends[rank]!=local.receives[peer] || local.sends[peer]!=remote.receives[rank])
    throw std::runtime_error("vecops collective sequence/count mismatch");
}
// Immutable per-plan descriptors occupy a sparse DDR control mapping. Only
// initialized records fault pages. Payload retains 4/16/64 KiB alignment.
inline constexpr size_t descriptor_offset = 65536;
inline constexpr size_t header_bytes = 8 << 20;
static_assert(descriptor_offset+max_plans*sizeof(Descriptor)<=header_bytes);
inline Descriptor* descriptor(Header header,size_t index) {
  if(index>=max_plans)throw std::runtime_error("invalid remote communication descriptor");
  return reinterpret_cast<Descriptor*>(header.base+descriptor_offset)+index;
}
inline uint64_t load(const uint64_t* p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
inline void store(uint64_t* p, uint64_t v) { __atomic_store_n(p, v, __ATOMIC_RELEASE); }
inline void hint() { barriers::detail::pause(); }
// A failed operation and a completed shutdown are independent facts. During
// close every peer must still drop aliases and publish stopped, even if abort
// has already poisoned data operations. Never substitute abort for that proof.
inline void wait_stopped(const uint64_t* token,const std::chrono::steady_clock::time_point& deadline,
                         const uint64_t* failed=nullptr) {
  size_t spin=0;
  while(!load(token)) {
    if(failed && load(failed))
      throw std::runtime_error("vecops comm peer failed to close");
    hint();
    if((++spin&1023)==0) {
      if(std::chrono::steady_clock::now()>deadline)
        throw std::runtime_error("vecops comm stopped handshake timeout");
      if((spin&65535)==0)std::this_thread::yield();
    }
  }
}
inline size_t add(size_t a, size_t b) {
  if (b > SIZE_MAX-a) throw std::overflow_error("vecops comm byte count overflow");
  return a+b;
}
inline size_t mul(size_t a, size_t b) {
  if (a && b > SIZE_MAX/a) throw std::overflow_error("vecops comm byte count overflow");
  return a*b;
}
inline void system_check(bool ok, const char* operation) {
  if (!ok) throw std::system_error(errno, std::generic_category(), operation);
}
// Payload metadata is in a separate part of the existing control mapping.
// No root descriptor is interpreted on an unchanged hot replay generation.
struct PayloadWire {
  uint64_t bytes=0,page=0,offset=0,physical_page=0,parts=0;
  char name[128]{},identity[256]{},pool[512]{},address_space[256]{};
};
inline constexpr size_t payload_offset=7<<20;
inline constexpr size_t rendezvous_offset=5<<20;
static_assert(descriptor_offset+max_plans*sizeof(Descriptor)<=rendezvous_offset);
static_assert(payload_offset+sizeof(PayloadWire)*(max_ranks+1)<=header_bytes);
inline PayloadWire* payloads(Header header) {
  return reinterpret_cast<PayloadWire*>(header.base+payload_offset);
}
inline void wire_text(char* out,size_t capacity,const std::string& text) {
  if(text.size()>=capacity)throw std::invalid_argument("communication export metadata exceeds control wire limit");
  std::memcpy(out,text.c_str(),text.size()+1);
}
inline std::string wire_text(const char* text,size_t capacity) {
  const auto* end=static_cast<const char*>(std::memchr(text,0,capacity));
  if(!end)throw std::invalid_argument("unterminated communication export metadata");
  return {text,end};
}

} // namespace shm
} // namespace vecops::comm
