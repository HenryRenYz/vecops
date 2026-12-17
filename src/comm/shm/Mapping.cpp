// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#include "Mapping.h"

#include <condition_variable>
#include <list>
#include <mutex>
#include <fcntl.h>
#include <sys/random.h>
#include <sys/stat.h>

namespace vecops::comm {
namespace [[gnu::visibility("hidden")]] shm {


namespace {
constexpr size_t max_payload_parts=4096;
struct ManifestFile {
  int fd;
  ~ManifestFile() { if (fd>=0) close(fd); }
};
template<class Transfer>
void transfer_manifest(size_t bytes, Transfer&& transfer) {
  for (size_t done=0;done<bytes;) {
    const auto count=transfer(done,bytes-done);
    if (count<0 && errno==EINTR) continue;
    if (count<=0) throw std::runtime_error("incomplete communication backing manifest");
    done+=static_cast<size_t>(count);
  }
}
} // namespace

Root PayloadStore::publish(mm::BackingRange range,size_t bytes,PayloadWire& wire) const {
  if (!bytes || range.empty() || range.size()>max_payload_parts)
    throw std::invalid_argument("invalid communication backing count");
  std::vector<PayloadWire> parts;
  parts.reserve(range.size());
  size_t covered=0,alignment=0;
  for (const auto& slice : range) {
    if(!slice.backing) throw std::invalid_argument("missing communication backing");
    auto part=describe_slice(*slice.backing,slice.offset_bytes,slice.size_bytes);
    alignment=std::max(alignment,static_cast<size_t>(part.physical_page));
    covered=add(covered,part.bytes);
    parts.push_back(part);
  }
  if (covered!=bytes)
    throw std::invalid_argument("communication backing does not cover the logical range");
  if (parts.size()==1) {
    wire=parts.front();
    return {{},std::move(range),{}};
  }
  uint64_t random=0;
  system_check(getrandom(&random,sizeof(random),0)==sizeof(random),"vecops backing manifest random");
  const auto name="/vecops-payload-"+std::to_string(getuid())+"-"+std::to_string(random);
  auto manifest=std::make_shared<PayloadManifest>();
  ManifestFile file{shm_open(name.c_str(),O_CREAT|O_EXCL|O_RDWR|O_CLOEXEC,0600)};
  system_check(file.fd>=0,"vecops backing manifest creation");
  manifest->name=name;
  const auto* data=reinterpret_cast<const char*>(parts.data());
  transfer_manifest(parts.size()*sizeof(PayloadWire),[&](size_t done,size_t remaining) {
    return pwrite(file.fd,data+done,remaining,done);
  });
  wire={};
  wire.bytes=bytes;
  wire.page=page;
  wire.physical_page=alignment;
  wire.parts=parts.size();
  wire_text(wire.name,sizeof(wire.name),name);
  return {{},std::move(range),std::move(manifest)};
}

mm::BackingRange PayloadStore::import(const PayloadWire& wire) {
  if (!wire.parts) return {{import_slice(wire),0,wire.bytes}};
  if (wire.parts<2 || wire.parts>max_payload_parts || wire.page!=page || !wire.bytes)
    throw std::invalid_argument("invalid communication backing manifest geometry");
  auto name=wire_text(wire.name,sizeof(wire.name));
  ManifestFile file{shm_open(name.c_str(),O_RDONLY|O_CLOEXEC,0)};
  system_check(file.fd>=0,"vecops backing manifest import");
  std::vector<PayloadWire> parts(wire.parts);
  auto* data=reinterpret_cast<char*>(parts.data());
  const auto bytes=parts.size()*sizeof(PayloadWire);
  struct stat info{};
  system_check(fstat(file.fd,&info)==0,"vecops backing manifest stat");
  if (info.st_uid!=getuid() || info.st_size!=static_cast<off_t>(bytes))
    throw std::invalid_argument("invalid communication backing manifest owner or length");
  transfer_manifest(bytes,[&](size_t done,size_t remaining) {
    return pread(file.fd,data+done,remaining,done);
  });
  mm::BackingRange range;
  range.reserve(parts.size());
  size_t covered=0;
  for (const auto& part : parts) {
    covered=add(covered,part.bytes);
    if (covered>wire.bytes || part.physical_page>wire.physical_page)
      throw std::invalid_argument("communication backing manifest exceeds its declared geometry");
    range.push_back({import_slice(part),0,part.bytes});
  }
  if (covered!=wire.bytes)
    throw std::invalid_argument("communication backing manifest is incomplete");
  return range;
}

Root PayloadStore::allocate_ordered(std::span<const std::string> candidates,size_t bytes,
                                    PayloadWire& wire,size_t mapping_stride) {
  mm::AllocateRequest request{bytes,candidates.front(),true,true,
                             std::vector<std::string>(candidates.begin(),candidates.end())};
  request.base_alignment_bytes=mapping_stride ? size_t{1}<<std::countr_zero(mapping_stride) : 0;
  auto allocation=std::make_shared<mm::Allocation>(take(runtime->allocate_range(
      view,request,mm::BackingMode::shareable_remappable,page)));
  auto root=publish(take(allocation->export_range()),bytes,wire);
  root.allocation=std::move(allocation);
  return root;
}

// Failure cannot certify remote quiescence. End publication while preserving
// existing aliases and local backing until kernel-owned lifetime ends.
void retain_unproven(std::vector<Root> roots,std::shared_ptr<mm::MemoryRuntime> runtime) {
  for (auto& root : roots)
    root.withdraw_export();
  struct Retained {std::vector<Root> roots;std::shared_ptr<mm::MemoryRuntime> runtime;};
  static auto* mutex=new std::mutex;
  static auto* records=new std::vector<Retained>;
  std::lock_guard lock(*mutex);records->push_back({std::move(roots),std::move(runtime)});
}

namespace {
struct Retirement {
  std::vector<Root> roots;
  std::shared_ptr<mm::MemoryRuntime> runtime;
  std::function<bool()> peers_stopped;
  std::chrono::steady_clock::time_point deadline;
};

struct Retirements {
  std::mutex mutex;
  std::condition_variable changed;
  std::list<Retirement> pending;

  void poll() {
    const auto now=std::chrono::steady_clock::now();
    for (auto it=pending.begin(); it!=pending.end();) {
      if (it->peers_stopped()) {
        it=pending.erase(it);
      } else if (now>=it->deadline) {
        retain_unproven(std::move(it->roots),std::move(it->runtime));
        it=pending.erase(it);
      } else {
        ++it;
      }
    }
  }
};

Retirements& retirements() {
  static auto* queue=[] {
    auto state=std::make_unique<Retirements>();
    std::thread([queue=state.get()] {
      std::unique_lock lock(queue->mutex);
      for (;;) {
        queue->changed.wait(lock,[&] { return !queue->pending.empty(); });
        queue->poll();
        if (!queue->pending.empty())
          queue->changed.wait_for(lock,std::chrono::milliseconds(1));
      }
    }).detach();
    return state.release();
  }();
  return *queue;
}
} // namespace

void retire_backing(std::vector<Root> roots,std::shared_ptr<mm::MemoryRuntime> runtime,
                    std::function<bool()> peers_stopped,std::chrono::milliseconds timeout) {
  if (roots.empty() || peers_stopped())return;
  try {
    auto& queue=retirements();
    {
      std::lock_guard lock(queue.mutex);
      // Allocate the queue entry before relinquishing the backing owners.
      queue.pending.emplace_back();
      queue.pending.back()={std::move(roots),runtime,std::move(peers_stopped),
                            std::chrono::steady_clock::now()+timeout};
    }
    queue.changed.notify_one();
  } catch (...) {
    retain_unproven(std::move(roots),std::move(runtime));
  }
}

void poll_retired_backings() {
  auto& queue=retirements();
  std::lock_guard lock(queue.mutex);
  queue.poll();
}

} // namespace shm
} // namespace vecops::comm
