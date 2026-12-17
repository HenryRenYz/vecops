// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once

#include "vecops/memory/Placement.h"
#include "Wire.h"
#include "vecops/memory/LinuxBackend.h"

#include <algorithm>
#include <bit>
#include <functional>
#include <sys/mman.h>
#include <unistd.h>
#include <utility>

namespace vecops::comm {
namespace [[gnu::visibility("hidden")]] shm {

namespace mm=vecops::memory::model;
struct MemoryFailure : std::runtime_error {
  explicit MemoryFailure(const mm::Error& error)
    : std::runtime_error(error.code+": "+error.message), code(error.code) {}
  std::string code;
  bool capacity_exhausted() const { return mm::placement_capacity_rejected({code,{}}); }
};
template<class T>T take(mm::Result<T> result) {
  if(!result)throw MemoryFailure(std::get<mm::Error>(result.state));
  return std::move(result).value();
}

struct PayloadManifest {
  std::string name;
  ~PayloadManifest() { if (!name.empty()) shm_unlink(name.c_str()); }
};
struct Root {
  std::shared_ptr<mm::Allocation> allocation;
  mm::BackingRange backing;
  std::shared_ptr<PayloadManifest> manifest;
  void withdraw_export() noexcept {
    manifest.reset();
    for (const auto& slice : backing)
      (void)slice.backing->withdraw_export();
  }
};
struct PayloadStore {
  std::shared_ptr<mm::MemoryRuntime> runtime;
  mm::ResourceView view;
  std::vector<std::string> payload_pools;
  size_t page=0;
  size_t base_page=0;
  mm::LinuxPageStore pages;
  PayloadStore(std::shared_ptr<mm::MemoryRuntime> value,const std::string& id,
               const std::vector<std::string>& payload_fallbacks={})
    :runtime(std::move(value)),payload_pools{id} {
    if(!runtime || id.empty())throw std::invalid_argument("communication requires a MemoryRuntime and preferred payload pool");
    view=take(runtime->view(take(runtime->current_scope())));
    const auto capability=take(runtime->mapping_capabilities(view,payload_pools));
    if(!capability.shareable || !capability.remappable || !capability.partial_backing_map)
      throw std::invalid_argument("communication requires shareable remappable partial page mappings");
    page=capability.page_bytes;
    base_page=static_cast<size_t>(sysconf(_SC_PAGESIZE));
    if(!page || page%base_page)
      throw std::invalid_argument("invalid communication backend page geometry");
    for(const auto& fallback:payload_fallbacks) {
      if(std::find(view.allocatable_pools.begin(),view.allocatable_pools.end(),fallback)==view.allocatable_pools.end() ||
         std::find(payload_pools.begin(),payload_pools.end(),fallback)!=payload_pools.end())
        throw std::invalid_argument("invalid host-local transfer fallback pool");
      const std::vector<std::string> pair{id,fallback};
      const auto combined=take(runtime->mapping_capabilities(view,pair));
      if(!combined.shareable || !combined.remappable || !combined.partial_backing_map || combined.page_bytes!=page)
        throw std::invalid_argument("host-local transfer fallback changes the payload mapping contract");
      payload_pools.push_back(fallback);
    }
  }
  Root allocate(size_t bytes,PayloadWire& wire,size_t mapping_stride=0,
                const std::optional<std::string>& preferred={},bool exact_pool=false) {
    if(!preferred)return allocate_ordered(payload_pools,bytes,wire,mapping_stride);
    const auto candidates=take(mm::order_placement_pools(payload_pools,{},preferred,!exact_pool));
    return allocate_ordered(candidates,bytes,wire,mapping_stride);
  }
private:
  Root allocate_ordered(std::span<const std::string> candidates, size_t bytes,
                        PayloadWire& wire, size_t mapping_stride);
public:
  Root publish(mm::BackingRange range, size_t bytes, PayloadWire& wire) const;
  mm::BackingRange import(const PayloadWire& wire);
private:
  PayloadWire describe_slice(const mm::SharedBacking& backing,size_t offset,size_t bytes) const {
    const auto& info=backing.info();
    if(!bytes || bytes%page || offset%page || info.page_bytes!=page ||
       offset>info.mapped_bytes || bytes>info.mapped_bytes-offset ||
       info.segments.size()!=1 || info.segments.front().offset_bytes!=0 ||
       info.segments.front().size_bytes!=info.mapped_bytes)
      throw std::invalid_argument("invalid communication backing range");
    const auto handle=std::any_cast<mm::LinuxBackingHandle>(take(backing.export_handle()));
    PayloadWire next;next.bytes=bytes;next.page=page;next.offset=add(handle.backing_offset_bytes,offset);
    if(info.actual_page_sizes_bytes.size()==1)next.physical_page=info.actual_page_sizes_bytes.front();
    wire_text(next.name,sizeof(next.name),handle.name);
    wire_text(next.identity,sizeof(next.identity),handle.physical_identity);
    wire_text(next.pool,sizeof(next.pool),info.segments.front().pool);
    wire_text(next.address_space,sizeof(next.address_space),handle.allocation.address_space);
    return next;
  }
  std::shared_ptr<mm::SharedBacking> import_slice(const PayloadWire& wire) {
    if(!wire.bytes || wire.parts || !wire.page || wire.bytes%wire.page || wire.page!=page)
      throw std::invalid_argument("invalid communication payload geometry");
    const auto name=wire_text(wire.name,sizeof(wire.name));
    const auto identity=wire_text(wire.identity,sizeof(wire.identity));
    const auto source_pool=wire_text(wire.pool,sizeof(wire.pool));
    const auto address_space=wire_text(wire.address_space,sizeof(wire.address_space));
    if(std::find(view.accessible_pools.begin(),view.accessible_pools.end(),source_pool)==view.accessible_pools.end())
      throw std::invalid_argument("communication payload pool is outside the runtime memory grant");
    mm::AllocationInfo allocation{name,address_space,wire.bytes,wire.bytes,wire.page,{},
      {{0,wire.bytes,source_pool}},true,true,1,mm::BackingMode::shareable_remappable};
    auto backing=take(pages.import_backing({name,identity,std::move(allocation),wire.offset}));
    if(backing->info().actual_page_sizes_bytes!=std::vector<uint64_t>{wire.physical_page})
      throw std::invalid_argument("communication payload physical page mismatch");
    return backing;
  }
};
struct PayloadWindow {
  std::unique_ptr<mm::VirtualReservation> reservation;
  std::vector<std::shared_ptr<mm::ImportedMemory>> imports;
  char* address=nullptr;
  size_t bytes=0;
  void reserve(PayloadStore& store,size_t total,size_t alignment=0) {
    reservation=take(store.pages.reserve(total,store.page,alignment));
    address=static_cast<char*>(take(mm::LinuxPageStore::address(*reservation)));bytes=total;
  }
  void map(PayloadStore& store,size_t offset,size_t count,const mm::BackingRange& backing,
           size_t physical_offset,bool write) {
    const std::vector<mm::AccessMode> access=write?std::vector{mm::AccessMode::read,mm::AccessMode::write}
                                                  :std::vector{mm::AccessMode::read};
    size_t logical=0, remaining=count;
    for (const auto& slice : backing) {
      const auto end=add(logical,slice.size_bytes);
      if (physical_offset<end && remaining) {
        const auto within=physical_offset-logical;
        const auto amount=std::min(remaining,end-physical_offset);
        auto mapping=take(store.pages.map(*reservation,slice.backing,
            {add(slice.offset_bytes,within),offset,amount},access));
        imports.push_back(take(store.runtime->import_mapping(store.view,std::move(mapping),"comm-page-alias")));
        remaining-=amount;
        offset=add(offset,amount);
        physical_offset=add(physical_offset,amount);
      }
      logical=end;
    }
    if (remaining) throw std::invalid_argument("communication mapping exceeds backing range");
  }
};
// Separate from communicator epochs so graphs can be destroyed in any order.
struct WorkspaceStop {
  uint64_t* word=nullptr;
  size_t bytes=0;
  WorkspaceStop()=default;
  WorkspaceStop(const WorkspaceStop&)=delete;
  WorkspaceStop(WorkspaceStop&& other)noexcept:
      word(std::exchange(other.word,nullptr)),bytes(other.bytes){}
  ~WorkspaceStop(){if(word)munmap(word,bytes);}
  void map(int fd,size_t page) {
    auto* address=mmap(nullptr,page,PROT_READ|PROT_WRITE,MAP_SHARED,fd,0);
    system_check(address!=MAP_FAILED,"vecops graph workspace stop mapping");
    word=static_cast<uint64_t*>(address);bytes=page;
  }
};
struct Mapping {
  int fd=-1;
  Header header{};
  char* data=nullptr;
  size_t mapped=0;
  uint64_t payload_generation=0;
  bool split_payload=false;
  std::unique_ptr<PayloadWindow> window;
  Mapping()=default;
  Mapping(const Mapping&)=delete;
  Mapping& operator=(const Mapping&)=delete;
  Mapping(Mapping&& other)noexcept {
    std::swap(fd,other.fd);std::swap(header,other.header);std::swap(data,other.data);
    std::swap(mapped,other.mapped);std::swap(payload_generation,other.payload_generation);
    std::swap(split_payload,other.split_payload);window=std::move(other.window);
  }
  ~Mapping() {
    window.reset();
    if(header.base)munmap(header.base,header_bytes);
    if(fd>=0)::close(fd);
  }
  void map_data(PayloadStore& store,size_t capacity,size_t segments) {
    const auto total=mul(capacity,segments);
    const auto generation=load(&header.publication().payload_generation);
    if(mapped==total && payload_generation==generation)return;
    if(!total) {
      window.reset();data=nullptr;mapped=0;payload_generation=generation;split_payload=false;
      return;
    }
    size_t alignment=0;
    for(size_t index=0;index<segments;++index)
      alignment=std::max(alignment,static_cast<size_t>(payloads(header)[index].physical_page));
    auto next=std::make_unique<PayloadWindow>();next->reserve(store,total,alignment);
    bool split=false;
    for(size_t index=0;index<segments;++index) {
      const auto& wire=payloads(header)[index];
      split |= wire.parts!=0;
      if(!wire.bytes)continue; // absent relay segments consume no physical backing
      if(wire.bytes>capacity || (!index && wire.bytes!=capacity))
        throw std::invalid_argument("communication payload capacity mismatch");
      next->map(store,mul(index,capacity),wire.bytes,store.import(wire),0,true);
    }
    data=next->address;mapped=total;payload_generation=generation;split_payload=split;window=std::move(next);
  }
};

void retain_unproven(std::vector<Root> roots,std::shared_ptr<mm::MemoryRuntime> runtime);
void retire_backing(std::vector<Root> roots,std::shared_ptr<mm::MemoryRuntime> runtime,
                    std::function<bool()> peers_stopped,std::chrono::milliseconds timeout);
void poll_retired_backings();

} // namespace shm
} // namespace vecops::comm
