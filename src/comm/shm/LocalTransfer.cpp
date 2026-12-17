// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#include "vecops/comm/LocalTransfer.h"
#include "vecops/comm/TransferPlan.h"
#include "vecops/memory/Calibration.h"
#include "vecops/memory/details/PhysicalRange.h"
#include "Group.h"

#include <algorithm>
#include <bitset>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <map>
#include <set>
#include <sstream>
#include <tuple>
#include <vector>

namespace vecops::comm {
namespace {

using collective::CopyEngine;

struct WireEdge {
  int source, destination;
  size_t bytes;
  size_t publication, ack_offset;
  uint64_t* ack=nullptr;
};

struct RootLayout {
  struct PayloadRegion {
    size_t offset=0,bytes=0;
    std::bitset<shm::max_ranks> readers;
  };
  size_t control_bytes=0,total=0;
  std::string pool;
  std::bitset<shm::max_ranks> control_readers;
  std::map<int,PayloadRegion> by_writer;
};

struct DmaCopy {
  std::shared_ptr<collective::SdmaProgress::Batch> batch;
  std::shared_ptr<collective::SdmaProgress> channel;
  collective::DmaRegion region{};
  uint64_t generation = 0;
  uint64_t fallback_generation = 0;
};

size_t rounded(size_t bytes,size_t stride) {
  return shm::mul(shm::add(bytes,stride-1) / stride, stride);
}

} // namespace

struct LocalTransferSchedule::ProducerBindings::State {
  const LocalTransferSchedule* schedule;
  Root owner;
  std::vector<std::unique_ptr<PayloadWindow>> readers;
  struct Place { char* address=nullptr; std::string pool; bool split=false; };
  std::vector<Place> sources;
  std::vector<bool> direct;
};

LocalTransferSchedule::ProducerBindings::ProducerBindings(std::unique_ptr<State> state)
  :state_(std::move(state)) {}
LocalTransferSchedule::ProducerBindings::~ProducerBindings() = default;

struct LocalTransferSchedule::State {
  std::shared_ptr<Communicator> group;
  Root root;
  std::vector<std::unique_ptr<PayloadWindow>> imports;
  std::vector<std::string> backing_pools;
  std::vector<bool> split_payloads;
  std::vector<WireEdge> edges;
  struct PublicationSlot {
    int writer, backing_owner;
    size_t bytes, ready_offset, data_offset;
    uint64_t* ready=nullptr;
    char* data=nullptr;
    std::vector<uint64_t*> acks;
    uint64_t readers_retired=0;
    uint64_t holder=0;
    size_t next_held=SIZE_MAX;
  };
  std::vector<PublicationSlot> publications;
  std::vector<size_t> writing_publications,incoming_edges;
  std::vector<DmaCopy> dma;
  std::map<size_t,collective::CopyShape> copy_shapes;
  std::vector<collective::Job> jobs;
  std::mutex generations;
  const int rank;
  uint64_t version = 0;
  // Generations arrive in order. Keep their small live set in retained
  // storage so steady-state begin/retire need no node allocation.
  struct Generation {
    uint64_t id;
    std::shared_ptr<const ProducerBindings> producers;
    size_t first_held=SIZE_MAX;
    size_t next_retirement=0;
  };
  std::vector<Generation> active;
  bool closed = false;

  State(std::shared_ptr<Communicator> group, int rank,int size)
      : group(std::move(group)), imports(static_cast<size_t>(size)),
        backing_pools(static_cast<size_t>(size)),split_payloads(static_cast<size_t>(size)),rank(rank) {}

  ~State() {
    // Reuse and release require proof that every registered reader has
    // retired. Unknown readers keep the allocation charged.
    if (active.empty()) return;
    std::vector<Root> roots;
    if (!root.backing.empty()) roots.push_back(std::move(root));
    for (const auto& generation:active)
      if (generation.producers)
        roots.push_back(generation.producers->state_->owner);
    if (!roots.empty()) shm::retain_unproven(std::move(roots),group->state_->payload->runtime);
  }

  static auto lower_generation(auto& live,uint64_t generation) noexcept {
    return std::ranges::lower_bound(live,generation,{},&Generation::id);
  }
  static auto find_generation(auto& live,uint64_t generation) noexcept {
    const auto it=lower_generation(live,generation);
    return it!=live.end() && it->id==generation ? &*it : nullptr;
  }
  const ProducerBindings::State::Place* producer(size_t index,const Generation& generation) const noexcept {
    if (!generation.producers || !generation.producers->state_->direct[index]) return nullptr;
    return &generation.producers->state_->sources[edges[index].source];
  }
  char* data(size_t index,const Generation& generation) const noexcept {
    if (const auto* bound=producer(index,generation)) return bound->address;
    return publications[edges[index].publication].data;
  }
  bool readers_retired(PublicationSlot& slot,uint64_t generation) const noexcept {
    if (slot.readers_retired>=generation) return true;
    for (const auto ack:slot.acks)
      if (load(ack)<generation) return false;
    slot.readers_retired=generation;
    return true;
  }
  char* target(size_t index,Generation& generation,uint64_t published,bool hold) noexcept {
    const auto slot_index=edges[index].publication;
    auto& slot=publications[slot_index];
    if ((slot.holder && slot.holder!=generation.id) ||
        published!=generation.id-1 || !readers_retired(slot,published)) return nullptr;
    if (hold && !slot.holder) {
      // A local ingress reader can still use the target after peer ACKs.
      // Keep it held until this generation's caller retires it.
      slot.holder=generation.id;
      slot.next_held=generation.first_held;
      generation.first_held=slot_index;
    }
    return data(index,generation);
  }
  void release_targets(Generation& generation) noexcept {
    while (generation.first_held!=SIZE_MAX) {
      auto& slot=publications[generation.first_held];
      generation.first_held=slot.next_held;
      slot.next_held=SIZE_MAX;
      slot.holder=0;
    }
  }
};

LocalTransferSchedule::LocalTransferSchedule(std::unique_ptr<State> state)
    : state_(std::move(state)) {}
LocalTransferSchedule::~LocalTransferSchedule() = default;

uint32_t LocalTransferSchedule::CopyWave::active_lanes(uint32_t available) const noexcept {
  if (commands_.empty()) return available;
  const auto first=commands_.front().budget;
  auto candidate=std::ranges::lower_bound(first,available,{},&CopyLaneBudget::value_type::first);
  for (;candidate!=first.end() && candidate->first==available;++candidate) {
    if (std::all_of(std::next(commands_.begin()),commands_.end(),[&](const auto& command) {
          return std::ranges::binary_search(command.budget,*candidate);
        })) return candidate->second;
  }
  return available;
}

std::unique_lock<std::mutex> LocalTransferSchedule::lock_generation() {
  return std::unique_lock(state_->generations);
}

std::shared_ptr<LocalTransferSchedule> Communicator::prepare_local_transfers(
    const std::vector<LocalTransfer>& transfers) {
  std::lock_guard lock(state_->mutex);
  return prepare_local_transfers_locked(transfers,false);
}

RankLocalTransfers Communicator::prepare_rank_local_transfers(const std::vector<LocalTransfer>& incident) {
  auto& c=*state_;
  std::lock_guard lock(c.mutex);
  if (c.closed || c.sealed)
    throw std::runtime_error("cannot bind new local transfer ranges after seal or shutdown");

  std::ostringstream own;
  own << "rank-local-transfers/3\n";
  for (const auto& edge:incident)
    own << edge.source << ' ' << edge.destination << ' ' << edge.publication << ' ' << edge.bytes
        << ' ' << edge.backing_owner << ' ' << std::quoted(edge.backing_pool) << '\n';
  const auto reports=c.exchange(own.str());

  using Key=std::tuple<int,int,size_t>;
  struct Declaration {size_t bytes,slot; int backing_owner; std::string backing_pool; unsigned endpoints=0;};
  std::map<Key,Declaration> agreed;
  for (int rank=0; rank<c.size; ++rank) {
    std::istringstream row(reports.at(rank));
    std::string header;
    std::getline(row,header);
    if (header!="rank-local-transfers/3")
      throw std::invalid_argument("host-local transfer protocol mismatch");
    LocalTransfer edge{};
    while (row >> edge.source) {
      if (!(row >> edge.destination >> edge.publication >> edge.bytes >> edge.backing_owner >> std::quoted(edge.backing_pool)) ||
          edge.source<0 || edge.source>=c.size || edge.destination<0 || edge.destination>=c.size ||
          edge.source==edge.destination || !edge.bytes || (edge.source!=rank && edge.destination!=rank) ||
          edge.backing_owner<-1 || edge.backing_owner>=c.size)
        throw std::invalid_argument("invalid incident host-local transfer");
      const auto owner=edge.backing_owner==-1 ? edge.source : edge.backing_owner;
      const Key key{edge.source,edge.destination,edge.publication};
      auto& declaration=agreed.try_emplace(key,Declaration{edge.bytes,0,owner,edge.backing_pool}).first->second;
      const unsigned endpoint=edge.source==rank ? 1 : 2;
      if (declaration.bytes!=edge.bytes || declaration.backing_owner!=owner ||
          declaration.backing_pool!=edge.backing_pool || (declaration.endpoints&endpoint))
        throw std::invalid_argument("conflicting host-local transfer declarations");
      declaration.endpoints|=endpoint;
    }
    if (!row.eof()) throw std::invalid_argument("invalid host-local transfer declaration");
  }

  RankLocalTransfers result;
  std::vector<LocalTransfer> transfers;
  transfers.reserve(agreed.size());
  for (auto& [key,decl]:agreed) {
    if (decl.endpoints!=3) throw std::invalid_argument("missing host-local transfer endpoint");
    const auto [source,destination,publication]=key;
    decl.slot=transfers.size();
    transfers.push_back({source,destination,publication,decl.bytes,decl.backing_owner,decl.backing_pool});
  }
  result.slots.reserve(incident.size());
  for (const auto& edge:incident)
    result.slots.push_back(agreed.at({edge.source,edge.destination,edge.publication}).slot);
  if (!transfers.empty())result.schedule=prepare_local_transfers_locked(transfers,true);
  return result;
}

std::shared_ptr<LocalTransferSchedule> Communicator::prepare_local_transfers_locked(
    const std::vector<LocalTransfer>& transfers,bool agreed) {
  auto& c = *state_;
  if (c.closed || c.sealed)
    throw std::runtime_error("cannot bind new local transfer ranges after seal or shutdown");
  auto plan = std::make_unique<LocalTransferSchedule::State>(shared_from_this(),c.rank,c.size);
  const auto stride = c.control_stride;
  std::vector<RootLayout> roots(c.size);
  std::map<std::pair<int,size_t>,size_t> declarations;
  if (!agreed) {
    std::string signature="local-transfer/3/";
    for (const auto& t:transfers) {
      const auto owner=t.backing_owner==-1 ? t.source : t.backing_owner;
      signature+=std::to_string(t.source)+":"+std::to_string(t.destination)+":"+
          std::to_string(t.publication)+":"+std::to_string(t.bytes)+":"+std::to_string(owner)+":"+
          std::to_string(t.backing_pool.size())+":"+t.backing_pool+";";
    }
    const auto layouts=c.exchange(signature);
    if (!std::all_of(layouts.begin(),layouts.end(),[&](const auto& row) {return row==signature;}))
      throw std::runtime_error("host-local transfer layout disagreement");
  }
  for (const auto& t : transfers) {
    if (t.source < 0 || t.source >= c.size || t.destination < 0 || t.destination >= c.size ||
        t.source == t.destination || !t.bytes || t.backing_owner<-1 || t.backing_owner>=c.size)
      throw std::invalid_argument("invalid host-local transfer");
    const auto owner=t.backing_owner==-1 ? t.source : t.backing_owner;
    auto& control=roots[t.source];
    auto& root=roots[owner];
    if (!t.backing_pool.empty()) {
      if (!root.pool.empty() && root.pool!=t.backing_pool)
        throw std::invalid_argument("host-local arena bound to different pools");
      root.pool=t.backing_pool;
    }
    auto& data=root.by_writer[t.source];
    const auto [entry,inserted]=declarations.try_emplace({t.source,t.publication},plan->publications.size());
    const auto slot=entry->second;
    if (inserted) {
      plan->publications.push_back({t.source,owner,t.bytes,control.control_bytes,data.bytes});
      control.control_bytes=shm::add(control.control_bytes,stride);
      data.bytes=shm::add(data.bytes,rounded(t.bytes,stride));
      if (t.source==c.rank) plan->writing_publications.push_back(slot);
    }
    const auto& publication=plan->publications[slot];
    if (publication.bytes!=t.bytes || publication.backing_owner!=owner)
      throw std::invalid_argument("host-local publication changed size or backing owner");
    const auto ack=control.control_bytes;
    control.control_bytes=shm::add(control.control_bytes,stride);
    control.control_readers.set(t.destination);
    data.readers.set(t.destination);
    if (t.destination==c.rank) {
      plan->incoming_edges.push_back(plan->edges.size());
    }
    plan->edges.push_back({t.source,t.destination,t.bytes,slot,ack});
    if (t.source==c.rank || t.destination==c.rank) {
      if (t.bytes>INT64_MAX) throw std::invalid_argument("huge local transfer exceeds the layout ABI");
      plan->copy_shapes.try_emplace(t.bytes,Layout{{static_cast<int64_t>(t.bytes)},{1},1},c.options);
    }
  }

  const auto page=c.payload->page;
  for (auto& layout:roots) {
    layout.control_bytes=rounded(layout.control_bytes,page);
    layout.total=layout.control_bytes;
    for (auto& [writer,region]:layout.by_writer) {
      (void)writer;
      region.offset=layout.total;
      region.bytes=rounded(region.bytes,page);
      layout.total=shm::add(layout.total,region.bytes);
    }
  }
  for (auto& slot:plan->publications)
    slot.data_offset=shm::add(roots[slot.backing_owner].by_writer.at(slot.writer).offset,slot.data_offset);
  PayloadWire wire{};
  std::vector<char*> bases(c.size);
  std::string own;
  try {
    const auto& layout=roots[c.rank];
    if (layout.total) {
      const auto preferred=layout.pool.empty() ? std::nullopt : std::optional{layout.pool};
      plan->root=c.payload->allocate(layout.total,wire,0,preferred,preferred.has_value());
      auto* base=static_cast<char*>(shm::take(plan->root.allocation->data()));
      for (const auto& [writer,region]:layout.by_writer) {
        if (writer==c.rank) continue;
        const auto access=region.readers.test(c.rank) ? PROT_READ : PROT_NONE;
        shm::system_check(::mprotect(base+region.offset,region.bytes,access)==0,
                          "protect foreign-writer communication range");
      }
      bases[c.rank]=base;
      plan->backing_pools[c.rank]=shm::wire_text(wire.pool,sizeof(wire.pool));
      plan->split_payloads[c.rank]=wire.parts!=0;
    }
    own.assign(reinterpret_cast<const char*>(&wire),sizeof(wire));
  } catch (const std::exception& error) {own=error.what();}
  const auto descriptors=c.exchange(own);
  std::string error;
  try {
    struct Region {size_t offset,bytes; bool write;};
    std::vector<Region> required;
    for (int peer=0;peer<c.size;++peer) {
      if (descriptors[peer].size()!=sizeof(PayloadWire))
        throw std::runtime_error("host-local transfer backing allocation failed: "+descriptors[peer]);
      if (peer==c.rank) continue;
      required.clear();
      const auto& layout=roots[peer];
      if (layout.control_readers.test(c.rank)) required.push_back({0,layout.control_bytes,true});
      for (const auto& [writer,region]:layout.by_writer) {
        const bool write=writer==c.rank;
        if (!write && !region.readers.test(c.rank)) continue;
        if (!required.empty() && required.back().write==write &&
            required.back().offset+required.back().bytes==region.offset)
          required.back().bytes=shm::add(required.back().bytes,region.bytes);
        else required.push_back({region.offset,region.bytes,write});
      }
      if (required.empty()) continue;
      PayloadWire source;
      std::memcpy(&source,descriptors[peer].data(),sizeof(source));
      if (source.bytes!=layout.total) throw std::invalid_argument("host-local backing does not match its bound layout");
      if (!layout.pool.empty() && shm::wire_text(source.pool,sizeof(source.pool))!=layout.pool)
        throw std::invalid_argument("host-local backing does not match its bound pool");
      auto backing=c.payload->import(source);
      auto window=std::make_unique<PayloadWindow>();
      window->reserve(*c.payload,source.bytes);
      for (const auto& region:required)
        window->map(*c.payload,region.offset,region.bytes,backing,region.offset,region.write);
      bases[peer]=window->address;
      plan->backing_pools[peer]=shm::wire_text(source.pool,sizeof(source.pool));
      plan->split_payloads[peer]=source.parts!=0;
      plan->imports[peer]=std::move(window);
    }
    for (auto& edge:plan->edges) {
      if (edge.source!=c.rank && edge.destination!=c.rank) continue;
      auto& slot=plan->publications[edge.publication];
      auto* control=bases[slot.writer];
      slot.ready=reinterpret_cast<uint64_t*>(control+slot.ready_offset);
      slot.data=bases[slot.backing_owner]+slot.data_offset;
      edge.ack=reinterpret_cast<uint64_t*>(control+edge.ack_offset);
      if (slot.writer==c.rank) {
        store(edge.ack,0);
        slot.acks.push_back(edge.ack);
      }
    }
    for (const auto slot:plan->writing_publications) store(plan->publications[slot].ready,0);
    plan->dma.resize(transfers.size());
    if (c.transfers.dma)
      for (std::size_t index=0;index<plan->edges.size();++index)
        if (plan->edges[index].destination==c.rank)
          plan->dma[index].batch=c.transfers.dma->prepare();
  } catch (const std::exception& failure) {error=failure.what();}
  for (const auto& result:c.exchange(error))
    if (!result.empty()) throw std::runtime_error("host-local transfer setup failed: "+result);
  // Every incoming edge is mapped before the receipt above. A static schedule
  // only reuses these mappings, so its root needs no name during generations.
  plan->root.withdraw_export();
  auto ready=std::shared_ptr<LocalTransferSchedule>(new LocalTransferSchedule(std::move(plan)));
  c.local_transfers.push_back(ready);
  return ready;
}

std::vector<std::string> LocalTransferSchedule::producer_pools(
    const std::vector<size_t>& slots,std::span<const std::string> candidates) const {
  const auto& s=*state_;
  auto& c=*s.group->state_;
  std::lock_guard lock(c.mutex);
  const auto& view=c.payload->view;
  std::ostringstream encoded;
  for (const auto& pool:view.accessible_pools)
    encoded << std::quoted(pool) << ' ';
  const auto peers=c.exchange(encoded.str());
  std::bitset<shm::max_ranks> readers;
  for (const auto index:slots) {
    const auto& edge=s.edges.at(index);
    if (s.publications[edge.publication].backing_owner!=edge.source) return {};
    if (edge.source==s.rank) readers.set(edge.destination);
  }
  std::set<std::string> permitted(view.allocatable_pools.begin(),view.allocatable_pools.end());
  for (size_t rank=0;rank<peers.size();++rank) {
    if (!readers.test(rank)) continue;
    std::istringstream decoded(peers[rank]);
    std::set<std::string> accessible;
    for (std::string pool; decoded >> std::quoted(pool);) accessible.insert(std::move(pool));
    std::erase_if(permitted,[&](const auto& pool){return !accessible.contains(pool);});
  }
  std::vector<std::string> out;
  for (const auto& pool:candidates) {
    if (!permitted.contains(pool)) continue;
    auto mapping=c.payload->runtime->mapping_capabilities(view,std::vector<std::string>{pool});
    if (mapping && mapping.value().shareable && mapping.value().remappable &&
        mapping.value().partial_backing_map && mapping.value().page_bytes==c.payload->page)
      out.push_back(pool);
  }
  return out;
}

std::shared_ptr<const LocalTransferSchedule::ProducerBindings> LocalTransferSchedule::bind_producers(
    const std::vector<size_t>& slots,const memory::model::BackingRange& local,void* address,size_t bytes) {
  auto& s=*state_;
  auto& c=*s.group->state_;
  std::lock_guard lock(c.mutex);
  auto bound=std::make_unique<ProducerBindings::State>();
  bound->schedule=this;
  bound->readers.resize(c.size);
  bound->sources.resize(c.size);
  bound->direct.resize(s.edges.size());
  PayloadWire wire{};
  std::string own;
  try {
    if (local.empty() || !address ||
        reinterpret_cast<uintptr_t>(address)%c.payload->page)
      throw std::invalid_argument("graph producer must have a page-aligned owned source");
    bound->owner=c.payload->publish(local,bytes,wire);
    size_t logical_offset=0;
    for (const auto& slice : local) {
      const auto& info=slice.backing->info();
      const auto& pool=info.segments.front().pool;
      if (std::find(c.payload->view.allocatable_pools.begin(),c.payload->view.allocatable_pools.end(),pool)
            ==c.payload->view.allocatable_pools.end())
        throw std::invalid_argument("graph producer pool is outside its allocation grant");
      const auto location=shm::take(slice.backing->physical_location());
      const auto physical=shm::add(location.offset_bytes,slice.offset_bytes);
      const mm::ExternalMemoryView external{"graph-publication-source",
          {info.address_space,shm::add(reinterpret_cast<uintptr_t>(address),logical_offset)},
          slice.size_bytes,pool,slice.backing,false,{}};
      const auto binding=shm::take(mm::LinuxPageStore::describe_external(external,"graph-publication-source",0));
      uint64_t checked=0;
      for (const auto& span:binding.spans) {
        if (span.physical_identity!=location.identity || span.offset_bytes!=checked ||
            span.physical_offset_bytes!=shm::add(physical,checked) ||
            std::find(span.access.begin(),span.access.end(),mm::AccessMode::write)==span.access.end())
          throw std::invalid_argument("graph producer address does not name its writable shared backing");
        checked=shm::add(checked,span.size_bytes);
      }
      if (checked!=slice.size_bytes) throw std::invalid_argument("incomplete graph producer shared backing proof");
      logical_offset=shm::add(logical_offset,slice.size_bytes);
    }
    bound->sources[c.rank]={static_cast<char*>(address),shm::wire_text(wire.pool,sizeof(wire.pool)),wire.parts!=0};
    own.assign(reinterpret_cast<const char*>(&wire),sizeof(wire));
  } catch (const std::exception& error) {own=error.what();}
  const auto descriptors=c.exchange(own);
  std::string failure;
  try {
    std::vector<PayloadWire> wires(c.size);
    for (int peer=0;peer<c.size;++peer) {
      if (descriptors[peer].size()!=sizeof(PayloadWire))
        throw std::runtime_error("graph producer backing binding failed: "+descriptors[peer]);
      std::memcpy(&wires[peer],descriptors[peer].data(),sizeof(PayloadWire));
    }
    std::vector<std::optional<size_t>> publications(c.size);
    for (const auto index:slots) {
      const auto& edge=s.edges.at(index);
      auto& publication=publications[edge.source];
      const auto& source=wires[edge.source];
      if (s.publications[edge.publication].backing_owner!=edge.source)
        throw std::invalid_argument("receiver-owned publication cannot bind an external producer backing");
      if (source.bytes!=edge.bytes || (publication && *publication!=edge.publication) || bound->direct[index])
        throw std::invalid_argument("graph producer range does not describe one full publication");
      publication=edge.publication;
      bound->direct[index]=true;
    }
    if (!publications[c.rank])
      throw std::invalid_argument("graph producer has no planned host-local reader");
    for (size_t i=0;i<s.edges.size();++i) {
      const auto& edge=s.edges[i];
      if (publications[edge.source]==edge.publication && !bound->direct[i])
        throw std::invalid_argument("graph producer binding omits a reader of its publication");
    }

    // One writer range per publication, irrespective of how many peers read
    // it. Every participant checks the same backing offsets before importing.
    std::vector<mm::ResolvedMemorySpan> writers;
    std::vector<mm::BackingRange> backing_ranges(wires.size());
    for (size_t source=0;source<wires.size();++source) if (publications[source]) {
      auto& range=backing_ranges[source];
      range=c.payload->import(wires[source]);
      for (const auto& slice : range) {
        auto location=shm::take(slice.backing->physical_location());
        if (location.identity.empty()) throw std::invalid_argument("graph producer lacks a physical backing identity");
        const auto offset=shm::add(location.offset_bytes,slice.offset_bytes);
        shm::add(offset,slice.size_bytes);
        writers.push_back({0,slice.size_bytes,std::move(location.identity),offset,{mm::AccessMode::write},{}});
      }
    }
    std::sort(writers.begin(),writers.end(),[](const auto& a,const auto& b) {
      return std::tie(a.physical_identity,a.physical_offset_bytes)<
          std::tie(b.physical_identity,b.physical_offset_bytes);
    });
    for (size_t i=1;i<writers.size();++i) {
      const auto& a=writers[i-1];
      const auto& b=writers[i];
      if (a.physical_identity==b.physical_identity && mm::details::physical_intervals_overlap(
            a.physical_offset_bytes,shm::add(a.physical_offset_bytes,a.size_bytes),
            b.physical_offset_bytes,shm::add(b.physical_offset_bytes,b.size_bytes)))
        throw std::invalid_argument("graph producer writer ranges physically overlap");
    }

    for (const auto index:slots) {
      const auto& edge=s.edges[index];
      if (edge.destination!=c.rank || bound->readers[edge.source]) continue;
      const auto& source=wires[edge.source];
      auto window=std::make_unique<PayloadWindow>();
      window->reserve(*c.payload,source.bytes);
      window->map(*c.payload,0,source.bytes,backing_ranges[edge.source],0,false);
      bound->sources[edge.source]={window->address,shm::wire_text(source.pool,sizeof(source.pool)),source.parts!=0};
      bound->readers[edge.source]=std::move(window);
    }
  } catch (const std::exception& error) {failure=error.what();}
  for (const auto& peer:c.exchange(failure))
    if (!peer.empty()) throw std::runtime_error("host-local graph producer setup failed: "+peer);
  return std::shared_ptr<const ProducerBindings>(new ProducerBindings(std::move(bound)));
}

uint64_t LocalTransferSchedule::begin(std::shared_ptr<const ProducerBindings> producers) {
  auto& s=*state_;
  if (s.closed || s.version==UINT64_MAX)
    throw std::runtime_error("host-local transfer schedule is stopped or exhausted");
  if (producers && producers->state_->schedule!=this)
    throw std::invalid_argument("host-local producer bindings belong to another schedule");
  s.active.push_back({s.version+1,std::move(producers)});
  return ++s.version;
}

void* LocalTransferSchedule::receive_target(size_t index,uint64_t generation,bool hold) {
  auto& s=*state_;
  const auto& edge=s.edges.at(index);
  auto* current=State::find_generation(s.active,generation);
  if (!current || edge.source!=s.rank)
    throw std::invalid_argument("invalid host-local transfer publication target");
  const auto published=load(s.publications[edge.publication].ready);
  return s.target(index,*current,published,hold);
}

LocalTransferSchedule::Step LocalTransferSchedule::publish(size_t index,uint64_t generation,
    const void* source,CopyWave* wave) {
  auto& s=*state_;
  const auto& edge=s.edges.at(index);
  auto* current=State::find_generation(s.active,generation);
  if (!current || edge.source!=s.rank || !source)
    throw std::invalid_argument("invalid host-local transfer publication");
  auto* ready=s.publications[edge.publication].ready;
  const auto published=load(ready);
  if (published==generation) return Step::ready;
  auto* destination=s.target(index,*current,published,false);
  if (!destination) return Step::pending;
  if (destination!=source) {
    if (s.producer(index,*current))
      throw std::invalid_argument("graph publication input is not its certified producer range");
    if (!wave) return Step::pending;
    // Several outgoing edges share one publication. Write its backing once.
    if (std::none_of(wave->commands_.begin(),wave->commands_.end(),
                     [&](const auto& command) {return command.receipt==ready;}))
      wave->commands_.push_back({destination,source,edge.bytes,ready,generation});
    return Step::compute;
  }
  store(ready,generation);
  return Step::ready;
}

bool LocalTransferSchedule::materialize(size_t index,uint64_t generation,void* destination,CopyWave& wave) {
  auto& s=*state_;
  const auto& edge=s.edges.at(index);
  const auto* current=State::find_generation(s.active,generation);
  if (!current || edge.source!=s.rank || !destination)
    throw std::invalid_argument("invalid host-local ingress materialization");
  const auto& slot=s.publications[edge.publication];
  if (load(slot.ready)!=generation) return false;
  if (slot.holder!=generation)
    throw std::invalid_argument("host-local ingress materialization requires a held publication target");
  wave.commands_.push_back({destination,s.data(index,*current),edge.bytes,nullptr,generation,{},
                            !s.producer(index,*current)});
  return true;
}

LocalTransferSchedule::CopyLaneBudget LocalTransferSchedule::prepare_receive_lane_budget(
    size_t index,const std::string& target_pool) const {
  const auto& s=*state_;
  const auto& c=*s.group->state_;
  const auto& edge=s.edges.at(index);
  if (edge.destination!=s.rank || target_pool.empty() || c.options.threads<2) return {};
  const auto& payload=*c.payload;
  const auto* model=dynamic_cast<const mm::CalibratedCostModel*>(&payload.runtime->costs());
  if (!model) return {};
  const auto& view=payload.view;
  const std::string* executor=nullptr;
  for (const auto& agent:view.graph.agents) {
    if (std::ranges::find(agent.capabilities,"host_load_store")==agent.capabilities.end() ||
        std::ranges::find(view.executable_agents,agent.id)==view.executable_agents.end()) continue;
    if (executor) return {};
    executor=&agent.id;
  }
  if (!executor) return {};
  const auto endpoint=[&](const std::string& id)->std::optional<mm::TransferEndpoint> {
    const auto pool=std::ranges::find(view.graph.pools,id,&mm::MemoryPool::id);
    if (pool==view.graph.pools.end() || !pool->address_space) return {};
    return mm::TransferEndpoint{*pool->address_space,{{0,edge.bytes,id}}};
  };
  const auto source=endpoint(s.backing_pools[s.publications[edge.publication].backing_owner]);
  const auto target=endpoint(target_pool);
  if (!source || !target) return {};
  // Eager and resident Graph currently dispatch the same temporal ByteTransfer leaf.
  const auto samples=model->copy_core_samples(view,{*source,*target,"cpu_copy",*executor,edge.bytes,{}},
                                              "vecops-copy-bytes-temporal");
  CopyLaneBudget budget;
  for (auto baseline=samples.begin();baseline!=samples.end() && baseline->first<=c.options.threads;++baseline) {
    for (auto candidate=samples.begin();candidate!=baseline;++candidate)
      if (candidate->second>=baseline->second) budget.emplace_back(baseline->first,candidate->first);
  }
  return budget;
}

LocalTransferSchedule::Step LocalTransferSchedule::receive(size_t index,uint64_t generation,
    void* destination,LocalTransferMethod method,CopyWave* wave,const CopyLaneBudget* budget) {
  auto& s=*state_;
  auto& c=*s.group->state_;
  const auto& edge=s.edges.at(index);
  const auto* current=State::find_generation(s.active,generation);
  if (!current || edge.destination!=s.rank || !destination)
    throw std::invalid_argument("invalid host-local transfer receive");
  const auto& slot=s.publications[edge.publication];
  if (load(slot.ready)!=generation) return Step::pending;
  auto* ack=edge.ack;
  if (load(ack)==generation) throw std::logic_error("host-local transfer was consumed twice");
  const auto* bound=s.producer(index,*current);
  const auto* source=bound ? bound->address : slot.data;
  auto& dma=s.dma[index];
  if (wave && !dma.generation && dma.fallback_generation!=generation) {
    const auto record=[&](uint64_t Statistics::*field,uint64_t amount=1) {
      if (!CopyEngine::profile_phases()) return;
      std::lock_guard lock(c.mutex);
      c.stats.*field+=amount;
    };
    const auto admit_dma=[&]() -> uint64_t Statistics::* {
      if (method==LocalTransferMethod::cpu_copy ||
          (bound ? bound->split : s.split_payloads[slot.backing_owner]))
        return &Statistics::profile_sdma_cpu_choice;
      if (!dma.batch || !c.transfers.dma) return &Statistics::profile_sdma_no_channel;
      if (edge.bytes<c.transfers.sdma_min_bytes || edge.bytes>UINT32_MAX)
        return &Statistics::profile_sdma_size;
      const auto alignment=platform::isolation().line_bytes;
      const auto source_owner=bound ? edge.source : slot.backing_owner;
      const bool affinity=!c.options.sdma_cross_engine_only ||
          (c.transfers.dma_devices[source_owner]>=0 &&
            c.transfers.dma_devices[source_owner]!=c.transfers.dma->device());
      if (!affinity) return &Statistics::profile_sdma_affinity;
      if ((reinterpret_cast<uintptr_t>(source)|reinterpret_cast<uintptr_t>(destination)|
           edge.bytes)&(alignment-1)) return &Statistics::profile_sdma_alignment;
      const bool profiling=CopyEngine::profile_phases();
      const auto start=profiling ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
      const bool placed=c.transfers.dma_placement(source,edge.bytes,c.options,c.payload->base_page) &&
          c.transfers.dma_placement(destination,edge.bytes,c.options,c.payload->base_page);
      if (profiling) record(&Statistics::profile_sdma_probe_ns,
          std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-start).count());
      if (!placed) return &Statistics::profile_sdma_residency;
      dma.region={static_cast<char*>(destination),source,edge.bytes,{},{}};
      if (!c.transfers.dma->try_submit(dma.batch,std::span(&dma.region,1),
          std::chrono::steady_clock::now()+std::chrono::milliseconds(c.options.timeout_ms),s.group))
        return &Statistics::profile_sdma_busy;
      dma.generation=generation;
      dma.channel=c.transfers.dma;
      return &Statistics::profile_sdma_submitted;
    };
    record(admit_dma());
  }
  if (dma.generation) {
    if (dma.generation!=generation || !dma.batch->ready()) return Step::pending;
    std::unique_lock lock(c.mutex,std::defer_lock);
    if (wave) lock.lock();
    else if (!lock.try_lock()) return Step::pending;
    const auto status=dma.channel->finish(*dma.batch);
    dma.channel.reset();
    dma.generation=0;
    if (status==memory::model::details::DmaResult::unsafe) std::abort();
    if (status==memory::model::details::DmaResult::completed) {
      ++c.stats.sdma_batches;
      c.stats.sdma_bytes+=edge.bytes;
      c.stats.copy_bytes+=edge.bytes;
      store(ack,generation);
      return Step::ready;
    }
    dma.fallback_generation=generation;
    ++c.stats.sdma_fallbacks;
  }
  if (!wave) return Step::pending;
  // A direct producer can replace the schedule-owned source with another backing.
  const auto limits=!bound && budget ? std::span<const CopyLaneBudget::value_type>(*budget)
                                      : std::span<const CopyLaneBudget::value_type>{};
  wave->commands_.push_back({destination,source,edge.bytes,ack,generation,limits,!bound});
  dma.fallback_generation=0;
  return Step::compute;
}

bool LocalTransferSchedule::copy(const CopyWave& wave,std::span<const CopyRange> private_copies) {
  if (wave.commands_.empty()) return private_copies.empty();
  auto& s=*state_;
  auto& c=*s.group->state_;
  const bool fused=!private_copies.empty();
  const auto& isolation=platform::isolation();
  collective::Batch::DenseTail direct{private_copies,&c.options,0,isolation.inter_numa};
  uint64_t direct_bytes=0;
  const auto nested=[&] {
    return c.executor->in_parallel_region && c.executor->in_parallel_region(c.executor->context);
  };
  if (fused) {
    const auto available=c.options.threads;
    if (!c.executor || available<2) return false;
    for (const auto& range:private_copies) {
      if (!range.bytes || !range.destination || !range.source) return false;
      const auto tasks=direct.tasks(range.bytes);
      if (tasks>SIZE_MAX/range.bytes) return false;
      direct.count=shm::add(direct.count,tasks);
      direct_bytes=shm::add(direct_bytes,range.bytes);
    }
    if (direct.count<2 || direct.count>SIZE_MAX/available) return false;
    size_t shared_tasks=0;
    for (const auto& command:wave.commands_) {
      shared_tasks+=std::min(available-shared_tasks,s.copy_shapes.at(command.bytes).cpu_tasks);
      if (shared_tasks==available) break;
    }
    if (wave.active_lanes(shared_tasks)<2 || nested()) return false;
    const auto overlaps=[mask=isolation.inter_numa-1](
        const void* left,size_t left_bytes,const void* right,size_t right_bytes) {
      const auto a=reinterpret_cast<uintptr_t>(left), b=reinterpret_cast<uintptr_t>(right);
      if (left_bytes>UINTPTR_MAX-a || right_bytes>UINTPTR_MAX-b) return true;
      // Two different byte ranges in the same isolation unit still share
      // write traffic. Do not introduce that coupling when dispatching together.
      return (a&~mask)<=((b+right_bytes-1)&~mask) &&
          (b&~mask)<=((a+left_bytes-1)&~mask);
    };
    const auto conflicts=[&](const CopyRange& a,const auto& b) {
      return overlaps(a.destination,a.bytes,b.source,b.bytes) ||
          overlaps(a.source,a.bytes,b.destination,b.bytes) ||
          overlaps(a.destination,a.bytes,b.destination,b.bytes);
    };
    for (size_t i=0;i<private_copies.size();++i) {
      const auto& run=private_copies[i];
      if (overlaps(run.destination,run.bytes,run.source,run.bytes)) return false;
      for (const auto& other:private_copies.first(i))
        if (conflicts(run,other)) return false;
      for (const auto& command:wave.commands_)
        if (!command.schedule_backing || conflicts(run,command)) return false;
    }
  }
  s.jobs.clear();
  size_t tasks=0;
  for (const auto& command:wave.commands_) {
    const auto& shape=s.copy_shapes.at(command.bytes);
    s.jobs.push_back({&shape,static_cast<const char*>(command.source),
        static_cast<char*>(command.destination),false,shape.cpu_tasks});
    tasks=shm::add(tasks,shape.cpu_tasks);
  }
  const auto lanes=wave.active_lanes(std::min<size_t>(c.options.threads,tasks));
  const bool parallel=c.executor && lanes>1;
  const bool profiling=CopyEngine::profile_phases();
  const bool nested_profile=profiling && parallel && !fused && nested();
  std::vector<collective::Batch::WorkerTiming> workers;
  if (profiling) workers.resize(parallel ? lanes : 1);
  collective::Batch work{s.jobs,tasks,c.transfers.backend,isolation.line_bytes,workers};
  work.direct=direct;
  const auto body=fused ? (profiling ? collective::Batch::profiled_fused_work : collective::Batch::fused_work)
                       : (profiling ? collective::Batch::profiled_work : collective::Batch::work);
  const auto start=profiling ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  if (parallel) {
    char description[512]{};
    VecopsError error{sizeof(VecopsError),0,description,sizeof(description),0};
    if (c.executor->parallel_for(c.executor->context,lanes,&work,body,&error))
      throw std::runtime_error(std::string("host-local planned copy: ")+description);
  } else {
    body(&work,0,1);
  }
  const auto dispatched=profiling ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  std::lock_guard lock(c.mutex);
  c.stats.range_cpu_dispatches+=parallel;
  c.stats.range_cpu_direct_bytes+=direct_bytes;
  if (profiling) {
    auto first=dispatched,last=start;
    for (const auto& worker:workers) {
      if (!worker.tid) continue;
      first=std::min(first,worker.first);
      last=std::max(last,worker.last);
      c.stats.profile_range_worker_copy_ns+=worker.payload_ns;
      if (std::find(c.stats.compute_worker_tids.begin(),c.stats.compute_worker_tids.end(),worker.tid)
          ==c.stats.compute_worker_tids.end())
        c.stats.compute_worker_tids.push_back(worker.tid);
    }
    const auto dispatch=std::chrono::duration_cast<std::chrono::nanoseconds>(dispatched-start).count();
    const auto envelope=last>first ? std::chrono::duration_cast<std::chrono::nanoseconds>(last-first).count():0;
    c.stats.profile_range_dispatch_ns+=dispatch;
    c.stats.profile_range_payload_envelope_ns+=envelope;
    c.stats.profile_range_dispatch_gap_ns+=dispatch-envelope;
    c.stats.profile_range_requested_lanes+=parallel ? lanes : 1;
    c.stats.profile_range_nested+=nested_profile;
    c.stats.profile_range_cpu_ns+=std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now()-start).count();
  }
  return true;
}

void LocalTransferSchedule::commit(CopyWave& wave) noexcept {
  if (wave.commands_.empty()) return;
  auto& c=*state_->group->state_;
  {
    std::lock_guard lock(c.mutex);
    ++c.stats.range_cpu_waves;
    c.stats.range_cpu_jobs+=wave.commands_.size();
    for (const auto& command:wave.commands_) c.stats.copy_bytes+=command.bytes;
  }
  for (const auto& command:wave.commands_)
    if (command.receipt) store(command.receipt,command.generation);
  wave.commands_.clear();
}

const void* LocalTransferSchedule::borrow(size_t index,uint64_t generation) const {
  const auto& s=*state_;
  const auto& edge=s.edges.at(index);
  const auto* current=State::find_generation(s.active,generation);
  if (!current || edge.destination!=s.rank)
    throw std::invalid_argument("invalid host-local transfer borrow");
  return load(s.publications[edge.publication].ready)==generation ? s.data(index,*current) : nullptr;
}

void LocalTransferSchedule::acknowledge(size_t index,uint64_t generation,bool materialized) {
  auto& s=*state_;
  const auto& edge=s.edges.at(index);
  if (!State::find_generation(s.active,generation) || edge.destination!=s.rank ||
      load(s.publications[edge.publication].ready)!=generation)
    throw std::invalid_argument("invalid host-local transfer reader retirement");
  auto* ack=edge.ack;
  if (load(ack)==generation) return;
  if (materialized) {
    auto& c=*s.group->state_;
    std::lock_guard lock(c.mutex);
    c.stats.copy_bytes+=edge.bytes;
    ++c.stats.range_cpu_jobs;
  }
  store(ack,generation);
}

bool LocalTransferSchedule::retire(uint64_t generation) {
  auto& s=*state_;
  const auto current=State::lower_generation(s.active,generation);
  if (current==s.active.end() || current->id!=generation)
    throw std::invalid_argument("invalid host-local transfer retirement");
  while (current->next_retirement<s.writing_publications.size()) {
    if (!s.readers_retired(s.publications[s.writing_publications[current->next_retirement]],generation)) return false;
    ++current->next_retirement;
  }
  for (const auto edge:s.incoming_edges)
    if (s.dma[edge].generation==generation) throw std::logic_error("cannot retire in-flight host-local DMA");
  s.release_targets(*current);
  s.active.erase(current);
  return true;
}

bool LocalTransferSchedule::cancel_unpublished(uint64_t generation) {
  auto& s=*state_;
  if (generation!=s.version || s.active.empty() || s.active.back().id!=generation) return false;
  for (const auto slot:s.writing_publications)
    if (load(s.publications[slot].ready)>=generation) return false;
  for (const auto index:s.incoming_edges) {
    const auto& edge=s.edges[index];
    if (load(edge.ack)>=generation || s.dma[index].generation==generation)
      return false;
  }
  s.release_targets(s.active.back());
  s.active.pop_back();
  --s.version;
  return true;
}

void LocalTransferSchedule::check_running() const {
  const auto& s=*state_;
  for (const auto& peer:s.group->state_->peers)
    if (load(&peer.header.termination().aborted) || load(&peer.header.termination().stopped))
      throw std::runtime_error("host-local transfer communicator stopped");
}

void LocalTransferSchedule::stop_device_access(uint64_t generation) noexcept {
  auto& s=*state_;
  auto& c=*s.group->state_;
  std::lock_guard lock(c.mutex);
  for (auto& dma:s.dma) {
    if (dma.generation!=generation) continue;
    const auto status=dma.channel->finish(*dma.batch);
    if (status==memory::model::details::DmaResult::unsafe) std::abort();
    dma.channel.reset();
    dma.generation=0;
  }
}

void LocalTransferSchedule::close() {
  auto& s=*state_;
  // Communicator shutdown already holds the group lock, which receipt
  // accounting takes after the generation lock. Do not reverse that order.
  std::unique_lock lock(s.generations,std::try_to_lock);
  if (!lock.owns_lock()) throw std::runtime_error("cannot stop a busy host-local transfer");
  if (!s.active.empty()) throw std::runtime_error("cannot stop with an active host-local transfer");
  // Received mappings are inactive. The finite root lifetime can end after
  // an acknowledged epoch, even when a peer still holds its unused alias.
  s.imports.clear();
  s.root={};
  s.closed=true;
}

} // namespace vecops::comm
