// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#include "vecops/comm/LocalTransfer.h"
#include "vecops/comm/TransferPlan.h"
#include "Group.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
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
  size_t ready_offset, data_offset, ack_offset;
  size_t local_publication;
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
  std::shared_ptr<mm::SharedBacking> owner;
  std::vector<std::unique_ptr<PayloadWindow>> readers;
  struct Place { char* address=nullptr; std::string pool; };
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
  std::vector<char*> backing;
  std::vector<std::string> source_pools;
  std::string dma_agent;
  std::set<std::string> calibrated_sources;
  std::map<std::tuple<std::string, std::string, std::size_t>, LocalTransferMethod> copy_methods;
  std::vector<WireEdge> edges;
  std::vector<std::vector<size_t>> publication_acks;
  std::vector<size_t> outgoing_acks, incoming_edges;
  std::vector<DmaCopy> dma;
  std::map<size_t,collective::CopyShape> copy_shapes;
  std::vector<collective::Job> jobs;
  std::mutex generations;
  const int rank;
  uint64_t version = 0;
  // Generations arrive in order. Keep their small live set in retained
  // storage so steady-state begin/retire need no node allocation.
  struct Generation { uint64_t id; std::shared_ptr<const ProducerBindings> producers; };
  std::vector<Generation> active;
  std::map<size_t,uint64_t> held_targets;
  bool closed = false;

  State(std::shared_ptr<Communicator> group, int rank,int size)
      : group(std::move(group)), imports(static_cast<size_t>(size)),
        backing(static_cast<size_t>(size)), source_pools(static_cast<size_t>(size)), rank(rank) {}

  ~State() {
    // Reuse and release require proof that every registered reader has
    // retired. Unknown readers keep the allocation charged.
    if (active.empty()) return;
    std::vector<Root> roots;
    if (root.backing) roots.push_back(std::move(root));
    for (const auto& generation:active)
      if (generation.producers)
        roots.push_back({{},generation.producers->state_->owner});
    if (!roots.empty()) shm::retain_unproven(std::move(roots),group->state_->payload->runtime);
  }

  void bind_calibrated_device() {
    auto& c = *group->state_;
    if (!c.transfers.dma)
      return;
    const auto device = "/dev/sdma" + std::to_string(c.transfers.dma->device());
    const auto& view = c.payload->view;
    const auto& runtime = *c.payload->runtime;
    for (const auto& binding : runtime.describe_bindings()) {
      const auto id = binding.labels.find("device");
      if (binding.backend != "linux_sdma" || id == binding.labels.end() || id->second != device ||
          std::find(view.executable_agents.begin(), view.executable_agents.end(), binding.object) ==
            view.executable_agents.end())
        continue;
      if (!dma_agent.empty())
        return; // ambiguous aliases are not device authorization
      dma_agent = binding.object;
    }
    if (dma_agent.empty())
      return;
    const auto& samples = runtime.performance().cases;
    for (const auto& method : view.graph.methods)
      for (const auto& route : method.routes)
        if (route.agent == dma_agent &&
            std::any_of(samples.begin(), samples.end(), [&](const auto& sample) {
              return sample.method == method.id && sample.route == route.id && sample.operation == "copy" &&
                     (!sample.executor || sample.executor == route.controller || sample.executor == route.agent);
            }))
          calibrated_sources.insert(route.source);
  }

  LocalTransferMethod materialization(const WireEdge& edge,const std::string& source_pool,void* target) {
    if (!calibrated_sources.contains(source_pool))
      return LocalTransferMethod::native;
    auto& c = *group->state_;
    const auto& runtime = *c.payload->runtime;
    const auto& view = c.payload->view;
    // External output placement may change between invocations. Observe this
    // range without migrating or faulting pages, and cache costs by proved
    // pool pair, never by a reused virtual address.
    const mm::ExternalMemoryView range{"local-transfer", {"host", reinterpret_cast<uintptr_t>(target)},
                                      edge.bytes, std::nullopt, {}, false, std::nullopt};
    auto observed = runtime.observe_external(view, range);
    if (!observed)
      return LocalTransferMethod::native;
    const auto& receipt = std::get<mm::ResidencyObservation>(observed.state);
    if (!receipt.complete || receipt.observed_placement.size() != 1)
      return LocalTransferMethod::native;
    const auto& placed = receipt.observed_placement.front();
    if (placed.offset_bytes || placed.size_bytes != edge.bytes)
      return LocalTransferMethod::native;
    const auto key = std::tuple{source_pool, placed.pool, edge.bytes};
    const auto found = copy_methods.find(key);
    if (found != copy_methods.end())
      return found->second;
    const auto method = calibrated_materialization(runtime.costs(), runtime.performance(), view,
        source_pool, placed.pool, dma_agent, edge.bytes, .05);
    copy_methods.emplace(key, method);
    return method;
  }

  auto lower_generation(uint64_t generation) const noexcept {
    return std::lower_bound(active.begin(),active.end(),generation,
                           [](const auto& row,uint64_t id){return row.id<id;});
  }
  const Generation* find_generation(uint64_t generation) const noexcept {
    const auto it=lower_generation(generation);
    return it!=active.end() && it->id==generation ? &*it : nullptr;
  }
  const ProducerBindings::State::Place* producer(size_t index,const Generation& generation) const noexcept {
    if (!generation.producers || !generation.producers->state_->direct[index]) return nullptr;
    return &generation.producers->state_->sources[edges[index].source];
  }
  char* data(size_t index,const Generation& generation) const noexcept {
    if (const auto* bound=producer(index,generation)) return bound->address;
    const auto& edge=edges[index];
    return backing[edge.source]+edge.data_offset;
  }
  uint64_t* word(int source,const size_t offset) const noexcept {
    return reinterpret_cast<uint64_t*>(backing[source]+offset);
  }
};

LocalTransferSchedule::LocalTransferSchedule(std::unique_ptr<State> state)
    : state_(std::move(state)) {}
LocalTransferSchedule::~LocalTransferSchedule() = default;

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
  own << "rank-local-transfers/1\n";
  for (const auto& edge:incident)
    own << edge.source << ' ' << edge.destination << ' ' << edge.publication << ' ' << edge.bytes << '\n';
  const auto reports=c.exchange(own.str());

  using Key=std::tuple<int,int,size_t>;
  struct Declaration {size_t bytes,slot; unsigned endpoints=0;};
  std::map<Key,Declaration> agreed;
  for (int rank=0; rank<c.size; ++rank) {
    std::istringstream row(reports.at(rank));
    std::string header;
    std::getline(row,header);
    if (header!="rank-local-transfers/1")
      throw std::invalid_argument("host-local transfer protocol mismatch");
    LocalTransfer edge{};
    while (row >> edge.source) {
      if (!(row >> edge.destination >> edge.publication >> edge.bytes) ||
          edge.source<0 || edge.source>=c.size || edge.destination<0 || edge.destination>=c.size ||
          edge.source==edge.destination || !edge.bytes || (edge.source!=rank && edge.destination!=rank))
        throw std::invalid_argument("invalid incident host-local transfer");
      const Key key{edge.source,edge.destination,edge.publication};
      auto& declaration=agreed.try_emplace(key,Declaration{edge.bytes,0}).first->second;
      const unsigned endpoint=edge.source==rank ? 1 : 2;
      if (declaration.bytes!=edge.bytes || (declaration.endpoints&endpoint))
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
    transfers.push_back({source,destination,publication,decl.bytes});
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
  std::vector<size_t> offsets(c.size);
  struct Publication {size_t ready,data,bytes,local_index;};
  std::map<std::pair<int,size_t>, Publication> publications;
  std::string signature;
  for (const auto& t : transfers) {
    if (t.source < 0 || t.source >= c.size || t.destination < 0 || t.destination >= c.size ||
        t.source == t.destination || !t.bytes)
      throw std::invalid_argument("invalid host-local transfer");
    auto& end = offsets[t.source];
    const auto key = std::pair(t.source,t.publication);
    auto it = publications.find(key);
    if (it == publications.end()) {
      const auto ready = end;
      const auto data = shm::add(end,stride);
      end = shm::add(data,rounded(t.bytes,stride));
      const auto local_index=t.source==c.rank ? plan->publication_acks.size() : SIZE_MAX;
      if (t.source==c.rank) plan->publication_acks.emplace_back();
      it = publications.emplace(key,Publication{ready,data,t.bytes,local_index}).first;
    }
    const auto& payload = it->second;
    if (payload.bytes != t.bytes) throw std::invalid_argument("host-local publication changed size");
    const auto ack = end;
    end = shm::add(end,stride);
    if (t.source==c.rank) {
      plan->publication_acks[payload.local_index].push_back(ack);
      plan->outgoing_acks.push_back(ack);
    } else if (t.destination==c.rank) {
      plan->incoming_edges.push_back(plan->edges.size());
    }
    plan->edges.push_back({t.source,t.destination,t.bytes,payload.ready,payload.data,ack,payload.local_index});
    if (t.source==c.rank || t.destination==c.rank) {
      if (t.bytes>INT64_MAX) throw std::invalid_argument("huge local transfer exceeds the layout ABI");
      plan->copy_shapes.try_emplace(t.bytes,Layout{{static_cast<int64_t>(t.bytes)},{1},1},c.options);
    }
    if(!agreed)
      signature+=std::to_string(t.source)+":"+std::to_string(t.destination)+":"+
          std::to_string(t.publication)+":"+std::to_string(t.bytes)+";";
  }
  if(!agreed) {
    const auto layouts=c.exchange("local-transfer/"+signature);
    if (!std::all_of(layouts.begin(),layouts.end(),[&](const auto& row) {return row=="local-transfer/"+signature;}))
      throw std::runtime_error("host-local transfer layout disagreement");
  }

  PayloadWire wire{};
  std::string own;
  try {
    if (const auto bytes=rounded(offsets[c.rank],c.payload->page)) {
      plan->root=c.payload->allocate(bytes,wire);
      plan->backing[c.rank]=static_cast<char*>(shm::take(plan->root.allocation->data()));
      for (const auto& edge:plan->edges) if (edge.source==c.rank) {
        store(plan->word(c.rank,edge.ready_offset),0);
        store(plan->word(c.rank,edge.ack_offset),0);
      }
    }
    own.assign(reinterpret_cast<const char*>(&wire),sizeof(wire));
  } catch (const std::exception& error) {own=error.what();}
  const auto descriptors=c.exchange(own);
  std::string error;
  try {
    for (int peer=0;peer<c.size;++peer) {
      if (descriptors[peer].size()!=sizeof(PayloadWire))
        throw std::runtime_error("host-local transfer backing allocation failed: "+descriptors[peer]);
      if (peer==c.rank || !std::any_of(plan->edges.begin(),plan->edges.end(),
            [&](const auto& edge) {return edge.source==peer && edge.destination==c.rank;})) continue;
      PayloadWire source;
      std::memcpy(&source,descriptors[peer].data(),sizeof(source));
      auto window=std::make_unique<PayloadWindow>();
      window->reserve(*c.payload,source.bytes);
      window->map(*c.payload,0,source.bytes,c.payload->import(source),0,true);
      plan->backing[peer]=window->address;
      plan->source_pools[peer]=shm::wire_text(source.pool,sizeof(source.pool));
      plan->imports[peer]=std::move(window);
    }
    plan->dma.resize(transfers.size());
    if (c.transfers.dma)
      for (std::size_t index=0;index<plan->edges.size();++index)
        if (plan->edges[index].destination==c.rank)
          plan->dma[index].batch=c.transfers.dma->prepare();
    plan->bind_calibrated_device();
  } catch (const std::exception& failure) {error=failure.what();}
  for (const auto& result:c.exchange(error))
    if (!result.empty()) throw std::runtime_error("host-local transfer setup failed: "+result);
  // Every incoming edge is mapped before the receipt above. A static schedule
  // only reuses these mappings, so its root needs no name during generations.
  if (plan->root.backing) {
    const auto withdrawn=mm::LinuxPageStore::withdraw_export(*plan->root.backing);
    if (!withdrawn)
      std::fprintf(stderr,"vecops could not withdraw host-local transfer backing export: %s\n",
                   withdrawn.error->message.c_str());
  }
  auto ready=std::shared_ptr<LocalTransferSchedule>(new LocalTransferSchedule(std::move(plan)));
  c.local_transfers.push_back(ready);
  return ready;
}

bool LocalTransferSchedule::accepts_producer_pool(
    const std::vector<size_t>& slots,const std::string& pool) const {
  const auto& s=*state_;
  auto& c=*s.group->state_;
  std::lock_guard lock(c.mutex);
  const auto pools=c.exchange(pool);
  const auto contains=[](const auto& choices,const auto& item) {
    return std::find(choices.begin(),choices.end(),item)!=choices.end();
  };
  if (!contains(c.payload->view.allocatable_pools,pool)) return false;
  for (const auto index:slots) {
    const auto& edge=s.edges[index];
    if (edge.destination==s.rank && !contains(c.payload->view.accessible_pools,pools[edge.source]))
      return false;
  }
  auto capabilities=c.payload->runtime->mapping_capabilities(c.payload->view,std::vector<std::string>{pool});
  if (!capabilities) return false;
  const auto& capability=capabilities.value();
  return capability.shareable && capability.remappable && capability.partial_backing_map &&
      capability.page_bytes==c.payload->page;
}

std::shared_ptr<const LocalTransferSchedule::ProducerBindings> LocalTransferSchedule::bind_producers(
    const std::vector<size_t>& slots,const SharedWorkspaceRange& local,void* address,size_t bytes) {
  auto& s=*state_;
  auto& c=*s.group->state_;
  std::lock_guard lock(c.mutex);
  auto bound=std::make_unique<ProducerBindings::State>();
  bound->schedule=this;
  bound->owner=local.backing;
  bound->readers.resize(c.size);
  bound->sources.resize(c.size);
  bound->direct.resize(s.edges.size());
  PayloadWire wire{};
  std::string own;
  try {
    if (!local.backing || !address ||
        reinterpret_cast<uintptr_t>(address)%c.payload->page)
      throw std::invalid_argument("graph producer must have a page-aligned owned source");
    wire=c.payload->describe(*local.backing,local.offset,bytes);
    const auto pool=shm::wire_text(wire.pool,sizeof(wire.pool));
    const auto identity=shm::wire_text(wire.identity,sizeof(wire.identity));
    const auto space=shm::wire_text(wire.address_space,sizeof(wire.address_space));
    if (std::find(c.payload->view.allocatable_pools.begin(),c.payload->view.allocatable_pools.end(),pool)
          ==c.payload->view.allocatable_pools.end())
      throw std::invalid_argument("graph producer pool is outside its allocation grant");
    const mm::ExternalMemoryView external{"graph-publication-source",
        {space,reinterpret_cast<uintptr_t>(address)},bytes,pool,local.backing,false,{}};
    const auto binding=shm::take(mm::LinuxPageStore::describe_external(external,"graph-publication-source",0));
    uint64_t checked=0;
    for (const auto& span:binding.spans) {
      if (span.physical_identity!=identity || span.offset_bytes!=checked ||
          span.physical_offset_bytes!=shm::add(wire.offset,checked) ||
          std::find(span.access.begin(),span.access.end(),mm::AccessMode::write)==span.access.end())
        throw std::invalid_argument("graph producer address does not name its writable shared backing");
      checked=shm::add(checked,span.size_bytes);
    }
    if (checked!=bytes) throw std::invalid_argument("incomplete graph producer shared backing proof");
    bound->sources[c.rank]={static_cast<char*>(address),pool};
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
      if (source.bytes!=edge.bytes || (publication && *publication!=edge.ready_offset) || bound->direct[index])
        throw std::invalid_argument("graph producer range does not describe one full publication");
      publication=edge.ready_offset;
      bound->direct[index]=true;
      if (edge.destination!=c.rank || bound->readers[edge.source]) continue;
      auto window=std::make_unique<PayloadWindow>();
      window->reserve(*c.payload,source.bytes);
      window->map(*c.payload,0,source.bytes,c.payload->import(source),0,false);
      bound->sources[edge.source]={window->address,shm::wire_text(source.pool,sizeof(source.pool))};
      bound->readers[edge.source]=std::move(window);
    }
    if (!publications[c.rank])
      throw std::invalid_argument("graph producer has no planned host-local reader");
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
  const auto* current=s.find_generation(generation);
  if (!current || edge.source!=s.rank)
    throw std::invalid_argument("invalid host-local transfer publication target");
  const auto held=s.held_targets.find(edge.ready_offset);
  if (held!=s.held_targets.end() && held->second!=generation) return nullptr;
  const auto published=load(s.word(edge.source,edge.ready_offset));
  if (published+1!=generation) return nullptr;
  for (const auto ack:s.publication_acks[edge.local_publication])
    if (load(s.word(s.rank,ack))<published) return nullptr;
  if (hold) s.held_targets.try_emplace(edge.ready_offset,generation);
  return s.data(index,*current);
}

LocalTransferSchedule::Step LocalTransferSchedule::publish(size_t index,uint64_t generation,
    const void* source,CopyWave* wave) {
  auto& s=*state_;
  const auto& edge=s.edges.at(index);
  const auto* current=s.find_generation(generation);
  if (!current || edge.source!=s.rank || !source)
    throw std::invalid_argument("invalid host-local transfer publication");
  auto* ready=s.word(edge.source,edge.ready_offset);
  if (load(ready)==generation) return Step::ready;
  auto* destination=receive_target(index,generation,false);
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
  const auto* current=s.find_generation(generation);
  if (!current || edge.source!=s.rank || !destination)
    throw std::invalid_argument("invalid host-local ingress materialization");
  if (load(s.word(edge.source,edge.ready_offset))!=generation) return false;
  wave.commands_.push_back({destination,s.data(index,*current),edge.bytes,nullptr,generation});
  return true;
}

LocalTransferSchedule::Step LocalTransferSchedule::receive(size_t index,uint64_t generation,
    void* destination,LocalTransferMethod method,CopyWave* wave) {
  auto& s=*state_;
  auto& c=*s.group->state_;
  const auto& edge=s.edges.at(index);
  const auto* current=s.find_generation(generation);
  if (!current || edge.destination!=s.rank || !destination)
    throw std::invalid_argument("invalid host-local transfer receive");
  if (load(s.word(edge.source,edge.ready_offset))!=generation) return Step::pending;
  auto* ack=s.word(edge.source,edge.ack_offset);
  if (load(ack)==generation) throw std::logic_error("host-local transfer was consumed twice");
  const auto* bound=s.producer(index,*current);
  const auto* source=bound ? bound->address : s.backing[edge.source]+edge.data_offset;
  auto& dma=s.dma[index];
  if (wave && !dma.generation && dma.fallback_generation!=generation) {
    const auto record=[&](uint64_t Statistics::*field,uint64_t amount=1) {
      if (!CopyEngine::profile_phases()) return;
      std::lock_guard lock(c.mutex);
      c.stats.*field+=amount;
    };
    const auto admit_dma=[&]() -> uint64_t Statistics::* {
      if (method==LocalTransferMethod::cpu_copy) return &Statistics::profile_sdma_cpu_choice;
      if (!dma.batch || !c.transfers.dma) return &Statistics::profile_sdma_no_channel;
      if (edge.bytes<c.transfers.sdma_min_bytes || edge.bytes>UINT32_MAX)
        return &Statistics::profile_sdma_size;
      const auto alignment=platform::isolation().line_bytes;
      const bool affinity=!c.options.sdma_cross_engine_only ||
          (c.transfers.dma_devices[edge.source]>=0 &&
            c.transfers.dma_devices[edge.source]!=c.transfers.dma->device());
      if (!affinity) return &Statistics::profile_sdma_affinity;
      if ((reinterpret_cast<uintptr_t>(source)|reinterpret_cast<uintptr_t>(destination)|
           edge.bytes)&(alignment-1)) return &Statistics::profile_sdma_alignment;
      const bool profiling=CopyEngine::profile_phases();
      const auto start=profiling ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
      const bool placed=c.transfers.dma_placement(source,edge.bytes,c.options,c.payload->base_page) &&
          c.transfers.dma_placement(destination,edge.bytes,c.options,c.payload->base_page);
      if (placed && method==LocalTransferMethod::native)
        method=s.materialization(edge,bound ? bound->pool : s.source_pools[edge.source],destination);
      if (profiling) record(&Statistics::profile_sdma_probe_ns,
          std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-start).count());
      if (!placed) return &Statistics::profile_sdma_residency;
      if (method==LocalTransferMethod::cpu_copy) return &Statistics::profile_sdma_cpu_choice;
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
  wave->commands_.push_back({destination,source,edge.bytes,ack,generation});
  dma.fallback_generation=0;
  return Step::compute;
}

void LocalTransferSchedule::copy(const CopyWave& wave) {
  if (wave.commands_.empty()) return;
  auto& s=*state_;
  auto& c=*s.group->state_;
  s.jobs.clear();
  size_t tasks=0;
  for (const auto& command:wave.commands_) {
    const auto& shape=s.copy_shapes.at(command.bytes);
    s.jobs.push_back({&shape,static_cast<const char*>(command.source),
        static_cast<char*>(command.destination),false,shape.cpu_tasks});
    tasks=shm::add(tasks,shape.cpu_tasks);
  }
  const auto lanes=std::min<size_t>(c.options.threads,tasks);
  const bool parallel=c.executor && lanes>1;
  const bool profiling=CopyEngine::profile_phases();
  const bool nested=profiling && parallel && c.executor->in_parallel_region &&
      c.executor->in_parallel_region(c.executor->context);
  std::vector<collective::Batch::WorkerTiming> workers;
  if (profiling) workers.resize(parallel ? lanes : 1);
  collective::Batch work{&s.jobs,tasks,c.transfers.backend,platform::isolation().line_bytes,workers};
  const auto body=profiling ? collective::Batch::profiled_work : collective::Batch::work;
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
    c.stats.profile_range_nested+=nested;
    c.stats.profile_range_cpu_ns+=std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now()-start).count();
  }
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
  const auto* current=s.find_generation(generation);
  if (!current || edge.destination!=s.rank)
    throw std::invalid_argument("invalid host-local transfer borrow");
  return load(s.word(edge.source,edge.ready_offset))==generation ? s.data(index,*current) : nullptr;
}

void LocalTransferSchedule::acknowledge(size_t index,uint64_t generation) {
  auto& s=*state_;
  const auto& edge=s.edges.at(index);
  if (!s.find_generation(generation) || edge.destination!=s.rank ||
      load(s.word(edge.source,edge.ready_offset))!=generation)
    throw std::invalid_argument("invalid host-local transfer reader retirement");
  store(s.word(edge.source,edge.ack_offset),generation);
}

bool LocalTransferSchedule::retire(uint64_t generation) {
  auto& s=*state_;
  const auto current=s.lower_generation(generation);
  if (current==s.active.end() || current->id!=generation)
    throw std::invalid_argument("invalid host-local transfer retirement");
  for (const auto ack:s.outgoing_acks)
    if (load(s.word(s.rank,ack))<generation) return false;
  for (const auto edge:s.incoming_edges)
    if (s.dma[edge].generation==generation) throw std::logic_error("cannot retire in-flight host-local DMA");
  std::erase_if(s.held_targets,[&](const auto& target) {return target.second==generation;});
  s.active.erase(current);
  return true;
}

bool LocalTransferSchedule::cancel_unpublished(uint64_t generation) {
  auto& s=*state_;
  if (generation!=s.version || s.active.empty() || s.active.back().id!=generation) return false;
  for (const auto& edge:s.edges) {
    if (edge.source==s.rank && load(s.word(edge.source,edge.ready_offset))>=generation)
      return false;
    if (edge.destination==s.rank && load(s.word(edge.source,edge.ack_offset))>=generation)
      return false;
  }
  for (const auto& dma:s.dma) if (dma.generation==generation) return false;
  std::erase_if(s.held_targets,[&](const auto& target){return target.second==generation;});
  s.active.pop_back();
  --s.version;
  return true;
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
