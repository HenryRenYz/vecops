// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#include "Group.h"

#include <fcntl.h>
#include <numeric>
#include <sys/random.h>

namespace vecops::comm {
using namespace shm;

namespace {
constexpr uint32_t max_slots=64;
struct SlotControl {uint64_t retired,logical_site;};
/** A lease's epochs share one cache line. Separate leases own separate slots. */
struct LeaseControl {
  Header window;
  Header::Termination& termination() const { return window.termination(); }
  SlotControl& slot(size_t index) const {
    return *reinterpret_cast<SlotControl*>(window.base + (2 + index) * window.stride);
  }
};

}
struct [[gnu::visibility("hidden")]] ExchangeBuffer::State {
  std::shared_ptr<Communicator> owner;
  std::vector<Mapping> peers;
  RankRendezvous publication_barriers;
  detail::AllToAllPlanner::Schedule copy_schedule;
  PagePlacement placement;
  bool packed_all_to_all=false;
  PayloadWindow producer,consumer;
  Root root;
  bool graph_owned=false;
  ~State() {
    if(!closed && root.backing) {
      std::vector<Root> roots;roots.push_back(std::move(root));
      retain_unproven(std::move(roots),owner->state_->payload->runtime);
    }
  }
  bool closed=false;
  std::mutex close_mutex;
  size_t bytes=0,stride=0,producer_count=0,producer_slab=0,consumer_slab=0;
  uint32_t count=0;
  std::vector<uint64_t> versions;
  std::vector<uint8_t> phase;
  std::array<std::mutex,max_slots> mutex;
  LeaseControl control(int rank) const { return {peers[rank].header}; }
  void check(uint32_t slot)const {
    if(closed || load(&control(owner->rank()).termination().stopped))throw std::runtime_error("vecops exchange is closed");
    if(slot>=count)throw std::out_of_range("vecops exchange slot index");
    if(load(&control(owner->rank()).termination().aborted))throw std::runtime_error("vecops exchange aborted");
  }
  void wait(const uint64_t* p,uint64_t version,const std::chrono::steady_clock::time_point& deadline) {
    ControlWait{peers,owner->state_->peers,deadline}.epoch(p,version);
  }
  void rendezvous(size_t phase) {
    const auto deadline=std::chrono::steady_clock::now()+std::chrono::milliseconds(owner->state_->options.timeout_ms);
    // A rank may unmap its data after returning while a tree's release is
    // still travelling through other ranks. Stopped is an unbinding proof,
    // not a failure signal for a rendezvous already in flight.
    ControlWait{peers,owner->state_->peers,deadline}.rendezvous(publication_barriers,phase);
  }
  void unbind_local() {
    producer.imports.clear();consumer.imports.clear();
    producer.mappings.clear();consumer.mappings.clear();
    store(&control(owner->rank()).termination().stopped,1);
  }
  void finish_unbinding(bool passive=false) {
    const auto deadline=std::chrono::steady_clock::now()+std::chrono::milliseconds(owner->state_->options.timeout_ms);
    for(int rank=0;rank<owner->size();++rank) {
      const auto* stopped=&control(rank).termination().stopped;
      if(!passive)wait_stopped(stopped,deadline);
      else while(!load(stopped)) {
        if(std::chrono::steady_clock::now()>=deadline)
          throw std::runtime_error("vecops shared-page unbinding timeout");
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
    }
    root={};closed=true;
  }
};
ExchangeBuffer::ExchangeBuffer(std::unique_ptr<State> state):state_(std::move(state)){}
ExchangeBuffer::~ExchangeBuffer(){
  if(state_->graph_owned && !state_->closed) {
    // Independent rank-local graph destruction must not block the caller
    // (in particular, one that holds the Python GIL). Keep the allocation
    // charged until every peer has removed its derived mapping.
    state_->unbind_local();
    try {
      if(std::all_of(state_->peers.begin(), state_->peers.end(), [](const Mapping& peer){
        return load(&peer.header.termination().stopped)!=0;
      })) {
        state_->finish_unbinding();
      } else {
        std::thread([state=std::move(state_)]{
          try{state->finish_unbinding(true);}catch(...){}
        }).detach();
      }
    }catch(...){}
    return;
  }
  try{close();}catch(...){
    abort();
    if(state_->root.backing) {
      std::vector<Root> roots;roots.push_back(std::move(state_->root));
      retain_unproven(std::move(roots),state_->owner->state_->payload->runtime);
    }
  }
}
size_t ExchangeBuffer::block_stride()const noexcept{return state_->stride;}
size_t ExchangeBuffer::block_bytes()const noexcept{return state_->bytes;}
uint32_t ExchangeBuffer::slots()const noexcept{return state_->count;}
uint32_t ExchangeBuffer::packed_copy_lanes()const noexcept {
  return state_->copy_schedule.pull_lanes?state_->copy_schedule.pull_lanes:state_->owner->state_->options.threads;
}
size_t ExchangeBuffer::packed_push_waves()const noexcept{return state_->copy_schedule.push_waves.size();}
void* ExchangeBuffer::producer(uint32_t slot)const{state_->check(slot);return state_->producer.address+slot*state_->producer_slab;}
const void* ExchangeBuffer::consumer(uint32_t slot)const{state_->check(slot);return state_->consumer.address+slot*state_->consumer_slab;}
void ExchangeBuffer::abort()noexcept {
  store(&state_->control(state_->owner->rank()).termination().aborted,1);
  if(state_->graph_owned)state_->owner->abort();
}
void ExchangeBuffer::push_packed_on_team(uint32_t slot,const void* input,uint64_t logical_site,
                                       const VecopsTeamContextV1& team) {
  if(!input || state_->placement!=PagePlacement::Destination)
    throw std::invalid_argument("packed push requires a destination lease and a private input");
  copy_packed_on_team(slot,input,nullptr,logical_site,team);
}
void ExchangeBuffer::pull_packed_on_team(uint32_t slot,void* output,const VecopsTeamContextV1& team) {
  if(!output || state_->placement!=PagePlacement::Source)
    throw std::invalid_argument("packed pull requires a source lease and a private output");
  copy_packed_on_team(slot,nullptr,output,0,team);
}
void ExchangeBuffer::copy_packed_on_team(uint32_t slot,const void* input,void* output,
                                        uint64_t logical_site,const VecopsTeamContextV1& team) {
  auto& s=*state_;
  auto& c=*s.owner->state_;
  if(!s.packed_all_to_all || !team.worker_count || team.worker_id>=team.worker_count ||
     (team.worker_count>1 && !team.barrier) || slot>=s.count)
    throw std::invalid_argument("invalid packed exchange team or layout");
  const bool leader=team.worker_id==0;
  const auto sync=[&] {
    if(team.worker_count>1 && team.barrier(team.context,nullptr))
      throw std::runtime_error("packed AllToAll team cancelled");
  };
  const auto copy=[&](const char* source,size_t src_stride,char* dest,size_t dst_stride,
                      unsigned cap,std::span<const unsigned> peers) {
    const size_t tasks=1+(s.bytes-1)/c.options.chunk_bytes;
    const size_t total=tasks*(peers.empty()?c.size:peers.size());
    const auto lanes=std::min<size_t>({cap?cap:c.options.threads,team.worker_count,total});
    if(team.worker_id>=lanes) return;
    const auto end=total*(team.worker_id+1)/lanes;
    for(size_t pos=total*team.worker_id/lanes;pos<end;) {
      const auto index=pos/tasks;
      const auto peer=peers.empty()?index:peers[index];
      const auto next=std::min(end,(index+1)*tasks);
      const auto first=s.bytes*(pos-index*tasks)/tasks;
      const auto last=s.bytes*(next-index*tasks)/tasks;
      c.transfers.backend->bytes(dest+peer*dst_stride+first,source+peer*src_stride+first,last-first);
      pos=next;
    }
  };
  try {
    if(input) {
      if(leader)begin(slot,logical_site);
      sync();
      auto* destination=s.producer.address+slot*s.producer_slab;
      if(s.copy_schedule.push_waves.empty()) {
        copy(static_cast<const char*>(input),s.bytes,destination,s.stride,0,{});
        sync();
      } else {
        ControlWait wait{s.peers,c.peers,{}};
        if(leader)wait.deadline=std::chrono::steady_clock::now()+std::chrono::milliseconds(c.options.timeout_ms);
        for(const auto& peers:s.copy_schedule.push_waves) {
          copy(static_cast<const char*>(input),s.bytes,destination,s.stride,0,peers);
          sync();
          if(leader)wait.rendezvous(s.publication_barriers,s.count+slot);
          sync();
        }
      }
      if(leader)publish(slot);
    } else {
      if(leader)publish(slot);
      sync();
      copy(s.consumer.address+slot*s.consumer_slab,s.stride,
           static_cast<char*>(output),s.bytes,s.copy_schedule.pull_lanes,{});
      sync();
      if(leader)retire(slot);
    }
    if(leader) {
      std::lock_guard lock(c.mutex);
      c.stats.copy_bytes+=s.bytes*c.size;
    }
    sync();
  } catch(...) { abort(); throw; }
}
void ExchangeBuffer::begin(uint32_t slot,uint64_t logical_site) {
  auto& s=*state_;
  try {
    s.check(slot);
    std::lock_guard lock(s.mutex[slot]);
    s.check(slot);
    if(s.phase[slot])throw std::runtime_error("exchange slot still leased or already writing");
    if(s.graph_owned)throw std::logic_error("graph orders the first shared-page write");
    const auto deadline=std::chrono::steady_clock::now()+std::chrono::milliseconds(s.owner->state_->options.timeout_ms);
    for(int r=0;r<s.owner->size();++r)s.wait(&s.control(r).slot(slot).retired,s.versions[slot],deadline);
    if(s.versions[slot]==UINT64_MAX)throw std::overflow_error("exchange version overflow");
    s.control(s.owner->rank()).slot(slot).logical_site=logical_site;
    ++s.versions[slot];s.phase[slot]=1;
  }catch(...){abort();throw;}
}
void ExchangeBuffer::publish(uint32_t slot) {
  auto& s=*state_;
  try {
    s.check(slot);
    std::lock_guard lock(s.mutex[slot]);
    s.check(slot);
    if(!s.graph_owned && s.phase[slot]!=1)throw std::runtime_error("exchange publish requires begin");
    s.rendezvous(slot);
    if(s.graph_owned)return;  // The bound region has one graph site and a compiled last-reader edge.
    auto& own=s.control(s.owner->rank()).slot(slot);
    for(int r=0;r<s.owner->size();++r) {
      auto& peer=s.control(r).slot(slot);
      if(peer.logical_site!=own.logical_site)throw std::runtime_error("shared-page logical collective site mismatch");
    }
    s.phase[slot]=2;
  }catch(...){abort();throw;}
}
void ExchangeBuffer::retire(uint32_t slot) {
  auto& s=*state_;
  try {
    s.check(slot);
    std::lock_guard lock(s.mutex[slot]);
    s.check(slot);
    if(s.graph_owned) {
      s.rendezvous(s.count+slot);
      return;
    }
    if(s.phase[slot]!=2)throw std::runtime_error("exchange retire requires a published lease");
    store(&s.control(s.owner->rank()).slot(slot).retired,s.versions[slot]);
    s.phase[slot]=0;
  }catch(...){abort();throw;}
}
std::shared_ptr<ExchangeBuffer> Communicator::prepare_exchange(size_t bytes,uint32_t slots,
    PagePlacement placement,PageExchangeKind kind,PageExchangeLayout layout,
    SharedWorkspaceRange workspace) {
  auto& c=*state_;std::lock_guard lock(c.mutex);
  if(c.closed)throw std::runtime_error("cannot allocate exchange storage after close");
  if(c.sealed)throw std::runtime_error("cannot allocate exchange storage after seal");
  const bool gather=kind==PageExchangeKind::AllGather;
  auto s=std::make_unique<ExchangeBuffer::State>();s->owner=shared_from_this();s->bytes=bytes;s->count=slots;
  s->graph_owned=static_cast<bool>(workspace.backing);
  const size_t page=c.payload->page;
  const bool striped=layout.interleaved_producer || layout.interleaved_consumer;
  s->placement=placement;
  s->packed_all_to_all=kind==PageExchangeKind::AllToAll && !striped && bytes!=0;
  if(s->packed_all_to_all)
    s->copy_schedule=c.all_to_all.prepare(c.rank,bytes,placement==PagePlacement::Destination,
                                        placement==PagePlacement::Source);
  const auto metadata="vecops-shared-page/v1/metadata:"+std::to_string(page)+":"+
      std::to_string(bytes)+":"+std::to_string(slots)+":"+
      std::to_string(static_cast<uint32_t>(placement))+":"+std::to_string(static_cast<uint32_t>(kind))+":"+
      std::to_string(layout.stripe_bytes)+":"+std::to_string(layout.interleaved_producer)+":"+
      std::to_string(layout.interleaved_consumer)+":"+std::to_string(s->graph_owned);
  for(const auto& remote:c.exchange(metadata))if(remote!=metadata)throw std::invalid_argument("exchange storage metadata mismatch");
  auto prepare_phase=[&](const char* phase,auto&& action,bool capacity_allowed=false) {
    const auto prefix="vecops-shared-page/v1/"+std::string(phase)+":";
    std::string status;
    try {action();}
    catch(const MemoryFailure& error) {
      const bool capacity=capacity_allowed && (error.code=="capacity_exhausted" ||
          error.code=="shared_capacity.exhausted" || error.code=="shared_capacity.physical_free");
      status=(capacity?"capacity\n":"error\n")+std::string(error.what());
    } catch(const std::exception& error) {
      status="error\n"+std::string(error.what());
    }
    const auto results=c.exchange(prefix+status);
    std::string failure;
    bool capacity_only=true;
    for(size_t rank=0;rank<results.size();++rank) {
      std::string_view result=results[rank];
      if(!result.starts_with(prefix)) {
        if(!failure.empty())failure+="; ";
        capacity_only=false;
        failure+="rank "+std::to_string(rank)+": preparation order mismatch";
        continue;
      }
      result.remove_prefix(prefix.size());
      if(result.empty())continue;
      if(!failure.empty())failure+="; ";
      const bool capacity=result.starts_with("capacity\n");
      capacity_only &= capacity;
      failure+="rank "+std::to_string(rank)+": ";
      failure+=result.substr(capacity?9:result.starts_with("error\n")?6:0);
    }
    if(failure.empty())return;
    // No producer alias has escaped. Everyone reached the same cold phase
    // result, so by construction no user-data access can be in flight.
    s->closed=true;
    failure="shared-page "+std::string(phase)+" failed ("+failure+")";
    if(capacity_only)throw ExchangeCapacityError(failure);
    throw std::runtime_error(failure);
  };
  struct Cleanup {
    std::string name;
    ~Cleanup(){if(!name.empty())shm_unlink(name.c_str());}
  } cleanup;
  size_t producer_total=0,consumer_total=0;
  prepare_phase("geometry",[&] {
    if(!slots || slots>max_slots || (placement!=PagePlacement::Source && placement!=PagePlacement::Destination))
      throw std::invalid_argument("invalid exchange storage options");
    if((!gather && kind!=PageExchangeKind::AllToAll) || (gather && placement!=PagePlacement::Source))
      throw std::invalid_argument("invalid exchange operation or placement");
    if(striped != (layout.stripe_bytes!=0) || (gather && layout.interleaved_producer) ||
       (striped && (!bytes || layout.stripe_bytes%page || bytes%layout.stripe_bytes)))
      throw std::invalid_argument("invalid page exchange stripe layout");
    s->stride=mul(std::max<size_t>(1,add(bytes,page-1)/page),page);
    s->producer_count=gather?1:c.size;
    s->producer_slab=mul(s->stride,s->producer_count);
    s->consumer_slab=mul(s->stride,c.size);
    producer_total=mul(s->producer_slab,slots);
    consumer_total=mul(s->consumer_slab,slots);
    s->versions.assign(slots,0);s->phase.assign(slots,0);
  });
  const size_t stripe=striped?layout.stripe_bytes:s->stride;
  const size_t runs=s->stride/stripe;
  Mapping own;
  prepare_phase("control allocation",[&] {
    uint64_t random=0;
    system_check(getrandom(&random,sizeof(random),0)==sizeof(random),"vecops exchange random");
    const auto name="/vecops-exchange-"+std::to_string(getuid())+"-"+std::to_string(random);
    own.fd=shm_open(name.c_str(),O_CREAT|O_EXCL|O_RDWR|O_CLOEXEC,0600);
    system_check(own.fd>=0,"vecops exchange shm_open");
    cleanup.name=name;
    system_check(ftruncate(own.fd,header_bytes)==0,"vecops exchange size");
  });
  const auto names=c.exchange(cleanup.name);
  prepare_phase("control mapping",[&] {
    s->peers.reserve(c.size);
    for(int rank=0;rank<c.size;++rank) {
      Mapping mapping;
      mapping.fd=rank==c.rank?own.fd:shm_open(names.at(rank).c_str(),O_RDWR|O_CLOEXEC,0);
      if(rank==c.rank)own.fd=-1;
      system_check(mapping.fd>=0,"vecops exchange import");
      auto* control=mmap(nullptr,header_bytes,PROT_READ|PROT_WRITE,MAP_SHARED,mapping.fd,0);
      system_check(control!=MAP_FAILED,"vecops exchange control");
      mapping.header={static_cast<char*>(control),c.control_stride};
      if (rank == c.rank) std::memset(control, 0, (2 + slots) * c.control_stride);
      s->peers.push_back(std::move(mapping));
    }
    s->publication_barriers.bind(c.barrier_plan,s->peers,c.rank,
                                slots*((s->graph_owned || !s->copy_schedule.push_waves.empty())?2:1));
  });
  auto& local=s->peers[c.rank];
  prepare_phase("backing admission",[&] {
    if(workspace.backing) {
      payloads(local.header)[0]=c.payload->describe(*workspace.backing,workspace.offset,producer_total);
      s->root.backing=std::move(workspace.backing);
    } else {
      s->root=c.payload->allocate(producer_total,payloads(local.header)[0]);
    }
  },true);
  prepare_phase("backing mapping",[&] {
    s->producer.reserve(*c.payload,producer_total);s->consumer.reserve(*c.payload,consumer_total);
    std::vector<std::shared_ptr<mm::SharedBacking>> imported;
    for(auto& peer:s->peers)imported.push_back(c.payload->import(payloads(peer.header)[0]));
    const bool source=placement==PagePlacement::Source;
    if(source)
      s->producer.map(*c.payload,0,producer_total,imported[c.rank],0,true);
    else
      s->consumer.map(*c.payload,0,consumer_total,imported[c.rank],0,false);
    auto stripe_offset=[&](size_t peer,size_t run,size_t peers,bool interleaved) {
      return interleaved?(run*peers+peer)*stripe:peer*s->stride+run*stripe;
    };
    for(uint32_t slot=0;slot<slots;++slot) {
      const size_t backing=slot*s->producer_slab;
      for(int peer=0;peer<c.size;++peer) {
        for(size_t run=0;run<runs;++run) {
          if(source) {
            const size_t offset=slot*s->consumer_slab+stripe_offset(peer,run,c.size,layout.interleaved_consumer);
            const size_t from=backing+stripe_offset(gather?0:c.rank,run,s->producer_count,layout.interleaved_producer);
            s->consumer.map(*c.payload,offset,stripe,imported[peer],from,false);
          } else {
            const size_t offset=backing+stripe_offset(peer,run,c.size,layout.interleaved_producer);
            const size_t to=backing+stripe_offset(c.rank,run,c.size,layout.interleaved_consumer);
            s->producer.map(*c.payload,offset,stripe,imported[peer],to,true);
          }
        }
      }
    }
    // Fault both alias page tables cold. Physical pages were already placed by
    // their owners; these reads do not move pages or make a second payload copy.
    volatile unsigned char touched=0;
    for(size_t i=0;i<producer_total;i+=page)
      touched=static_cast<unsigned char>(touched^s->producer.address[i]);
    for(size_t i=0;i<consumer_total;i+=page)
      touched=static_cast<unsigned char>(touched^s->consumer.address[i]);
    (void)touched;
  });
  auto result=std::shared_ptr<ExchangeBuffer>(new ExchangeBuffer(std::move(s)));
  c.exchanges.push_back(result);return result;
}
void ExchangeBuffer::close() {
  auto& s=*state_;
  std::lock_guard close_lock(s.close_mutex);
  if(s.closed)return;
  std::vector<std::unique_lock<std::mutex>> locks;
  for(uint32_t slot=0;slot<s.count;++slot)locks.emplace_back(s.mutex[slot]);
  if(std::any_of(s.phase.begin(),s.phase.end(),[](auto p){return p!=0;}))
    throw std::runtime_error("cannot close exchange with active producer/consumer leases");
  // Closing certifies that local readers/writers have stopped. Drop every
  // imported alias before acknowledging, so the final owner can refund roots.
  s.unbind_local();
  s.finish_unbinding();
}

} // namespace vecops::comm
