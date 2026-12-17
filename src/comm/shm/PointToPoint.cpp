// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#include "Group.h"

#include <limits>
#include <set>

namespace vecops::comm {
using namespace shm;

namespace {
using Message = PointToPointState::PendingMessage;
using Slot = PointToPointState::Slot;
using Clock = std::chrono::steady_clock;

struct MessageWire {
  uint64_t bytes=0,type=0;
  PayloadWire backing;
};
struct ArenaWire {
  PayloadWire backing;
  size_t small_slots=0, small_bytes=0, slots=0, bytes=0;
};
struct Publication {
  uint64_t epoch, peer, tag, sequence, bytes, type;
};
static_assert(sizeof(Publication)<=sizeof(Header::Publication));

size_t align_bytes(size_t bytes,size_t alignment) {
  return mul(add(bytes,alignment-1)/alignment,alignment);
}
size_t slot_stride(size_t bytes,size_t stride) {
  return align_bytes(add(bytes,2*stride),stride);
}
uint64_t* consumed(Slot slot,size_t stride) {
  return reinterpret_cast<uint64_t*>(slot.address+stride);
}
Publication& publication(Slot slot) {
  return *reinterpret_cast<Publication*>(slot.address);
}
std::vector<Slot> describe_slots(char* address,const ArenaWire& wire,size_t stride) {
  std::vector<Slot> result;
  result.reserve(add(wire.small_slots,wire.slots));
  size_t offset=0;
  auto add_slots=[&](size_t count,size_t capacity) {
    for(size_t index=0;index<count;++index) {
      result.push_back({address+offset,capacity});
      offset=add(offset,slot_stride(capacity,stride));
    }
  };
  add_slots(wire.small_slots,wire.small_bytes);
  add_slots(wire.slots,wire.bytes);
  if(offset>wire.backing.bytes)throw std::runtime_error("point-to-point staging descriptor exceeds backing");
  return result;
}
std::string message_key(int source,int destination,int tag,uint64_t sequence) {
  return "vecops-comm/p2p/"+std::to_string(source)+"/"+std::to_string(destination)+"/"+
      std::to_string(tag)+"/"+std::to_string(sequence);
}
struct MessageWork {
  std::mutex mutex;
  std::function<bool()> advance;
  std::function<void()> abandon;
  Clock::time_point deadline;
  std::exception_ptr failure;
  ~MessageWork(){if(abandon)abandon();}
  bool test() {
    std::lock_guard lock(mutex);
    if(advance) {
      try {
        if(!advance()) {
          if(Clock::now()<deadline)return false;
          throw std::runtime_error("vecops point-to-point timeout");
        }
      } catch(...) {failure=std::current_exception();abandon();}
      abandon={};
      advance={};
    }
    if(failure)std::rethrow_exception(failure);
    return true;
  }
  void wait() {
    size_t spin=0;
    while(!test()) {
      hint();
      if((++spin&1023)==0)std::this_thread::yield();
    }
  }
};
PointToPointRequest message_work(std::function<bool()> advance,std::function<void()> abandon,
                                uint64_t timeout_ms) {
  auto work=std::make_shared<MessageWork>();
  PointToPointRequest result{[work]{return work->test();},[work]{work->wait();}};
  work->advance=std::move(advance);
  work->abandon=std::move(abandon);
  work->deadline=Clock::now()+std::chrono::milliseconds(timeout_ms);
  return result;
}
} // namespace

void Communicator::State::validate_message_peer(int peer,int tag) const {
  if(peer<0 || peer>=size || peer==rank || tag<0)
    throw std::invalid_argument("invalid vecops point-to-point peer or tag");
  if(load(&peers[peer].header.termination().aborted))
    throw std::runtime_error("vecops point-to-point peer aborted");
  if(closed || load(&peers[rank].header.termination().aborted))
    throw std::runtime_error("vecops point-to-point communicator is stopped");
}

void Communicator::State::wait_message_epoch(const uint64_t* token,uint64_t expected,int peer) {
  const auto deadline=Clock::now()+std::chrono::milliseconds(options.timeout_ms);
  size_t spin=0;
  while(load(token)<expected) {
    hint();
    if((++spin&1023)==0) {
      validate_message_peer(peer,0);
      if(Clock::now()>deadline)
        throw std::runtime_error("vecops prepared point-to-point timeout");
      if((spin&65535)==0)std::this_thread::yield();
    }
  }
}

void Communicator::State::prepare_eager_messages(size_t small_slots,size_t small_bytes,
                                                 size_t slots,size_t bytes) {
  constexpr std::string_view phase="vecops-p2p-arena/v1:";
  Root next;
  ArenaWire wire{{},small_slots,small_bytes,slots,bytes};
  std::string descriptor;
  try {
    const auto storage=add(mul(small_slots,slot_stride(small_bytes,control_stride)),
                           mul(slots,slot_stride(bytes,control_stride)));
    if(storage) {
      next=payload->allocate(align_bytes(storage,payload->page),wire.backing);
      const auto address=static_cast<char*>(take(next.allocation->data()));
      for(const auto& slot:describe_slots(address,wire,control_stride)) {
        store(&publication(slot).epoch,0);
        store(consumed(slot,control_stride),0);
      }
    }
    descriptor.assign(reinterpret_cast<const char*>(&wire),sizeof(wire));
  } catch(const std::exception& error) {descriptor="error:"+std::string(error.what());}
  const auto descriptors=exchange(std::string(phase)+descriptor);
  if(descriptors.size()!=static_cast<size_t>(size))
    throw std::runtime_error("point-to-point staging agreement misses a rank");
  for(const auto& item:descriptors)
    if(!item.starts_with(phase) || item.size()!=phase.size()+sizeof(wire))
      throw std::runtime_error("point-to-point staging allocation failed: "+item);

  std::vector<PointToPointState::Source> sources(size);
  bool discard_confirmed=false;
  try {
    std::string error;
    try {
      for(int peer=0;peer<size;++peer) {
        ArenaWire remote;
        std::memcpy(&remote,descriptors[peer].data()+phase.size(),sizeof(remote));
        if(!remote.backing.bytes) {
          if(remote.small_slots || remote.slots)
            throw std::runtime_error("point-to-point staging has no backing");
          continue;
        }
        auto& local=sources[peer];
        char* address;
        if(peer==rank) {
          address=static_cast<char*>(take(next.allocation->data()));
        } else {
          local.window=std::make_unique<PayloadWindow>();
          local.window->reserve(*payload,remote.backing.bytes);
          local.window->map(*payload,0,remote.backing.bytes,payload->import(remote.backing),0,true);
          address=local.window->address;
        }
        local.slots=describe_slots(address,remote,control_stride);
      }
    } catch(const std::exception& exception) {error=exception.what();}
    const auto mapping=exchange(std::string(phase)+"mapped:"+error);
    auto failed=std::find_if(mapping.begin(),mapping.end(),[&](const auto& item){
      return item!=std::string(phase)+"mapped:";
    });
    if(mapping.size()!=static_cast<size_t>(size) || failed!=mapping.end()) {
      sources.clear();
      const auto discard=std::string(phase)+"new-mappings-discarded";
      const auto discarded=exchange(discard);
      discard_confirmed=discarded.size()==static_cast<size_t>(size) &&
          std::all_of(discarded.begin(),discarded.end(),[&](const auto& item){return item==discard;});
      throw std::runtime_error("point-to-point staging mapping failed: "+
          (failed==mapping.end()?std::string("incomplete mapping agreement"):*failed));
    }
    // Imports of the old arena end on every rank before its physical charge
    // can be released. Pending receive leases were rejected before entry.
    p2p.eager_sources.clear();
    const auto retired=exchange(std::string(phase)+"old-mappings-retired");
    if(retired.size()!=static_cast<size_t>(size) || std::any_of(retired.begin(),retired.end(),[&](const auto& item){
      return item!=std::string(phase)+"old-mappings-retired";
    }))throw std::runtime_error("point-to-point staging retirement agreement failed");
  } catch(...) {
    // If preparation was interrupted, peers may retain unproven aliases.
    if(!next.backing.empty() && !discard_confirmed)retain_unproven({std::move(next)},payload->runtime);
    throw;
  }
  p2p.eager_root=std::move(next);
  p2p.eager_sources=std::move(sources);
  stats.p2p_staging_slots=add(small_slots,slots);
}

void Communicator::State::retire_overflow_messages() {
  for(auto item=p2p.dynamic_message_roots.begin();item!=p2p.dynamic_message_roots.end();) {
    if(auto acknowledgment=p2p.mailbox.poll(item->acknowledgment)) {
      if(*acknowledgment!="1")throw std::runtime_error("invalid point-to-point retirement receipt");
      p2p.mailbox.erase(item->acknowledgment);
      item=p2p.dynamic_message_roots.erase(item);
    } else ++item;
  }
}

bool Communicator::State::has_eager_publications() {
  retire_overflow_messages();
  if(!p2p.dynamic_message_roots.empty())return true;
  if(p2p.eager_sources.empty())return false;
  return std::any_of(p2p.eager_sources[rank].slots.begin(),p2p.eager_sources[rank].slots.end(),
     [&](auto slot){return load(&publication(slot).epoch)!=load(consumed(slot,control_stride));});
}

void Communicator::prepare_point_to_point(size_t max_payload_bytes,uint32_t slots) {
  auto& c=*state_;
  std::lock_guard lock(c.mutex);
  constexpr std::string_view phase="vecops-p2p-prepare/v2:";
  const bool unchanged=c.p2p.max_message_payload==max_payload_bytes && c.stats.p2p_staging_slots==slots;
  std::string state=unchanged?"unchanged":"replace";
  try {
    if(c.closed || c.sealed || load(&c.peers[c.rank].header.termination().aborted))
      throw std::runtime_error("point-to-point staging requires an open unsealed communicator");
    if(c.p2p.messages_pending || c.has_eager_publications())
      throw std::runtime_error("point-to-point staging requires retired payloads and completed work");
  } catch(const std::exception& error) {state="error:"+std::string(error.what());}
  const auto result=c.exchange(std::string(phase)+state);
  if(result.size()!=static_cast<size_t>(c.size))
    throw std::runtime_error("point-to-point staging preparation misses a rank");
  for(const auto& item:result)
    if(item!=std::string(phase)+"unchanged" && item!=std::string(phase)+"replace")
      throw std::runtime_error("point-to-point staging preparation failed: "+item);
  if(std::all_of(result.begin(),result.end(),[&](const auto& item){return item==std::string(phase)+"unchanged";}))
    return;
  try {
    c.prepare_eager_messages(0,0,slots,max_payload_bytes);
    c.p2p.max_message_payload=max_payload_bytes;
  } catch(...) {abort();throw;}
}

void Communicator::prepare_point_to_point_edges(const std::vector<PointToPointEdge>& edges,
                                                bool graph_payloads) {
  auto& c=*state_;
  std::lock_guard lock(c.mutex);
  std::string signature=graph_payloads?"vecops/p2p-pair/v2/graph;":"vecops/p2p-pair/v2/snapshot;";
  for(const auto& edge:edges) {
    signature+=std::to_string(edge.source)+":"+std::to_string(edge.destination)+":"+
        std::to_string(edge.tag)+":"+std::to_string(edge.bytes)+":"+std::to_string(edge.type)+";";
  }
  const bool reuse=edges==c.p2p.paired_edges && graph_payloads==c.p2p.paired_graph_payloads;
  const auto pending_publication=std::any_of(c.p2p.paired_messages.begin(),c.p2p.paired_messages.end(),
      [&](const auto& entry){
        const auto& message=entry.second;
        return !message.root.backing.empty() && message.sent!=load(
            reinterpret_cast<uint64_t*>(message.address+c.control_stride));
      });
  const bool unavailable=c.p2p.messages_pending || pending_publication || c.closed || (!reuse && c.sealed) ||
      load(&c.peers[c.rank].header.termination().aborted);
  const auto readiness=c.exchange(signature+(unavailable ? "busy" : reuse ? "reuse" : "new"));
  if(readiness.size()!=static_cast<size_t>(c.size))
    throw std::runtime_error("vecops point-to-point edge agreement misses a rank");
  if(std::all_of(readiness.begin(),readiness.end(),[&](const auto& entry){return entry==signature+"reuse";}))
    return;
  if(!std::all_of(readiness.begin(),readiness.end(),[&](const auto& entry){return entry==signature+"new";}))
    throw std::runtime_error("vecops point-to-point edge agreement failed or work is outstanding");

  decltype(c.p2p.paired_messages) prepared;
  std::vector<PayloadWire> wires(edges.size());
  std::string result;
  try {
    std::set<std::tuple<int,int,int>> keys;
    for(size_t index=0;index<edges.size();++index) {
      const auto& edge=edges[index];
      const auto key=std::tuple(edge.source,edge.destination,edge.tag);
      if(edge.source<0 || edge.source>=c.size || edge.destination<0 || edge.destination>=c.size ||
         edge.source==edge.destination || edge.tag<0 || !keys.insert(key).second)
        throw std::invalid_argument("invalid or duplicate vecops point-to-point edge");
      if(edge.source!=c.rank && edge.destination!=c.rank)continue;
      auto& message=prepared[key];
      message.bytes=edge.bytes;
      message.type=edge.type;
      if(edge.source==c.rank) {
        auto size=add(edge.bytes,c.paired_message_offset());
        const auto page=c.payload->page;
        size=mul(add(size,page-1)/page,page);
        message.root=c.payload->allocate(size,wires[index]);
        message.address=static_cast<char*>(take(message.root.allocation->data()));
        store(reinterpret_cast<uint64_t*>(message.address),0);
        store(reinterpret_cast<uint64_t*>(message.address+c.control_stride),0);
      }
    }
    if(!wires.empty())
      result.assign(reinterpret_cast<const char*>(wires.data()),wires.size()*sizeof(PayloadWire));
  } catch(const std::exception& error) {result=error.what();}
  auto retain_new_roots=[&] {
    std::vector<Root> roots;
    for(auto& [key,message]:prepared) {
      message.read_window.reset();
      message.window.reset();
      if(!message.root.backing.empty())roots.push_back(std::move(message.root));
    }
    if(!roots.empty())retain_unproven(std::move(roots),c.payload->runtime);
    abort();
  };
  std::vector<std::string> publications;
  try {
    publications=c.exchange(result);
    if(publications.size()!=static_cast<size_t>(c.size))
      throw std::runtime_error("vecops point-to-point edge publication misses a rank");
  } catch(...) {retain_new_roots();throw;}
  for(const auto& row:publications)
    if(row.size()!=wires.size()*sizeof(PayloadWire))
      throw std::runtime_error("vecops point-to-point edge allocation failed: "+row);

  std::string map_error;
  try {
    for(size_t index=0;index<edges.size();++index) {
      const auto& edge=edges[index];
      if(edge.destination!=c.rank)continue;
      PayloadWire wire;
      std::memcpy(&wire,publications[edge.source].data()+index*sizeof(wire),sizeof(wire));
      auto& message=prepared.at({edge.source,edge.destination,edge.tag});
      message.window=std::make_unique<PayloadWindow>();
      message.window->reserve(*c.payload,wire.bytes);
      auto backing=c.payload->import(wire);
      message.window->map(*c.payload,0,wire.bytes,backing,0,true);
      message.address=message.window->address;
      if(graph_payloads) {
        // The protocol updates its ACK through the control mapping. The tensor
        // given to consumer kernels uses a separate read-only virtual mapping.
        message.read_window=std::make_unique<PayloadWindow>();
        message.read_window->reserve(*c.payload,wire.bytes);
        message.read_window->map(*c.payload,0,wire.bytes,std::move(backing),0,false);
      }
    }
  } catch(const std::exception& error) {map_error=error.what();}
  std::string mapping_failure;
  try {
    const auto mapped=c.exchange(map_error);
    if(mapped.size()!=static_cast<size_t>(c.size))
      throw std::runtime_error("vecops point-to-point edge mapping misses a rank");
    const auto failure=std::ranges::find_if(mapped,[](const auto& error){return !error.empty();});
    if(failure!=mapped.end()) {
      mapping_failure=*failure;
      for(auto& [key,message]:prepared) {
        message.read_window.reset();
        message.window.reset();
      }
      const std::string discarded="vecops/p2p-pair/v2/new-mappings-discarded";
      const auto peers=c.exchange(discarded);
      if(peers.size()!=static_cast<size_t>(c.size) ||
          std::ranges::any_of(peers,[&](const auto& peer){return peer!=discarded;}))
        throw std::runtime_error("vecops point-to-point edge mapping rollback is incomplete");
    }
  } catch(...) {retain_new_roots();throw;}
  if(!mapping_failure.empty())
    throw std::runtime_error("vecops point-to-point edge mapping failed: "+mapping_failure);
  for(auto& [key,message]:c.p2p.paired_messages) {
    message.read_window.reset();
    message.window.reset();
  }
  const std::string stopped="vecops/p2p-pair/v2/stopped";
  try {
    const auto peers=c.exchange(stopped);
    if(peers.size()!=static_cast<size_t>(c.size) ||
        std::ranges::any_of(peers,[&](const auto& peer){return peer!=stopped;}))
      throw std::runtime_error("vecops point-to-point edge replacement order mismatch");
  } catch(...) {retain_new_roots();throw;}
  c.p2p.paired_edges=edges;
  c.p2p.paired_messages=std::move(prepared);
  c.p2p.paired_graph_payloads=graph_payloads;
  ++c.p2p.paired_generation;
  c.stats.p2p_prepared_edges=c.p2p.paired_messages.size();
}
Communicator::PointToPointBinding Communicator::bind_point_to_point(
    int peer,int tag,bool sending,size_t bytes,uint64_t type) {
  auto& c=*state_;
  std::lock_guard lock(c.mutex);
  auto edge=c.p2p.paired_messages.find(sending?std::tuple(c.rank,peer,tag):std::tuple(peer,c.rank,tag));
  if(c.closed || edge==c.p2p.paired_messages.end() || !c.p2p.paired_graph_payloads)
    throw std::invalid_argument("vecops point-to-point graph edge must be prepared first");
  auto& message=edge->second;
  if(message.bytes!=bytes || message.type!=type)
    throw std::invalid_argument("vecops point-to-point graph layout mismatch");
  return {(sending?message.address:message.read_window->address)+c.paired_message_offset(),
          c.p2p.paired_generation};
}
void Communicator::point_to_point_phase(int peer,int tag,bool sending,
    PointToPointBinding binding,PointToPointPhase phase) {
  using Lease=PointToPointState::PairedMessage::Lease;
  auto& c=*state_;
  std::unique_lock lock(c.mutex);
  if(c.closed || binding.generation!=c.p2p.paired_generation ||
     load(&c.peers[c.rank].header.termination().aborted))
    throw std::runtime_error("vecops point-to-point graph binding is stale or stopped");
  auto& message=c.p2p.paired_messages.at(sending?std::tuple(c.rank,peer,tag):std::tuple(peer,c.rank,tag));
  auto* published=reinterpret_cast<uint64_t*>(message.address);
  auto* consumed=reinterpret_cast<uint64_t*>(message.address+c.control_stride);
  auto start=[&](Lease lease) {
    if(message.busy)throw std::runtime_error("vecops point-to-point graph edge is already live");
    message.lease=lease;
    message.busy=true;
    ++c.p2p.messages_pending;
  };
  auto require=[&](Lease lease,bool send_phase) {
    if(message.lease!=lease || sending!=send_phase)
      throw std::runtime_error("vecops point-to-point graph lease is out of order");
  };
  auto finish=[&] {
    message.lease=Lease::idle;
    message.busy=false;
    --c.p2p.messages_pending;
  };
  auto wait=[&](const uint64_t* token,uint64_t epoch) {
    message.lease=Lease::waiting;
    // The live lease pins the mapping during the wait. Other edges may progress.
    lock.unlock();
    c.wait_message_epoch(token,epoch,peer);
    lock.lock();
  };
  try {
    switch(phase) {
    case PointToPointPhase::acquire:
      require(Lease::idle,true);
      start(Lease::writing);
      if(load(consumed)!=message.sent) {
        wait(consumed,message.sent);
        message.lease=Lease::writing;
      }
      break;
    case PointToPointPhase::send:
      require(Lease::writing,true);
      store(published,++message.sent);
      message.lease=Lease::published;
      ++c.stats.sends;c.stats.p2p_send_bytes+=message.bytes;
      ++c.stats.p2p_prepared_sends;++c.stats.p2p_graph_sends;
      break;
    case PointToPointPhase::send_wait:
      require(Lease::published,true);
      wait(consumed,message.sent);
      finish();
      break;
    case PointToPointPhase::recv:
      require(Lease::idle,false);
      start(Lease::posted);
      ++message.received;
      break;
    case PointToPointPhase::recv_ready:
      require(Lease::posted,false);
      wait(published,message.received);
      message.lease=Lease::reading;
      ++c.stats.receives;c.stats.p2p_receive_bytes+=message.bytes;
      ++c.stats.p2p_prepared_receives;++c.stats.p2p_graph_receives;
      break;
    case PointToPointPhase::recv_retire:
      require(Lease::reading,false);
      store(consumed,message.received);
      finish();
      break;
    }
  } catch(...) {abort();throw;}
}
bool Communicator::State::progress_message(Message& message) {
  validate_message_peer(message.peer,message.tag);
  auto& peer=peers[message.peer];
  const auto copy=[&](void* destination,const void* source) {
    if(!message.bytes)return;
    if(message.copy)
      detail::run_cpu_affine_copy(*message.copy,destination,source,executor,options.threads,"shm.p2p_layout_copy");
    else transfers.backend->bytes(destination,source,message.bytes);
  };
  if(message.paired) {
    auto& pair=*message.paired;
    auto* published=reinterpret_cast<uint64_t*>(pair.address);
    auto* acknowledged=reinterpret_cast<uint64_t*>(pair.address+control_stride);
    auto* data=pair.address+paired_message_offset();
    if(message.sending) {
      if(load(&peer.header.termination().stopped))
        throw std::runtime_error("vecops point-to-point peer already stopped");
      if(load(acknowledged)!=pair.sent)return false;
      copy(data,message.source);
      store(published,++pair.sent);
      ++stats.sends;stats.p2p_send_bytes+=message.bytes;
      ++stats.p2p_prepared_sends;
    } else {
      const auto epoch=pair.received+1;
      if(load(published)<epoch) {
        if(load(&peer.header.termination().stopped))
          throw std::runtime_error("vecops point-to-point peer stopped without publishing this message");
        return false;
      }
      copy(message.destination,data);
      store(acknowledged,epoch);
      pair.received=epoch;
      ++stats.receives;stats.p2p_receive_bytes+=message.bytes;
      ++stats.p2p_prepared_receives;
    }
    return true;
  }
  auto& own=peers[rank];
  const auto peer_id=static_cast<uint64_t>(message.peer);
  const auto tag=static_cast<uint64_t>(message.tag);
  if(message.sending) {
    if(load(&peer.header.termination().stopped))
      throw std::runtime_error("vecops point-to-point peer already stopped");
    // The shared count changes only after the receiver closes the overflow
    // mapping and publishes its acknowledgment. No Store check is needed
    // unless at least one of our outstanding roots can have retired.
    if(!p2p.dynamic_message_roots.empty() &&
       load(&own.header.point_to_point().overflow_pending)<p2p.dynamic_message_roots.size())
      retire_overflow_messages();
    bool fits=false;
    if(!p2p.eager_sources.empty())for(const auto& slot:p2p.eager_sources[rank].slots) {
      if(message.bytes>slot.capacity)continue;
      fits=true;
      auto& header=publication(slot);
      const auto epoch=load(&header.epoch);
      if(epoch!=load(consumed(slot,control_stride)))continue;
      if(epoch==std::numeric_limits<uint64_t>::max())
        throw std::overflow_error("vecops point-to-point publication generation overflow");
      copy(slot.address+paired_message_offset(),message.source);
      store(&header.peer,peer_id);
      store(&header.tag,tag);
      store(&header.sequence,message.sequence);
      store(&header.bytes,message.bytes);
      store(&header.type,message.type);
      store(&header.epoch,epoch+1);
      ++stats.sends;stats.p2p_send_bytes+=message.bytes;
      return true;
    }

    if(p2p.max_message_payload || sealed) {
      if(!fits)throw std::runtime_error("point-to-point send exceeds prepared payload bound");
      return false;
    }
    // Oversized or temporarily oversubscribed unprepared sends keep the
    // overflow protocol. The normal rank-owned slots never consult the Store.
    if(!p2p.mailbox.publish || !p2p.mailbox.poll || !p2p.mailbox.erase)
      throw std::runtime_error("point-to-point send requires staging for this payload");
    const auto key=message_key(rank,message.peer,message.tag,message.sequence);
    MessageWire wire{message.bytes,message.type,{}};
    const auto capacity=align_bytes(add(message.bytes,message_offset()),payload->page);
    auto root=payload->allocate(capacity,wire.backing);
    auto* address=static_cast<char*>(take(root.allocation->data()));
    copy(address+message_offset(),message.source);
    store(reinterpret_cast<uint64_t*>(address),1);
    // Keep the backing before advertising it: a failing Store operation
    // gives no proof that no receiver saw the key.
    p2p.dynamic_message_roots.push_back({std::move(root),key+"/done"});
    __atomic_fetch_add(&own.header.point_to_point().overflow_pending,1,__ATOMIC_RELEASE);
    p2p.mailbox.publish(key,std::string(reinterpret_cast<const char*>(&wire),sizeof(wire)));
    ++stats.p2p_dynamic_allocations;
    ++stats.sends;stats.p2p_send_bytes+=message.bytes;
    return true;
  }

  if(!p2p.eager_sources.empty())for(const auto& slot:p2p.eager_sources[message.peer].slots) {
    const auto& header=publication(slot);
    auto* acknowledged=consumed(slot,control_stride);
    const auto epoch=load(&header.epoch);
    if(epoch<=load(acknowledged) || load(&header.peer)!=static_cast<uint64_t>(rank) ||
       load(&header.tag)!=tag || load(&header.sequence)!=message.sequence)continue;
    const auto bytes=load(&header.bytes), type=load(&header.type);
    // A slot for another receiver can be recycled concurrently. The
    // second generation/ACK read validates this descriptor snapshot.
    if(epoch!=load(&header.epoch) || epoch<=load(acknowledged))continue;
    if(bytes!=message.bytes || type!=message.type || bytes>slot.capacity)
      throw std::runtime_error("vecops point-to-point dtype or size mismatch");
    copy(message.destination,slot.address+paired_message_offset());
    store(acknowledged,epoch);
    ++stats.receives;stats.p2p_receive_bytes+=bytes;
    return true;
  }

  if(load(&peer.header.point_to_point().overflow_pending)) {
    const auto key=message_key(message.peer,rank,message.tag,message.sequence);
    if(auto value=p2p.mailbox.poll(key)) {
      MessageWire wire;
      if(value->size()!=sizeof(wire))throw std::runtime_error("invalid vecops point-to-point descriptor");
      std::memcpy(&wire,value->data(),sizeof(wire));
      if(wire.bytes!=message.bytes || wire.type!=message.type || wire.backing.bytes<add(wire.bytes,message_offset()))
        throw std::runtime_error("vecops point-to-point dtype or size mismatch");
      {
        PayloadWindow window;
        window.reserve(*payload,wire.backing.bytes);
        window.map(*payload,0,wire.backing.bytes,payload->import(wire.backing),0,false);
        if(load(reinterpret_cast<uint64_t*>(window.address))!=1)
          throw std::runtime_error("vecops point-to-point payload is not published");
        copy(message.destination,window.address+message_offset());
      }
      p2p.mailbox.erase(key);
      p2p.mailbox.publish(key+"/done","1");
      __atomic_fetch_sub(&peer.header.point_to_point().overflow_pending,1,__ATOMIC_RELEASE);
      ++stats.receives;stats.p2p_receive_bytes+=message.bytes;
      return true;
    }
  }
  if(load(&peer.header.termination().stopped))
    throw std::runtime_error("vecops point-to-point peer stopped without publishing this message");
  return false;
}

PointToPointRequest Communicator::eager_message(int peer,int tag,const void* source,void* destination,
                                               size_t bytes,uint64_t type,bool sending,
                                               std::shared_ptr<const detail::CpuAffineCopy> copy) {
  auto& c=*state_;
  std::unique_lock lock(c.mutex);
  c.validate_message_peer(peer,tag);
  auto edge=c.p2p.paired_messages.find(sending?std::tuple(c.rank,peer,tag):std::tuple(peer,c.rank,tag));
  auto* paired=edge==c.p2p.paired_messages.end()?nullptr:&edge->second;
  if(paired && (paired->bytes!=bytes || paired->type!=type || paired->busy)) {
    abort();
    throw std::invalid_argument("vecops prepared point-to-point layout mismatch or live edge reuse");
  }
  auto* sequence=paired?nullptr:&c.p2p.message_sequences[{sending,peer,tag}];
  if(sequence && *sequence==std::numeric_limits<uint64_t>::max())
    throw std::overflow_error("vecops point-to-point message sequence overflow");
  auto message=std::make_shared<Message>(Message{
      peer,tag,sequence?*sequence:0,type,bytes,source,destination,sending,paired,std::move(copy)});
  auto owner=shared_from_this();
  auto abandon=[owner,message] {
    auto& state=*owner->state_;
    std::lock_guard lock(state.mutex);
    if(message->complete)return;
    owner->abort();
    if(message->paired)message->paired->busy=false;
    state.p2p.pending.remove(message);
    --state.p2p.messages_pending;
  };
  auto advance=[owner,message] {
    auto& state=*owner->state_;
    std::lock_guard lock(state.mutex);
    auto& pending=state.p2p.pending;
    auto complete=[&](auto item) {
      auto& target=**item;
      try {if(!state.progress_message(target))return false;}
      catch(...) {target.error=std::current_exception();owner->abort();}
      target.complete=true;
      if(target.paired)target.paired->busy=false;
      pending.erase(item);
      --state.p2p.messages_pending;
      return true;
    };
    if(!message->complete) {
      // A later send for the same peer/tag cannot occupy the only free
      // fitting slot while the receiver is expecting its predecessor.
      auto next=std::find_if(pending.begin(),pending.end(),[&](const auto& item){
        return item==message || (message->sending && item->sending &&
            item->peer==message->peer && item->tag==message->tag);
      });
      if(!complete(next)) {
        // Return credit while waiting for a send slot or a later receive.
        // With one slot the peer may be blocked behind an earlier message
        // even when the caller waits for the newer receive first.
        for(auto item=pending.begin();item!=pending.end();++item)
          if(*item!=message && !(*item)->sending && complete(item))break;
      }
    }
    if(message->error)std::rethrow_exception(message->error);
    return message->complete;
  };
  c.p2p.pending.push_back(message);
  PointToPointRequest request;
  try {request=message_work(std::move(advance),std::move(abandon),c.options.timeout_ms);}
  catch(...) {c.p2p.pending.pop_back();throw;}
  if(sequence)++*sequence;
  if(paired)paired->busy=true;
  ++c.p2p.messages_pending;
  lock.unlock();
  if(sending)request.wait();
  return request;
}

PointToPointRequest Communicator::send(int peer,int tag,const void* data,size_t bytes,uint64_t type) {
  if(bytes && !data)throw std::invalid_argument("missing vecops point-to-point source");
  return eager_message(peer,tag,data,nullptr,bytes,type,true);
}

PointToPointRequest Communicator::recv(int peer,int tag,void* data,size_t bytes,uint64_t type) {
  if(bytes && !data)throw std::invalid_argument("missing vecops point-to-point destination");
  return eager_message(peer,tag,nullptr,data,bytes,type,false);
}

PointToPointRequest Communicator::send(int peer,int tag,const void* data,const Layout& layout,uint64_t type) {
  auto copy=detail::prepare_cpu_affine_copy(layout,state_->options,true);
  const auto bytes=detail::cpu_affine_copy_bytes(*copy);
  if(bytes && !data)throw std::invalid_argument("missing vecops point-to-point source");
  return eager_message(peer,tag,data,nullptr,bytes,type,true,std::move(copy));
}

PointToPointRequest Communicator::recv(int peer,int tag,void* data,const Layout& layout,uint64_t type) {
  auto copy=detail::prepare_cpu_affine_copy(layout,state_->options,false);
  const auto bytes=detail::cpu_affine_copy_bytes(*copy);
  if(bytes && !data)throw std::invalid_argument("missing vecops point-to-point destination");
  return eager_message(peer,tag,nullptr,data,bytes,type,false,std::move(copy));
}

} // namespace vecops::comm
