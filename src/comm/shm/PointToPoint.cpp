// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#include "Group.h"

#include <numeric>
#include <set>

namespace vecops::comm {
using namespace shm;

namespace {
struct MessageWire {
  uint64_t bytes=0,type=0;
  PayloadWire backing;
};
struct MessageWork {
  std::mutex mutex;
  std::function<void()> run;
  std::function<void()> abandon;
  std::exception_ptr failure;
  ~MessageWork(){if(abandon)abandon();}
  void wait() {
    std::lock_guard lock(mutex);
    if(run) {
      abandon={};
      try {run();} catch(...) {failure=std::current_exception();}
      run={};
    }
    if(failure)std::rethrow_exception(failure);
  }
};
std::function<void()> message_wait(std::function<void()> run,std::function<void()> abandon) {
  auto work=std::make_shared<MessageWork>();
  work->run=std::move(run);
  work->abandon=std::move(abandon);
  return [work=std::move(work)] {work->wait();};
}

} // namespace

std::string Communicator::State::next_message(bool sending,int peer,int tag) {
    if(!p2p.mailbox.publish || !p2p.mailbox.poll || !p2p.mailbox.erase)
      throw std::logic_error("vecops point-to-point requires a mailbox");
    if(peer<0 || peer>=size || peer==rank || tag<0)
      throw std::invalid_argument("invalid vecops point-to-point peer or tag");
    if(closed || load(&peers[rank].header.termination().aborted) || load(&peers[peer].header.termination().aborted))
      throw std::runtime_error("vecops communicator is stopped");
    auto& counter=p2p.message_sequences[{sending,peer,tag}];
    return "vecops-comm/p2p/"+std::to_string(sending?rank:peer)+"/"+
      std::to_string(sending?peer:rank)+"/"+std::to_string(tag)+"/"+std::to_string(counter++);
  }
std::string Communicator::State::wait_message(const std::string& key) {
    const auto until=std::chrono::steady_clock::now()+std::chrono::milliseconds(options.timeout_ms);
    auto delay=std::chrono::microseconds(20);
    do {
      for(auto& peer:peers)
        if(load(&peer.header.termination().aborted))throw std::runtime_error("vecops point-to-point peer aborted");
      if(auto message=p2p.mailbox.poll(key))return std::move(*message);
      std::this_thread::sleep_for(delay);
      delay=std::min(delay*2,std::chrono::microseconds(250));
    } while(std::chrono::steady_clock::now()<until);
    throw std::runtime_error("vecops point-to-point timeout");
  }
  void Communicator::State::wait_message_epoch(const uint64_t* token,uint64_t expected,int peer) {
    const auto deadline=std::chrono::steady_clock::now()+std::chrono::milliseconds(options.timeout_ms);
    size_t spin=0;
    while(load(token)<expected) {
      hint();
      if((++spin&1023)==0) {
        if(load(&peers[peer].header.termination().aborted) || load(&peers[rank].header.termination().aborted))
          throw std::runtime_error("vecops prepared point-to-point peer aborted");
        if(std::chrono::steady_clock::now()>deadline)
          throw std::runtime_error("vecops prepared point-to-point timeout");
        if((spin&65535)==0)std::this_thread::yield();
      }
    }
  }

void Communicator::prepare_point_to_point(size_t max_payload_bytes,uint32_t slots) {
  auto& c=*state_;
  std::lock_guard lock(c.mutex);
  std::vector<PointToPointState::MessageSlot> replacements;
  std::string status;
  const bool unchanged=c.p2p.max_message_payload && *c.p2p.max_message_payload>=max_payload_bytes &&
      c.p2p.message_slots.size()>=slots;
  try {
    if(c.closed || c.sealed || load(&c.peers[c.rank].header.termination().aborted))
      throw std::runtime_error("point-to-point staging requires an open unsealed communicator");
    if(c.p2p.messages_pending)
      throw std::runtime_error("point-to-point staging requires completed work");
    if(!unchanged) {
      replacements.resize(slots);
      const auto page=c.payload->page;
      const auto capacity=mul(add(add(max_payload_bytes,c.message_offset()),page-1)/page,page);
      for(auto& entry:replacements)
        entry.root=c.payload->allocate(capacity,entry.wire);
    }
  } catch(const std::exception& error) {status=error.what();}
  constexpr std::string_view prefix="vecops-p2p-staging/v1:";
  const auto results=c.exchange(std::string(prefix)+status);
  for(size_t rank=0;rank<results.size();++rank) {
    if(!results[rank].starts_with(prefix))
      throw std::runtime_error("point-to-point staging preparation order mismatch on rank "+std::to_string(rank));
    if(results[rank].size()!=prefix.size())
      throw std::runtime_error("point-to-point staging preparation failed on rank "+
          std::to_string(rank)+": "+results[rank].substr(prefix.size()));
  }
  if(!unchanged) {
    c.p2p.message_slots=std::move(replacements);
    c.p2p.max_message_payload=max_payload_bytes;
    c.stats.p2p_staging_slots=c.p2p.message_slots.size();
  }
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
  const bool unavailable=c.p2p.messages_pending || c.closed || (!reuse && c.sealed) ||
      load(&c.peers[c.rank].header.termination().aborted);
  const auto readiness=c.exchange(signature+(unavailable ? "busy" : reuse ? "reuse" : "new"));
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
  const auto publications=c.exchange(result);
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
  const auto mapped=c.exchange(map_error);
  for(const auto& error:mapped)
    if(!error.empty())throw std::runtime_error("vecops point-to-point edge mapping failed: "+error);
  for(auto& [key,message]:c.p2p.paired_messages) {
    message.read_window.reset();
    message.window.reset();
  }
  const std::string stopped="vecops/p2p-pair/v1/stopped";
  for(const auto& status:c.exchange(stopped))
    if(status!=stopped)throw std::runtime_error("vecops point-to-point edge replacement order mismatch");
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
// The caller holds the communicator mutex until the Work has been registered.
std::function<void()> Communicator::paired_work(int peer,int tag,const void* source,void* destination,
                                               size_t bytes,uint64_t type,bool sending) {
  auto& c=*state_;
  auto edge=c.p2p.paired_messages.find(sending?std::tuple(c.rank,peer,tag):std::tuple(peer,c.rank,tag));
  if(edge==c.p2p.paired_messages.end())return {};
  auto& message=edge->second;
  if(c.closed || load(&c.peers[c.rank].header.termination().aborted))
    throw std::runtime_error("vecops prepared point-to-point communicator is stopped");
  if(message.bytes!=bytes || message.type!=type || message.busy) {
    abort();
    throw std::invalid_argument("vecops prepared point-to-point layout mismatch or live edge reuse");
  }
  const auto epoch=sending?++message.sent:++message.received;
  auto* published=reinterpret_cast<uint64_t*>(message.address);
  auto* consumed=reinterpret_cast<uint64_t*>(message.address+c.control_stride);
  auto* payload=message.address+c.paired_message_offset();
  if(sending) {
    if(bytes)c.transfers.backend->bytes(payload,source,bytes);
    store(published,epoch);
    ++c.stats.sends;c.stats.p2p_send_bytes+=bytes;
    ++c.stats.p2p_prepared_sends;
  }
  message.busy=true;
  ++c.p2p.messages_pending;
  auto release=[owner=shared_from_this(),&message] {
    auto& state=*owner->state_;
    std::lock_guard guard(state.mutex);
    message.busy=false;
    --state.p2p.messages_pending;
  };
  auto abandon=[owner=shared_from_this(),release] {owner->abort();release();};
  return message_wait([owner=shared_from_this(),published,consumed,payload,peer,epoch,
                       destination,bytes,sending,release,abandon] {
    auto& state=*owner->state_;
    try {
      state.wait_message_epoch(sending?consumed:published,epoch,peer);
      if(!sending) {
        if(bytes)state.transfers.backend->bytes(destination,payload,bytes);
        store(consumed,epoch);
        std::lock_guard guard(state.mutex);
        ++state.stats.receives;state.stats.p2p_receive_bytes+=bytes;
        ++state.stats.p2p_prepared_receives;
      }
    } catch(...) {abandon();throw;}
    release();
  },abandon);
}
std::function<void()> Communicator::send(int peer,int tag,const void* data,size_t bytes,uint64_t type) {
  if(bytes && !data)throw std::invalid_argument("missing vecops point-to-point source");
  auto& c=*state_;
  std::unique_lock lock(c.mutex);
  if(auto work=paired_work(peer,tag,data,nullptr,bytes,type,true))return work;
  const auto key=c.next_message(true,peer,tag);
  MessageWire wire{bytes,type,{}};
  std::optional<size_t> staging;
  std::optional<std::list<Root>::iterator> dynamic_root;
  bool publishing=false;
  try {
    mm::Allocation* allocation=nullptr;
    if(c.p2p.max_message_payload || c.sealed) {
      if(!c.p2p.max_message_payload || bytes>*c.p2p.max_message_payload)
        throw std::runtime_error("point-to-point send exceeds prepared payload bound");
      auto slot=std::find_if(c.p2p.message_slots.begin(),c.p2p.message_slots.end(),[](const auto& entry){return !entry.busy;});
      if(slot==c.p2p.message_slots.end())throw std::runtime_error("point-to-point staging slots exhausted");
      staging=slot-c.p2p.message_slots.begin();
      slot->busy=true;
      wire.backing=slot->wire;
      allocation=slot->root.allocation.get();
    } else {
      const auto page=c.payload->page;
      const auto capacity=mul(add(add(bytes,c.message_offset()),page-1)/page,page);
      dynamic_root=c.p2p.dynamic_message_roots.emplace(c.p2p.dynamic_message_roots.end());
      **dynamic_root=c.payload->allocate(capacity,wire.backing);
      allocation=(**dynamic_root).allocation.get();
      ++c.stats.p2p_dynamic_allocations;
    }
    auto* address=static_cast<char*>(take(allocation->data()));
    if(bytes)c.transfers.backend->bytes(address+c.message_offset(),data,bytes);
    store(reinterpret_cast<uint64_t*>(address),1);
    publishing=true;
    c.p2p.mailbox.publish(key,std::string(reinterpret_cast<const char*>(&wire),sizeof(wire)));
    ++c.p2p.messages_pending;
    ++c.stats.sends;c.stats.p2p_send_bytes+=bytes;
  } catch(...) {
    if(dynamic_root && !publishing)c.p2p.dynamic_message_roots.erase(*dynamic_root);
    if(staging && !publishing)c.p2p.message_slots[*staging].busy=false;
    abort();
    throw;
  }
  auto abandon=[owner=shared_from_this()] {
    owner->abort();
    auto& state=*owner->state_;
    std::lock_guard guard(state.mutex);
    --state.p2p.messages_pending;
  };
  return message_wait([owner=shared_from_this(),key,dynamic_root,staging,abandon] {
    auto& state=*owner->state_;
    try {
      if(state.wait_message(key+"/done")!="1")
        throw std::runtime_error("invalid vecops point-to-point completion");
      state.p2p.mailbox.erase(key+"/done");
    } catch(...) {
      abandon();
      throw;
    }
    std::lock_guard guard(state.mutex);
    if(dynamic_root)state.p2p.dynamic_message_roots.erase(*dynamic_root);
    if(staging)state.p2p.message_slots[*staging].busy=false;
    --state.p2p.messages_pending;
  },abandon);
}
std::function<void()> Communicator::recv(int peer,int tag,void* data,size_t bytes,uint64_t type) {
  if(bytes && !data)throw std::invalid_argument("missing vecops point-to-point destination");
  auto& c=*state_;
  std::lock_guard lock(c.mutex);
  if(auto work=paired_work(peer,tag,nullptr,data,bytes,type,false))return work;
  const auto key=c.next_message(false,peer,tag);
  ++c.p2p.messages_pending;
  auto abandon=[owner=shared_from_this()] {
    owner->abort();
    auto& state=*owner->state_;
    std::lock_guard guard(state.mutex);
    --state.p2p.messages_pending;
  };
  return message_wait([owner=shared_from_this(),key,data,bytes,type,abandon] {
    auto& state=*owner->state_;
    try {
      const auto value=state.wait_message(key);
      MessageWire wire;
      if(value.size()!=sizeof(wire))throw std::runtime_error("invalid vecops point-to-point descriptor");
      std::memcpy(&wire,value.data(),sizeof(wire));
      if(wire.bytes!=bytes || wire.type!=type || wire.backing.bytes<add(bytes,state.message_offset()))
        throw std::runtime_error("vecops point-to-point dtype or size mismatch");
      {
        PayloadWindow window;
        auto& payload=*state.payload;
        window.reserve(payload,wire.backing.bytes);
        window.map(payload,0,wire.backing.bytes,payload.import(wire.backing),0,false);
        if(load(reinterpret_cast<uint64_t*>(window.address))!=1)
          throw std::runtime_error("vecops point-to-point payload is not published");
        if(bytes)state.transfers.backend->bytes(static_cast<char*>(data),window.address+state.message_offset(),bytes);
      }
      state.p2p.mailbox.erase(key);
      state.p2p.mailbox.publish(key+"/done","1");
    } catch(...) {
      abandon();
      throw;
    }
    std::lock_guard guard(state.mutex);--state.p2p.messages_pending;
    ++state.stats.receives;state.stats.p2p_receive_bytes+=bytes;
  },abandon);
}

} // namespace vecops::comm
