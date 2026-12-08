// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#include "Plan.h"
#include "../shm/Group.h"

#include <fcntl.h>
#include <sys/random.h>

namespace vecops::comm {
using namespace shm;
using namespace collective;

void CollectiveWorkspace::State::finish_unbinding(bool passive) {
    const auto deadline=std::chrono::steady_clock::now()+
        std::chrono::milliseconds(owner->state_->options.timeout_ms);
    for(const auto& stop:stops) {
      if(!passive)wait_stopped(stop.word,deadline);
      else while(!load(stop.word)) {
        if(std::chrono::steady_clock::now()>=deadline)
          throw std::runtime_error("vecops graph workspace unbinding timeout");
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
    }
    roots.clear();
  }
CollectiveWorkspace::State::~State() {
    if(live && !roots.empty())
      retain_unproven(std::move(roots),owner->state_->payload->runtime);
  }
CollectiveWorkspace::CollectiveWorkspace(std::unique_ptr<State> state):state_(std::move(state)) {}
CollectiveWorkspace::~CollectiveWorkspace() {
  auto& s=*state_;
  if(!s.live || s.roots.empty())return;
  s.unbind_local();
  try {
    if(std::ranges::all_of(s.stops,[](const auto& stop){return load(stop.word)!=0;}))
      s.finish_unbinding();
    else
      std::thread([state=std::move(state_)]{
        try{state->finish_unbinding(true);}catch(...){}
      }).detach();
  }catch(...){}
}
void CollectiveWorkspace::close() {
  auto& s=*state_;
  std::lock_guard close(s.close_mutex);
  if(!s.live || s.roots.empty())return;
  {
    std::lock_guard stopped(s.owner->state_->mutex);
    s.unbind_local();
  }
  s.finish_unbinding();
}

std::vector<size_t> Plan::workspace_sizes() const {
  const auto& p=*state_;
  if(p.spec.operation==Operation::Barrier)return {};
  const auto page=p.owner->state_->payload->page;
  const auto round=[&](size_t bytes){return mul(add(bytes,page-1)/page,page);};
  std::vector<size_t> sizes;
  sizes.reserve(p.relay_needed.size()+1);
  sizes.push_back(round(std::max<size_t>(1,p.required)));
  for(auto needed:p.relay_needed)sizes.push_back(round(needed));
  return sizes;
}

std::shared_ptr<CollectiveWorkspace> Communicator::bind_graph_workspace(
    const std::vector<CollectiveWorkspaceSite>& sites) {
  auto& c=*state_;
  std::lock_guard lock(c.mutex);
  auto scope=std::make_unique<CollectiveWorkspace::State>();
  scope->owner=shared_from_this();
  scope->generation=++c.collective.workspace_generation;
  const auto prefix="vecops/graph-workspace/v2/"+std::to_string(scope->generation)+"/";
  auto exchange=[&](const std::string& phase,const std::string& payload,const std::string& error) {
    const auto tag=prefix+phase+"/";
    auto values=c.exchange(tag+(error.empty()?"ok/"+payload:"error/"+error));
    if(values.size()!=static_cast<size_t>(c.size))
      throw std::runtime_error("invalid graph workspace exchange");
    for(size_t rank=0;rank<values.size();++rank) {
      if(!values[rank].starts_with(tag+"ok/"))
        throw std::runtime_error("graph workspace "+phase+" rank "+std::to_string(rank)+
            ": "+values[rank].substr(0,512));
      values[rank].erase(0,tag.size()+3);
    }
    return values;
  };
  struct LocalStop {
    std::string name;
    int fd=-1;
    ~LocalStop(){if(fd>=0)::close(fd);if(!name.empty())shm_unlink(name.c_str());}
  } stop;
  std::string local,error;
  auto append=[&](const auto& value) {
    local.append(reinterpret_cast<const char*>(&value),sizeof(value));
  };
  try {
    if(c.closed || load(&c.peers[c.rank].header.termination().aborted) ||
       load(&c.peers[c.rank].header.epochs().done)!=c.collective.epoch)
      throw std::runtime_error("graph workspace requires a stopped local communicator");
    if(sites.empty())throw std::invalid_argument("graph workspace has no sites");
    uint64_t random=0;
    system_check(getrandom(&random,sizeof(random),0)==sizeof(random),"vecops graph workspace random");
    const auto name="/vecops-graph-"+std::to_string(getuid())+"-"+std::to_string(random);
    stop.fd=shm_open(name.c_str(),O_CREAT|O_EXCL|O_RDWR|O_CLOEXEC,0600);
    system_check(stop.fd>=0,"vecops graph workspace stop creation");
    stop.name=name;
    system_check(ftruncate(stop.fd,c.payload->base_page)==0,"vecops graph workspace stop size");
    char wire_name[128]{};
    wire_text(wire_name,sizeof(wire_name),name);
    append(wire_name);
    append(sites.size());
    scope->sites.resize(sites.size());
    for(size_t index=0;index<sites.size();++index) {
      const auto& input=sites[index];
      if(!input.plan || input.plan->state_->owner.get()!=this || !input.logical_site)
        throw std::invalid_argument("invalid collective graph site owner");
      auto sizes=input.plan->workspace_sizes();
      if(sizes.empty() || sizes.size()!=input.ranges.size())
        throw std::invalid_argument("invalid collective graph site ranges");
      auto& site=scope->sites[index];
      site.logical_site=input.logical_site;
      site.descriptor=input.plan->state_->descriptor_id;
      site.push_waves=!input.plan->state_->all_to_all.push_waves.empty();
      site.primary.resize(c.size);
      site.relays.resize(c.size);
      if(c.transfers.materialization.uses_calibration()) {
        site.primary_pools.resize(c.size);
        site.relay_pools.resize(c.size);
      }
      site.inbox_offsets.resize(c.size);
      append(site.logical_site);
      append(site.descriptor);
      append(static_cast<size_t>(std::ranges::count_if(sizes,[](size_t bytes){return bytes!=0;})));
      for(size_t segment=0;segment<sizes.size();++segment) {
        const auto& range=input.ranges[segment];
        const auto bytes=sizes[segment];
        if(static_cast<bool>(range.backing)!=(bytes!=0))
          throw std::invalid_argument("missing or unexpected graph workspace slice");
        if(!bytes)continue;
        append(segment);
        const auto backing=c.payload->describe(*range.backing,range.offset,bytes);
        const auto& plan=*input.plan->state_;
        if (!segment && plan.scoped_gather_route && plan.spec.gather_route &&
            std::ranges::any_of(plan.spec.gather_route->transfers,[&](const PlannedTransfer& edge) {
              return edge.local_method==LocalTransferMethod::readonly_view && edge.source.rank==c.rank &&
                  edge.source.pool!=wire_text(backing.pool,sizeof(backing.pool));
            }))
          throw std::invalid_argument("graph workspace does not match the scoped AllGather snapshot pool");
        append(backing);
        scope->roots.push_back({{},range.backing});
      }
    }
  }catch(const std::exception& failure){error=failure.what();}
  auto peers=exchange("describe",local,error);
  auto read=[](std::string_view& message,auto& value) {
    if(message.size()<sizeof(value))throw std::invalid_argument("truncated graph workspace descriptor");
    std::memcpy(&value,message.data(),sizeof(value));message.remove_prefix(sizeof(value));
  };
  try {
    scope->stops.reserve(c.size);
    for(int rank=0;rank<c.size;++rank) {
      std::string_view message(peers[rank]);
      char wire_name[128]{};
      size_t count=0;
      read(message,wire_name);read(message,count);
      if(count!=sites.size())throw std::invalid_argument("graph workspace site count differs across ranks");
      Mapping fd;
      auto name=wire_text(wire_name,sizeof(wire_name));
      fd.fd=shm_open(name.c_str(),O_RDWR|O_CLOEXEC,0600);
      system_check(fd.fd>=0,"vecops graph workspace stop import");
      scope->stops.emplace_back();
      scope->stops.back().map(fd.fd,c.payload->base_page);
      std::map<std::string,char*> aliases;
      for(auto& site:scope->sites) {
        uint64_t logical_site=0;
        size_t descriptor_id=0,segments=0;
        read(message,logical_site);read(message,descriptor_id);read(message,segments);
        if(logical_site!=site.logical_site || !segments || segments>static_cast<size_t>(c.size+1))
          throw std::invalid_argument("graph workspace site order differs across ranks");
        const auto& own=*descriptor(c.peers[c.rank].header,site.descriptor);
        const auto& remote=*descriptor(c.peers[rank].header,descriptor_id);
        validate_descriptor(own,remote,c.rank,rank);
        site.push_waves &= remote.push_waves==own.push_waves;
        for(int sender=0;sender<c.rank;++sender)
          site.inbox_offsets[rank]=add(site.inbox_offsets[rank],remote.receives[sender]);
        for(size_t j=0;j<segments;++j) {
          size_t segment=0;
          PayloadWire wire{};
          read(message,segment);read(message,wire);
          if(segment>static_cast<size_t>(c.size) || (j==0)!=(segment==0))
            throw std::invalid_argument("invalid graph workspace segment index");
          if(!segment)site.same_payload_pool &= wire_text(wire.pool,sizeof(wire.pool))==c.payload->pool;
          if(!site.primary_pools.empty()) {
            auto pool=wire_text(wire.pool,sizeof(wire.pool));
            if(segment) {
              auto& pools=site.relay_pools[rank];
              if(pools.empty())pools.resize(c.size);
              pools[segment-1]=std::move(pool);
            } else site.primary_pools[rank]=std::move(pool);
          }
          auto& relays=site.relays[rank];
          if(segment && relays.empty())relays.resize(c.size);
          auto& address=segment?relays[segment-1]:site.primary[rank];
          if(address)throw std::invalid_argument("duplicate graph workspace segment");
          const std::string key(reinterpret_cast<const char*>(&wire),sizeof(wire));
          if(auto found=aliases.find(key);found!=aliases.end()) {
            address=found->second;
          } else {
            auto window=std::make_unique<PayloadWindow>();
            window->reserve(*c.payload,wire.bytes);
            window->map(*c.payload,0,wire.bytes,c.payload->import(wire),0,true);
            address=window->address;
            aliases.emplace(key,address);
            scope->windows.push_back(std::move(window));
          }
        }
      }
      if(!message.empty())throw std::invalid_argument("extra graph workspace descriptor bytes");
    }
  }catch(const std::exception& failure){error=failure.what();}
  try {
    exchange("mapped",{},error);
  } catch(...) {
    scope->windows.clear();
    try { exchange("rollback",{},{}); }
    catch(...) { scope->live=true; } // An absent peer has not proved it unmapped.
    throw;
  }
  scope->live=true;
  return std::shared_ptr<CollectiveWorkspace>(new CollectiveWorkspace(std::move(scope)));
}

} // namespace vecops::comm
