// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#include "vecops/comm/LocalTransfer.h"
#include "shm/Group.h"
#include "vecops/memory/LinuxDiscovery.h"

#include <charconv>
#include <fcntl.h>
#include <sys/random.h>

namespace vecops::comm {
using namespace shm;

Communicator::State::~State() {
    if(!closed && payload) {
      if(!p2p.eager_root.backing.empty())eager.roots.push_back(std::move(p2p.eager_root));
      for(auto& message:p2p.dynamic_message_roots)eager.roots.push_back(std::move(message.root));
      for(auto& [edge,message]:p2p.paired_messages)if(message.root.allocation)
        eager.roots.push_back(std::move(message.root));
      for(auto& [epoch,root]:eager.retired_roots){(void)epoch;eager.roots.push_back(std::move(root));}
      std::erase_if(eager.roots,[](const auto& root){return root.backing.empty();});
      if(!eager.roots.empty())retain_unproven(std::move(eager.roots),payload->runtime);
    }
    if(executor && executor->release)executor->release(executor->context);
  }

Communicator::Communicator(std::unique_ptr<State> state):state_(std::move(state)) {}
Communicator::~Communicator()=default;

std::shared_ptr<Communicator> Communicator::create(int rank,int size,Options options,
    Exchange exchange,const VecopsThreadPoolV1* executor,Mailbox mailbox) {
  if(size<1 || size>static_cast<int>(max_ranks) || rank<0 || rank>=size || !options.threads || !options.chunk_bytes ||
     !options.timeout_ms || !options.memory_runtime || options.payload_pool.empty())
    throw std::invalid_argument("invalid vecops communicator dimensions/options");
  if (options.small_copy && (!options.small_copy->max_bytes || !options.small_copy->chunk_bytes))
    throw std::invalid_argument("small copy limit and chunk must be positive");
  if(options.locality_groups.empty()) options.locality_groups.assign(size,0);
  if(options.locality_groups.size()!=static_cast<size_t>(size)) throw std::invalid_argument("invalid locality group map");
  if(options.replica_levels.empty()) {
    options.replica_levels.push_back(options.locality_groups);
    options.copy_levels.push_back(options.relay?1:0);
  }
  if(options.replica_levels.size()>16 || options.copy_levels.size()!=options.replica_levels.size())
    throw std::invalid_argument("invalid replica level count");
  for(size_t level=0;level<options.replica_levels.size();++level) {
    if(options.replica_levels[level].size()!=static_cast<size_t>(size) || (options.copy_levels[level]!=0 && options.copy_levels[level]!=1))
      throw std::invalid_argument("invalid replica partition/mode");
    if(level)for(int a=0;a<size;++a)for(int b=0;b<a;++b)
      if(options.replica_levels[level][a]==options.replica_levels[level][b] &&
         options.replica_levels[level-1][a]!=options.replica_levels[level-1][b])
        throw std::invalid_argument("replica partitions must be nested coarse-to-fine");
  }
  if(executor && (executor->abi_major!=VECOPS_THREAD_POOL_ABI_MAJOR || !executor->parallel_for))
    throw std::invalid_argument("unsupported vecops comm executor ABI");
  auto s=std::make_unique<State>(); s->rank=rank;s->size=size;s->options=std::move(options);s->executor=executor;s->exchange=exchange;
  s->p2p.mailbox=std::move(mailbox);
  if(executor && executor->retain) executor->retain(executor->context);
  s->payload=std::make_unique<PayloadStore>(s->options.memory_runtime,s->options.payload_pool,
                                           s->options.payload_fallback_pools);
  std::vector<std::string> sdma_devices;
  const auto& allowed_agents = s->payload->view.executable_agents;
  std::optional<std::vector<unsigned>> default_nodes;
  const bool automatic_sdma = !s->options.sdma_min_bytes;
  for (const auto& binding : s->payload->runtime->describe_bindings()) {
    if (binding.backend != "linux_sdma" ||
        std::find(allowed_agents.begin(), allowed_agents.end(), binding.object) == allowed_agents.end())
      continue;
    const auto device = binding.labels.find("device");
    if (device == binding.labels.end() || device->second.empty())
      continue;
    if (automatic_sdma) {
      const auto minimum = binding.labels.find("collective_min_bytes");
      if (minimum == binding.labels.end())
        continue;
      size_t threshold = 0;
      const auto& text = minimum->second;
      const auto result = std::from_chars(text.data(), text.data() + text.size(), threshold);
      if (result.ec != std::errc{} || result.ptr != text.data() + text.size() || !threshold)
        throw std::invalid_argument("invalid automatic SDMA byte threshold");
      if (s->transfers.sdma_min_bytes && s->transfers.sdma_min_bytes != threshold)
        throw std::invalid_argument("inconsistent automatic SDMA byte thresholds");
      s->transfers.sdma_min_bytes = threshold;
      if (s->options.sdma_numa_nodes.empty()) {
        const auto nodes = binding.labels.find("collective_numa_nodes");
        auto eligible = nodes == binding.labels.end() ? std::vector<unsigned>{}
            : take(mm::parse_linux_id_list(nodes->second));
        if (default_nodes && eligible != *default_nodes)
          throw std::invalid_argument("inconsistent automatic SDMA endpoint grants");
        default_nodes = std::move(eligible);
      }
    }
    sdma_devices.push_back(device->second);
  }
  if (automatic_sdma && default_nodes)
    s->options.sdma_numa_nodes = std::move(*default_nodes);
  if (!automatic_sdma)
    s->transfers.sdma_min_bytes = *s->options.sdma_min_bytes;
  if (s->transfers.sdma_min_bytes && !sdma_devices.empty()) {
    s->transfers.dma=collective::SdmaProgress::open(rank,sdma_devices,s->options.progress);
    if(s->transfers.dma) {
      s->stats.sdma_device=s->transfers.dma->device();
      s->transfers.dma_regions.reserve(max_ranks);
      s->transfers.materialization.bind(*s->payload->runtime,s->payload->view,s->stats.sdma_device);
    }
  }
  const auto isolation = platform::isolation();
  s->control_stride = isolation.inter_numa;
  const auto os_page = sysconf(_SC_PAGESIZE);
  if (os_page <= 0 || static_cast<size_t>(os_page) % s->control_stride ||
      descriptor_offset / Header::slot_count < s->control_stride ||
      isolation.line_bytes < sizeof(Header::Publication))
    throw std::invalid_argument("invalid shared communication control geometry");
  s->barrier_plan=rank_barrier_plan(s->options,size,alignof(barriers::Epoch),s->control_stride);
  auto geometry = "vecops-control/7:" + std::to_string(s->control_stride) + ":" +
                  std::to_string(s->barrier_plan->lane_bytes()) + ":" +
                  std::to_string(s->options.eager_point_to_point);
  for(const auto& level:s->options.replica_levels) {
    geometry += ";";
    for(auto group:level) geometry += std::to_string(group) + ",";
  }
  if(s->options.all_to_all_calibration) geometry += "\n"+detail::encode(*s->options.all_to_all_calibration);
  const auto geometries = exchange(geometry);
  if (geometries.size() != static_cast<size_t>(size) ||
      std::any_of(geometries.begin(), geometries.end(), [&](const auto& peer) { return peer != geometry; }))
    throw std::invalid_argument("mismatched shared communication control geometry");
  if(const auto& tune=s->options.all_to_all_calibration) {
    const auto& view=s->payload->view;
    std::string agent;
    unsigned matches=0;
    for(const auto& candidate:view.graph.agents)
      if(std::ranges::find(view.executable_agents,candidate.id)!=view.executable_agents.end() &&
         std::ranges::find(candidate.capabilities,"host_load_store")!=candidate.capabilities.end()) {
        agent=candidate.id;
        ++matches;
      }
    if(matches!=1)agent.clear();
    auto placement=exchange(detail::encode(detail::AllToAllMember{agent,s->options.payload_pool,s->options.threads}));
    if(placement.size()!=static_cast<size_t>(size))throw std::invalid_argument("missing AllToAll participants");
    std::vector<detail::AllToAllMember> members;
    for(const auto& entry:placement) members.push_back(detail::decode_all_to_all_member(entry));
    const auto& graph=s->payload->runtime->physical_graph();
    detail::AllToAllPlanner planner(*tune,members,s->options.replica_levels,graph);
    const auto fingerprint=planner.fingerprint();
    const auto agreements=exchange(fingerprint);
    if(agreements.size()!=static_cast<size_t>(size))throw std::invalid_argument("missing AllToAll topology agreement");
    if(std::ranges::all_of(agreements,[&](const auto& peer){return peer==fingerprint;}))
      s->all_to_all=std::move(planner);
  }
  uint64_t random=0;
  system_check(getrandom(&random,sizeof(random),0)==sizeof(random),"vecops comm random identifier");
  std::string name="/vecops-"+std::to_string(getuid())+"-"+std::to_string(random);
  int fd=shm_open(name.c_str(),O_CREAT|O_EXCL|O_RDWR|O_CLOEXEC,0600);
  system_check(fd>=0,"vecops comm shm_open");
  struct FileGuard {int fd;~FileGuard(){if(fd>=0)::close(fd);}} file_guard{fd};
  struct Cleanup {std::string name;~Cleanup(){shm_unlink(name.c_str());}} cleanup{name};
  system_check(ftruncate(fd,header_bytes)==0,"vecops comm control size");
  // Exchange the rank's local engine with its control-window name, including
  // when it cannot open a device. Per-rank eligibility cannot change bootstrap order.
  auto names=exchange(name+":"+std::to_string(s->stats.sdma_device));
  if(names.size()!=static_cast<size_t>(size)) throw std::invalid_argument("invalid bootstrap exchange");
  for(auto& entry:names) {
    const auto separator=entry.rfind(':');
    if(separator==std::string::npos) throw std::invalid_argument("invalid bootstrap engine identity");
    s->transfers.dma_devices.push_back(std::stoi(entry.substr(separator+1)));
    entry.resize(separator);
  }
  s->peers.reserve(size);
  for(int p=0;p<size;++p) {
    Mapping m; m.fd=p==rank?fd:shm_open(names[p].c_str(),O_RDWR|O_CLOEXEC,0);
    if(p==rank)file_guard.fd=-1;
    system_check(m.fd>=0,"vecops comm import window");
    auto* control=mmap(nullptr,header_bytes,PROT_READ|PROT_WRITE,MAP_SHARED,m.fd,0);
    system_check(control!=MAP_FAILED,"vecops comm map control");
    m.header={static_cast<char*>(control),s->control_stride};
    // Fault the writable control pages on their owning rank before peers poll.
    if (p == rank) std::memset(control, 0, Header::slot_count * s->control_stride);
    s->peers.push_back(std::move(m));
  }
  if(!__atomic_is_lock_free(sizeof(uint64_t),&s->peers[rank].header.epochs().arrived))
    throw std::runtime_error("vecops comm requires lock-free shared uint64 atomics");
  s->collective.barrier.bind(s->barrier_plan,s->peers,rank,3+s->relay_phases());
  // Certify that every rank has opened the control window before unlinking it.
  // Payload ranges are acquired only when a plan actually asks for them.
  exchange("control-mapped");
  if(size>1 && s->options.eager_point_to_point) {
    const auto control=s->paired_message_offset();
    const auto small=std::max(s->payload->base_page,control+size_t{256})-control;
    s->prepare_eager_messages(4,small,1,256 << 10);
  }
  return std::shared_ptr<Communicator>(new Communicator(std::move(s)));
}

bool Communicator::provision_registered_capacity(bool allow_growth) {
  auto& c=*state_;
  std::lock_guard lock(c.mutex);
  const auto prefix="vecops-capacity/v1/"+std::to_string(++c.collective.provision_epoch)+"/"+std::to_string(c.collective.epoch)+"/";
  // Each participant reports local failures at the next checkpoint rather
  // than leaving peers blocked waiting for a publication that will not exist.
  auto checkpoint=[&](const char* phase,const std::string& error={},bool grew=false) {
    const auto tag=prefix+phase+"/";
    auto values=c.exchange(tag+(error.empty()?(grew?"grown":"ok"):"error:"+error));
    if(values.size()!=static_cast<size_t>(c.size))throw std::runtime_error("invalid capacity preparation exchange");
    bool any=false;
    for(const auto& value:values) {
      if(value==tag+"grown")any=true;
      else if(value!=tag+"ok")throw std::runtime_error("vecops capacity preparation mismatch or peer failure: "+value);
    }
    return any;
  };
  auto attempt=[](auto&& action) {
    try{action();return std::string{};}
    catch(const std::exception& error){return std::string(error.what());}
    catch(...){return std::string("unknown capacity preparation failure");}
  };
  try {
    const auto entry=attempt([&] {
      if(c.closed || load(&c.peers[c.rank].header.termination().stopped))throw std::runtime_error("communicator is closed");
      if(load(&c.peers[c.rank].header.termination().aborted))throw std::runtime_error("communicator is aborted");
      if(load(&c.peers[c.rank].header.epochs().done)!=c.collective.epoch)throw std::runtime_error("local publication has not stopped");
    });
    checkpoint("entered",entry);
    c.collective.deadline=std::chrono::steady_clock::now()+std::chrono::milliseconds(c.options.timeout_ms);
    checkpoint("stopped",attempt([&] {
      for(auto& peer:c.peers)c.wait(&peer.header.epochs().done,c.collective.epoch);
    }));
    auto& own=c.peers[c.rank];
    const auto cap=load(&own.header.publication().capacity);
    const auto target=std::max(cap,c.eager.registered_required);
    auto needed=c.eager.registered_relays;
    if(needed.empty())needed.assign(c.size,0);
    bool rebuild=target>cap;
    for(int source=0;source<c.size;++source) {
      const size_t existing=payloads(own.header)[source+1].bytes;
      rebuild|=needed[source]>existing;
      needed[source]=std::max(needed[source],existing);
    }
    const bool needs_growth=checkpoint(allow_growth ? "validated" : "probe",attempt([&] {
      if(rebuild && c.sealed)throw std::runtime_error("sealed communicator requires unregistered capacity");
    }),rebuild);
    if(needs_growth && !allow_growth)return true;
    // A remote imported mapping keeps physical pages alive even after an
    // owner's receipt is released. Remove all aliases BEFORE refunding roots.
    for(auto& peer:c.peers){peer.window.reset();peer.data=nullptr;peer.mapped=0;}
    checkpoint("unmapped");
    c.eager.retired_roots.clear();
    const auto growths=c.stats.capacity_growths;
    const auto allocation_error=attempt([&] {
      if(rebuild) {
        c.eager.roots.clear();
        std::fill_n(payloads(own.header),c.size+1,PayloadWire{});
        store(&own.header.publication().capacity,0);
        store(&own.header.publication().payload_generation,load(&own.header.publication().payload_generation)+1);
        // This boundary already knows the complete registered requirement.
        // Geometric growth is only useful for incremental eager requests.
        c.reserve(target,needed,/*exact_capacity=*/true);
      }
    });
    const bool grew=checkpoint("published",allocation_error,c.stats.capacity_growths!=growths);
    checkpoint("mapped",attempt([&] {
      for(auto& peer:c.peers)peer.map_data(*c.payload,load(&peer.header.publication().capacity),c.size+1);
    }));
    return grew;
  }catch(...){abort();throw;}
}
bool Communicator::preparation_consensus(bool local_success) {
  return preparation_consensus(local_success,0);
}
bool Communicator::preparation_consensus(bool local_success,uint64_t signature) {
  auto& c=*state_;
  std::lock_guard lock(c.mutex);
  const auto prefix="vecops-preparation/v1/"+std::to_string(++c.preparation_epoch)+"/";
  const auto stage=prefix+std::to_string(signature)+"/";
  try {
    const bool stopped=c.closed || load(&c.peers[c.rank].header.termination().stopped) || load(&c.peers[c.rank].header.termination().aborted);
    const auto values=c.exchange(stopped ? prefix+"error:communicator stopped" : stage+(local_success?"true":"false"));
    if(values.size()!=static_cast<size_t>(c.size))throw std::runtime_error("invalid preparation consensus exchange");
    bool result=true;
    for(const auto& value:values) {
      if (!value.starts_with(prefix) || (!value.ends_with("/true") && !value.ends_with("/false")))
        throw std::runtime_error("vecops preparation consensus failure or order mismatch: "+value);
      result &= value==stage+"true";
    }
    return result;
  }catch(...){abort();throw;}
}
Statistics Communicator::statistics() const {std::lock_guard lock(state_->mutex);return state_->stats;}
void Communicator::record_collective_copies(uint64_t bytes) {
  std::lock_guard lock(state_->mutex);
  ++state_->stats.calls;
  state_->stats.copy_bytes+=bytes;
}

void Communicator::seal(){std::lock_guard lock(state_->mutex);state_->sealed=true;}
void Communicator::abort() noexcept {if(state_ && !state_->peers.empty())store(&state_->peers[state_->rank].header.termination().aborted,1);}
void Communicator::abandon_close() noexcept {
  abort();
  if(state_ && !state_->peers.empty())
    store(&state_->peers[state_->rank].header.termination().close_failed,1);
}
int Communicator::rank()const noexcept{return state_->rank;}
int Communicator::size()const noexcept{return state_->size;}

void Communicator::close() {
  auto& c=*state_;
  std::lock_guard lock(c.mutex);
  if(c.closed)return;
  if(c.p2p.messages_pending)throw std::runtime_error("cannot close with incomplete point-to-point work");
  // The embedding drains its submission queue before this cold operation.
  for(auto& weak:c.exchanges)if(auto exchange=weak.lock())exchange->close();
  for(auto& weak:c.local_transfers)if(auto transfer=weak.lock())transfer->close();
  for(auto& [key,message]:c.p2p.paired_messages) {
    message.read_window.reset();
    message.window.reset();
  }
  c.p2p.eager_sources.clear();
  for(auto& peer:c.peers){peer.window.reset();peer.data=nullptr;peer.mapped=0;}
  store(&c.peers[c.rank].header.termination().stopped,1);
  c.collective.deadline=std::chrono::steady_clock::now()+std::chrono::milliseconds(c.options.timeout_ms);
  for(auto& peer:c.peers) {
    auto& status=peer.header.termination();
    wait_stopped(&status.stopped,c.collective.deadline,&status.close_failed);
  }
  c.eager.retired_roots.clear();c.eager.roots.clear();c.p2p.eager_root={};c.p2p.dynamic_message_roots.clear();
  c.p2p.paired_messages.clear();c.closed=true;
  poll_retired_backings();
}

} // namespace vecops::comm
