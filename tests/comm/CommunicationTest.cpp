// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
// Standalone fork test: no Torch/Python/GTest or external transport dependency.
#include "vecops/comm/Communication.h"
#include "vecops/comm/details/AllToAll.h"
#include "vecops/comm/details/ReplicaRouting.h"
#include "vecops/comm/Copy.h"
#include "vecops/comm/LocalTransfer.h"
#include "vecops/comm/TransferPlan.h"
#include "vecops/memory/LinuxRuntime.h"
#include "vecops/memory/details/SharedCapacityAuthority.h"
#include "comm/collective/CopyEngine.h"
#include "comm/shm/Wire.h"
#include <filesystem>
#include <fstream>
#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <cstdlib>
#include <fcntl.h>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <mutex>
#include <source_location>
#include <sys/mman.h>
#include <sys/wait.h>
#include <sys/syscall.h>
#include <sys/stat.h>
#include <linux/mempolicy.h>
#include <sched.h>
#include <unistd.h>
using namespace vecops::comm;
namespace vecops::comm::detail::portable { const CopyBackend& backend() noexcept; }
#if defined(VECOPS_TEST_COMM_COPY_AVX2)
namespace vecops::comm::detail::avx2 { const CopyBackend& backend() noexcept; }
#endif
namespace {
constexpr int ranks=3, phases=160;
struct Bootstrap {
  struct Record {std::atomic<int> ready{0};size_t bytes=0;char value[4096]{};} values[ranks][phases];
  std::atomic<int> cold_provision_entered{0},cold_reader_stopped{0};
};
void check(bool result,const std::source_location where=std::source_location::current()) {
  if(!result)throw std::runtime_error("standalone communication assertion at line "+std::to_string(where.line()));
}
void replica_routing() {
  const std::vector<uint64_t> bytes(8,1024);
  const std::vector<int> contiguous{0,0,0,0,1,1,1,1};
  check(detail::balanced_relay_targets(contiguous,0,bytes)==std::vector<int>({-1,-1,-1,-1,0,1,2,3}));
  const std::vector<int> interleaved{0,1,0,1,0,1,0,1};
  const std::vector<int> expected{-1,0,-1,2,-1,4,-1,6};
  for(int rank:{0,2,4,6})check(detail::balanced_relay_targets(interleaved,rank,bytes)==expected);
  check(detail::balanced_relay_targets(interleaved,1,bytes)==std::vector<int>({1,-1,3,-1,5,-1,7,-1}));
  // Unequal rank counts and payloads, with non-dense domain labels.
  const std::vector<int> unequal{8,9,8,9,9};
  const std::vector<uint64_t> ragged{10,100,10,20,10};
  check(detail::balanced_relay_targets(unequal,0,ragged)==std::vector<int>({-1,0,-1,2,2}));
  bool rejected=false;
  try{detail::balanced_relay_targets(unequal,-1,ragged);}catch(const std::invalid_argument&){rejected=true;}
  check(rejected);
  const std::vector<int> one{0,1,1};
  const std::vector<uint64_t> overflow{0,UINT64_MAX,1};rejected=false;
  try{detail::balanced_relay_targets(one,0,overflow);}catch(const std::overflow_error&){rejected=true;}
  check(rejected);
}
void packed_all_to_all_routing() {
  using namespace vecops::memory::model;
  const std::vector<int> cut{8,4,8,4,4};
  const std::vector<detail::AllToAllMember> members{
    {"cpu-a","pool-a",6},{"cpu-b","pool-b",2},{"cpu-c","pool-c",5},
    {"cpu-d","pool-d",7},{"cpu-e","pool-e",9}};
  ResourceGraph graph;
  Resource link{};
  link.id="fabric/link";
  link.rule="measured-cut";
  graph.resources.push_back(link);
  Resource payload_service{};
  payload_service.id="memory/controller";
  payload_service.rule="calibrated-memory";
  graph.resources.push_back(payload_service);
  for(const auto& member:members) {
    MemoryPool pool{};
    pool.id=member.pool;
    pool.read_service=payload_service.id;
    pool.write_service=payload_service.id;
    graph.pools.push_back(std::move(pool));
  }
  for (size_t source=0;source<members.size();++source)
    for (size_t target=0;target<members.size();++target) {
      AccessConnection edge{};
      edge.agent=members[source].agent;
      edge.pool=members[target].pool;
      edge.access={AccessMode::read};
      if(cut[source]!=cut[target])edge.read_fabric={link.id};
      graph.access.push_back(edge);
      edge.access={AccessMode::write}; // separate allowed direction
      edge.read_fabric.clear();
      if(cut[source]!=cut[target])edge.write_fabric={link.id};
      graph.access.push_back(edge);
    }
  AllToAllCalibration tune{};
  tune.fabric_rule=link.rule;
  tune.payload_service_rule=payload_service.rule;
  tune.min_remote_peers=2;
  tune.min_lane_pressure=12;
  tune.push_min_bytes=1024;
  tune.push_max_bytes=2048;
  tune.push_wave_peers=1;
  tune.pull_min_bytes=1024;
  tune.pull_lane_numerator=2;
  tune.pull_lane_denominator=3;
  detail::AllToAllPlanner planner(tune,members,{cut},graph);
  std::vector<std::vector<unsigned>> destinations(members.size());
  for(unsigned rank=0;rank<members.size();++rank) {
    const auto prepared=planner.prepare(rank,1536,true,false);
    check(prepared.push_waves.size()==members.size());
    for(size_t wave=0;wave<prepared.push_waves.size();++wave) {
      check(prepared.push_waves[wave].size()==1);
      destinations[wave].push_back(prepared.push_waves[wave].front());
    }
  }
  for(auto& wave:destinations) {
    std::ranges::sort(wave);
    check(wave==std::vector<unsigned>({0,1,2,3,4}));
  }
  check(planner.prepare(0,1536,false,true).pull_lanes==4);
  check(planner.prepare(1,1536,false,true).pull_lanes==0);
  check(planner.prepare(0,512,true,true).push_waves.empty());
  check(planner.prepare(0,1536,true,true,true).push_waves.empty());
  auto ambiguous=graph.access[1];
  ambiguous.pool=members[1].pool;
  graph.access.push_back(ambiguous);
  detail::AllToAllPlanner unresolved(tune,members,{cut},graph);
  check(unresolved.prepare(0,1536,true,false).push_waves.empty());
  check(unresolved.prepare(0,1536,false,true).pull_lanes==4);
  graph.pools.back().write_service.reset();
  detail::AllToAllPlanner different_memory(tune,members,{cut},graph);
  check(different_memory.prepare(0,1536,false,true).pull_lanes==0);
}
struct Guarded {
  void* mapping;
  size_t capacity, page;
  uint8_t* data;
  explicit Guarded(size_t bytes) {
    page=static_cast<size_t>(sysconf(_SC_PAGESIZE));
    capacity=((bytes+64+page-1)/page)*page;
    mapping=mmap(nullptr,capacity+page,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
    check(mapping!=MAP_FAILED);
    check(mprotect(static_cast<char*>(mapping)+capacity,page,PROT_NONE)==0);
    data=static_cast<uint8_t*>(mapping)+capacity-bytes;
    std::memset(mapping,99,capacity);
  }
  ~Guarded(){munmap(mapping,capacity+page);}
};
void copy_boundaries(const detail::CopyBackend& copy) {
  for(size_t bytes:{0UL,1UL,3UL,15UL,16UL,17UL,31UL,32UL,63UL,64UL,65UL,
                    127UL,128UL,191UL,192UL,193UL,255UL,256UL,257UL,
                    511UL,512UL,513UL,4097UL,1048579UL}) {
    Guarded source(bytes),destination(bytes);
    for(size_t i=0;i<bytes;++i)source.data[i]=static_cast<uint8_t>(i*13+7);
    copy.bytes(destination.data,source.data,bytes);
    check(bytes==0 || std::memcmp(source.data,destination.data,bytes)==0);
    for(size_t i=1;i<=64;++i)check(destination.data[-static_cast<ptrdiff_t>(i)]==99);
  }
  for(size_t run:{1UL,17UL,32UL,64UL,192UL,256UL,513UL}) {
    constexpr size_t rows=13,peers=3;
    const size_t stride=run*peers+7;
    std::array<Guarded,peers> sources{Guarded(rows*run),Guarded(rows*run),Guarded(rows*run)};
    Guarded destination(rows*stride);
    std::array<const void*,peers> pointers;
    for(size_t peer=0;peer<peers;++peer) {
      pointers[peer]=sources[peer].data;
      for(size_t i=0;i<rows*run;++i)sources[peer].data[i]=static_cast<uint8_t>(i+peer*23);
    }
    detail::CopyRows job{pointers.data(),destination.data,peers,rows,run,stride};
    for(uint32_t lane=0;lane<4;++lane)copy.rows(&job,lane,4);
    for(size_t row=0;row<rows;++row) {
      for(size_t peer=0;peer<peers;++peer)
        check(std::memcmp(destination.data+row*stride+peer*run,sources[peer].data+row*run,run)==0);
      for(size_t i=run*peers;i<stride;++i)check(destination.data[row*stride+i]==99);
    }
  }
}
namespace mm=vecops::memory::model;
template<class T>T take(mm::Result<T> result) {
  if(!result){const auto& error=std::get<mm::Error>(result.state);throw std::runtime_error(error.code+": "+error.message);}
  return std::move(result).value();
}
void deferred_device_cancel(int cpu) {
  using DmaResult=mm::details::DmaResult;
  using DmaSpan=mm::details::DmaSpan;
  struct Script {
    std::atomic<bool> submitted{false}, confirmed{false};
    DmaResult result=DmaResult::unavailable;
  } state;
  struct FakeDevice final:mm::details::SdmaCopy {
    Script& script;
    DmaSpan span{};
    explicit FakeDevice(Script& value):script(value){}
    int device()const noexcept override{return 0;}
    bool local_controller()const noexcept override{return true;}
    void submit(std::span<const DmaSpan> batch,std::chrono::steady_clock::time_point)noexcept override {
      if(batch.size()!=1)std::terminate();
      span=batch.front();
      script.submitted.store(true,std::memory_order_release);
    }
    std::optional<DmaResult> query()noexcept override {
      if(!script.confirmed.load(std::memory_order_acquire))return {};
      if(script.result==DmaResult::completed)
        std::memcpy(span.destination,span.source,span.bytes);
      return script.result;
    }
  };
  auto progress=std::make_shared<ProgressExecutor>(ProgressExecutor::Options{cpu,1,0});
  collective::CopyEngine engine;
  engine.sdma_min_bytes=1;
  engine.dma_devices={0,1};
  Options policy;
  const auto line=static_cast<int64_t>(vecops::platform::isolation().line_bytes);
  collective::CopyShape strided(Layout{{2,line},{2*line,1},1},policy);
  check(!engine.qualifies_dma_shape(strided,0,policy,0,8));
  check(!engine.qualifies_dma_shape(strided,1,policy,0,1));
  check(engine.qualifies_dma_shape(strided,1,policy,0,2));
  policy.sdma_min_strided_run_bytes=0;
  check(!engine.qualifies_dma_shape(strided,1,policy,0,2));
  const auto reset=[&] {
    state.confirmed.store(false,std::memory_order_relaxed);
    state.submitted.store(false,std::memory_order_relaxed);
    engine.dma=collective::SdmaProgress::bind(std::make_unique<FakeDevice>(state),progress);
  };
  const auto release=[&] {
    const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(1);
    while(!state.submitted.load(std::memory_order_acquire)) {
      check(std::chrono::steady_clock::now()<deadline);
      std::this_thread::yield();
    }
    state.confirmed.store(true,std::memory_order_release);
  };
  std::array<char,64> source{}, output{};
  source.fill(9);
  const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(2);
  const collective::DmaRegion region{output.data(),source.data(),source.size(),{},{}};
  Statistics stats;
  reset();
  engine.dma_regions.push_back(region);
  engine.start_dma(deadline);
  check(output.front()==0);
  release();
  engine.cancel_dma(stats,{});
  check(stats.sdma_fallbacks==1 && !engine.dma && output.front()==0 && engine.dma_regions.empty());

  reset();
  state.result=DmaResult::completed;
  engine.dma_regions.push_back(region);
  engine.start_dma(deadline);
  check(output.front()==0);
  release();
  engine.finish_dma(stats,{},collective::CopyEngine::DmaCompletion::deferred);
  check(output==source && stats.sdma_bytes==source.size() && stats.sdma_batches==1 &&
        stats.sdma_deferred_bytes==source.size() && stats.sdma_deferred_batches==1);
}
void worker(int rank,Bootstrap* store,const std::string& directory) {
  size_t phase=0;
  std::array<std::string,ranks>* transfer_names=nullptr;
  Exchange exchange=[&](const std::string& value) {
    check(phase<phases);
    auto& record=store->values[rank][phase];
    check(value.size()<=sizeof(record.value));
    record.bytes=value.size();
    std::memcpy(record.value,value.data(),value.size());
    record.ready.store(1,std::memory_order_release);
    std::vector<std::string> values;
    auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(5);
    for(int peer=0;peer<ranks;++peer) {
      while(!store->values[peer][phase].ready.load(std::memory_order_acquire)) {
        if(std::chrono::steady_clock::now()>deadline)throw std::runtime_error("test bootstrap timeout");
        std::this_thread::yield();
      }
      const auto& completed=store->values[peer][phase];
      values.emplace_back(completed.value,completed.bytes);
    }
    if (transfer_names && value.size()==sizeof(shm::PayloadWire)) {
      for (int peer=0;peer<ranks;++peer) {
        check(values[peer].size()==sizeof(shm::PayloadWire));
        shm::PayloadWire wire;
        std::memcpy(&wire,values[peer].data(),sizeof(wire));
        (*transfer_names)[peer]=shm::wire_text(wire.name,sizeof(wire.name));
      }
      transfer_names=nullptr;
    }
    ++phase;return values;
  };
  Options options;options.early_snapshot=std::getenv("VECOPS_TEST_EARLY_SNAPSHOT")!=nullptr;options.timeout_ms=5000;options.relay_threshold=0;
  const auto page=static_cast<uint64_t>(sysconf(_SC_PAGESIZE));
  mm::LinuxDiscovery discovery;
  discovery.graph.agents={{"cpu",{"host_load_store"},"host"}};
  discovery.graph.capacity_groups={{"physical",64ULL<<20}};
  discovery.graph.pools={{"opaque-payload",64ULL<<20,"host",page,{page},{},{},"physical"}};
  discovery.graph.access={{"direct","cpu-map","cpu","opaque-payload",{mm::AccessMode::read,mm::AccessMode::write},
                           {},{},mm::MappingMode::direct,{},{},{},{},{}}};
  discovery.scope={{"cpu"},{"opaque-payload"},{"opaque-payload"},{{"cpu",1}}};
  std::vector<unsigned> nodes;
  const auto* requested_node=std::getenv("VECOPS_TEST_MEMORY_NODE");
  if(requested_node)nodes.push_back(std::stoul(requested_node));
  discovery.pool_bindings={{"opaque-payload",nodes,"host"}};
  discovery.pool_available_bytes={{"opaque-payload",64ULL<<20}};
  mm::LinuxRuntimeOptions memory_options;
  memory_options.participant="rank-"+std::to_string(rank);memory_options.capacity_directory=directory;
  options.memory_runtime=take(mm::make_linux_runtime(std::move(discovery),memory_options));
  options.payload_pool="opaque-payload";
  auto authority=take(mm::details::SharedCapacityAuthority::open(directory,
      {{"physical",64ULL<<20,64ULL<<20}},{},"audit-rank-"+std::to_string(rank)));
  auto charged=[&] {
    uint64_t bytes=0;for(const auto& group:take(authority->snapshot()).groups)bytes+=group.committed_bytes;
    return bytes;
  };
  options.replica_levels={{0,0,1},{0,1,2}};options.copy_levels={1,1};
  options.threads=4;
  std::vector<uint32_t> copy_lanes;
  VecopsThreadPoolV1 executor{};
  executor.abi_major=VECOPS_THREAD_POOL_ABI_MAJOR;
  executor.struct_size=sizeof(executor);
  executor.context=&copy_lanes;
  executor.parallel_for=[](void* context,uint32_t lanes,void* payload,VecopsParallelTaskFn task,VecopsError*) -> int {
    static_cast<std::vector<uint32_t>*>(context)->push_back(lanes);
    std::vector<std::thread> workers;
    for(uint32_t lane=1;lane<lanes;++lane)workers.emplace_back([=]{task(payload,lane,lanes);});
    task(payload,0,lanes);
    for(auto& thread:workers)thread.join();
    return 0;
  };
  auto on_team=[](auto&& body) {
    struct Team {std::barrier<> phase{4};} team;
    std::mutex mutex;std::exception_ptr failure;std::vector<std::thread> lanes;
    auto work=[&](uint32_t lane) {
      struct Lane {Team* team;uint32_t id;} local{&team,lane};
      VecopsTeamContextV1 context{sizeof(VecopsTeamContextV1),lane,4,&local,
        [](void* opaque,VecopsError*)->int{
          auto& local=*static_cast<Lane*>(opaque);
          local.team->phase.arrive_and_wait();
          // A join releases workers independently. Deliberately delay one
          // return to expose reuse of mutable task metadata after empty phases.
          if(local.id==3)std::this_thread::sleep_for(std::chrono::microseconds(20));
          return 0;
        }};
      try{body(context);}catch(...){team.phase.arrive_and_drop();std::lock_guard lock(mutex);if(!failure)failure=std::current_exception();}
    };
    for(uint32_t lane=1;lane<4;++lane)lanes.emplace_back(work,lane);
    work(0);for(auto& lane:lanes)lane.join();if(failure)std::rethrow_exception(failure);
  };
  {
    // A real payload broadcast, not just a control barrier, precedes metadata
    // registration in applications that distribute weights/inputs cold.
    auto cold_options=options;cold_options.initial_capacity=page;
    cold_options.copy_levels={0,0};
    auto cold=Communicator::create(rank,ranks,cold_options,exchange,&executor);
    const auto before_consensus=cold->statistics();
    check(cold->preparation_consensus(true));
    check(!cold->preparation_consensus(rank!=1));
    check(!cold->preparation_consensus(rank==0));
    check(cold->preparation_consensus(true));
    check(cold->statistics().calls==before_consensus.calls &&
        cold->statistics().capacity_growths==before_consensus.capacity_growths);
    const size_t exchange_bytes=page*8+17;
    Specification deferred;deferred.operation=Operation::AllToAll;
    deferred.inputs.assign(ranks,Layout{{static_cast<int64_t>(exchange_bytes)},{1},1});
    deferred.outputs=deferred.inputs;
    auto deferred_plan=cold->prepare(deferred, /*defer_capacity=*/true);
    check(cold->statistics().capacity_growths==before_consensus.capacity_growths);
    Specification barrier;barrier.operation=Operation::Barrier;
    auto control=cold->prepare(barrier);control->execute(nullptr,nullptr);
    Specification broadcast;broadcast.operation=Operation::Broadcast;
    broadcast.inputs={Layout{{17},{1},1}};broadcast.outputs=broadcast.inputs;
    auto publication=cold->prepare(broadcast);
    std::array<uint8_t,17> small{};if(!rank)small.fill(73);
    const void* small_in[]{small.data()};void* small_out[]{small.data()};
    auto copy_before=cold->statistics().copy_bytes;
    publication->execute(small_out,small_in);for(auto byte:small)check(byte==73);
    check(cold->statistics().copy_bytes-copy_before==small.size()*(rank==0?2:1));
    std::array<uint8_t,17> separate{};
    void* separate_out[]{separate.data()};
    copy_before=cold->statistics().copy_bytes;
    publication->execute(separate_out,small_in);
    for(auto byte:separate)check(byte==73);
    check(cold->statistics().copy_bytes-copy_before==small.size()*(rank==0?2:1));
    const size_t bytes=page*4+17;
    Specification flat;flat.operation=Operation::AllGather;
    flat.inputs={Layout{{static_cast<int64_t>(bytes)},{1},1}};
    flat.outputs.assign(ranks,flat.inputs.front());flat.copy_levels={0,0};
    auto gather=cold->prepare(flat);
    auto relayed=flat;relayed.copy_levels={1,1};
    auto relay=cold->prepare(relayed);
    Specification borrowed=flat;borrowed.inputs=broadcast.inputs;
    borrowed.outputs.assign(ranks,broadcast.inputs.front());
    auto slow=cold->prepare(borrowed);
    small.fill(static_cast<uint8_t>(rank+31));
    slow->consume(small_in,[&](const void* const* sources,size_t count) {
      check(count==ranks);
      if(rank==2) {
        const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(5);
        while(!store->cold_provision_entered.load(std::memory_order_acquire)) {
          if(std::chrono::steady_clock::now()>deadline)throw std::runtime_error("slow-reader preparation timeout");
          std::this_thread::yield();
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
      }
      for(int peer=0;peer<ranks;++peer)for(size_t i=0;i<small.size();++i)
        check(static_cast<const uint8_t*>(sources[peer])[i]==peer+31);
      if(rank==2)store->cold_reader_stopped.store(1,std::memory_order_release);
    });
    if(!rank)store->cold_provision_entered.store(1,std::memory_order_release);
    // Leave enough room for the registered publication/relay union and one
    // page, even though geometric publication growth would exceed the limit.
    uint64_t expected=0;
    for(int owner=0;owner<ranks;++owner) {
      std::vector<bool> needed(ranks,false);
      for(const auto& partition:cold_options.replica_levels) {
        const auto targets=detail::balanced_relay_targets(partition,owner,std::vector<uint64_t>(ranks,bytes));
        for(int source=0;source<ranks;++source)needed[source]=needed[source] || targets[source]==owner;
      }
      const size_t publication=(ranks*exchange_bytes+page-1)/page*page;
      const size_t relay_bytes=(bytes+page-1)/page*page;
      expected+=publication+relay_bytes*std::count(needed.begin(),needed.end(),true);
    }
    std::shared_ptr<mm::Allocation> filler;
    if(!rank) {
      const auto remaining=take(authority->snapshot()).groups.front().hard_remaining_bytes;
      const auto committed=charged();
      check(expected>=committed && remaining>expected-committed+page);
      auto view=take(options.memory_runtime->view(take(options.memory_runtime->current_scope())));
      mm::BackingRequest request{"cold-near-capacity",memory_options.participant,"opaque-payload",
          remaining-(expected-committed)-page,page,mm::BackingMode::private_memory,{}};
      filler=std::make_shared<mm::Allocation>(take(options.memory_runtime->allocate(view,request)));
    }
    exchange("cold-budget-nearly-full");
    const auto before_probe=cold->statistics().capacity_growths;
    check(cold->provision_registered_capacity(false));
    check(cold->statistics().capacity_growths==before_probe);
    check(cold->provision_registered_capacity());
    check(store->cold_reader_stopped.load(std::memory_order_acquire)==1);
    check(!cold->provision_registered_capacity());
    exchange("cold-exact-union-observed");check(take(authority->snapshot()).groups.front().hard_remaining_bytes==page);
    cold->seal();check(!cold->provision_registered_capacity(false));
    const auto growths=cold->statistics().capacity_growths;
    std::vector<uint8_t> input(bytes),output(bytes*ranks);
    for(size_t i=0;i<bytes;++i)input[i]=static_cast<uint8_t>(i+rank*17);
    const void* in[]{input.data()};std::array<void*,ranks> out;
    for(int peer=0;peer<ranks;++peer)out[peer]=output.data()+peer*bytes;
    for(const auto& plan:{gather,relay}) {
      plan->execute(out.data(),in);
      for(int peer=0;peer<ranks;++peer)for(size_t i=0;i<bytes;++i)
        check(output[peer*bytes+i]==static_cast<uint8_t>(i+peer*17));
      check(cold->statistics().capacity_growths==growths);
    }
    std::vector<uint8_t> exchange_input(exchange_bytes*ranks),exchange_output(exchange_bytes*ranks);
    std::array<const void*,ranks> exchange_in;
    std::array<void*,ranks> exchange_out;
    for(int peer=0;peer<ranks;++peer) {
      exchange_in[peer]=exchange_input.data()+peer*exchange_bytes;
      exchange_out[peer]=exchange_output.data()+peer*exchange_bytes;
      std::fill_n(exchange_input.data()+peer*exchange_bytes,exchange_bytes,rank*ranks+peer);
    }
    deferred_plan->execute(exchange_out.data(),exchange_in.data());
    for(int peer=0;peer<ranks;++peer)for(size_t i=0;i<exchange_bytes;++i)
      check(exchange_output[peer*exchange_bytes+i]==peer*ranks+rank);
    check(cold->statistics().capacity_growths==growths);
    cold->close();filler.reset();exchange("cold-publications-and-filler-refunded");
    const auto snapshot=take(authority->snapshot());
    check(snapshot.roots.empty() && snapshot.grants.empty());
    check(snapshot.groups.front().committed_bytes==0 && snapshot.groups.front().pending_bytes==0);
  }
  options.small_copy=SmallCopyChunks{96,32};
  auto comm=Communicator::create(rank,ranks,options,exchange,&executor);
  // This CPU-only hardware fixture leaves the threshold unset. Automatic
  // discovery must leave SDMA disabled without a bound device.
  check(comm->statistics().sdma_device==-1);
  exchange("initial-source-roots");
  // Bootstrap allocates one real source root/rank. Potential relay address
  // space is sparse until a registered route actually requires its segment.
  const auto initial_charge=charged();exchange("initial-source-roots-observed");
  check(initial_charge==ranks*options.initial_capacity);
  {
    const std::vector<LocalTransfer> declarations{{0,1,4,24},{0,2,4,24},{0,1,13,51},{1,2,11,73}};
    std::vector<LocalTransfer> incident;
    for (auto row:declarations) if (row.source==rank || row.destination==rank) incident.push_back(row);
    std::reverse(incident.begin(),incident.end());
    auto mismatched=incident;
    if (rank==1) ++mismatched.at(1).bytes;
    try {
      comm->prepare_rank_local_transfers(mismatched);
      check(false);
    } catch (const std::invalid_argument&) {}
    auto bound=comm->prepare_rank_local_transfers(incident);
    check(bound.slots.size()==incident.size());
    const auto unposted=bound.schedule->begin();
    check(bound.schedule->cancel_unpublished(unposted));
    const auto generation=bound.schedule->begin();
    check(generation==unposted);
    LocalTransferSchedule::CopyWave wave;
    std::array<std::array<uint8_t,73>,4> inputs{},outputs{};
    for (size_t i=0; i<incident.size(); ++i) {
      const auto& row=incident[i];
      const auto slot=bound.slots[i];
      inputs[slot].fill(static_cast<uint8_t>(row.publication));
      if (row.source==rank)
        check(bound.schedule->publish(slot,generation,inputs[slot].data(),&wave)==LocalTransferSchedule::Step::compute);
    }
    bound.schedule->copy(wave);
    bound.schedule->commit(wave);
    exchange("negotiated-publications");
    if (rank!=2)check(!bound.schedule->cancel_unpublished(generation));
    for (size_t i=0; i<incident.size(); ++i) {
      const auto& row=incident[i];
      if (row.destination==rank)
        check(bound.schedule->receive(bound.slots[i],generation,outputs[bound.slots[i]].data(),
              LocalTransferMethod::cpu_copy,&wave)==LocalTransferSchedule::Step::compute);
    }
    bound.schedule->copy(wave);
    bound.schedule->commit(wave);
    for (size_t i=0; i<incident.size(); ++i) if (incident[i].destination==rank) {
      const auto first=outputs[bound.slots[i]].begin();
      check(std::all_of(first,first+incident[i].bytes,[&](uint8_t byte){return byte==incident[i].publication;}));
    }
    exchange("negotiated-acknowledgements");
    const auto next=bound.schedule->begin();
    check(next==generation+1);
    check(bound.schedule->retire(generation));
    check(bound.schedule->cancel_unpublished(next));
    bound.schedule->close();
    exchange("negotiated-regions-closed");
  }
  {
    using Step=LocalTransferSchedule::Step;
    std::array<std::string,ranks> names;
    transfer_names=&names;
    auto schedule=comm->prepare_local_transfers({{0,1,0,96},{0,2,0,96},{1,2,0,96}});
    exchange("fixed-transfer-roots-withdrawn");
    check(!transfer_names && !names[0].empty() && !names[1].empty() && names[2].empty());
    for (int source_rank:{0,1}) {
      const auto fd=shm_open(names[source_rank].c_str(),O_RDONLY|O_CLOEXEC,0);
      const bool inaccessible=fd<0 && errno==ENOENT;
      if (fd>=0) ::close(fd);
      check(inaccessible);
    }
    const auto generation=schedule->begin();
    std::array<uint8_t,96> source, first{}, second{};
    source.fill(static_cast<uint8_t>(rank+31));
    LocalTransferSchedule::CopyWave copies;
    const auto before=comm->statistics();
    copy_lanes.clear();
    if(rank==0) {
      check(!schedule->materialize(0,generation,first.data(),copies));
      check(copies.size()==0 && first.front()==0);
      check(schedule->publish(0,generation,source.data(),nullptr)==Step::pending);
      check(schedule->publish(0,generation,source.data(),&copies)==Step::compute);
      check(schedule->publish(1,generation,source.data(),&copies)==Step::compute);
    } else if(rank==1) {
      check(schedule->publish(2,generation,source.data(),&copies)==Step::compute);
    }
    exchange("range-copy-waves-pending");
    if(rank==2)check(!schedule->borrow(1,generation) && !schedule->borrow(2,generation));
    exchange("range-copy-waves-unpublished");
    schedule->copy(copies);
    exchange("range-copy-waves-copied");
    if(rank==2)check(!schedule->borrow(1,generation) && !schedule->borrow(2,generation));
    exchange("range-copy-waves-inspected-before-publish");
    schedule->commit(copies);
    exchange("range-copy-waves-published");
    if(rank==0) {
      check(schedule->materialize(0,generation,first.data(),copies));
      schedule->copy(copies);
      schedule->commit(copies);
      check(!schedule->retire(generation));
    }
    if(rank==1)check(schedule->receive(0,generation,first.data(),LocalTransferMethod::cpu_copy,&copies)==Step::compute);
    if(rank==2) {
      check(schedule->receive(1,generation,first.data(),LocalTransferMethod::cpu_copy,nullptr)==Step::pending);
      check(schedule->receive(1,generation,first.data(),LocalTransferMethod::cpu_copy,&copies)==Step::compute);
      check(schedule->receive(2,generation,second.data(),LocalTransferMethod::cpu_copy,&copies)==Step::compute);
      check(copy_lanes.empty());
    }
    exchange("range-copy-waves-receives-pending");
    schedule->copy(copies);
    exchange("range-copy-waves-copied-before-ack");
    if(rank==0)check(!schedule->retire(generation));
    exchange("range-copy-waves-inspected-before-ack");
    schedule->commit(copies);
    exchange("range-copy-waves-received");
    check(schedule->retire(generation));
    schedule->close();
    const auto after=comm->statistics();
    check(after.range_cpu_jobs-before.range_cpu_jobs==2);
    check(copy_lanes==(rank==2 ? std::vector<uint32_t>{4} : std::vector<uint32_t>{3,3}));
    check(std::all_of(first.begin(),first.end(),[](auto byte){return byte==31;}));
    if(rank==2)check(std::all_of(second.begin(),second.end(),[](auto byte){return byte==32;}));
  }
  {
    const std::vector<LocalTransfer> transfers{{0,1,0,page},{0,2,0,page},{1,0,0,page},{2,0,0,page}};
    const std::vector<size_t> slots{0,1,2,3};
    auto schedule=comm->prepare_local_transfers(transfers);
    auto& runtime=*options.memory_runtime;
    const auto view=take(runtime.view(take(runtime.current_scope())));
    const mm::BackingRequest request{"graph-producer",runtime.participant(),options.payload_pool,
        page,page,mm::BackingMode::shareable_remappable,{}};
    auto source=take(runtime.allocate(view,request));
    auto foreign=take(runtime.allocate(view,request));
    auto* address=static_cast<unsigned char*>(take(source.data()));
    SharedWorkspaceRange range{take(source.export_backing()),0};
    check(schedule->accepts_producer_pool(slots,options.payload_pool));
    try {
      schedule->bind_producers(slots,range,rank==0 ? take(foreign.data()) : address,page);
      check(false);
    } catch (const std::runtime_error& error) {
      check(std::string(error.what()).find("does not name its writable shared backing")!=std::string::npos);
    }
    auto bindings=schedule->bind_producers(slots,range,address,page);
    for (int round=0;round<3;++round) {
      const auto generation=schedule->begin(bindings);
      std::fill_n(address,page,static_cast<unsigned char>(round*ranks+rank));
      for (size_t i=0;i<slots.size();++i)
        if (transfers[i].destination==rank) check(!schedule->borrow(i,generation));
      exchange("unpublished-direct-producers");
      LocalTransferSchedule::CopyWave wave;
      for (size_t i=0;i<slots.size();++i)
        if (transfers[i].source==rank)
          check(schedule->publish(i,generation,address,&wave)==LocalTransferSchedule::Step::ready);
      check(wave.size()==0);
      exchange("published-direct-producers");
      check(!schedule->retire(generation));
      exchange("direct-producer-retirement-requires-readers");
      for (size_t i=0;i<slots.size();++i) if (transfers[i].destination==rank) {
        const auto* data=static_cast<const unsigned char*>(schedule->borrow(i,generation));
        check(data && std::all_of(data,data+page,[&](auto byte){return byte==round*ranks+transfers[i].source;}));
        schedule->acknowledge(i,generation);
      }
      exchange("direct-producer-readers-retired");
      check(schedule->retire(generation));
    }
    schedule->close();
  }
  for (int64_t bytes : {96, 97}) {
    Specification broadcast;
    broadcast.operation=Operation::Broadcast;
    broadcast.inputs=broadcast.outputs={Layout{{bytes},{1},1}};
    auto plan=comm->prepare(broadcast);
    std::vector<uint8_t> source(bytes,rank==0?42:0), destination(bytes,0);
    const void* input[]{source.data()};
    void* output[]{destination.data()};
    copy_lanes.clear();
    plan->execute(output,input);
    const std::vector<uint32_t> expected(bytes==96?(rank==0?2:1):0,3);
    check(copy_lanes==expected);
    check(std::all_of(destination.begin(),destination.end(),[](uint8_t x){return x==42;}));
  }
  // Three ranks, independent pointer rebinding, non-vector tails, empty and
  // single rows, canary padding, and unsupported large-run fallback.
  for(int run:{16,17,32,192,256,512})for(int rows:{0,1,13}) {
    const int stride=ranks*run+7;
    Specification s;s.operation=Operation::AllGather;
    s.inputs={Layout{{rows,run},{run,1},1}};
    s.outputs.assign(ranks,Layout{{rows,run},{stride,1},1});
    auto gather=comm->prepare(s);
    for(int iteration=0;iteration<2;++iteration) {
      std::vector<uint8_t> source(rows*run),destination(rows*stride+64,99);
      for(size_t i=0;i<source.size();++i)source[i]=uint8_t(rank*17+i+iteration);
      std::array<void*,ranks> destinations;
      for(int peer=0;peer<ranks;++peer)destinations[peer]=destination.data()+peer*run;
      const void* input[]{source.data()};
      if(iteration==0)gather->execute(destinations.data(),input);
      else on_team([&](const auto& team){gather->execute_on_team(destinations.data(),input,team);});
      for(int row=0;row<rows;++row) {
        for(int peer=0;peer<ranks;++peer)for(int byte=0;byte<run;++byte)
          check(destination[row*stride+peer*run+byte]==uint8_t(peer*17+row*run+byte+iteration));
        for(int byte=ranks*run;byte<stride;++byte)check(destination[row*stride+byte]==99);
      }
      for(size_t i=rows*stride;i<destination.size();++i)check(destination[i]==99);
    }
  }
  check(comm->statistics().row_copy_calls>0);
  {
    constexpr int count=65539;
    Specification partial_sum;
    partial_sum.operation=Operation::SumFloat32;
    partial_sum.inputs={Layout{{count},{1},sizeof(float)}};
    partial_sum.outputs=partial_sum.inputs;
    auto reduction=comm->prepare(partial_sum);
    std::vector<float> values(count, rank==0?1e20f:rank==1?-1e20f:3.0f);
    std::vector<float> result(count+2,-5.0f);
    const void* source[]{values.data()};
    void* target[]{result.data()+1};
    for(bool resident:{false,true}) {
      if(resident)on_team([&](const auto& team){reduction->execute_on_team(target,source,team);});
      else reduction->execute(target,source);
      check(result.front()==-5.0f && result.back()==-5.0f);
      for(auto i=1;i<=count;++i)check(result[i]==3.0f);
      std::fill(result.begin()+1,result.end()-1,0.0f);
    }
  }
  std::array<float,17> input;input.fill(rank+1);
  Specification spec;spec.operation=Operation::AllGather;
  spec.inputs={Layout{{17},{1},4}};spec.outputs.assign(ranks,spec.inputs[0]);
  auto plan=comm->prepare(spec);
  const void* inputs[]{input.data()};
  plan->consume(inputs,[&](const void* const* sources,size_t size) {
    check(size==ranks);for(int r=0;r<ranks;++r)for(int i=0;i<17;++i)check(static_cast<const float*>(sources[r])[i]==r+1);
  });
  Plan::TeamConsumer consumer=[&](const void* const* sources,size_t size,const VecopsTeamContextV1&) {
    check(size==ranks);for(int r=0;r<ranks;++r)for(int i=0;i<17;++i)check(static_cast<const float*>(sources[r])[i]==r+1);
  };
  on_team([&](const auto& team){plan->execute_on_team(nullptr,inputs,team,&consumer);});
  const auto before_rejection=charged();
  try {
    (void)comm->prepare_exchange(64ULL<<20,1,PagePlacement::Source,PageExchangeKind::AllGather);
    check(false);
  } catch(const ExchangeCapacityError& error) {
    const std::string text=error.what();
    check(text.find("backing admission")!=std::string::npos && text.find("rank 0")!=std::string::npos);
  }
  try {
    (void)comm->prepare_exchange(17*sizeof(float),1,PagePlacement::Source,PageExchangeKind::AllGather,
        rank==0?PageExchangeLayout{1,false,true}:PageExchangeLayout{});
    check(false);
  } catch(const std::invalid_argument& error) {
    check(std::string(error.what()).find("metadata mismatch")!=std::string::npos);
  }
  exchange("all-rejections-refunded");
  check(charged()==before_rejection);
  std::vector<std::shared_ptr<ExchangeBuffer>> buffers;
  for(auto placement:{PagePlacement::Source,PagePlacement::Destination}) {
    auto buffer=comm->prepare_exchange(17*sizeof(float),2,placement);
    if(requested_node)for(int peer=0;peer<ranks;++peer) {
      int policy=0;unsigned long nodes[16]{};
      auto* address=static_cast<const char*>(buffer->consumer(0))+peer*buffer->block_stride();
      check(syscall(SYS_get_mempolicy,&policy,nodes,1024,address,MPOL_F_ADDR)==0);
      check((policy&~MPOL_F_STATIC_NODES)==MPOL_BIND);
      check(nodes[std::stoul(requested_node)/64] == (1UL<<(std::stoul(requested_node)%64)));
    }
    for(int i=0;i<16;++i) {
      auto slot=i%2;buffer->begin(slot);
      auto* producer=static_cast<char*>(buffer->producer(slot));
      for(int peer=0;peer<ranks;++peer)for(int j=0;j<17;++j)
        reinterpret_cast<float*>(producer+peer*buffer->block_stride())[j]=rank*100+peer+i*1000;
      buffer->publish(slot);
      if(rank==2 && i==3)std::this_thread::sleep_for(std::chrono::milliseconds(20));
      auto* consumer=static_cast<const char*>(buffer->consumer(slot));
      for(int peer=0;peer<ranks;++peer)for(int j=0;j<17;++j)
        check(reinterpret_cast<const float*>(consumer+peer*buffer->block_stride())[j]==peer*100+rank+i*1000);
      buffer->retire(slot);
    }
    buffers.push_back(buffer);
  }
  // A waiting begin on one slot must not block retirement of another slot.
  auto concurrent=buffers.front();
  for(int slot=0;slot<2;++slot){concurrent->begin(slot);concurrent->publish(slot);}
  int waiting=rank%2,delayed=1-waiting;
  concurrent->retire(waiting);
  std::thread reader([&]{std::this_thread::sleep_for(std::chrono::milliseconds(20));concurrent->retire(delayed);});
  concurrent->begin(waiting);reader.join();
  concurrent->begin(delayed);
  for(int slot=0;slot<2;++slot){concurrent->publish(slot);concurrent->retire(slot);}
  comm->seal();
  // All regions and plans remain usable after freezing; no new descriptors.
  for(auto& buffer:buffers) {buffer->begin(0);buffer->publish(0);buffer->retire(0);}
  check(charged()>0);
  comm->close();exchange("all-roots-refunded");
  check(charged()==0);
  try{comm->prepare(spec);check(false);}catch(const std::runtime_error&){}
  for(auto op:{Operation::AllToAll,Operation::AllGather}) {
    // Keep actual graph-planned backing through a delayed push or through
    // materialization from peer/replica pages, including graph reuse.
    const bool gather=op==Operation::AllGather;
    auto split=Communicator::create(rank,ranks,options,exchange,&executor);
    const Layout layout{{17},{1},sizeof(float)};
    Specification deferred_spec;
    deferred_spec.operation=op;
    deferred_spec.inputs.assign(gather?1:ranks,layout);
    deferred_spec.outputs.assign(ranks,layout);
    auto plan=split->prepare(deferred_spec,true);
    auto view=take(options.memory_runtime->view(take(options.memory_runtime->current_scope())));
    auto sizes=plan->workspace_sizes();
    std::vector<mm::Allocation> allocations;
    allocations.reserve(sizes.size());
    CollectiveWorkspaceSite site{plan,77,std::vector<SharedWorkspaceRange>(sizes.size())};
    for(size_t segment=0;segment<sizes.size();++segment) {
      if(!sizes[segment])continue;
      allocations.push_back(take(options.memory_runtime->allocate(view,mm::BackingRequest{
          "split-test-"+std::to_string(segment),options.memory_runtime->participant(),options.payload_pool,
          sizes[segment],page,mm::BackingMode::shareable_remappable,{}})));
      site.ranges[segment].backing=take(allocations.back().export_backing());
    }
    auto workspace=split->bind_graph_workspace({site});
    auto deferred=plan->prepare_deferred(workspace,0,77);
    using Payload=std::array<std::array<float,17>,ranks>;
    auto result=std::make_shared<Payload>();
    for(int step=0;step<3;++step) {
      struct Lease { Payload input; std::shared_ptr<Payload> output; };
      auto lease=std::make_shared<Lease>();
      lease->output=result;
      for(int peer=0;peer<ranks;++peer) {
        lease->input[peer].fill(static_cast<float>(step*100+rank*10+peer));
        (*result)[peer].fill(-1);
      }
      std::weak_ptr<Lease> retained=lease;
      std::shared_ptr<const void> owner=lease;
      std::array<void*,ranks> destinations;
      std::array<const void*,ranks> sources;
      for(int peer=0;peer<ranks;++peer) {
        destinations[peer]=(*result)[peer].data();
        sources[peer]=lease->input[peer].data();
      }
      on_team([&](const auto& team){deferred->start_on_team(destinations.data(),sources.data(),team,owner);});
      lease.reset();owner.reset();
      check(!retained.expired());
      check(split->statistics().calls==static_cast<uint64_t>(step));
      for(int peer=0;peer<ranks;++peer) {
        const float expected=gather?static_cast<float>(step*100+peer*10):-1;
        check(std::ranges::all_of((*result)[peer],[&](float value){return value==expected;}));
      }
      try{workspace->close();check(false);}catch(const std::runtime_error& error){
        check(std::string(error.what()).find("incomplete collective publication")!=std::string::npos);
      }
      try{split->close();check(false);}catch(const std::runtime_error& error){
        check(std::string(error.what()).find("incomplete collective publication")!=std::string::npos);
      }
      if(step==2) {
        deferred->cancel();
        deferred->cancel();
        check(retained.expired() && split->statistics().calls==2);
        break;
      }
      if(rank==1)std::this_thread::sleep_for(std::chrono::milliseconds(3));
      on_team([&](const auto& team){deferred->wait_on_team(team);});
      check(retained.expired());
      for(int peer=0;peer<ranks;++peer)
        check(std::ranges::all_of((*result)[peer],[&](float value){
          return value==step*100+peer*10+(gather?0:rank);
        }));
    }
    workspace->close();
    split->close();
    exchange("split-workspace-closed");
  }
  exchange("split-collective-roots-refunded");
  check(charged()==0);

  {
    // A graph-resident reducer keeps result shards separate from the peer
    // input publications. It must preserve each rank's FP32 add order.
    auto graph_comm=Communicator::create(rank,ranks,options,exchange,&executor);
    const size_t count=65539;
    Specification sum;
    sum.operation=Operation::SumFloat32;
    sum.sum_publication_tasks=1;
    sum.inputs={Layout{{static_cast<int64_t>(count)},{1},sizeof(float)}};
    sum.outputs=sum.inputs;
    auto plan=graph_comm->prepare(sum,true);
    const auto sizes=plan->workspace_sizes();
    check(sizes.size()==ranks+1 && sizes.front() && sizes[rank+1]);
    check(std::ranges::count_if(sizes,[](size_t size){return size!=0;})==2);
    auto view=take(options.memory_runtime->view(take(options.memory_runtime->current_scope())));
    CollectiveWorkspaceSite site{plan,89,std::vector<SharedWorkspaceRange>(sizes.size())};
    for(size_t segment=0;segment<sizes.size();++segment) {
      if(!sizes[segment])continue;
      auto block=take(options.memory_runtime->allocate(view,mm::BackingRequest{
          "sum-graph-"+std::to_string(segment),options.memory_runtime->participant(),options.payload_pool,
          sizes[segment],page,mm::BackingMode::shareable_remappable,{}}));
      site.ranges[segment].backing=take(block.export_backing());
    }
    auto workspace=graph_comm->bind_graph_workspace({site});
    site.ranges.clear();
    std::vector<float> input(count+2,-5.0f), output(count+2,-5.0f);
    for(int replay=0;replay<5;++replay) {
      auto value=[&](size_t index){return static_cast<float>((index%103)+127*replay);};
      for(size_t i=0;i<count;++i)input[i+1]=rank==0?1e20f:rank==1?-1e20f:value(i);
      auto& target=replay%2?input:output;
      const void* sources[]={input.data()+1};
      void* destinations[]={target.data()+1};
      on_team([&](const auto& team){
        plan->execute_on_team(destinations,sources,team,nullptr,89,workspace.get(),0);
      });
      for(size_t i=0;i<count;++i)check(target[i+1]==value(i));
      check(target.front()==-5.0f && target.back()==-5.0f);
    }
    check(graph_comm->statistics().copy_bytes==5*2*count*sizeof(float));
    workspace->close();
    graph_comm->close();
  }
  exchange("sum-graph-workspace-roots-refunded");
  check(charged()==0);
  // A shared planning failure can abort every otherwise idle group. Staggered
  // cleanup must await stopped acknowledgements rather than reject the abort
  // flags and leak named physical roots. Exercise page aliases as well.
  auto idle=Communicator::create(rank,ranks,options,exchange,&executor);
  auto idle_exchange=idle->prepare_exchange(17*sizeof(float),1,PagePlacement::Destination);
  check(charged()>0);
  idle->abort();idle_exchange->abort();exchange("idle-aborted");
  if(rank==1)std::this_thread::sleep_for(std::chrono::milliseconds(40));
  idle->close();exchange("idle-aborted-roots-refunded");
  check(charged()==0);
  auto mismatched=Communicator::create(rank,ranks,options,exchange,&executor);
  auto same_shape=mismatched->prepare(spec);
  VecopsTeamContextV1 single{};
  single.worker_count=1;
  std::array<std::array<float,17>,ranks> mismatched_outputs{};
  for(auto& block:mismatched_outputs)block.fill(-1);
  std::array<void*,ranks> pointers;
  for(int peer=0;peer<ranks;++peer)pointers[peer]=mismatched_outputs[peer].data();
  try {
    same_shape->execute_on_team(pointers.data(),inputs,single,nullptr,rank==0?1:2);
    check(false);
  } catch(const std::runtime_error& error) {
    const std::string text=error.what();
    check(text.find("logical site mismatch")!=std::string::npos || text.find("peer aborted")!=std::string::npos);
  }
  for(auto& block:mismatched_outputs)
    check(std::all_of(block.begin(),block.end(),[](float value){return value==-1;}));
  mismatched->close();exchange("site-mismatch-refunded");
  check(charged()==0);
  auto failing=Communicator::create(rank,ranks,options,exchange,&executor);
  auto bad=failing->prepare_exchange(17*sizeof(float),1,PagePlacement::Destination);
  bad->begin(0,rank==0?1:2);
  try {
    bad->publish(0);
    check(false);
  } catch(const std::runtime_error& error) {
    const std::string text=error.what();
    check(text.find("logical collective site mismatch")!=std::string::npos || text.find("peer aborted")!=std::string::npos);
  }
}
}
int main(int argc,char** argv) {
  (void)argc;
  try {
    deferred_device_cancel(-1);
    deferred_device_cancel(sched_getcpu());
    replica_routing();
    packed_all_to_all_routing();
    copy_boundaries(detail::copy_backend());
    copy_boundaries(detail::portable::backend());
#if defined(VECOPS_TEST_COMM_COPY_AVX2)
    if(__builtin_cpu_supports("avx2"))copy_boundaries(detail::avx2::backend());
#endif
  } catch(const std::exception& error) {std::cerr<<error.what()<<'\n';return 1;}
  auto* mapping=mmap(nullptr,sizeof(Bootstrap),PROT_READ|PROT_WRITE,MAP_SHARED|MAP_ANONYMOUS,-1,0);
  if(mapping==MAP_FAILED)return 1;
  auto* store=new(mapping) Bootstrap;
  const auto directory=std::filesystem::absolute(argv[0]).parent_path()/("comm-capacity-"+std::to_string(getpid()));
  std::filesystem::create_directory(directory);
  std::filesystem::permissions(directory,std::filesystem::perms::owner_all,std::filesystem::perm_options::replace);
  std::array<pid_t,ranks> children;
  for(int rank=0;rank<ranks;++rank) {
    auto pid=fork();if(pid<0)return 1;
    if(!pid) {try{worker(rank,store,directory.string());_exit(0);}catch(const std::exception& e){std::cerr<<rank<<": "<<e.what()<<'\n';_exit(1);}}
    children[rank]=pid;
  }
  bool okay=true;
  for(auto pid:children){int status=0;waitpid(pid,&status,0);okay &= WIFEXITED(status) && WEXITSTATUS(status)==0;}
  if(okay) {
    try {
      auto authority=take(mm::details::SharedCapacityAuthority::open(directory,
          {{"physical",64ULL<<20,64ULL<<20}},{},"audit"));
      const auto snapshot=take(authority->snapshot());
      check(!snapshot.roots.empty() && snapshot.groups.front().committed_bytes>0);
      check(snapshot.groups.front().pending_bytes==0);
      for(const auto& root:snapshot.roots)
        check(root.owner.state==mm::details::SharedCapacityOwnerState::owner_dead);
      std::cout<<"3-rank Runtime payload/relay/page-alias tests passed; normal shutdown refunded all roots; "
               <<snapshot.roots.size()<<" aborted root receipts retained conservatively\n";
      // Every test child has been joined. The active-lease negative case must
      // retain receipts, but its named files must not leak into later tests.
      // Match kernel identity and test-child creator, never unlink by prefix
      // alone. Live production owners are deliberately not reclaimed this way.
      std::string boot;std::ifstream("/proc/sys/kernel/random/boot_id")>>boot;
      check(!boot.empty());
      size_t removed=0;
      for(const auto& entry:std::filesystem::directory_iterator("/dev/shm")) {
        const auto name=entry.path().filename().string();
        if(std::none_of(children.begin(),children.end(),[&](auto pid){return name.starts_with("vecops-"+std::to_string(pid)+"-");}))continue;
        struct stat info{};check(lstat(entry.path().c_str(),&info)==0);
        check(S_ISREG(info.st_mode) && info.st_uid==getuid());
        const auto identity="linux:"+boot+":"+std::to_string(info.st_dev)+":"+std::to_string(info.st_ino);
        const auto receipt=std::find_if(snapshot.roots.begin(),snapshot.roots.end(),[&](const auto& r){return r.physical_identity==identity;});
        check(receipt!=snapshot.roots.end() && receipt->bytes==static_cast<uint64_t>(info.st_size));
        check(unlink(entry.path().c_str())==0);++removed;
      }
      check(removed==snapshot.roots.size());
    }catch(const std::exception& error){std::cerr<<error.what()<<'\n';okay=false;}
  }
  store->~Bootstrap();munmap(mapping,sizeof(Bootstrap));
  if(okay)std::filesystem::remove_all(directory);
  else std::cerr<<"Failed communication test metadata retained at "<<directory<<'\n';
  return okay?0:1;
}
