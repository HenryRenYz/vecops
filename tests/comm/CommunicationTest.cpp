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
#include "vecops/platform/Isolation.h"
#include "comm/collective/CopyEngine.h"
#include "comm/shm/Mapping.h"
#include <filesystem>
#include <fstream>
#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstring>
#include <cstdlib>
#include <fcntl.h>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <mutex>
#include <sys/mman.h>
#include <sys/resource.h>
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
constexpr int ranks=3, phases=192;
struct Bootstrap {
  struct Record {std::atomic<int> ready{0};size_t bytes=0;char value[4096]{};} values[ranks][phases];
  std::atomic<int> cold_provision_entered{0},cold_reader_stopped{0};
};
void check(bool result, unsigned line = __builtin_LINE()) {
  if (!result) throw std::runtime_error("standalone communication assertion at line " + std::to_string(line));
}

std::vector<std::string> exchange_value(Bootstrap& store,int rank,size_t phase,const std::string& value) {
  check(phase<phases);
  auto& record=store.values[rank][phase];
  check(value.size()<=sizeof(record.value));
  record.bytes=value.size();
  std::memcpy(record.value,value.data(),value.size());
  record.ready.store(1,std::memory_order_release);
  std::vector<std::string> values;
  const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(5);
  for (int peer=0;peer<ranks;++peer) {
    const auto& completed=store.values[peer][phase];
    while (!completed.ready.load(std::memory_order_acquire)) {
      if (std::chrono::steady_clock::now()>deadline) throw std::runtime_error("test bootstrap timeout");
      std::this_thread::yield();
    }
    values.emplace_back(completed.value,completed.bytes);
  }
  return values;
}

// The test releases all lanes at each phase and drops a lane if its body throws.
class TestBarrier {
public:
  explicit TestBarrier(unsigned lanes) : lanes_(lanes), remaining_(lanes) {}

  void arrive_and_wait() {
    std::unique_lock lock(mutex_);
    const auto phase = phase_;
    if (--remaining_ == 0) next_phase();
    else changed_.wait(lock, [&] { return phase_ != phase; });
  }

  void arrive_and_drop() {
    std::lock_guard lock(mutex_);
    --lanes_;
    if (--remaining_ == 0) next_phase();
  }

private:
  void next_phase() {
    remaining_ = lanes_;
    ++phase_;
    changed_.notify_all();
  }

  unsigned lanes_, remaining_, phase_ = 0;
  std::mutex mutex_;
  std::condition_variable changed_;
};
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
    std::array<DmaSpan,8> spans{};
    size_t count=0;
    explicit FakeDevice(Script& value):script(value){}
    int device()const noexcept override{return 0;}
    bool local_controller()const noexcept override{return true;}
    void submit(std::span<const DmaSpan> batch,std::chrono::steady_clock::time_point)noexcept override {
      if(batch.size()>spans.size())std::terminate();
      count=batch.size();
      std::copy(batch.begin(),batch.end(),spans.begin());
      script.submitted.store(true,std::memory_order_release);
    }
    std::optional<DmaResult> query()noexcept override {
      if(!script.confirmed.load(std::memory_order_acquire))return {};
      if(script.result==DmaResult::completed)
        for(size_t i=0;i<count;++i)std::memcpy(spans[i].destination,spans[i].source,spans[i].bytes);
      return script.result;
    }
  };
  if(cpu<0) {
    const auto page=static_cast<size_t>(sysconf(_SC_PAGESIZE));
    auto* mapping=static_cast<char*>(mmap(nullptr,2*page,PROT_READ|PROT_WRITE,MAP_SHARED|MAP_ANONYMOUS,-1,0));
    check(mapping!=MAP_FAILED);
    const shm::Header header{mapping,vecops::platform::isolation().inter_numa};
    auto* destination=mapping+page;
    const auto child=fork();
    check(child>=0);
    if(!child) {
      const rlimit no_core{0,0};
      (void)setrlimit(RLIMIT_CORE,&no_core);
      auto drive=std::make_shared<ProgressExecutor>(ProgressExecutor::Options{-1,1,0});
      collective::CopyEngine unsafe;
      state.result=DmaResult::unsafe;
      state.confirmed.store(true,std::memory_order_release);
      unsafe.dma=collective::SdmaProgress::bind(std::make_unique<FakeDevice>(state),drive);
      std::array<char,64> source;
      source.fill(23);
      unsafe.dma_regions.push_back({destination,source.data(),source.size(),{},{}});
      unsafe.start_dma(std::chrono::steady_clock::now()+std::chrono::seconds(2));
      Statistics unsafe_stats;
      (void)unsafe.finish_dma(unsafe_stats,header);
      _exit(2);
    }
    int status=0;
    check(waitpid(child,&status,0)==child && WIFSIGNALED(status) && WTERMSIG(status)==SIGABRT);
    check(shm::load(&header.termination().aborted)==1 && !shm::load(&header.epochs().done));
    check(std::all_of(destination,destination+64,[](auto value){return value==0;}));
    munmap(mapping,2*page);
  }
  auto progress=std::make_shared<ProgressExecutor>(ProgressExecutor::Options{cpu,8,0});
  collective::CopyEngine engine;
  engine.sdma_min_bytes=1;
  engine.dma_devices={0,1};
  Options policy;
  const auto line=static_cast<int64_t>(vecops::platform::isolation().line_bytes);
  const Layout strided_layout{{2,line},{2*line,1},1};
  const collective::CopyShape strided(strided_layout,policy,2);
  const collective::CopyShape over_budget(strided_layout,policy,1);
  check(!engine.qualifies_dma_shape(over_budget,1,policy,0,8));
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
  std::jthread complete([&] {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    release();
  });
  check(!engine.finish_dma(stats,{},collective::CopyEngine::DmaCompletion::deferred));
  check(output==source && stats.sdma_bytes==source.size() && stats.sdma_batches==1 &&
        stats.sdma_deferred_bytes==source.size() && stats.sdma_deferred_batches==1);

  // Two independently planned methods in the same batch must not be
  // collapsed into the communicator's default DMA policy.
  alignas(256) std::array<char,256> payload{},cpu_out{},dma_out{};
  payload.fill(27);
  const collective::CopyShape dense(Layout{{256},{1},1},policy);
  std::vector<collective::Job> jobs{
    {&dense,payload.data(),cpu_out.data(),false,0,1,LocalTransferMethod::cpu_copy},
    {&dense,payload.data(),dma_out.data(),false,0,1,LocalTransferMethod::sdma}
  };
  reset();
  auto tasks=engine.prepare_batch(jobs,policy,stats,4096);
  check(tasks==dense.cpu_tasks && jobs[0].tasks==tasks && jobs[1].tasks==0);
  check(engine.dma_regions.size()==1 && engine.dma_regions.front().destination==dma_out.data());
  engine.start_dma(std::chrono::steady_clock::now()+std::chrono::seconds(2));
  collective::Batch cpu_batch{jobs,tasks,engine.backend};
  collective::Batch::work(&cpu_batch,0,1);
  release();
  check(!engine.finish_dma(stats,{}));
  check(cpu_out==payload && dma_out==payload);

  struct CopyCalls {
    size_t dense_bytes=0,strided_bytes=0,joins=0;
    bool strided_before_receipt=false;
    const std::atomic<bool>* confirmed=nullptr;
  };
  static thread_local CopyCalls* observed=nullptr;
  auto spy=detail::copy_backend();
  spy.bytes=[](void* destination,const void* source,size_t bytes) noexcept {
    observed->dense_bytes+=bytes;
    detail::copy_backend().bytes(destination,source,bytes);
  };
  spy.layout=[](const VecopsByteLayoutCopyV1& copy) noexcept {
    observed->strided_before_receipt|=!observed->confirmed->load(std::memory_order_acquire);
    observed->strided_bytes+=(copy.end-copy.begin)*copy.element_bytes;
    detail::copy_backend().layout(copy);
  };
  const auto run_batch=[&](DmaResult result,bool resident) {
    constexpr uint32_t lanes=4;
    const auto width=static_cast<size_t>(line);
    alignas(4096) std::array<char,4096> input,plain,rebuilt;
    check(2*lanes*width<=rebuilt.size());
    for(size_t i=0;i<input.size();++i)input[i]=static_cast<char>(i%97);
    plain.fill(99);
    rebuilt.fill(99);
    policy.chunk_bytes=width;
    policy.sdma_min_strided_run_bytes=width;
    const collective::CopyShape compact(Layout{{lanes*line},{1},1},policy);
    const collective::CopyShape strided(Layout{{lanes,line},{2*line,1},1},policy,lanes);
    std::vector<collective::Job> jobs{
      {&compact,input.data(),plain.data(),false,0,1,LocalTransferMethod::cpu_copy},
      {&strided,input.data(),rebuilt.data(),false,0,1,LocalTransferMethod::sdma},
    };
    reset();
    state.result=result;
    engine.backend=&spy;
    std::array<CopyCalls,lanes> calls;
    for(auto& lane:calls)lane.confirmed=&state.confirmed;
    std::jthread confirm([&] {
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
      release();
    });
    Statistics counts;
    const auto stop=std::chrono::steady_clock::now()+std::chrono::seconds(2);
    if(resident) {
      const auto tasks=engine.prepare_batch(jobs,policy,counts,4096);
      check(tasks==lanes && jobs[1].tasks==0 && engine.dma_regions.size()==1);
      TestBarrier sync(lanes);
      const auto run_lane=[&](uint32_t lane) {
        observed=&calls[lane];
        engine.batch_on_team({jobs,tasks,&spy,width},lane,lanes,counts,stop,{},[&] {
          ++observed->joins;
          sync.arrive_and_wait();
        });
        observed=nullptr;
      };
      std::vector<std::jthread> team;
      for(uint32_t lane=1;lane<lanes;++lane)team.emplace_back(run_lane,lane);
      // The resident caller is lane zero and owns caller-driven progress.
      run_lane(0);
    } else {
      VecopsThreadPoolV1 executor{};
      executor.context=calls.data();
      executor.parallel_for=[](void* context,uint32_t workers,void* work,VecopsParallelTaskFn fn,VecopsError*) {
        auto* lane_calls=static_cast<CopyCalls*>(context);
        std::vector<std::jthread> team;
        for(uint32_t lane=0;lane<workers;++lane)team.emplace_back([&,lane] {
          observed=&lane_calls[lane];
          fn(work,lane,workers);
        });
        return 0;
      };
      engine.batch(jobs,lanes,policy,counts,4096,&executor,stop,{});
    }
    confirm.join();
    const auto failed=result==DmaResult::unavailable;
    check(counts.sdma_fallbacks==failed && counts.sdma_batches==!failed);
    check(counts.copy_bytes==2*lanes*width);
    for(size_t lane=0;lane<lanes;++lane) {
      check(calls[lane].dense_bytes==width && calls[lane].strided_bytes==(failed?width:0));
      check(!calls[lane].strided_before_receipt);
      check(calls[lane].joins==(resident?1+failed:0));
      check(std::equal(input.data()+lane*width,input.data()+(lane+1)*width,rebuilt.data()+2*lane*width));
      check(std::all_of(rebuilt.data()+(2*lane+1)*width,rebuilt.data()+(2*lane+2)*width,
                        [](auto value){return value==99;}));
    }
    check(std::equal(input.data(),input.data()+lanes*width,plain.data()));
  };
  run_batch(DmaResult::unavailable,false);
  run_batch(DmaResult::unavailable,true);
  run_batch(DmaResult::completed,true);
}
Options test_options(int rank,size_t page,const std::string& directory,bool with_fallback=false) {
  Options options;
  options.early_snapshot=std::getenv("VECOPS_TEST_EARLY_SNAPSHOT")!=nullptr;
  options.timeout_ms=5000;
  options.relay_threshold=0;
  mm::LinuxDiscovery discovery;
  discovery.graph.agents={{"cpu",{"host_load_store"},"host"}};
  discovery.graph.capacity_groups={{"physical",64ULL<<20}};
  discovery.graph.pools={{"opaque-payload",64ULL<<20,"host",page,{page},{},{},"physical"}};
  discovery.graph.access={{"direct","cpu-map","cpu","opaque-payload",{mm::AccessMode::read,mm::AccessMode::write},
                           {},{},mm::MappingMode::direct,{},{},{},{},{}}};
  discovery.scope={{"cpu"},{"opaque-payload"},{"opaque-payload"},{{"cpu",1}}};
  std::vector<unsigned> nodes;
  const auto* requested_node=std::getenv("VECOPS_TEST_MEMORY_NODE");
  if (requested_node) nodes.push_back(std::stoul(requested_node));
  discovery.pool_bindings={{"opaque-payload",nodes,"host"}};
  discovery.pool_available_bytes={{"opaque-payload",64ULL<<20}};
  if(with_fallback) {
    constexpr auto fallback="alternate-payload";
    discovery.graph.pools.front().capacity_bytes=page*16;
    discovery.graph.pools.push_back({fallback,page*24,"host",page,{page},{},{},"physical"});
    auto access=discovery.graph.access.front();
    access.id="alternate-direct";
    access.pool=fallback;
    discovery.graph.access.push_back(std::move(access));
    discovery.scope.allocatable_pools.push_back(fallback);
    discovery.scope.accessible_pools.push_back(fallback);
    discovery.pool_bindings.push_back({fallback,nodes,"host"});
    discovery.pool_available_bytes.emplace(fallback,64ULL<<20);
    options.payload_fallback_pools={fallback};
  }
  mm::LinuxRuntimeOptions memory_options;
  memory_options.participant="rank-"+std::to_string(rank);
  memory_options.capacity_directory=directory;
  options.memory_runtime=take(mm::make_linux_runtime(std::move(discovery),memory_options));
  options.payload_pool="opaque-payload";
  return options;
}

void local_payload_pool_fallback(const Options& options,size_t page) {
  shm::PayloadStore store(options.memory_runtime,options.payload_pool,options.payload_fallback_pools);
  shm::PayloadWire wire;
  auto primary=store.allocate(page,wire);
  check(shm::wire_text(wire.pool,sizeof(wire.pool))==options.payload_pool);
  auto spilled=store.allocate(page*32,wire,0,options.payload_pool);
  check(wire.parts==2);
  auto imported=store.import(wire);
  check(imported.size()==2);
  check(imported.front().backing->info().segments.front().pool==options.payload_pool);
  check(imported.back().backing->info().segments.front().pool==options.payload_fallback_pools.front());
  shm::PayloadWindow alias;
  alias.reserve(store,wire.bytes);
  alias.map(store,0,wire.bytes,imported,0,true);
  auto* owner=static_cast<char*>(take(spilled.allocation->data()));
  std::fill_n(owner,wire.bytes,char{0x5a});
  check(std::equal(owner,owner+wire.bytes,alias.address));
  alias.address[imported.front().size_bytes]=char{0x2b};
  check(owner[imported.front().size_bytes]==char{0x2b});
  try {
    (void)store.allocate(64ULL<<20,wire,0,options.payload_pool);
    check(false);
  } catch(const shm::MemoryFailure& failure) {check(failure.capacity_exhausted());}
}

void with_local_ranks(const Options& options,const auto& work) {
  auto bootstrap=std::make_unique<Bootstrap>();
  std::array<std::exception_ptr,ranks> failures{};
  std::vector<std::jthread> workers;
  for (int rank=0;rank<ranks;++rank) workers.emplace_back([&,rank] {
    try {
      size_t phase=0;
      Exchange exchange=[&,rank](const std::string& value) {
        return exchange_value(*bootstrap,rank,phase++,value);
      };
      auto comm=Communicator::create(rank,ranks,options,exchange);
      work(rank,*comm,exchange);
      comm->close();
    } catch (...) {failures[rank]=std::current_exception();}
  });
  for (auto& worker:workers) worker.join();
  for (const auto& failure:failures) if (failure) std::rethrow_exception(failure);
}

void producer_pool_candidates(const Options& options,size_t page) {
  const std::vector<LocalTransfer> transfers{{0,1,0,page},{0,2,0,page},{1,0,0,page},{2,0,0,page}};
  const std::vector<size_t> slots{0,1,2,3};
  const auto& primary=options.payload_pool;
  const auto& alternate=options.payload_fallback_pools.front();
  with_local_ranks(options,[&](int rank,Communicator& comm,const Exchange&) {
    auto schedule=comm.prepare_local_transfers(transfers);
    const auto choices=rank==0 ? std::vector<std::string>{primary,alternate}
                              : std::vector<std::string>{alternate,primary};
    check(schedule->producer_pools(slots,choices)==choices);
    schedule->close();
  });
}

void producer_physical_ranges(const Options& options,size_t page) {
  auto& runtime=*options.memory_runtime;
  const auto view=take(runtime.view(take(runtime.current_scope())));
  const auto bytes=2*page;
  const mm::BackingRequest request{"graph-producer-shared-root",runtime.participant(),options.payload_pool,
      ranks*bytes,page,mm::BackingMode::shareable_remappable,{}};
  auto allocation=take(runtime.allocate(view,request));
  auto backing=take(allocation.export_backing());
  const auto* root=static_cast<const std::byte*>(take(allocation.data()));
  const std::vector<LocalTransfer> transfers{{0,1,0,bytes},{0,2,0,bytes},{1,0,0,bytes},{2,0,0,bytes}};
  const std::vector<size_t> slots{0,1,2,3}, omitted_reader{0,2,3};
  with_local_ranks(options,[&](int rank,Communicator& comm,const Exchange& exchange) {
    auto schedule=comm.prepare_local_transfers(transfers);
    mm::LinuxPageStore pages;
    const std::array access{mm::AccessMode::read,mm::AccessMode::write};
    struct Attempt { const std::vector<size_t>& slots; bool overlap; std::string_view error; };
    for (const auto& attempt : {Attempt{omitted_reader,false,"omits a reader of its publication"},
                                Attempt{slots,true,"writer ranges physically overlap"},
                                Attempt{slots,false,{}}}) {
      // All ranks can export their ranges because one process owns the
      // backing. Each rank maps its writable alias at a separate VA.
      const size_t offset=rank*bytes-(rank==1 && attempt.overlap ? page : 0);
      auto reserved=take(pages.reserve(bytes,page));
      auto mapping=take(pages.map(*reserved,backing,{offset,0,bytes},access));
      auto* data=static_cast<uint8_t*>(take(mapping->data()));
      check(static_cast<const void*>(data)!=static_cast<const void*>(root+offset));
      std::shared_ptr<const LocalTransferSchedule::ProducerBindings> bindings;
      try {
        bindings=schedule->bind_producers(attempt.slots,{{backing,offset,bytes}},data,bytes);
      } catch (const std::runtime_error& failure) {
        if (attempt.error.empty()) throw;
        check(std::string_view(failure.what()).find(attempt.error)!=std::string_view::npos);
      }
      check(static_cast<bool>(bindings)==attempt.error.empty());
      if (!bindings) continue;

      const auto generation=schedule->begin(bindings);
      std::fill_n(data,bytes,static_cast<uint8_t>(rank+41));
      for (const auto i:slots) if (transfers[i].source==rank)
        check(schedule->publish(i,generation,data,nullptr)==LocalTransferSchedule::Step::ready);
      exchange("adjacent-physical-producers-published");
      for (const auto i:slots) if (transfers[i].destination==rank) {
        const auto* source=static_cast<const uint8_t*>(schedule->borrow(i,generation));
        check(source && std::all_of(source,source+bytes,[&](uint8_t value){return value==transfers[i].source+41;}));
        schedule->acknowledge(i,generation);
      }
      exchange("adjacent-physical-producers-read");
      check(schedule->retire(generation));
    }
    schedule->close();
  });
}

void local_publication_receipts(const Options& options) {
  using Step=LocalTransferSchedule::Step;
  constexpr size_t bytes=96, independent=0, first_reader=1, last_reader=2, third=3;
  const std::vector<LocalTransfer> transfers{{0,1,0,bytes},{0,1,1,bytes},{0,2,1,bytes},{0,2,2,bytes}};
  with_local_ranks(options,[&](int rank,Communicator& comm,const Exchange& exchange) {
    auto schedule=comm.prepare_local_transfers(transfers);
    const auto unpublished=schedule->begin();
    if (rank==0) {
      auto* output=schedule->receive_target(first_reader,unpublished);
      check(output && output==schedule->receive_target(last_reader,unpublished));
      check(schedule->receive_target(third,unpublished));
    }
    try {
      schedule->close();
      check(false);
    } catch (const std::runtime_error& failure) {
      check(std::string_view(failure.what()).find("active host-local transfer")!=std::string_view::npos);
    }
    check(schedule->cancel_unpublished(unpublished));
    const auto first=schedule->begin();
    auto second=schedule->begin();
    check(first==unpublished && second==first+1);
    LocalTransferSchedule::CopyWave wave;
    std::array<uint8_t,bytes> buffer;
    const auto produce=[&](size_t slot,uint64_t generation,uint8_t value) {
      auto* output=static_cast<uint8_t*>(schedule->receive_target(slot,generation));
      check(output);
      std::fill_n(output,bytes,value);
      check(schedule->publish(slot,generation,output,nullptr)==Step::ready);
    };
    const auto read=[&](size_t slot,uint64_t generation,uint8_t value) {
      const auto* data=static_cast<const uint8_t*>(schedule->borrow(slot,generation));
      check(data && std::all_of(data,data+bytes,[&](uint8_t byte){return byte==value;}));
    };
    if (rank==0) {
      produce(first_reader,first,19);
      produce(third,first,23);
      buffer.fill(29);
      check(schedule->publish(independent,first,buffer.data(),&wave)==Step::compute);
      schedule->copy(wave);
    }
    exchange("first-wave-uncommitted");
    if (rank==1) check(!schedule->borrow(independent,first));
    exchange("first-wave-checked");
    if (rank==0) schedule->commit(wave);
    exchange("first-wave-visible");
    if (rank==1) {
      read(independent,first,29);
      read(first_reader,first,19);
      schedule->acknowledge(independent,first);
      const auto before=comm.statistics();
      schedule->acknowledge(first_reader,first,true);
      schedule->acknowledge(first_reader,first,true);
      const auto after=comm.statistics();
      check(after.copy_bytes-before.copy_bytes==bytes && after.range_cpu_jobs-before.range_cpu_jobs==1);
      try {
        schedule->receive(first_reader,first,buffer.data(),LocalTransferMethod::cpu_copy,nullptr);
        check(false);
      } catch (const std::logic_error&) {}
    } else if (rank==2) {
      read(last_reader,first,19);
      read(third,first,23);
      schedule->acknowledge(third,first);
    }
    exchange("first-wave-one-pending-reader");
    if (rank==0) {
      check(!schedule->retire(first));
      check(!schedule->receive_target(first_reader,second));
      check(schedule->receive_target(independent,second));
      check(!schedule->cancel_unpublished(first));
    }
    exchange("first-wave-pending-reader-checked");
    check(schedule->cancel_unpublished(second));
    second=schedule->begin();
    check(second==first+1);
    if (rank==2) schedule->acknowledge(last_reader,first);
    exchange("first-wave-peer-acks-complete");
    if (rank==0) {
      check(!schedule->receive_target(last_reader,second));
      check(schedule->materialize(last_reader,first,buffer.data(),wave));
      schedule->copy(wave);
      schedule->commit(wave);
      check(std::ranges::all_of(buffer,[](auto value){return value==19;}));
      produce(independent,second,31);
      check(schedule->retire(first));
      produce(first_reader,second,37);
      produce(third,second,41);
    }
    exchange("second-wave-visible");
    if (rank!=0) {
      const auto shared=rank==1 ? first_reader : last_reader;
      const auto separate=rank==1 ? independent : third;
      try {
        schedule->acknowledge(shared,first);
        check(false);
      } catch (const std::invalid_argument&) {}
      check(schedule->retire(first));
      read(shared,second,37);
      read(separate,second,rank==1 ? 31 : 41);
      schedule->acknowledge(shared,second);
      schedule->acknowledge(separate,second);
    }
    exchange("second-wave-acked");
    check(schedule->retire(second));
    const auto next=schedule->begin();
    if (rank==0) {
      check(schedule->receive_target(independent,next));
      check(schedule->receive_target(first_reader,next));
      check(schedule->receive_target(third,next));
    }
    check(schedule->cancel_unpublished(next));
    schedule->close();
  });
}

void receiver_owned_publications(int rank,const std::shared_ptr<LocalTransferSchedule>& lease,const Exchange& exchange,
                                 const std::array<shm::PayloadWire,ranks>& roots,size_t page) {
  using Step=LocalTransferSchedule::Step;
  constexpr size_t bytes=96,fanout=0,owner_reader=1,source_owned=2,other_writer=3;
  auto& schedule=*lease;
  const auto verify_mapping=[&](const void* data,int owner,size_t offset,bool write) {
    check(data);
    const auto& root=roots[owner];
    const mm::ExternalMemoryView view{"publication-test",
        {shm::wire_text(root.address_space,sizeof(root.address_space)),reinterpret_cast<uintptr_t>(data)},
        bytes,{},lease,false,{}};
    const auto description=take(mm::LinuxPageStore::describe_external(view,"publication-test",0));
    check(description.spans.size()==1);
    const auto& span=description.spans.front();
    check(span.physical_identity==shm::wire_text(root.identity,sizeof(root.identity)) &&
          span.physical_offset_bytes==root.offset+offset && span.size_bytes==bytes);
    check(std::ranges::find(span.access,mm::AccessMode::read)!=span.access.end());
    check((std::ranges::find(span.access,mm::AccessMode::write)!=span.access.end())==write);
  };
  const auto cancelled=schedule.begin();
  if (rank==0) {
    auto* target=schedule.receive_target(fanout,cancelled);
    check(target && schedule.receive_target(owner_reader,cancelled)==target);
  }
  if (rank==1) check(schedule.receive_target(other_writer,cancelled));
  if (rank==2) {
    try {schedule.receive_target(owner_reader,cancelled);check(false);}
    catch (const std::invalid_argument&) {}
  }
  check(schedule.cancel_unpublished(cancelled));
  const auto first=schedule.begin();
  const auto second=schedule.begin();
  check(first==cancelled);

  const auto writer_edge=rank==0 ? fanout : other_writer;
  LocalTransferSchedule::CopyWave wave;
  std::array<uint8_t,bytes> source,legacy,local;
  if (rank<2) {
    auto* target=schedule.receive_target(writer_edge,first);
    verify_mapping(target,2,rank*page,true);
    source.fill(static_cast<uint8_t>(rank+61));
    check(schedule.publish(writer_edge,first,source.data(),&wave)==Step::compute);
    if (rank==0) {
      const mm::ExternalMemoryView inaccessible{"unbound-writer-region",
          {shm::wire_text(roots[2].address_space,sizeof(roots[2].address_space)),
              reinterpret_cast<uintptr_t>(target)+page},bytes,{},lease,false,{}};
      check(!mm::LinuxPageStore::describe_external(inaccessible,"unbound-writer-region",0));
      verify_mapping(schedule.receive_target(source_owned,first,false),0,page,true);
      legacy.fill(63);
      check(schedule.publish(source_owned,first,legacy.data(),&wave)==Step::compute);
    }
    schedule.copy(wave);
  }
  exchange("receiver-owned-data-written-before-ready");
  if (rank==1) check(!schedule.borrow(fanout,first));
  if (rank==2) {
    check(!schedule.borrow(owner_reader,first));
    check(!schedule.borrow(other_writer,first));
    check(!schedule.borrow(source_owned,first));
  }
  exchange("receiver-owned-read-before-ready-rejected");
  if (rank<2) schedule.commit(wave);
  exchange("receiver-owned-ready");

  const auto read=[&](size_t slot,uint64_t generation,int owner,size_t offset,uint8_t expected) {
    const auto* data=static_cast<const uint8_t*>(schedule.borrow(slot,generation));
    verify_mapping(data,owner,offset,false);
    check(std::all_of(data,data+bytes,[&](auto byte){return byte==expected;}));
  };
  if (rank==1) {
    read(fanout,first,2,0,61);
    schedule.acknowledge(fanout,first);
  } else if (rank==2) {
    read(owner_reader,first,2,0,61);
    read(other_writer,first,2,page,62);
    read(source_owned,first,0,page,63);
  }
  exchange("backing-owner-reader-still-live");
  if (rank<2) {
    check(!schedule.receive_target(writer_edge,second));
    check(!schedule.retire(first));
  }
  exchange("receiver-owned-writer-blocked-by-reader");
  if (rank==2) for (const auto slot:{owner_reader,other_writer,source_owned}) schedule.acknowledge(slot,first);
  exchange("receiver-owned-readers-acked");
  if (rank<2) {
    check(!schedule.receive_target(writer_edge,second));
    check(schedule.materialize(writer_edge,first,local.data(),wave));
    schedule.copy(wave);
    schedule.commit(wave);
    check(source==local);
    if (rank==0) {
      try {schedule.materialize(source_owned,first,local.data(),wave);check(false);}
      catch (const std::invalid_argument&) {}
    }
  }
  check(schedule.retire(first));
  if (rank<2) check(schedule.receive_target(writer_edge,second));
  check(schedule.cancel_unpublished(second));
}

void worker(int rank,Bootstrap* store,const std::string& directory) {
  size_t phase=0;
  std::array<shm::PayloadWire,ranks>* transfer_wires=nullptr;
  bool corrupt_receiver_descriptor=false;
  Exchange exchange=[&](const std::string& value) {
    auto values=exchange_value(*store,rank,phase++,value);
    if (transfer_wires && value.size()==sizeof(shm::PayloadWire)) {
      for (int peer=0;peer<ranks;++peer) {
        check(values[peer].size()==sizeof(shm::PayloadWire));
        shm::PayloadWire wire;
        std::memcpy(&wire,values[peer].data(),sizeof(wire));
        (*transfer_wires)[peer]=wire;
      }
      if (rank==1 && corrupt_receiver_descriptor) {
        auto invalid=(*transfer_wires)[2];
        shm::wire_text(invalid.identity,sizeof(invalid.identity),"wrong receiver backing");
        values[2].assign(reinterpret_cast<const char*>(&invalid),sizeof(invalid));
      }
      transfer_wires=nullptr;
    }
    return values;
  };
  const auto page=static_cast<uint64_t>(sysconf(_SC_PAGESIZE));
  auto options=test_options(rank,page,directory);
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
    TestBarrier team{4};
    std::mutex mutex;std::exception_ptr failure;std::vector<std::thread> lanes;
    auto work=[&](uint32_t lane) {
      struct Lane {TestBarrier* team;uint32_t id;} local{&team,lane};
      VecopsTeamContextV1 context{sizeof(VecopsTeamContextV1),lane,4,&local,
        [](void* opaque,VecopsError*)->int{
          auto& local=*static_cast<Lane*>(opaque);
          local.team->arrive_and_wait();
          // A join releases workers independently. Deliberately delay one
          // return to expose reuse of mutable task metadata after empty phases.
          if(local.id==3)std::this_thread::sleep_for(std::chrono::microseconds(20));
          return 0;
        }};
      try{body(context);}catch(...){team.arrive_and_drop();std::lock_guard lock(mutex);if(!failure)failure=std::current_exception();}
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
    auto deferred_plan=cold->prepare(deferred,Communicator::CollectiveBacking::deferred);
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
      mm::BackingRequest request{"cold-near-capacity",options.memory_runtime->participant(),"opaque-payload",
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
  // Bootstrap opens control pages only. A payload or relay root needs a
  // registered demand or an actual eager call.
  const auto initial_charge=charged();exchange("initial-source-roots-observed");
  check(initial_charge==0);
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
    std::array<shm::PayloadWire,ranks> publications{};
    transfer_wires=&publications;
    auto schedule=comm->prepare_local_transfers({{0,1,0,96},{0,2,0,96},{1,2,0,96}});
    exchange("fixed-transfer-roots-withdrawn");
    check(!transfer_wires && publications[0].bytes && publications[1].bytes && !publications[2].bytes);
    shm::PayloadStore verifier(options.memory_runtime,options.payload_pool);
    for (int source_rank:{0,1}) {
      try {
        verifier.import(publications[source_rank]);
        check(false);
      } catch (const shm::MemoryFailure&) {
        // Already mapped peers still hold the lease used by the schedule below.
      }
    }
    const auto generation=schedule->begin();
    std::array<uint8_t,96> source;
    alignas(4096) std::array<uint8_t,256> first{};
    std::array<uint8_t,96> second{};
    source.fill(static_cast<uint8_t>(rank+31));
    LocalTransferSchedule::CopyWave copies;
    const auto before=comm->statistics();
    copy_lanes.clear();
    if(rank==0) {
      check(!schedule->materialize(0,generation,first.data(),copies));
      check(copies.size()==0 && first.front()==0);
      check(schedule->receive_target(0,generation));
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
    if (rank==2) {
      alignas(4096) std::array<uint8_t,96> direct_input,direct_output{};
      direct_input.fill(55);
      const LocalTransferSchedule::CopyRange independent{direct_output.data(),direct_input.data(),96};
      const LocalTransferSchedule::CopyRange write_after_read{direct_output.data(),first.data(),96};
      check(!schedule->copy(copies,{&write_after_read,1}));
      const LocalTransferSchedule::CopyRange partial_alias{direct_input.data()+1,direct_input.data(),95};
      check(!schedule->copy(copies,{&partial_alias,1}));
      if (96%vecops::platform::isolation().inter_numa) {
        const LocalTransferSchedule::CopyRange adjacent{first.data()+96,direct_input.data(),96};
        check(!schedule->copy(copies,{&adjacent,1}));
      }
      check(copy_lanes.empty() && first.front()==0 && direct_output.front()==0);
      check(schedule->copy(copies,{&independent,1}));
      check(std::all_of(direct_output.begin(),direct_output.end(),[](auto byte){return byte==55;}));
    } else {
      schedule->copy(copies);
    }
    exchange("range-copy-waves-copied-before-ack");
    if(rank==0)check(!schedule->retire(generation));
    exchange("range-copy-waves-inspected-before-ack");
    schedule->commit(copies);
    exchange("range-copy-waves-received");
    check(schedule->retire(generation));
    schedule->close();
    const auto after=comm->statistics();
    check(after.range_cpu_jobs-before.range_cpu_jobs==2);
    check(after.range_cpu_direct_bytes-before.range_cpu_direct_bytes==(rank==2 ? 96 : 0));
    check(copy_lanes==(rank==2 ? std::vector<uint32_t>{4} : std::vector<uint32_t>{3,3}));
    check(std::all_of(first.begin(),first.begin()+96,[](auto byte){return byte==31;}));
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
    auto range=take(source.export_range());
    check(schedule->producer_pools(slots,std::vector<std::string>{"unavailable",options.payload_pool}) ==
          std::vector<std::string>{options.payload_pool});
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
  {
    const std::vector<LocalTransfer> transfers{{0,1,1,96,2},{0,2,1,96,2},{0,2,2,96},{1,2,1,96,2}};
    std::vector<LocalTransfer> incident;
    std::vector<size_t> expected_slots;
    for (size_t slot=0;slot<transfers.size();++slot) {
      const auto& edge=transfers[slot];
      if (edge.source!=rank && edge.destination!=rank) continue;
      incident.push_back(edge);
      expected_slots.push_back(slot);
    }
    auto incompatible=incident;
    if (rank==1) incompatible.front().backing_owner=0;
    try {comm->prepare_rank_local_transfers(incompatible);check(false);}
    catch (const std::invalid_argument&) {}
    auto mismatched=transfers;
    mismatched[1].backing_owner=1;
    try {comm->prepare_local_transfers(mismatched);check(false);}
    catch (const std::invalid_argument&) {}

    exchange("receiver-owned-before-failed-bind");
    mm::LinuxPageStore::poll_retired_publications();
    exchange("receiver-owned-baseline-polled");
    const auto before=charged();
    exchange("receiver-owned-baseline-observed");
    std::array<shm::PayloadWire,ranks> failed{};
    transfer_wires=&failed;
    corrupt_receiver_descriptor=true;
    try {comm->prepare_local_transfers(transfers);check(false);}
    catch (const std::runtime_error& failure) {
      check(std::string_view(failure.what()).find("shared backing identity mismatch")!=std::string_view::npos);
    }
    check(!transfer_wires);
    corrupt_receiver_descriptor=false;
    exchange("receiver-owned-after-failed-bind");
    mm::LinuxPageStore::poll_retired_publications();
    exchange("receiver-owned-failed-imports-released");
    check(charged()==before);
    if (rank==0) {
      shm::PayloadStore verifier(options.memory_runtime,options.payload_pool);
      for (const auto& root:failed) {
        try {verifier.import(root);check(false);}
        catch (const shm::MemoryFailure&) {}
      }
    }
    exchange("receiver-owned-refund-observed");

    std::array<shm::PayloadWire,ranks> publications{};
    transfer_wires=&publications;
    auto prepared=comm->prepare_rank_local_transfers(incident);
    auto& schedule=prepared.schedule;
    check(prepared.slots==expected_slots);
    check(!transfer_wires && publications[2].bytes==2*page);
    receiver_owned_publications(rank,schedule,exchange,publications,page);
    schedule->close();
    exchange("receiver-owned-backing-closed");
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
  {
    // A borrowed collective may mix a local materialization and read-only
    // aliases. Count the publication and exactly one extra copy at each
    // receiver, and verify both paths before the shared generations retire.
    constexpr size_t bytes=1024;
    Specification specification;
    specification.operation=Operation::AllGather;
    specification.inputs={Layout{{bytes},{1},1}};
    specification.outputs.assign(ranks,specification.inputs.front());
    std::vector<RankLocation> locations(ranks,RankLocation{0,0,0,0,0,0,options.payload_pool});
    std::vector<TransferShard> shards;
    for(int source=0;source<ranks;++source) {
      TransferShard shard{{source,0,0,false,options.payload_pool},bytes,{}};
      for(int receiver=0;receiver<ranks;++receiver) {
        const auto binding=source==(receiver+1)%ranks ? TransferReaderBinding::scoped_copy
                                                      : TransferReaderBinding::scoped_readonly;
        shard.readers.push_back({{receiver,static_cast<size_t>(source),0,true,options.payload_pool},binding,true});
      }
      shards.push_back(std::move(shard));
    }
    auto route=std::make_shared<TransferPlan>(plan_transfers(locations,shards));
    specification.gather_route=route;
    auto plan=comm->prepare(specification);
    std::array<uint8_t,bytes> payload;
    payload.fill(static_cast<uint8_t>(rank+11));
    const void* input[]={payload.data()};
    for (auto method : {LocalTransferMethod::native, LocalTransferMethod::readonly_view}) {
      auto manual=std::make_shared<TransferPlan>();
      manual->transfers=route->transfers;
      for (auto& edge : manual->transfers) edge.local_method=method;
      specification.gather_route=manual;
      auto manual_plan=comm->prepare(specification);
      bool rejected=false;
      try {
        manual_plan->consume(input,[](const void* const*,size_t) {check(false);});
      } catch (const std::invalid_argument&) {rejected=true;}
      check(rejected);
      std::array<std::array<uint8_t,bytes>,ranks> materialized{};
      std::array<void*,ranks> output;
      for(size_t peer=0;peer<ranks;++peer) output[peer]=materialized[peer].data();
      manual_plan->execute(output.data(),input);
      for(size_t peer=0;peer<ranks;++peer)
        check(std::ranges::all_of(materialized[peer],[&](auto value){return value==peer+11;}));
    }
    for(int iteration=0;iteration<2;++iteration) {
      const auto before=comm->statistics().copy_bytes;
      plan->consume(input,[&](const void* const* addresses,size_t count) {
        check(count==ranks);
        for(size_t peer=0;peer<count;++peer) {
          const auto* data=static_cast<const uint8_t*>(addresses[peer]);
          check(std::all_of(data,data+bytes,[&](uint8_t value){return value==peer+11;}));
        }
      });
      check(comm->statistics().copy_bytes-before==2*bytes);
    }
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
    if(const auto* requested_node=std::getenv("VECOPS_TEST_MEMORY_NODE"))for(int peer=0;peer<ranks;++peer) {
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
  {
    bool reject_mapping=rank==1;
    Exchange edge_exchange=[&](const std::string& local) {
      auto rows=exchange(local);
      if(reject_mapping && local.size()==sizeof(shm::PayloadWire)) {
        shm::PayloadWire publication;
        std::memcpy(&publication,rows[0].data(),sizeof(publication));
        publication.page=0;
        std::memcpy(rows[0].data(),&publication,sizeof(publication));
        reject_mapping=false;
      }
      return rows;
    };
    auto edges=Communicator::create(rank,ranks,options,edge_exchange,&executor);
    try {
      edges->prepare_point_to_point_edges({{0,1,7,64,1}},true);
      check(false);
    } catch(const std::runtime_error& error) {
      check(std::string_view(error.what()).find("edge mapping failed")!=std::string_view::npos);
    }
    exchange("failed-edge-fully-discarded");
    check(charged()==0);
    exchange("failed-edge-charge-checked");
    edges->prepare_point_to_point_edges({{0,1,7,64,1}},true);
    if(rank!=2)check(edges->bind_point_to_point(1-rank,7,rank==0,64,1).data!=nullptr);
    edges->close();
  }
  exchange("retried-edge-fully-discarded");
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
    auto plan=graph_comm->prepare(sum,Communicator::CollectiveBacking::graph);
    check(!graph_comm->provision_registered_capacity(false));
    const auto sizes=plan->workspace_sizes();
    check(sizes.size()==ranks+1 && sizes.front() && sizes[rank+1]);
    check(std::ranges::count_if(sizes,[](size_t size){return size!=0;})==2);
    auto view=take(options.memory_runtime->view(take(options.memory_runtime->current_scope())));
    CollectiveWorkspaceSite site{plan,89,std::vector<mm::BackingRange>(sizes.size()),rank==0};
    for(size_t segment=0;segment<sizes.size();++segment) {
      if(!sizes[segment])continue;
      size_t remaining=sizes[segment];
      while (remaining) {
        const size_t piece=remaining>page && remaining==sizes[segment] ? page : remaining;
        auto block=take(options.memory_runtime->allocate(view,mm::BackingRequest{
            "sum-graph-"+std::to_string(segment)+"-"+std::to_string(remaining),
            options.memory_runtime->participant(),options.payload_pool,
            piece,page,mm::BackingMode::shareable_remappable,{}}));
        auto range=take(block.export_range());
        site.ranges[segment].insert(site.ranges[segment].end(),range.begin(),range.end());
        remaining-=piece;
      }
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
    if(rank==0)workspace->close();
    exchange("one-rank-retired-graph-workspace");
    if(rank!=0)workspace->close();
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
  const std::string_view selector=argc==2 ? argv[1] : "";
  if (selector=="--producer-physical-ranges" || selector=="--local-publication-receipts" ||
      selector=="--local-payload-pool-fallback") {
    char directory[]="/dev/shm/vecops-comm-local-XXXXXX";
    try {
      shm::system_check(::mkdtemp(directory)!=nullptr,"create node-local communication test directory");
      const auto page=static_cast<size_t>(sysconf(_SC_PAGESIZE));
      {
        const auto options=test_options(0,page,directory,selector=="--local-payload-pool-fallback");
        if (selector=="--producer-physical-ranges") producer_physical_ranges(options,page);
        else if (selector=="--local-publication-receipts") local_publication_receipts(options);
        else {
          local_payload_pool_fallback(options,page);
          producer_pool_candidates(options,page);
        }
      }
      mm::LinuxPageStore::poll_retired_publications();
      {
        auto authority=take(mm::details::SharedCapacityAuthority::open(directory,
            {{"physical",64ULL<<20,64ULL<<20}}, {}, "audit"));
        const auto snapshot=take(authority->snapshot());
        check(snapshot.roots.empty() && snapshot.groups.front().pending_bytes==0 &&
              snapshot.groups.front().committed_bytes==0);
      }
      const std::filesystem::path path(directory);
      for (const auto& entry:std::filesystem::directory_iterator(path)) {
        const auto name=entry.path().filename();
        if (name!="capacity.toml" && name!="lock" && name!="admission")
          throw std::runtime_error("unexpected communication test ledger entry "+name.string());
      }
      check(std::filesystem::remove(path/"capacity.toml"));
      check(std::filesystem::remove(path/"admission"));
      check(std::filesystem::remove(path/"lock"));
      check(std::filesystem::remove(path));
      return 0;
    } catch (const std::exception& error) {std::cerr<<directory<<' '<<error.what()<<'\n';return 1;}
  }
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
      check(snapshot.roots.empty() && !snapshot.grants.empty() && snapshot.groups.front().committed_bytes>0);
      check(snapshot.groups.front().pending_bytes==0);
      for(const auto& grant:snapshot.grants)
        check(grant.batch && grant.owner.state==mm::details::SharedCapacityOwnerState::owner_dead);
      // All test children have been joined. The authority can certify that the
      // witnesses are gone and admit a new full-size grant.
      const auto all_free=[]() -> mm::Result<std::map<std::string,uint64_t>> {
        return {std::map<std::string,uint64_t>{{"physical",64ULL<<20}}};
      };
      auto probe=take(authority->reserve_batch("physical",64ULL<<20,64ULL<<20,all_free));
      check(take(authority->snapshot()).groups.front().committed_bytes==0);
      for(const auto& entry:std::filesystem::directory_iterator("/dev/shm")) {
        const auto name=entry.path().filename().string();
        check(std::none_of(children.begin(),children.end(),[&](auto pid){
          return name.starts_with("vecops-"+std::to_string(pid)+"-");
        }));
      }
      std::cout<<"3-rank Runtime payload/relay/page-alias tests passed; dead credit recovered after its final witness\n";
    }catch(const std::exception& error){std::cerr<<error.what()<<'\n';okay=false;}
  }
  store->~Bootstrap();munmap(mapping,sizeof(Bootstrap));
  if(okay)std::filesystem::remove_all(directory);
  else std::cerr<<"Failed communication test metadata retained at "<<directory<<'\n';
  return okay?0:1;
}
