// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#include "vecops/comm/Communication.h"
#include "vecops/memory/LinuxDiscovery.h"
#include "vecops/memory/LinuxRuntime.h"
#include "vecops/platform/Isolation.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <thread>
#include <sched.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

namespace vc=vecops::comm;
namespace mm=vecops::memory::model;
namespace fs=std::filesystem;
extern "C" const VecopsThreadPoolV1* vecops_native_thread_pool_v1(uint32_t);

namespace {
using Epoch=std::uint64_t;
using Clock=std::chrono::steady_clock;
constexpr unsigned warmup=3, boot_count=96;
void require(bool ok,const char* message) { if(!ok)throw std::runtime_error(message); }
template<class T>T take(mm::Result<T> result) {
    if(!result)throw std::runtime_error(std::get<mm::Error>(result.state).message);
    return std::move(result).value();
}
Epoch now() { return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count(); }
void pause() noexcept {
#if defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#elif defined(__x86_64__)
    asm volatile("pause" ::: "memory");
#else
    std::this_thread::yield();
#endif
}
void wait(const std::atomic<Epoch>& word,Epoch want,const char* phase) {
    const auto deadline=now()+120'000'000'000UL;
    for(unsigned spin=0;word.load(std::memory_order_acquire)<want;++spin) {
        if((spin&1023)==0 && now()>deadline)
            throw std::runtime_error(std::string("benchmark timeout in ")+phase+" at epoch "+std::to_string(want));
        pause();
    }
}
struct Record { std::atomic<Epoch> epoch{}; std::size_t size{}; char data[8192]; };
struct Gate { std::atomic<Epoch> epoch{}; };
struct Shared {
    unsigned size;
    std::size_t record_stride, gate_stride;
    std::byte* base;
    Record& record(unsigned rank,unsigned phase) const {
        return *reinterpret_cast<Record*>(base+(rank*boot_count+phase)*record_stride);
    }
    std::atomic<Epoch>& gate(unsigned index) const {
        return reinterpret_cast<Gate*>(base+size*boot_count*record_stride+index*gate_stride)->epoch;
    }
};
struct Rank { unsigned numa; std::string cpus; std::vector<unsigned> ids; };
struct Window { Epoch enter, begin, end; };
struct Sample { Epoch enter{},end{},work_begin{},work_end{}; };
struct Job {
    std::string route;
    std::size_t bytes;
    unsigned repeats;
    fs::path out;
    std::vector<Rank> ranks;
    std::vector<std::vector<int>> partitions;
    std::vector<std::vector<Window>> timeline;
    std::optional<vc::AllToAllCalibration> tuning;
};
struct Payload {
    explicit Payload(std::size_t size) : size(size) {
        void* raw=nullptr;
        if(posix_memalign(&raw,vecops::platform::isolation().inter_numa,size)!=0)throw std::bad_alloc();
        data.reset(static_cast<unsigned char*>(raw));
    }
    std::size_t size;
    std::unique_ptr<unsigned char,decltype(&std::free)> data{nullptr,&std::free};
};

struct Replay {
    const Job& job;
    const Shared& shared;
    unsigned rank;
    vc::ExchangeBuffer* pages;
    vc::Plan* plan;
    vc::Communicator* wire;
    Payload& input;
    Payload& output;
    std::vector<void*> outputs;
    std::vector<const void*> inputs;
    std::vector<Sample> receipts;
    static void invoke(void* opaque,const VecopsTeamContextV1* team) {
        static_cast<Replay*>(opaque)->run(*team);
    }
    unsigned char byte(unsigned source,unsigned dest,std::size_t offset) const {
        return static_cast<unsigned char>(1+source*shared.size+dest+13*offset+17*(offset>>8)+29*(offset>>16));
    }
    void run(const VecopsTeamContextV1& team) {
        const bool leader=team.worker_id==0, push=job.route=="push", pull=job.route=="pull";
        const auto sync=[&] {
            if(team.worker_count>1 && team.barrier(team.context,nullptr))
                throw std::runtime_error("benchmark resident team cancelled");
        };
        const auto& timeline=job.timeline[rank];
        const bool timed_compute=std::ranges::any_of(timeline,[](auto w){return w.end>w.begin;});
        std::vector<float> scratch(timed_compute?64*1024:0,1.f);
        for(unsigned round=0;round<receipts.size();++round) {
            auto& receipt=receipts[round];
            const auto stamp=[&](auto* data,std::size_t stride) {
                for(unsigned peer=0;peer<shared.size;++peer)
                    data[peer*stride]=data[peer*stride+job.bytes-1]=byte(rank,peer,0)+round;
            };
            if(leader) {
                if(pull) {
                    pages->begin(0,1);
                    stamp(static_cast<unsigned char*>(pages->producer(0)),pages->block_stride());
                } else if(wire) {
                    if(!rank) input.data.get()[0]=input.data.get()[job.bytes-1]=byte(0,1,0)+round;
                } else if(job.route!="barrier") stamp(input.data.get(),job.bytes);
                shared.gate(rank).store(round+1,std::memory_order_release);
                if(!rank) {
                    for(unsigned peer=0;peer<shared.size;++peer)
                        wait(shared.gate(peer),round+1,"participant preparation");
                    shared.gate(shared.size+1).store(now()+100'000,std::memory_order_relaxed);
                    shared.gate(shared.size).store(round+1,std::memory_order_release);
                }
                wait(shared.gate(shared.size),round+1,"round release");
            }
            sync();
            const auto base=shared.gate(shared.size+1).load(std::memory_order_relaxed);
            const auto w=timeline[round];
            if(w.end>w.begin) {
                while(now()<base+w.begin)pause();
                const auto started=now();
                std::size_t passes=0;
                while(now()<base+w.end) {
                    for(std::size_t j=0;j<scratch.size();++j)
                        scratch[j]=.9999f*scratch[j]+.0001f*float(1+j%17);
                    ++passes;
                }
                if(leader && passes){receipt.work_begin=started;receipt.work_end=now();}
            }
            if(leader)while(now()<base+w.enter)pause();
            sync();
            if(leader)receipt.enter=now();
            if(push) pages->push_packed_on_team(0,input.data.get(),1,team);
            else if(pull) pages->pull_packed_on_team(0,output.data.get(),team);
            else if(wire) {
                if(leader && rank==0)wire->send(1,7,input.data.get(),job.bytes,0)();
                if(leader && rank==1)wire->recv(0,7,output.data.get(),job.bytes,0)();
            }
            else plan->execute_on_team(outputs.data(),inputs.data(),team,nullptr,1);
            if(leader) {
                receipt.end=now();
                if(wire) {
                    const auto mark=static_cast<unsigned char>(byte(0,1,0)+round);
                    if(rank==1)require(output.data.get()[0]==mark && output.data.get()[job.bytes-1]==mark,
                        "prepared point-to-point markers differ");
                } else if(job.route!="barrier") {
                    const auto* actual=push?static_cast<const unsigned char*>(pages->consumer(0)):output.data.get();
                    const auto stride=push?pages->block_stride():job.bytes;
                    for(unsigned peer=0;peer<shared.size;++peer) {
                        const auto mark=static_cast<unsigned char>(byte(peer,rank,0)+round);
                        require(actual[peer*stride]==mark && actual[peer*stride+job.bytes-1]==mark,
                                "packed AllToAll markers do not match");
                    }
                }
                if(push)pages->retire(0);
            }
            sync();
        }
        require(scratch.empty() || scratch.front()>0,"invalid compute window");
    }
};

void run_rank(const Job& job,const Shared& shared,unsigned rank) {
    const auto& placement=job.ranks[rank];
    cpu_set_t mask;
    CPU_ZERO(&mask);
    for(auto cpu:placement.ids) {
        require(cpu<CPU_SETSIZE,"CPU ID exceeds affinity representation");
        CPU_SET(cpu,&mask);
    }
    require(sched_setaffinity(0,sizeof(mask),&mask)==0,"rank affinity failed");
    setenv("VECOPS_THREAD_POOL_CPU_LIST",placement.cpus.c_str(),1);
    const auto* pool=vecops_native_thread_pool_v1(placement.ids.size());
    require(pool && pool->team_executor,"resident provider unavailable");
    const auto topology=take(mm::probe_linux_topology());
    auto hardware=std::optional<mm::HardwareExpansion>{};
    auto profile=mm::LinuxCpuProfile::generic_cpu;
    if(const auto* path=std::getenv("VECOPS_BENCH_HARDWARE")) {
        std::ifstream file(path);
        require(bool(file),"cannot open benchmark hardware template");
        const std::string source((std::istreambuf_iterator<char>(file)),{});
        hardware=take(mm::expand_hardware_template(source,{{"node",1}}));
        if(const auto* binding=std::getenv("VECOPS_BENCH_LINUX_BACKEND")) {
            require(std::string_view(binding)=="lx2_flat","unknown benchmark Linux backend profile");
            profile=mm::LinuxCpuProfile::lx2_flat;
        }
    }
    auto discovered=take(mm::discover_linux_cpu(topology,hardware?&*hardware:nullptr,profile));
    vc::Options options;
    options.threads=placement.ids.size();
    for(const auto& binding:discovered.pool_bindings)
        if(binding.numa_nodes==std::vector<unsigned>{placement.numa})options.payload_pool=binding.pool;
    mm::LinuxRuntimeOptions runtime;
    runtime.participant="bench-"+std::to_string(rank);
    runtime.capacity_directory=(job.out/"capacity").string();
    options.memory_runtime=take(mm::make_linux_runtime(std::move(discovered),runtime));
    options.initial_capacity=4096;
    options.sdma_min_bytes=0;
    options.relay=false;
    options.replica_levels=job.partitions;
    options.copy_levels.resize(job.partitions.size());
    options.all_to_all_calibration=job.tuning;
    unsigned phase=0;
    const auto exchange=[&](const std::string& data) {
        require(phase<boot_count && data.size()<=sizeof(Record::data),"benchmark bootstrap limit");
        auto& own=shared.record(rank,phase);
        std::memcpy(own.data,data.data(),data.size());
        own.size=data.size();
        own.epoch.store(1,std::memory_order_release);
        std::vector<std::string> values;
        for(unsigned peer=0;peer<shared.size;++peer) {
            auto& record=shared.record(peer,phase);
            wait(record.epoch,1,"shared-memory bootstrap");
            values.emplace_back(record.data,record.size);
        }
        ++phase;
        return values;
    };
    auto comm=vc::Communicator::create(rank,shared.size,options,exchange,pool);
    const bool push=job.route=="push",pull=job.route=="pull",barrier=job.route=="barrier",p2p=job.route=="p2p";
    std::shared_ptr<vc::Plan> plan;
    std::shared_ptr<vc::ExchangeBuffer> pages;
    if(push || pull)
        pages=comm->prepare_exchange(job.bytes,1,push?vc::PagePlacement::Destination:vc::PagePlacement::Source);
    else if(p2p) comm->prepare_point_to_point_edges({{0,1,7,job.bytes,0}});
    else {
        vc::Specification spec;
        spec.operation=barrier?vc::Operation::Barrier:vc::Operation::AllToAll;
        if(!barrier) {
            spec.inputs.assign(shared.size,{{static_cast<int64_t>(job.bytes)},{1},1});
            spec.outputs=spec.inputs;
        }
        plan=comm->prepare(std::move(spec));
    }
    const std::size_t extent=job.bytes*(p2p?1:shared.size);
    Payload input(pull || barrier || (p2p && rank!=0)?1:extent);
    Payload output(push || barrier || (p2p && rank!=1)?1:extent);
    Replay replay{job,shared,rank,pages.get(),plan.get(),p2p?comm.get():nullptr,input,output,{},{},
                  std::vector<Sample>(job.repeats+warmup)};
    if(p2p) {
        if(!rank)for(std::size_t i=0;i<job.bytes;++i)input.data.get()[i]=replay.byte(0,1,i);
        if(rank==1)std::memset(output.data.get(),0,output.size);
    } else if(!barrier) {
        auto* source=pull?static_cast<unsigned char*>(pages->producer(0)):input.data.get();
        const auto stride=pull?pages->block_stride():job.bytes;
        for(unsigned peer=0;peer<shared.size;++peer)
            for(std::size_t i=0;i<job.bytes;++i)source[peer*stride+i]=replay.byte(rank,peer,i);
        std::memset(output.data.get(),0,output.size);
        if(plan)for(unsigned peer=0;peer<shared.size;++peer) {
            replay.inputs.push_back(input.data.get()+peer*job.bytes);
            replay.outputs.push_back(output.data.get()+peer*job.bytes);
        }
    }
    exchange("ready");
    char msg[256]{};
    VecopsError error{sizeof(VecopsError),0,msg,sizeof(msg),0};
    const auto before=comm->statistics().copy_bytes;
    if(pool->team_executor->run(pool->context,options.threads,&replay,Replay::invoke,&error))
        throw std::runtime_error(msg);
    if(p2p) {
        unsigned wrong=0;
        if(rank==1)for(std::size_t i=1;i+1<job.bytes;++i)wrong|=output.data.get()[i]^replay.byte(0,1,i);
        require(!wrong,"prepared point-to-point interior payload differs");
    } else if(!barrier) {
        const auto* actual=push?static_cast<const unsigned char*>(pages->consumer(0)):output.data.get();
        const auto stride=push?pages->block_stride():job.bytes;
        unsigned wrong=0;
        for(unsigned peer=0;peer<shared.size;++peer)
            for(std::size_t offset=1;offset+1<job.bytes;++offset)
                wrong|=actual[peer*stride+offset]^replay.byte(peer,rank,offset);
        require(!wrong,"packed AllToAll interior payload differs");
    }
    const auto statistics=comm->statistics();
    const auto copied=statistics.copy_bytes-before;
    auto output_path=job.out/("rank-"+std::to_string(rank)+".csv");
    std::ofstream rows(output_path);
    rows<<"round,enter_ns,end_ns,work_begin,work_end\n";
    for(unsigned i=warmup;i<replay.receipts.size();++i) {
        const auto& s=replay.receipts[i];
        rows<<i-warmup<<','<<s.enter<<','<<s.end<<','<<s.work_begin<<','<<s.work_end<<'\n';
    }
    std::ofstream stats(job.out/("route-"+std::to_string(rank)+".csv"));
    stats<<"rank,numa,workers,copy_lanes,waves,copy_bytes,p2p_send_bytes,p2p_receive_bytes\n"<<rank<<','<<placement.numa<<','
         <<options.threads<<','<<(pages?pages->packed_copy_lanes():options.threads)<<','
         <<(pages?pages->packed_push_waves():0)<<','<<copied<<','
         <<statistics.p2p_send_bytes<<','<<statistics.p2p_receive_bytes<<'\n';
    if(pages)pages->close();
    comm->close();
}
}

int main(int argc,char** argv) try {
    require(argc==8,"PackedAllToAll ROUTE PEER_BYTES REPEATS PLACEMENT TIMELINE TUNING OUT");
    Job job{};
    job.route=argv[1];
    job.bytes=std::stoull(argv[2]);
    job.repeats=std::stoul(argv[3]);
    job.out=fs::absolute(argv[7]);
    require(job.repeats && job.repeats<10000 && job.bytes &&
            (job.route=="push" || job.route=="pull" || job.route=="staged" ||
             job.route=="barrier" || job.route=="p2p"),
            "invalid benchmark dimensions");
    std::ifstream affinity(argv[4]);
    for(Rank rank;affinity>>rank.numa>>rank.cpus;) {
        rank.ids=take(mm::parse_linux_id_list(rank.cpus));
        require(!rank.ids.empty(),"empty rank CPU assignment");
        job.ranks.push_back(std::move(rank));
    }
    require(!job.ranks.empty() && job.ranks.size()<=256,"invalid rank count");
    const auto size=static_cast<unsigned>(job.ranks.size());
    require(job.route!="p2p" || size>=2,"point-to-point requires two endpoints");
    require(job.bytes<=SIZE_MAX/size && job.bytes<=INT64_MAX,"invalid packed extent");
    std::ifstream timeline(argv[5]);
    job.timeline.resize(size,std::vector<Window>(job.repeats+warmup));
    for(auto& rank:job.timeline)for(auto& w:rank)
        require(bool(timeline>>w.enter>>w.begin>>w.end) && w.begin<=w.end && w.end<=w.enter,
                "invalid timeline window");
    if(std::string_view(argv[6])!="-") {
        std::ifstream config(argv[6]);
        unsigned levels;
        require(bool(config>>levels) && levels<=16,"invalid benchmark topology levels");
        for(unsigned level=0;level<levels;++level) {
            auto& partition=job.partitions.emplace_back(size);
            for(auto& group:partition)require(bool(config>>group),"invalid topology partition");
        }
        if(config>>std::ws && config.peek()!=EOF) {
            auto& t=job.tuning.emplace();
            require(bool(config>>t.partition>>t.min_remote_peers>>t.min_lane_pressure
                    >>t.push_min_bytes>>t.push_max_bytes>>t.push_wave_peers>>t.pull_min_bytes
                    >>t.pull_lane_numerator>>t.pull_lane_denominator),"invalid calibration");
            if(config>>std::ws && config.peek()!=EOF)
                require(bool(config>>std::quoted(t.fabric_rule)>>t.staged),"invalid calibration selector");
            if(config>>std::ws && config.peek()!=EOF)
                require(bool(config>>std::quoted(t.payload_service_rule)),"invalid payload service selector");
        }
    }
    fs::create_directories(job.out/"capacity");
    fs::permissions(job.out/"capacity",fs::perms::owner_all);
    const auto alignment=vecops::platform::isolation().inter_numa;
    const auto round=[&](std::size_t n) {return (n+alignment-1)&~(alignment-1);};
    const auto records=round(sizeof(Record)),gates=round(sizeof(Gate));
    const auto bytes=records*size*boot_count+gates*(size+2);
    auto* mapping=mmap(nullptr,bytes,PROT_READ|PROT_WRITE,MAP_SHARED|MAP_ANONYMOUS,-1,0);
    require(mapping!=MAP_FAILED,"cannot map replay controls");
    Shared shared{size,records,gates,static_cast<std::byte*>(mapping)};
    for(unsigned rank=0;rank<size;++rank)
        for(unsigned phase=0;phase<boot_count;++phase)std::construct_at(&shared.record(rank,phase));
    for(unsigned i=0;i<size+2;++i)std::construct_at(&shared.gate(i));
    std::vector<pid_t> children;
    for(unsigned rank=0;rank<size;++rank) {
        const auto pid=fork();
        if(pid<0) {
            for(auto child:children)kill(child,SIGTERM);
            for(auto child:children)waitpid(child,nullptr,0);
            throw std::runtime_error("cannot fork benchmark rank");
        }
        if(!pid) {
            try { run_rank(job,shared,rank); _exit(0); }
            catch(const std::exception& e){std::fprintf(stderr,"rank %u: %s\n",rank,e.what());_exit(1);}
        }
        children.push_back(pid);
    }
    while(!children.empty()) {
        int status;
        const auto pid=waitpid(-1,&status,0);
        require(pid>0,"cannot wait for benchmark rank");
        std::erase(children,pid);
        if(!WIFEXITED(status) || WEXITSTATUS(status)) {
            for(auto child:children)kill(child,SIGTERM);
            for(auto child:children)waitpid(child,nullptr,0);
            throw std::runtime_error("packed AllToAll rank failed");
        }
    }
    munmap(mapping,bytes);
} catch(const std::exception& e) {std::fprintf(stderr,"%s\n",e.what());return 1;}
