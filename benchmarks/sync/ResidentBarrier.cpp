// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#include "vecops/runtime/CallAbi.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <vector>
#if defined(__unix__)
#include <dlfcn.h>
#endif

extern "C" const VecopsThreadPoolV1* vecops_native_thread_pool_v1(uint32_t);

namespace {
using Clock=std::chrono::steady_clock;
struct Sample {
    Clock::time_point entered, exited;
};

double nanoseconds(Clock::duration duration) {
    return std::chrono::duration<double, std::nano>(duration).count();
}

struct Trial {
    unsigned rounds;
    bool single;
    std::vector<Sample> samples;
    static void run(void* context,const VecopsTeamContextV1* worker) {
        auto& trial=*static_cast<Trial*>(context);
        const auto wait=[&] {
            if(worker->barrier && worker->barrier(worker->context,nullptr))
                throw std::runtime_error("resident barrier failed");
        };
        for(unsigned i=0;i<32;++i) wait();
        if(trial.single) {
            for(unsigned i=0;i<trial.rounds;++i) {
                wait();
                const auto entered=Clock::now();
                wait();
                trial.samples[worker->worker_id*trial.rounds+i]={entered, Clock::now()};
            }
        } else {
            wait();
            const auto entered=Clock::now();
            for(unsigned i=0;i<trial.rounds;++i) wait();
            trial.samples[worker->worker_id]={entered, Clock::now()};
        }
    }
};

void measure(const VecopsThreadPoolV1* pool, unsigned workers, unsigned rounds,
             unsigned repeats, std::FILE* output) {
    if(!workers || !rounds || !repeats)throw std::invalid_argument("nonpositive benchmark dimensions");
    if(!pool || !pool->team_executor)throw std::runtime_error("missing resident pool");
    std::fputs("mode,repeat,round,ns,arrival_skew_ns,last_arrival_to_last_departure_ns\n", output);
    for(bool single:{false,true})
        for(unsigned i=0;i<repeats;++i) {
            const unsigned stride=single?rounds:1;
            Trial trial{rounds,single,std::vector<Sample>(std::size_t(workers)*stride)};
            char message[256]{};
            VecopsError error{sizeof(VecopsError),0,message,sizeof(message),0};
            if(pool->team_executor->run(pool->context,workers,&trial,Trial::run,&error))
                throw std::runtime_error(message);
            for(unsigned r=0;r<stride;++r) {
                auto first=trial.samples[r].entered, last=first, finished=trial.samples[r].exited;
                Clock::duration longest{};
                for(unsigned lane=0;lane<workers;++lane) {
                    const auto& sample=trial.samples[lane*stride+r];
                    first=std::min(first,sample.entered);
                    last=std::max(last,sample.entered);
                    finished=std::max(finished,sample.exited);
                    longest=std::max(longest,sample.exited-sample.entered);
                }
                if(single) {
                    std::fprintf(output,"single,%u,%u,%.3f,%.3f,%.3f\n",i,r,nanoseconds(longest),
                                 nanoseconds(last-first),nanoseconds(finished-last));
                } else {
                    std::fprintf(output,"stream,%u,%u,%.3f,,\n",i,r,nanoseconds(longest)/rounds);
                }
            }
        }
}
}

// A loaded callback keeps the embedding's exact Torch thread budget and affinity.
extern "C" int vecops_measure_resident_barrier(const VecopsThreadPoolV1* pool, unsigned workers,
                                               unsigned rounds, unsigned repeats, const char* csv) {
    std::FILE* output=std::fopen(csv,"w");
    if(!output)return 1;
    try {
        measure(pool,workers,rounds,repeats,output);
    } catch(const std::exception& error) {
        std::fprintf(stderr,"%s\n",error.what());
        std::fclose(output);
        return 1;
    }
    return std::fclose(output)!=0;
}

int main(int argc,char** argv) try {
    if(argc<4 || argc>5)throw std::invalid_argument("ResidentBarrier WORKERS ROUNDS REPEATS [TORCH_PROVIDER]");
    const unsigned workers=std::stoul(argv[1]),rounds=std::stoul(argv[2]),repeats=std::stoul(argv[3]);
    const VecopsThreadPoolV1* pool=nullptr;
#if defined(__unix__)
    struct ProviderLibrary {
        void* handle=nullptr;
        ~ProviderLibrary() { if(handle)dlclose(handle); }
    } library;
    if(argc==5) {
        library.handle=dlopen(argv[4],RTLD_NOW|RTLD_LOCAL);
        if(!library.handle)throw std::runtime_error(dlerror());
        auto query=reinterpret_cast<const VecopsThreadPoolV1*(*)()>(
            dlsym(library.handle,"vecops_torch_resident_pool_v1"));
        if(!query)throw std::runtime_error(dlerror());
        pool=query();
    }
#else
    if(argc==5)throw std::runtime_error("loading a Torch provider requires dlopen");
#endif
    if(argc==4)pool=vecops_native_thread_pool_v1(workers);
    measure(pool,workers,rounds,repeats,stdout);
    return 0;
} catch(const std::exception& error) {
    std::fprintf(stderr,"%s\n",error.what());
    return 1;
}
