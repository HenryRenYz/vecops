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
struct Trial {
    unsigned rounds;
    bool single;
    std::vector<double> samples;
    static void run(void* context,const VecopsTeamContextV1* worker) {
        auto& trial=*static_cast<Trial*>(context);
        const auto wait=[&] {
            if(worker->barrier && worker->barrier(worker->context,nullptr))
                throw std::runtime_error("resident barrier failed");
        };
        const auto ns=[](auto duration) {
            return std::chrono::duration<double,std::nano>(duration).count();
        };
        for(unsigned i=0;i<32;++i) wait();
        if(trial.single) {
            for(unsigned i=0;i<trial.rounds;++i) {
                wait();
                const auto entered=Clock::now();
                wait();
                trial.samples[worker->worker_id*trial.rounds+i]=ns(Clock::now()-entered);
            }
        } else {
            wait();
            const auto entered=Clock::now();
            for(unsigned i=0;i<trial.rounds;++i) wait();
            trial.samples[worker->worker_id]=ns(Clock::now()-entered)/trial.rounds;
        }
    }
};
}

int main(int argc,char** argv) try {
    if(argc<4 || argc>5)throw std::invalid_argument("ResidentBarrier WORKERS ROUNDS REPEATS [TORCH_PROVIDER]");
    const unsigned workers=std::stoul(argv[1]),rounds=std::stoul(argv[2]),repeats=std::stoul(argv[3]);
    if(!workers || !rounds || !repeats)throw std::invalid_argument("nonpositive benchmark dimensions");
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
    if(!pool || !pool->team_executor)throw std::runtime_error("missing resident pool");
    std::puts("mode,repeat,round,ns");
    for(bool single:{false,true})
        for(unsigned i=0;i<repeats;++i) {
            Trial trial{rounds,single,std::vector<double>(std::size_t(workers)*(single?rounds:1))};
            char message[256]{};
            VecopsError error{sizeof(VecopsError),0,message,sizeof(message),0};
            if(pool->team_executor->run(pool->context,workers,&trial,Trial::run,&error))
                throw std::runtime_error(message);
            for(unsigned r=0;r<(single?rounds:1);++r) {
                double max_time=0;
                for(unsigned lane=0;lane<workers;++lane)
                    max_time=std::max(max_time,trial.samples[lane*(single?rounds:1)+r]);
                std::printf("%s,%u,%u,%.3f\n",single?"single":"stream",i,r,max_time);
            }
        }
    return 0;
} catch(const std::exception& error) {
    std::fprintf(stderr,"%s\n",error.what());
    return 1;
}
