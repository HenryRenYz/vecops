// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#include "vecops/runtime/CallAbi.h"

#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <string_view>
#include <vector>
#if defined(__unix__)
#include <dlfcn.h>
#endif

extern "C" const VecopsThreadPoolV1* vecops_native_thread_pool_v1(uint32_t);

namespace {
struct Exercise {
    unsigned width;
    bool cancel;
    std::vector<unsigned> values;

    static void run(void* opaque, const VecopsTeamContextV1* team) {
        auto& test = *static_cast<Exercise*>(opaque);
        if (team->worker_count != test.width)
            throw std::runtime_error("resident team width changed");
        if (test.width == 1) return;
        const auto wait = [&] { return team->barrier(team->context, nullptr); };
        for (unsigned epoch = 1; epoch <= 32; ++epoch) {
            // Two barriers bracket a non-atomic read/write window. Every
            // reader must acquire all writes before any lane overwrites.
            test.values[team->worker_id] = epoch;
            if (test.cancel && epoch == 17 && !team->worker_id)
                throw std::runtime_error("injected resident lane failure");
            if (wait() != VECOPS_STATUS_OK) {
                if (test.cancel && epoch == 17) return;
                throw std::runtime_error("resident barrier cancelled before the injected failure");
            }
            if (!std::ranges::all_of(test.values, [epoch](auto value) { return value == epoch; }))
                throw std::runtime_error("resident barrier lost publication");
            if (wait() != VECOPS_STATUS_OK) {
                if (test.cancel && epoch == 16) return;
                throw std::runtime_error("resident barrier cancelled before the next write");
            }
        }
    }
};

void exercise(const VecopsThreadPoolV1& pool, unsigned width, bool cancel) {
    Exercise exercise{width, cancel, std::vector<unsigned>(width)};
    char message[512]{};
    VecopsError error{sizeof(VecopsError), 0, message, sizeof(message), 0};
    const auto result = pool.team_executor->run(pool.context, width, &exercise, Exercise::run, &error);
    if (cancel) {
        if (result == VECOPS_STATUS_OK ||
            std::string_view(message).find("injected resident lane failure") == std::string_view::npos)
            throw std::runtime_error("resident cancellation did not return the original error");
    } else if (result != VECOPS_STATUS_OK) {
        throw std::runtime_error(message);
    }
}
}

int main(int argc, char** argv) try {
    const VecopsThreadPoolV1* pool = nullptr;
#if defined(__unix__)
    struct Library {
        void* handle{};
        ~Library() { if (handle) dlclose(handle); }
    } library;
    if (argc == 2) {
        library.handle = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
        if (!library.handle) throw std::runtime_error(dlerror());
        auto query = reinterpret_cast<const VecopsThreadPoolV1* (*)()>(
            dlsym(library.handle, "vecops_torch_resident_pool_v1"));
        if (!query) throw std::runtime_error(dlerror());
        pool = query();
    }
#endif
    if (argc == 1) pool = vecops_native_thread_pool_v1(6);
    if (!pool || !pool->team_executor) throw std::runtime_error("missing resident pool");
    const auto width = std::min(6u, pool->max_parallelism(pool->context));
    if (width < 2) return 77;
    for (const auto lanes : {width, (width + 1) / 2, 1u, width - 1, width})
        exercise(*pool, lanes, false);
    const auto cancelled = std::max(2u, width - 1);
    exercise(*pool, cancelled, true);
    exercise(*pool, cancelled, false);
    exercise(*pool, width, false);
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
}
