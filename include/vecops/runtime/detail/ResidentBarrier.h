// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once

#include "vecops/runtime/CallAbi.h"
#include "vecops/runtime/detail/Barrier.h"

#include <cstddef>
#include <memory>

namespace vecops::runtime::detail {

class AtomicWait32;

/** One cached resident team. All lanes are owned by one provider and a team
 * can be reused after its previous invocation has finished. Cancellation
 * retires the entire binding. */
class ResidentBarrier {
public:
    // The Torch provider can use a different C++ standard library from the SDK.
    ResidentBarrier(const int* cpus, std::size_t count);
    ~ResidentBarrier();
    ResidentBarrier(const ResidentBarrier&) = delete;
    ResidentBarrier& operator=(const ResidentBarrier&) = delete;

    void initialize_lane(unsigned lane) noexcept;
    VecopsTeamContextV1 context(unsigned lane) noexcept;
    void cancel() noexcept { cancelled_.store(true, std::memory_order_release); }
    bool cancelled() const noexcept { return cancelled_.load(std::memory_order_acquire); }

private:
    struct SignalStorage {
        explicit SignalStorage(const barrier::Plan&, std::size_t page_bytes);
        ~SignalStorage();
        std::byte* data;
        std::align_val_t alignment;
    };
    struct Lane {
        barrier::Binding::Lane barrier;
        ResidentBarrier* owner;
    };
    static std::int32_t wait(void*, VecopsError*) noexcept;
    static bool failed(void*) noexcept;

    std::shared_ptr<const barrier::Plan> plan_;
    SignalStorage signals_;
    barrier::Binding binding_;
    std::vector<Lane> lanes_;
    std::unique_ptr<AtomicWait32> first_touch_remaining_;
    const barrier::WaitControl wait_control_;
    std::atomic<bool> cancelled_{false};
};

} // namespace vecops::runtime::detail
