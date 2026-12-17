// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#include "vecops/runtime/detail/ResidentBarrier.h"
#include "vecops/runtime/detail/AtomicWait.h"

#include <cstring>
#include <numeric>
#if defined(__unix__)
#include <unistd.h>
#endif
#ifdef VECOPS_HAS_MEMORY_RUNTIME
#include "vecops/memory/LinuxDiscovery.h"
#endif

namespace vecops::runtime::detail {
namespace {
std::size_t page_bytes() {
#if defined(__unix__)
    const auto value = sysconf(_SC_PAGESIZE);
    if (value > 0 && std::has_single_bit(static_cast<std::size_t>(value))) return value;
#endif
    return vecops::platform::isolation().inter_numa;
}

std::shared_ptr<const barrier::Plan> make_plan(std::span<const int> cpus) {
    std::vector<barrier::Domain> domains;
    std::vector<barrier::Worker> workers;
    std::vector<barrier::WorkerId> members(cpus.size());
    std::iota(members.begin(), members.end(), 0);
    bool known = false;
#ifdef VECOPS_HAS_MEMORY_RUNTIME
    auto topology = memory::model::probe_linux_topology();
    if (topology) {
        for (auto cpu : cpus) {
            const auto& nodes = topology.value().nodes;
            const auto node = std::ranges::find_if(nodes, [&](const auto& item) {
                return cpu >= 0 && std::ranges::find(item.cpus, unsigned(cpu)) != item.cpus.end();
            });
            if (node == nodes.end()) break;
            auto domain = node->os_numa;
            if (std::ranges::find(domains, domain, &barrier::Domain::id) == domains.end())
                domains.push_back({domain, {domain}});
            workers.push_back({static_cast<barrier::WorkerId>(workers.size()), domain});
        }
        known = workers.size() == cpus.size();
    }
#endif
    if (!known) {
        domains = {{0, {}}};
        workers.clear();
        for (auto id : members) workers.push_back({id, 0});
    }
    const auto& isolation = vecops::platform::isolation();
    barrier::Planner planner(domains, workers, page_bytes(), {},
                             known && domains.size() == 1 ? isolation.intra_numa : isolation.inter_numa);
    return planner.prepare(members);
}

bool share_cpu(std::span<const int> cpus) {
    std::vector<int> ordered(cpus.begin(), cpus.end());
    std::ranges::sort(ordered);
    return ordered.front() < 0 || std::ranges::adjacent_find(ordered) != ordered.end();
}
}

ResidentBarrier::SignalStorage::SignalStorage(const barrier::Plan& plan, std::size_t page)
    : data(static_cast<std::byte*>(::operator new(plan.bytes(), std::align_val_t(std::max(page, plan.signal_bytes()))))),
      alignment{std::max(page, plan.signal_bytes())} {}

ResidentBarrier::SignalStorage::~SignalStorage() { ::operator delete(data, alignment); }

ResidentBarrier::ResidentBarrier(const int* cpus, std::size_t count)
    : plan_(make_plan(std::span{cpus, count})), signals_(*plan_, page_bytes()),
      binding_(plan_, std::span{signals_.data, plan_->bytes()}),
      first_touch_remaining_(std::make_unique<AtomicWait32>(static_cast<std::uint32_t>(count))),
      wait_control_{this, failed, share_cpu(std::span{cpus, count})} {
    lanes_.reserve(count);
    for (unsigned lane = 0; lane < count; ++lane) lanes_.push_back({binding_.lane(lane), this});
}
ResidentBarrier::~ResidentBarrier() = default;

void ResidentBarrier::initialize_lane(unsigned lane) noexcept {
    std::memset(signals_.data + lane * plan_->lane_bytes(), 0, plan_->lane_bytes());
    // The last arrival acquires all earlier lanes' first-touch writes.
    const auto previous = first_touch_remaining_->fetch_sub(1, std::memory_order_acq_rel);
    if (previous == 1) {
        first_touch_remaining_->notify_all();
        return;
    }
    while (const auto remaining = first_touch_remaining_->load(std::memory_order_acquire))
        first_touch_remaining_->wait(remaining, std::memory_order_acquire);
}

VecopsTeamContextV1 ResidentBarrier::context(unsigned lane) noexcept {
    return {sizeof(VecopsTeamContextV1), lane, static_cast<std::uint32_t>(lanes_.size()), &lanes_[lane], wait};
}

bool ResidentBarrier::failed(void* context) noexcept { return static_cast<ResidentBarrier*>(context)->cancelled(); }

std::int32_t ResidentBarrier::wait(void* opaque, VecopsError* error) noexcept {
    auto& lane = *static_cast<Lane*>(opaque);
    if (!lane.owner->cancelled() && lane.barrier.wait(lane.owner->wait_control_) &&
        !lane.owner->cancelled()) return VECOPS_STATUS_OK;
    constexpr char message[] = "resident team barrier cancelled";
    if (error && error->struct_size >= sizeof(VecopsError)) {
        error->code = VECOPS_STATUS_EXECUTION_ERROR;
        error->message_required = sizeof(message);
        if (error->message && error->message_capacity) {
            const auto n = std::min<std::size_t>(sizeof(message) - 1, error->message_capacity - 1);
            std::memcpy(error->message, message, n);
            error->message[n] = '\0';
        }
    }
    return VECOPS_STATUS_EXECUTION_ERROR;
}
} // namespace vecops::runtime::detail
