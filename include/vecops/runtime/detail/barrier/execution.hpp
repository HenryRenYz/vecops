// SPDX-FileCopyrightText: 2026 HenryRenYz and contributors
// SPDX-License-Identifier: MIT
#pragma once
#include "planner.hpp"

namespace vecops::runtime::detail::barrier {

// Known kernels inline into the user's replay callback. Runtime extensions
// use the same replay contract with a cached indirect call.
template<Kernel... Known>
struct ReplayKernels {
    template<class Body>
    static void run(Kernel kernel, void* context, Epoch& stored, const WaitControl& control, Body&& body) noexcept {
        Epoch epoch = stored;
        [[maybe_unused]] const auto invoke = [&]<Kernel Wait> {
            std::forward<Body>(body)([&] { return Wait(context, ++epoch, control); });
            return true;
        };
        if (!((kernel == Known && invoke.template operator()<Known>()) || ...))
            std::forward<Body>(body)([&] { return kernel(context, ++epoch, control); });
        stored = epoch;
    }
};

template<class Replay>
class BasicBinding {
public:
    class Lane {
    public:
        // Exactly one sequenced caller for this plan lane, including copies.
        // Binding and the coherent mapped backing must outlive all calls.
        bool wait(const WaitControl& control = {}) const noexcept {
            if (*target_.epoch == std::numeric_limits<Epoch>::max()) return false;
            return wait_(target_.context, ++*target_.epoch, control);
        }

        // The callback must finish synchronously and must not reenter the lane
        // or retain the supplied wait function.
        template<class Body>
        void replay(Body&& body) const noexcept {
            Replay::run(wait_, target_.context, *target_.epoch, {}, std::forward<Body>(body));
        }
    private:
        friend class BasicBinding;
        Lane(Kernel wait, WaitTarget target) : wait_(wait), target_(target) {}
        Kernel wait_;
        WaitTarget target_;
    };

    // Backing is fresh, zero-filled coherent shared storage. Binding only
    // resolves addresses so the lane owners can first-touch their own pages.
    BasicBinding(std::shared_ptr<const Plan> plan, std::span<std::byte> backing)
        : BasicBinding(plan, backing, plan ? plan->members() : std::span<const WorkerId>{}) {}

    BasicBinding(std::shared_ptr<const Plan> plan, std::span<std::byte> backing,
                 std::span<const WorkerId> local)
        : plan_(std::move(plan)), local_(local.begin(), local.end()) {
        detail::expect(plan_ && backing.size() >= plan_->bytes() && aligned(backing.data()),
                       "invalid barrier backing");
        bind({backing.data(), plan_->lane_bytes(), plan_->signal_bytes()});
    }

    // Each owner supplies at least Plan::lane_bytes() of initialized storage.
    BasicBinding(std::shared_ptr<const Plan> plan, std::span<std::byte* const> owners,
                 std::span<const WorkerId> local)
        : plan_(std::move(plan)), local_(local.begin(), local.end()) {
        detail::expect(plan_ && owners.size() == plan_->members().size() &&
                       std::ranges::all_of(owners, [&](auto* owner) { return aligned(owner); }),
                       "invalid distributed barrier backing");
        bind({nullptr, plan_->lane_bytes(), plan_->signal_bytes(), owners});
    }

    BasicBinding(const BasicBinding&) = delete;
    BasicBinding& operator=(const BasicBinding&) = delete;

    Lane lane(WorkerId id) const {
        const auto it = std::lower_bound(local_.begin(), local_.end(), id);
        detail::expect(it != local_.end() && *it == id, "worker is not bound in this process");
        return Lane(bound_.wait, bound_.lanes[static_cast<std::size_t>(it - local_.begin())]);
    }
private:
    bool aligned(std::byte* base) const noexcept {
        return base && reinterpret_cast<std::uintptr_t>(base) % plan_->signal_bytes() == 0;
    }
    void bind(SignalMapping mapping) {
        std::sort(local_.begin(), local_.end());
        const auto members = plan_->members();
        detail::expect(!local_.empty() && std::adjacent_find(local_.begin(), local_.end()) == local_.end(),
                       "empty or duplicate local barrier lane");
        std::vector<std::size_t> indexes;
        indexes.reserve(local_.size());
        for (auto id : local_) {
            const auto it = std::lower_bound(members.begin(), members.end(), id);
            detail::expect(it != members.end() && *it == id, "local lane is outside the barrier team");
            indexes.push_back(static_cast<std::size_t>(it - members.begin()));
        }
        bound_ = plan_->program_->bind(mapping, indexes);
        detail::expect(bound_.wait && bound_.lanes.size() == local_.size(),
                       "backend returned an invalid barrier binding");
        for (const auto& lane : bound_.lanes)
            detail::expect(lane.epoch != nullptr, "backend returned a lane without an epoch");
    }
    std::shared_ptr<const Plan> plan_;
    std::vector<WorkerId> local_;
    BoundProgram bound_{};
};
} // namespace vecops::runtime::detail::barrier
