// SPDX-FileCopyrightText: 2026 HenryRenYz and contributors
// SPDX-License-Identifier: MIT
#pragma once
#include "options.hpp"
#include <bit>
#include <map>
#include <string>
#include <variant>

namespace vecops::runtime::detail::barrier {
namespace detail {
struct Selection {
    Algorithm algorithm;
    std::string_view name;
    std::unique_ptr<const Program> program;
};
} // namespace detail

class Plan {
public:
    Algorithm algorithm() const noexcept { return algorithm_; }
    std::string_view backend_name() const noexcept { return name_; }
    std::span<const WorkerId> members() const noexcept { return members_; }
    std::size_t signal_bytes() const noexcept { return signal_bytes_; }
    std::size_t lane_bytes() const noexcept { return lane_bytes_; }
    std::size_t bytes() const noexcept { return members_.size() * lane_bytes_; }

private:
    friend class Planner;
    template<class> friend class BasicBinding;

    Plan(std::vector<WorkerId> members, std::size_t lane_bytes, std::size_t signal_bytes,
         detail::Selection selection)
        : algorithm_(selection.algorithm), name_(selection.name), lane_bytes_(lane_bytes), signal_bytes_(signal_bytes),
          members_(std::move(members)), program_(std::move(selection.program)) {}

    Algorithm algorithm_;
    std::string name_;
    std::size_t lane_bytes_, signal_bytes_;
    std::vector<WorkerId> members_;
    std::unique_ptr<const Program> program_;
};

class Planner {
public:
    Planner(std::span<const Domain> domains, std::span<const Worker> workers,
            std::size_t page_bytes = alignof(Epoch), Tuning tuning = {},
            std::size_t signal_bytes = vecops::platform::isolation().inter_numa)
        : page_bytes_(page_bytes), signal_bytes_(signal_bytes), tuning_(std::move(tuning)) {
        detail::expect(std::has_single_bit(page_bytes) && page_bytes >= alignof(Epoch),
                       "invalid barrier page size");
        for (const auto& domain : domains)
            detail::expect(paths_.emplace(domain.id, domain.ancestors).second, "duplicate domain");
        for (const auto& worker : workers)
            detail::expect(paths_.contains(worker.domain) &&
                           workers_.emplace(worker.id, worker.domain).second, "invalid worker placement");
    }

    std::shared_ptr<const Plan> prepare(std::span<const WorkerId> ids, Options opt = {});

    // Reuse the same immutable, owning backend handle to cache a custom plan.
    std::shared_ptr<const Plan> prepare_with(std::span<const WorkerId> ids,
                                            std::shared_ptr<const Backend> backend) {
        detail::expect(backend != nullptr, "missing barrier backend");
        return prepare_impl(ids, backend, [&](TeamView team, SignalLayout& layout) {
            return detail::Selection{Algorithm::custom, backend->name(), backend->compile(team, layout)};
        });
    }

    void clear_cache() { plans_.clear(); }

private:
    using Request = std::variant<Options, std::shared_ptr<const Backend>>;

    template<class Compile>
    std::shared_ptr<const Plan> prepare_impl(std::span<const WorkerId> ids, Request request,
                                           Compile compile) {
        detail::expect(!ids.empty(), "empty barrier team");
        std::vector<WorkerId> members(ids.begin(), ids.end());
        std::sort(members.begin(), members.end());
        detail::expect(std::adjacent_find(members.begin(), members.end()) == members.end(),
                       "duplicate barrier member");
        auto key = std::pair{members, std::move(request)};
        if (auto it = plans_.find(key); it != plans_.end()) return it->second;
        std::map<DomainId, std::vector<std::size_t>> selected;
        for (std::size_t lane = 0; lane < members.size(); ++lane) {
            const auto it = workers_.find(members[lane]);
            detail::expect(it != workers_.end(), "barrier member outside worker pool");
            selected[it->second].push_back(lane);
        }
        std::vector<Group> groups;
        for (auto& [domain, lanes] : selected) groups.push_back({domain, paths_.at(domain), std::move(lanes)});
        std::sort(groups.begin(), groups.end(), [](const auto& a, const auto& b) {
            if (a.path != b.path) return a.path < b.path;
            return a.lanes.front() < b.lanes.front();
        });
        SignalLayout layout(members.size(), signal_bytes_);
        auto selection = compile({members, groups}, layout);
        detail::expect(selection.program != nullptr, "backend returned no barrier program");
        auto plan = std::shared_ptr<const Plan>(new Plan(
            std::move(members), layout.lane_bytes(page_bytes_), layout.signal_bytes(), std::move(selection)));
        plans_.emplace(std::move(key), plan);
        return plan;
    }

    std::size_t page_bytes_, signal_bytes_;
    Tuning tuning_;
    std::map<DomainId, std::vector<std::uint32_t>> paths_;
    std::map<WorkerId, DomainId> workers_;
    std::map<std::pair<std::vector<WorkerId>, Request>, std::shared_ptr<const Plan>> plans_;
};
} // namespace vecops::runtime::detail::barrier
