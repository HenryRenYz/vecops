// SPDX-FileCopyrightText: 2026 HenryRenYz and contributors
// SPDX-License-Identifier: MIT
#pragma once
#include "graph.hpp"
#include "../options.hpp"

namespace vecops::runtime::detail::barrier::backends::hierarchical {
inline bool wait(void* opaque, Epoch epoch, const WaitControl& control) noexcept {
    const auto& lane = *static_cast<const GraphLane<Epoch*>*>(opaque);
    if (!wait_arrivals(lane, epoch, control) || !wait_rounds(lane, epoch, control)) return false;
    if (lane.relay) detail::send(lane.relay, epoch);
    wake_children(lane, epoch);
    return true;
}

class Builder {
public:
    Builder(std::size_t width, SignalLayout& layout)
        : graph_(width), layout_(layout), arrivals_(graph_, layout_) {}

    Graph build(std::span<const Group> groups, Options opt) {
        std::vector<std::size_t> roots;
        for (const auto& group : groups) {
            tiled(group.lanes, opt);
            roots.push_back(group.lanes.front());
        }
        if (opt.route == Route::nested) nested(groups, 0);
        else exchange(graph_, layout_, roots, opt.radix, true, 66);
        return std::move(graph_);
    }

private:
    void tiled(std::span<const std::size_t> ids, Options opt) {
        std::vector<std::size_t> leaders;
        const auto root = ids.front();
        for (std::size_t begin = 0; begin < ids.size(); begin += opt.tile) {
            const auto tile = ids.subspan(begin, std::min<std::size_t>(opt.tile, ids.size() - begin));
            const auto leader = tile.front();
            leaders.push_back(leader);
            arrivals_.link(tile, opt.arrival_fan);
            auto down = layout_.word(leader, 0);
            for (auto child : tile.subspan(1)) graph_[child].down = down;
            graph_[leader].release.push_back(down);
            if (leader != root) graph_[leader].down = layout_.word(root, 65);
        }
        arrivals_.link(leaders, opt.arrival_fan);
        graph_[root].relay = layout_.word(root, 65);
    }

    // A unary prefix adds no communication. Only occupied children are joined.
    std::size_t nested(std::span<const Group> groups, std::size_t depth) {
        if (groups.size() == 1) return groups.front().lanes.front();
        std::vector<std::size_t> representatives;
        for (std::size_t begin = 0; begin < groups.size();) {
            std::size_t end = begin + 1;
            const auto& path = groups[begin].path;
            if (depth < path.size()) {
                while (end < groups.size() && depth < groups[end].path.size() &&
                       groups[end].path[depth] == path[depth]) ++end;
            }
            representatives.push_back(nested(groups.subspan(begin, end - begin), depth + 1));
            begin = end;
        }
        constexpr unsigned fan = 4;
        arrivals_.link(representatives, fan);
        for (std::size_t i = 1; i < representatives.size(); ++i) {
            const auto child = representatives[i];
            const auto down = layout_.word(child, 64);
            graph_[child].down = down;
            auto& release = graph_[representatives[(i - 1) / fan]].release;
            release.insert(release.begin(), down);
        }
        return representatives.front();
    }

    Graph graph_;
    SignalLayout& layout_;
    ArrivalTree arrivals_;
};

inline std::unique_ptr<const Program> compile(TeamView team, SignalLayout& layout, Options opt) {
    return std::make_unique<GraphProgram<wait>>(Builder(team.members.size(), layout).build(team.groups, opt));
}
} // namespace vecops::runtime::detail::barrier::backends::hierarchical
