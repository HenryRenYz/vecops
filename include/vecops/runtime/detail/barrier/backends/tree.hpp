// SPDX-FileCopyrightText: 2026 HenryRenYz and contributors
// SPDX-License-Identifier: MIT
#pragma once
#include "graph.hpp"
#include "../options.hpp"
#include <numeric>

namespace vecops::runtime::detail::barrier::backends::tree {
inline bool wait(void* opaque, Epoch epoch, const WaitControl& control) noexcept {
    const auto& lane = *static_cast<const GraphLane<Epoch*>*>(opaque);
    if (!wait_arrivals(lane, epoch, control)) return false;
    wake_children(lane, epoch);
    return true;
}
inline std::unique_ptr<const Program> compile(TeamView team, SignalLayout& layout, Options opt) {
    Graph graph(team.members.size());
    std::vector<std::size_t> all(graph.size());
    std::iota(all.begin(), all.end(), 0);
    ArrivalTree(graph, layout).link(all, opt.arrival_fan ? opt.arrival_fan : 4);
    for (std::size_t i = 1; i < all.size(); ++i) {
        auto down = layout.word(i, 0);
        graph[i].down = down;
        graph[(i - 1) / 2].release.push_back(down);
    }
    return std::make_unique<GraphProgram<wait>>(std::move(graph));
}
} // namespace vecops::runtime::detail::barrier::backends::tree
