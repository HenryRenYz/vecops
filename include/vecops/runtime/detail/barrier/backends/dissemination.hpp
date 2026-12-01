// SPDX-FileCopyrightText: 2026 HenryRenYz and contributors
// SPDX-License-Identifier: MIT
#pragma once
#include "graph.hpp"
#include "../options.hpp"
#include <numeric>

namespace vecops::runtime::detail::barrier::backends::dissemination {

inline bool wait(void* opaque, Epoch epoch, const WaitControl& control) noexcept {
    return wait_rounds(*static_cast<const GraphLane<Epoch*>*>(opaque), epoch, control);
}

// Radix two always has exactly one edge in each nonempty round.
inline bool wait_binary(void* opaque, Epoch epoch, const WaitControl& control) noexcept {
    const auto& lane = *static_cast<const GraphLane<Epoch*>*>(opaque);
    for (const auto& round : lane.rounds) {
        detail::send(round.send[0], epoch);
        if (!detail::receive(round.receive[0], epoch, control)) return false;
    }
    return true;
}

struct OffsetRound {
    std::vector<std::size_t> send, receive;
};
struct OffsetLane {
    std::vector<OffsetRound> rounds;
    std::byte* backing;
};

inline bool wait_offsets(void* opaque, Epoch epoch, const WaitControl& control) noexcept {
    const auto& lane = *static_cast<const OffsetLane*>(opaque);
    for (const auto& round : lane.rounds) {
        for (auto offset : round.send)
            detail::send(reinterpret_cast<Epoch*>(lane.backing + offset), epoch);
        for (auto offset : round.receive)
            if (!detail::receive(reinterpret_cast<Epoch*>(lane.backing + offset), epoch, control)) return false;
    }
    return true;
}

class OffsetProgram final : public Program {
public:
    explicit OffsetProgram(Graph graph) : graph_(std::move(graph)) {}

    BoundProgram bind(SignalMapping mapping, std::span<const std::size_t> indexes) const override {
        detail::expect(mapping.owners.empty(), "offset barrier requires contiguous storage");
        return bind_program<wait_offsets, true>(indexes, [&](auto global) {
            OffsetLane lane{{}, mapping.base};
            for (const auto& round : graph_[global].rounds) {
                OffsetRound offsets;
                for (unsigned j = 0; j < round.count; ++j) {
                    offsets.send.push_back(mapping.offset(round.send[j]));
                    offsets.receive.push_back(mapping.offset(round.receive[j]));
                }
                lane.rounds.push_back(std::move(offsets));
            }
            return lane;
        }, mapping.signal_bytes);
    }

private:
    Graph graph_;
};

inline std::unique_ptr<const Program> compile(TeamView team, SignalLayout& layout, Options opt) {
    Graph graph(team.members.size());
    std::vector<std::size_t> all(graph.size());
    std::iota(all.begin(), all.end(), 0);
    exchange(graph, layout, all, opt.radix, false, opt.flat_layout == FlatLayout::pointers ? 66 : 65);
    if (opt.flat_layout == FlatLayout::offsets) return std::make_unique<OffsetProgram>(std::move(graph));
    if (opt.radix == 2) return std::make_unique<GraphProgram<wait_binary>>(std::move(graph));
    return std::make_unique<GraphProgram<wait>>(std::move(graph));
}
} // namespace vecops::runtime::detail::barrier::backends::dissemination
