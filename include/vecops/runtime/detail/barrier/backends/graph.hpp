// SPDX-FileCopyrightText: 2026 HenryRenYz and contributors
// SPDX-License-Identifier: MIT
#pragma once
#include "../contracts.hpp"
#include <array>
#include <bit>

namespace vecops::runtime::detail::barrier::backends {

template<class Address>
struct Round {
    std::array<Address, 3> send, receive;
    unsigned count = 0;
};
template<class Address>
struct GraphLane {
    std::vector<Address> arrivals;
    std::vector<Round<Address>> rounds;
    std::vector<Address> release;
    Address up{}, down{}, relay{};
};
using Graph = std::vector<GraphLane<Signal>>;

inline void exchange(Graph& graph, SignalLayout& layout, std::span<const std::size_t> ids,
                     unsigned radix, bool allow_xor, std::size_t slot) {
    const auto n = ids.size();
    const bool use_xor = allow_xor && std::has_single_bit(n);
    for (std::size_t distance = 1; distance < n; distance *= radix) {
        const auto fan = std::min<std::size_t>(radix - 1, (n - 1) / distance);
        for (std::size_t i = 0; i < n; ++i) {
            Round<Signal> round{};
            for (std::size_t j = 0; j < fan; ++j) {
                const auto step = (j + 1) * distance;
                const auto peer = use_xor ? i ^ step : (i + step) % n;
                round.send[j] = layout.word(ids[peer], slot + j);
                round.receive[j] = layout.word(ids[i], slot + j);
            }
            round.count = static_cast<unsigned>(fan);
            graph[ids[i]].rounds.push_back(round);
        }
        slot += fan;
    }
}

class ArrivalTree {
public:
    ArrivalTree(Graph& graph, SignalLayout& layout)
        : graph_(graph), layout_(layout), arrival_slots_(graph.size()) {}

    void link(std::span<const std::size_t> ids, unsigned fan) {
        for (std::size_t i = 1; i < ids.size(); ++i) {
            auto parent = ids[fan ? (i - 1) / fan : 0];
            auto& arrival = arrival_slots_[parent];
            // Deep trees can spill past the reserved wakeup and exchange slots.
            auto address = layout_.word(parent, arrival < 64 ? arrival + 1 : arrival + 64);
            ++arrival;
            graph_[ids[i]].up = address;
            graph_[parent].arrivals.push_back(address);
        }
    }
private:
    Graph& graph_;
    SignalLayout& layout_;
    std::vector<std::size_t> arrival_slots_;
};

inline bool wait_rounds(const GraphLane<Epoch*>& lane, Epoch epoch, const WaitControl& control) noexcept {
    for (const auto& round : lane.rounds) {
        for (unsigned i = 0; i < round.count; ++i) detail::send(round.send[i], epoch);
        for (unsigned i = 0; i < round.count; ++i)
            if (!detail::receive(round.receive[i], epoch, control)) return false;
    }
    return true;
}
inline bool wait_arrivals(const GraphLane<Epoch*>& lane, Epoch epoch, const WaitControl& control) noexcept {
    for (auto* address : lane.arrivals)
        if (!detail::receive(address, epoch, control)) return false;
    if (lane.up) {
        detail::send(lane.up, epoch);
        return detail::receive(lane.down, epoch, control);
    }
    return true;
}
inline void wake_children(const GraphLane<Epoch*>& lane, Epoch epoch) noexcept {
    for (auto* address : lane.release) detail::send(address, epoch);
}

template<class Resolve>
GraphLane<Epoch*> resolve_lane(const GraphLane<Signal>& src, const Resolve& address) {
    GraphLane<Epoch*> dst;
    for (auto signal : src.arrivals) dst.arrivals.push_back(address(signal));
    for (auto signal : src.release) dst.release.push_back(address(signal));
    dst.up = address(src.up);
    dst.down = address(src.down);
    dst.relay = address(src.relay);
    for (const auto& round : src.rounds) {
        Round<Epoch*> resolved{};
        resolved.count = round.count;
        for (unsigned j = 0; j < round.count; ++j) {
            resolved.send[j] = address(round.send[j]);
            resolved.receive[j] = address(round.receive[j]);
        }
        dst.rounds.push_back(resolved);
    }
    return dst;
}

template<Kernel Wait>
class GraphProgram final : public Program {
public:
    explicit GraphProgram(Graph graph) : graph_(std::move(graph)) {}

    BoundProgram bind(SignalMapping mapping, std::span<const std::size_t> indexes) const override {
        return bind_program<Wait>(indexes, [&](auto index) {
            return resolve_lane(graph_[index], [&](Signal signal) { return mapping.address(signal); });
        }, mapping.signal_bytes);
    }

private:
    Graph graph_;
};
} // namespace vecops::runtime::detail::barrier::backends
