// SPDX-FileCopyrightText: 2026 HenryRenYz and contributors
// SPDX-License-Identifier: MIT
#pragma once
#include "../options.hpp"

namespace vecops::runtime::detail::barrier::backends::row {
template<class Address>
struct RowLane {
    std::vector<Address> arrivals, ready;
    Address arrive{}, publish{};
};

inline bool wait(void* opaque, Epoch epoch, const WaitControl& control) noexcept {
    const auto& lane = *static_cast<const RowLane<Epoch*>*>(opaque);
    detail::send(lane.arrive, epoch);
    for (auto* p : lane.arrivals)
        if (!detail::receive(p, epoch, control)) return false;
    detail::send(lane.publish, epoch);
    for (auto* p : lane.ready)
        if (!detail::receive(p, epoch, control)) return false;
    return true;
}

class RowProgram final : public Program {
public:
    explicit RowProgram(std::vector<RowLane<Signal>> rows) : rows_(std::move(rows)) {}

    BoundProgram bind(SignalMapping mapping, std::span<const std::size_t> indexes) const override {
        return bind_program<wait, true>(indexes, [&](auto index) {
            const auto& row = rows_[index];
            return RowLane<Epoch*>{mapping.addresses(row.arrivals), mapping.addresses(row.ready),
                                  mapping.address(row.arrive), mapping.address(row.publish)};
        }, mapping.signal_bytes);
    }
private:
    std::vector<RowLane<Signal>> rows_;
};

inline std::unique_ptr<const Program> compile(TeamView team, SignalLayout& layout, Options) {
    constexpr std::size_t columns = 6;
    std::vector<RowLane<Signal>> rows(team.members.size());
    std::vector<std::span<const std::size_t>> row_members;
    for (const auto& group : team.groups) {
        const std::span ids = group.lanes;
        for (std::size_t first = 0; first < ids.size(); first += columns)
            row_members.push_back(ids.subspan(first, std::min(columns, ids.size() - first)));
    }
    for (auto members : row_members) {
        for (std::size_t column = 0; column < members.size(); ++column) {
            const auto id = members[column];
            auto& lane = rows[id];
            lane.arrive = layout.word(id, 1);
            lane.publish = layout.word(id, 2);
            for (auto peer : members)
                if (peer != id) lane.arrivals.push_back(layout.word(peer, 1));
            for (auto row : row_members) {
                const auto replica = row[column % row.size()];
                // Our own row is already acquired before publishing its replica.
                if (replica != id) lane.ready.push_back(layout.word(replica, 2));
            }
        }
    }
    return std::make_unique<RowProgram>(std::move(rows));
}
} // namespace vecops::runtime::detail::barrier::backends::row
