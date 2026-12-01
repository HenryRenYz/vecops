// SPDX-FileCopyrightText: 2026 HenryRenYz and contributors
// SPDX-License-Identifier: MIT
#pragma once
#include "contracts.hpp"
#include <compare>
#include <functional>

namespace vecops::runtime::detail::barrier {
// These names identify the bundled algorithms. External backends use their own name.
enum class Algorithm { automatic, dissemination, tree, hierarchical, row, custom };
enum class Route { exchange, nested };
enum class FlatLayout { pointers, compact_slots, offsets };

struct Options {
    Algorithm algorithm = Algorithm::automatic;
    unsigned radix = 4;
    unsigned tile = 8;
    unsigned arrival_fan = 0;
    Route route = Route::exchange;
    FlatLayout flat_layout = FlatLayout::pointers;
    // Optional spacing for calibrated layouts, in units of the planner quantum.
    unsigned signal_stride_units = 1;
    auto operator<=>(const Options&) const = default;
};
using Tuning = std::function<Options(std::span<const GroupShape>)>;
} // namespace vecops::runtime::detail::barrier
