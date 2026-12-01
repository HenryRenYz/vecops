// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <string>

namespace vecops::comm {

/** Parameters measured for a specific resource cut and workload.
 * A fabric rule matches read and write paths independently. A partition
 * identifies a coarse-to-fine cut from the configured communication graph,
 * usable when only the authoritative partition list is available. */
struct AllToAllCalibration {
    std::string fabric_rule;
    std::size_t partition{};
    std::size_t min_remote_peers{}, min_lane_pressure{};
    std::size_t push_min_bytes{}, push_max_bytes{}, push_wave_peers{};
    std::size_t pull_min_bytes{}, pull_lane_numerator{1}, pull_lane_denominator{1};
    bool staged{};
    // Optional rule of both payload pool services in the physical graph.
    std::string payload_service_rule;
};

} // namespace vecops::comm
