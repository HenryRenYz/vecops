// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>

namespace vecops::memory::model::details {

/** Intersect nonempty half-open intervals in the same physical backing.
 * Callers verify the backing identity and compute checked end offsets. */
constexpr bool physical_intervals_overlap(std::uint64_t first_begin, std::uint64_t first_end,
                                          std::uint64_t second_begin, std::uint64_t second_end) noexcept {
  return first_begin < second_end && second_begin < first_end;
}

} // namespace vecops::memory::model::details
