// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>
#include <span>
#include "vecops/vec/VecBase.h"

namespace vec_test::oversized_conversion {

using Tag = vecops::vec::ScalableTag<std::int8_t, VEC_MAX_POW>;

constexpr std::int8_t expected_value(vecops::nint_t lane) {
  return static_cast<std::int8_t>((lane % 101) - 50);
}

void load_contiguous(std::span<const double> input, std::span<std::int8_t> converted);
void store_contiguous(std::span<const std::int8_t> converted);
void load_first(std::span<const double> input);
void load_masked(std::span<const double> input, std::span<std::int8_t> converted);
void store_masked(std::span<const std::int8_t> converted);

} // namespace vec_test::oversized_conversion
