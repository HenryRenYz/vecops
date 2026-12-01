// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>
#include <vector>
#include "ConversionMemoryOversizedCases.h"
#include "vecops/vec/ConversionMemory.h"

namespace vec_test::oversized_conversion {
namespace vec = vecops::vec;

void load_contiguous(std::span<const double> input, std::span<std::int8_t> converted) {
  const Tag tag{};
  const auto loaded = vec::load_convert(tag, input.data());
  for (vecops::nint_t lane = 0; lane < vec::size(tag); ++lane) {
    converted[lane] = vec::get(tag, loaded, lane);
    EXPECT_EQ(converted[lane], expected_value(lane));
  }
}

} // namespace vec_test::oversized_conversion
