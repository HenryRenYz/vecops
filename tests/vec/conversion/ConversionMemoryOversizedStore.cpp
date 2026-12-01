// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>
#include <vector>
#include "ConversionMemoryOversizedCases.h"
#include "vecops/vec/ConversionMemory.h"

namespace vec_test::oversized_conversion {
namespace vec = vecops::vec;

void store_contiguous(std::span<const std::int8_t> converted) {
  const Tag tag{};
  std::vector<double> output(converted.size(), -1.0);
  const auto loaded = vec::load(tag, converted.data());
  vec::store_convert(tag, output.data(), loaded);
  for (vecops::nint_t lane = 0; lane < vec::size(tag); ++lane)
    EXPECT_DOUBLE_EQ(output[lane], expected_value(lane));
}

} // namespace vec_test::oversized_conversion
