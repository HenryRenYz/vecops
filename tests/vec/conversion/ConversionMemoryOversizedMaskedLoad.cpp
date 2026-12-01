// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>
#include <vector>
#include "ConversionMemoryOversizedCases.h"
#include "vecops/vec/ConversionMemory.h"

namespace vec_test::oversized_conversion {
namespace vec = vecops::vec;

void load_masked(std::span<const double> input, std::span<std::int8_t> converted) {
  const Tag tag{};
  auto mask = vec::mfalse(tag);
  for (vecops::nint_t lane = 0; lane < vec::size(tag); ++lane)
    mask = vec::set(tag, mask, lane, lane % 3 == 0);
  const auto loaded = vec::load_convert(
      tag, input.data(), vec::cvt::unordered, vec::opt::masked(mask));
  for (vecops::nint_t lane = 0; lane < vec::size(tag); ++lane) {
    converted[lane] = vec::get(tag, loaded, lane);
    EXPECT_EQ(converted[lane], lane % 3 == 0 ? expected_value(lane) : 0);
  }
}

} // namespace vec_test::oversized_conversion
