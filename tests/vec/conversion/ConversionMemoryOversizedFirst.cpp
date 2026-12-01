// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>
#include <vector>
#include "ConversionMemoryOversizedCases.h"
#include "vecops/vec/ConversionMemory.h"

namespace vec_test::oversized_conversion {
namespace vec = vecops::vec;

void load_first(std::span<const double> input) {
  const Tag tag{};
  const auto lanes = vec::size(tag);
  const auto active = lanes - 3;
  const auto tail = vec::load_convert(
      tag, input.data(), vec::opt::first(active),
      vec::opt::merge(std::int8_t{77}));
  for (vecops::nint_t lane = 0; lane < lanes; ++lane)
    EXPECT_EQ(vec::get(tag, tail, lane), lane < active ? expected_value(lane) : 77);
}

} // namespace vec_test::oversized_conversion
