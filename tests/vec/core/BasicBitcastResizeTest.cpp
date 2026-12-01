// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT

#include "BasicCases.h"

namespace vec_test::basic_cases {

namespace {

void verify_resizing_bitcast() {
  using Small = vec::ScalableTag<std::uint8_t, -1>;
  using Large = vec::ScalableTag<std::uint8_t, 0>;
  auto source = vec::zeros(Small{});
  for (vecops::nint_t lane = 0; lane < vec::size(Small{}); ++lane) {
    source = vec::set(
        Small{}, source, lane,
        static_cast<std::uint8_t>((lane * 17 + 3) & 0xff));
  }

  const auto widened = vec::bitcast(Large{}, Small{}, source);
  for (vecops::nint_t lane = 0; lane < vec::size(Large{}); ++lane) {
    const auto expected = lane < vec::size(Small{})
        ? static_cast<std::uint8_t>((lane * 17 + 3) & 0xff)
        : std::uint8_t{};
    EXPECT_EQ(vec::get(Large{}, widened, lane), expected) << "lane=" << lane;
  }

  const auto narrowed = vec::bitcast(Small{}, Large{}, widened);
  for (vecops::nint_t lane = 0; lane < vec::size(Small{}); ++lane) {
    EXPECT_EQ(vec::get(Small{}, narrowed, lane), vec::get(Small{}, source, lane))
        << "lane=" << lane;
  }
}

} // namespace

void run_resizing_bitcast_test() {
  verify_resizing_bitcast();
}

} // namespace vec_test::basic_cases
