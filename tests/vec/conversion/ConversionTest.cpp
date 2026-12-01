// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <typeinfo>
#include <type_traits>
#include <vector>

#include "vecops/vec/Conversion.h"
#include "vecops/vec/ConversionMemory.h"
#include "vecops/vec/Memory.h"
#include "vecops/util/ScalarConvert.h"
#include "vec/support/Shapes.h"

namespace vec = vecops::vec;

TEST(VecScalarConversionTest, FloatingNarrowingClampsBeforeIntegerConversion) {
  EXPECT_EQ(::vecops::convert<int8_t>(300.0f), int8_t{127});
  EXPECT_EQ(::vecops::convert<int8_t>(-300.0f), int8_t{-128});
  EXPECT_EQ(::vecops::convert<int8_t>(1e30f), int8_t{127});
  EXPECT_EQ(::vecops::convert<uint8_t>(-1e30f), uint8_t{0});
  EXPECT_EQ(::vecops::convert<uint8_t>(1e30f), uint8_t{255});
  EXPECT_EQ(::vecops::convert<int32_t>(2147483648.0f), std::numeric_limits<int32_t>::max());
  EXPECT_EQ(::vecops::convert<uint32_t>(4294967296.0f), std::numeric_limits<uint32_t>::max());
  EXPECT_EQ(::vecops::convert<int64_t>(0x1p63), std::numeric_limits<int64_t>::max());
  EXPECT_EQ(::vecops::convert<uint64_t>(0x1p64), std::numeric_limits<uint64_t>::max());
  EXPECT_EQ(::vecops::convert<int8_t>(std::numeric_limits<float>::quiet_NaN()), int8_t{0});
  EXPECT_EQ(::vecops::convert<int8_t>(std::numeric_limits<float>::infinity()), int8_t{127});
  EXPECT_EQ(::vecops::convert<int8_t>(-std::numeric_limits<float>::infinity()), int8_t{-128});
  EXPECT_EQ(::vecops::convert<int8_t>(-2.75f), int8_t{-2});
}

namespace {

template <typename Tag, typename... Options>
concept ConvertsToSameTag = requires(Tag tag, vec::Vec<Tag> value, Options... options) {
  vec::convert(tag, tag, value, options...);
};

static_assert(!ConvertsToSameTag<vec::ScalableTag<int32_t>, vec::cvt::Wrap>);

template <vec::FloatingTag Tag>
void verify_same_tag_conversion(Tag tag) {
  constexpr uint32_t patterns[]{
      0x80000000u, 0x7fa12345u, 0x7fc12345u, 0x00000001u, 0x80000001u};
  using BitsTag = vec::Rebind<uint32_t, Tag>;
  const auto lanes = vec::size(tag);
  std::vector<uint32_t> input(lanes), observed(lanes);
  for (vecops::nint_t base = 0; base < std::size(patterns); ++base) {
    for (vecops::nint_t i = 0; i < lanes; ++i)
      input[i] = patterns[(base + i) % std::size(patterns)];
    const auto value = vec::bitcast(tag, BitsTag{}, vec::load(BitsTag{}, input.data()));
    const auto check = [&](vec::Vec<Tag> result) {
      vec::store(BitsTag{}, observed.data(), vec::bitcast(BitsTag{}, tag, result));
      EXPECT_EQ(observed, input);
    };
    check(vec::convert(tag, tag, value));
    check(vec::convert(tag, tag, value, vec::cvt::ordered, vec::cvt::saturate));
    check(vec::convert(tag, tag, value, vec::cvt::unordered, vec::opt::unmasked));
  }

  const auto mask = vec::mwhilelt(tag, 0, 1);
  const auto active = vec::fill(tag, 7.0f);
  const auto result = vec::convert(tag, tag, active,
      vec::opt::masked(mask), vec::opt::merge(-1.0f));
  std::vector<float> values(lanes);
  vec::store(tag, values.data(), result);
  ASSERT_FALSE(values.empty());
  EXPECT_EQ(values.front(), 7.0f);
  for (vecops::nint_t i = 1; i < lanes; ++i) EXPECT_EQ(values[i], -1.0f);
}

} // namespace

TEST(VecConversion, SameTagReturnsUnmaskedBitsAndHonorsMaskedPopulation) {
  verify_same_tag_conversion(vec::FixedTag<float, 2>{});
  verify_same_tag_conversion(vec::ScalableTag<float, 1>{});
}
