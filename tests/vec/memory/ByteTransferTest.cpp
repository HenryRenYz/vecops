// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#include "vecops/ops/ByteTransfer.h"
#include "vecops/ops/ByteLayout.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <gtest/gtest.h>
#include <vector>

namespace {
using namespace vecops::ops;

TEST(ByteTransfer, CoalescesOnlyCommonDenseSuffixAndClipsPartialRanges) {
  // The singleton's strides are irrelevant. Each logical 3x2 block is
  // dense, with a different gap between blocks on each side.
  const int64_t sizes[]{2, 3, 1, 2};
  const int64_t from[]{6, 2, 61, 1};
  const int64_t to[]{8, 2, 73, 1};
  std::array<uint8_t,12> source{};
  std::array<uint8_t,16> destination{};
  for (size_t i=0;i<source.size();++i) source[i]=i+1;
  std::vector<size_t> calls;
  copy_byte_layout({destination.data(),source.data(),sizes,to,from,4,1,1,11},
      [&](void* out,const void* in,size_t bytes) {
        calls.push_back(bytes);
        copy_bytes(out,in,bytes);
      });
  EXPECT_EQ(calls,(std::vector<size_t>{5,5}));
  EXPECT_EQ(destination,(std::array<uint8_t,16>{0,2,3,4,5,6,0,0,7,8,9,10,11,0,0,0}));
}

TEST(ByteTransfer, UnalignedTailsAndZeroSizePreserveCanaries) {
  constexpr std::array<std::size_t, 15> lengths{
      0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 294912};
  std::vector<std::uint8_t> source(lengths.back() + 64);
  for (std::size_t i = 0; i < source.size(); ++i)
    source[i] = static_cast<std::uint8_t>(i * 37 + i / 256);
  copy_bytes(nullptr, nullptr, 0);
  move_bytes(nullptr, nullptr, 0);
  fill_bytes(nullptr, 0, 0);

  for (const auto size : lengths) {
    SCOPED_TRACE(size);
    for (const auto offset : {std::size_t{1}, std::size_t{17}, std::size_t{32}}) {
      std::vector<std::uint8_t> actual(size + offset + 1, 0xa7);
      auto expected = actual;
      std::copy_n(source.data() + 3, size, expected.data() + offset);
      copy_bytes(actual.data() + offset, source.data() + 3, size);
      EXPECT_EQ(actual, expected);
      std::fill_n(expected.data() + offset, size, 0xfd);
      fill_bytes(actual.data() + offset, 0xfd, size);
      EXPECT_EQ(actual, expected);
    }
  }
}

TEST(ByteTransfer, MovePreservesBothOverlapDirectionsAndExactAlias) {
  for (const auto distance : {0, 1, 3, 15, 31, 63, 64, 257}) {
    for (const auto size : {1, 15, 63, 64, 65, 129, 293}) {
      SCOPED_TRACE(::testing::Message() << "distance=" << distance << " size=" << size);
      for (const bool backward : {false, true}) {
        std::array<std::uint8_t, 576> actual;
        for (std::size_t i = 0; i < actual.size(); ++i)
          actual[i] = static_cast<std::uint8_t>(i * 73 + i / 256);
        auto expected = actual;
        const auto input = 3 + (backward ? 0 : distance);
        const auto output = 3 + (backward ? distance : 0);
        std::memmove(expected.data() + output, expected.data() + input, size);
        move_bytes(actual.data() + output, actual.data() + input, size);
        EXPECT_EQ(actual, expected);
      }
    }
  }
}
} // namespace
