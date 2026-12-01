// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <vector>

#include "CounterVectors.h"
#include "vecops/vec/Random.h"
#include "vecops/vec/Memory.h"

namespace {

namespace vec = vecops::vec;

template <unsigned StateWords, unsigned KeyWords, vec::CounterTag Tag>
void check_cases(Tag tag, const std::array<std::array<vec::ElementOf<Tag>,
    StateWords * 2 + KeyWords>, 3>& cases) {
  using T = vec::ElementOf<Tag>;
  const auto lanes = static_cast<std::size_t>(vec::size(tag));
  std::vector<T> buffer(lanes);
  const auto load = [&](std::size_t word, std::size_t offset) {
    for (std::size_t i = 0; i < lanes; ++i)
      buffer[i] = cases[(i + offset) % cases.size()][word];
    return vec::load(tag, buffer.data());
  };
  const auto verify = [&](vec::Vec<Tag> value, unsigned word, std::size_t offset) {
    vec::store(tag, buffer.data(), value);
    for (std::size_t i = 0; i < lanes; ++i) {
      EXPECT_EQ(buffer[i], cases[(i + offset) % cases.size()][StateWords + KeyWords + word]);
    }
  };

  // Vary both counter and key across lanes, and cover all rows even for
  // a 128-bit register with two 64-bit lanes.
  for (std::size_t offset = 0; offset < cases.size(); ++offset) {
    auto x0 = load(0, offset);
    auto x1 = load(1, offset);
    if constexpr (StateWords == 2) {
      if constexpr (KeyWords == 1) vec::philox2(tag, x0, x1, load(2, offset));
      else vec::threefry2(tag, x0, x1, load(2, offset), load(3, offset));
    } else {
      auto x2 = load(2, offset);
      auto x3 = load(3, offset);
      if constexpr (KeyWords == 2)
        vec::philox4(tag, x0, x1, x2, x3, load(4, offset), load(5, offset));
      else vec::threefry4(tag, x0, x1, x2, x3, load(4, offset), load(5, offset),
                        load(6, offset), load(7, offset));
      verify(x2, 2, offset);
      verify(x3, 3, offset);
    }
    verify(x0, 0, offset);
    verify(x1, 1, offset);
  }
}

template <vec::CounterTag Tag>
void check_all(Tag tag) {
  using namespace counter_test;
  if constexpr (std::same_as<vec::ElementOf<Tag>, vecops::uint32_t>) {
    check_cases<2, 1>(tag, philox2x32);
    check_cases<4, 2>(tag, philox4x32);
    check_cases<2, 2>(tag, threefry2x32);
    check_cases<4, 4>(tag, threefry4x32);
  } else {
    check_cases<2, 1>(tag, philox2x64);
    check_cases<4, 2>(tag, philox4x64);
    check_cases<2, 2>(tag, threefry2x64);
    check_cases<4, 4>(tag, threefry4x64);
  }
}

TEST(RandomCounter, KnownAnswers) {
  check_all(vec::FixedTag<vecops::uint32_t, 4>{});
  check_all(vec::FixedTag<vecops::uint64_t, 2>{});
  check_all(vec::ScalableTag<vecops::uint32_t, 0>{});
  check_all(vec::ScalableTag<vecops::uint64_t, 0>{});
}

TEST(RandomCounter, IndependentMultipleWords) {
  check_all(vec::ScalableTag<vecops::uint32_t, 1>{});
  check_all(vec::ScalableTag<vecops::uint32_t, 2>{});
  check_all(vec::ScalableTag<vecops::uint64_t, 1>{});
  check_all(vec::ScalableTag<vecops::uint64_t, 2>{});
}

} // namespace
