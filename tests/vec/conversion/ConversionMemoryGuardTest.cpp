// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <typeinfo>
#include <vector>

#include "vecops/vec/ConversionMemory.h"
#include "vecops/util/ScalarConvert.h"
#include "vec/support/Shapes.h"
#include "vec/support/TestPlatform.h"

namespace vec = vecops::vec;

namespace {

#if !defined(CPU_CAPABILITY_SVE) || defined(HAS_FIXED_SVE_BITS)
TEST(VecConversionMemoryTest, FilteredLoadAndStoreDoNotCrossGuardPage) {
  using LoadTag = vec::FixedTag<int32_t, 8>;
  using StoreTag = vec::FixedTag<int32_t, 8>;
  constexpr vecops::nint_t active = 3;
  vec_test::GuardPageStorage guard;
  ASSERT_TRUE(guard.valid());
  const long page_size = guard.page_size();
  ASSERT_GT(page_size, 0);

  auto* load_pointer = reinterpret_cast<int16_t*>(guard.rw_end()) - active;
  for (vecops::nint_t lane = 0; lane < active; ++lane)
    load_pointer[lane] = static_cast<int16_t>(lane + 11);
  const auto loaded = vec::load_convert(
      LoadTag{}, load_pointer, vec::opt::first(active));
  for (vecops::nint_t lane = 0; lane < 8; ++lane)
    EXPECT_EQ(lane < active ? lane + 11 : 0,
              vec::get(LoadTag{}, loaded, lane));

  auto source = vec::fill(StoreTag{}, int32_t{37});
  auto* store_pointer = reinterpret_cast<int16_t*>(guard.rw_end()) - active;
  vec::store_convert(
      StoreTag{}, store_pointer, source, vec::opt::first(active));
  for (vecops::nint_t lane = 0; lane < active; ++lane)
    EXPECT_EQ(37, store_pointer[lane]);
}

template <typename Memory, typename Vector>
void verify_conversion_guard_pair() {
  using Tag = vec::FixedTag<Vector, 8>;
  constexpr vecops::nint_t active = 3;
  vec_test::GuardPageStorage guard;
  ASSERT_TRUE(guard.valid());
  ASSERT_GT(guard.page_size(), 0);
  auto* protected_pointer = reinterpret_cast<Memory*>(guard.rw_end());
  const auto empty = vec::load_convert(
      Tag{}, protected_pointer, vec::opt::first(0));
  for (vecops::nint_t lane = 0; lane < vec::size(Tag{}); ++lane)
    EXPECT_TRUE(vec_test::values_identical(
        Vector{}, vec::get(Tag{}, empty, lane)));
  auto* pointer = protected_pointer - active;
  for (vecops::nint_t lane = 0; lane < active; ++lane)
    pointer[lane] = static_cast<Memory>(lane + 11);
  const auto loaded = vec::load_convert(
      Tag{}, pointer, vec::opt::first(active));
  for (vecops::nint_t lane = 0; lane < vec::size(Tag{}); ++lane) {
    const Vector expected = lane < active
        ? ::vecops::convert<Vector>(pointer[lane]) : Vector{};
    EXPECT_TRUE(vec_test::values_identical(
        expected, vec::get(Tag{}, loaded, lane)));
  }
  vec::store_convert(Tag{}, pointer, loaded, vec::opt::first(active));
  vec::store_convert(Tag{}, protected_pointer, loaded, vec::opt::first(0));
}

TEST(VecConversionMemoryTest, GuardPageCoversEqualWidenAndNarrow) {
  verify_conversion_guard_pair<int32_t, int32_t>();
  verify_conversion_guard_pair<int16_t, int32_t>();
  verify_conversion_guard_pair<int32_t, int16_t>();
}

// Representative guard-page combinations that the first-count-only tests above
// do not reach: a masked load with a hole, a mem::split narrowing store, and
// strided/indexed addressing. Each writes at most `active` elements ending at
// the guard boundary, so any access to lane `active` or beyond faults.

TEST(VecConversionMemoryTest, MaskedLoadAndSplitStoreRespectGuardPage) {
  using Tag = vec::FixedTag<int32_t, 8>;
  constexpr vecops::nint_t active = 3;
  vec_test::GuardPageStorage guard;
  ASSERT_TRUE(guard.valid());
  ASSERT_GT(guard.page_size(), 0);

  auto* load_pointer = reinterpret_cast<int16_t*>(guard.rw_end()) - active;
  for (vecops::nint_t lane = 0; lane < active; ++lane)
    load_pointer[lane] = static_cast<int16_t>(lane + 21);
  // Lane 1 is a hole: its address is still inside the read/write page, but the
  // masked load must leave it as the merge value while lane 2 sits on the
  // boundary and lanes 3..7 fall in the guard page.
  auto mask = vec::mfalse(Tag{});
  mask = vec::set(Tag{}, mask, 0, true);
  mask = vec::set(Tag{}, mask, 2, true);
  const auto loaded = vec::load_convert(
      Tag{}, load_pointer, vec::opt::masked(mask), vec::opt::merge(-5));
  for (vecops::nint_t lane = 0; lane < 8; ++lane) {
    const int32_t expected = (lane == 0 || lane == 2) ? lane + 21 : -5;
    EXPECT_EQ(expected, vec::get(Tag{}, loaded, lane)) << "lane=" << lane;
  }

  auto value = vec::fill(Tag{}, int32_t{1234});
  auto* store_pointer = reinterpret_cast<int16_t*>(guard.rw_end()) - active;
  vec::store_convert(
      Tag{}, store_pointer, value, vec::mem::split,
      vec::opt::first(active));
  for (vecops::nint_t lane = 0; lane < active; ++lane)
    EXPECT_EQ(int16_t{1234}, store_pointer[lane]) << "split lane=" << lane;
}

TEST(VecConversionMemoryTest, StridedAndIndexedLoadStoreRespectGuardPage) {
  using Tag = vec::FixedTag<int32_t, 8>;
  using IndexTag = vec::Rebind<int32_t, Tag>;
  constexpr vecops::nint_t active = 3;
  vec_test::GuardPageStorage guard;
  ASSERT_TRUE(guard.valid());
  ASSERT_GT(guard.page_size(), 0);

  auto* input = reinterpret_cast<int16_t*>(guard.rw_end()) - active;
  for (vecops::nint_t lane = 0; lane < active; ++lane)
    input[lane] = static_cast<int16_t>(lane + 31);
  std::array<int32_t, 8> offsets{};
  for (vecops::nint_t lane = 0; lane < 8; ++lane)
    offsets[static_cast<std::size_t>(lane)] = lane;
  const auto indices = vec::load(IndexTag{}, offsets.data());

  const auto by_stride = vec::load_convert(
      Tag{}, input, vec::strided(1), vec::opt::first(active));
  const auto by_index = vec::load_convert(
      Tag{}, input, vec::indexed(indices), vec::opt::first(active));
  for (vecops::nint_t lane = 0; lane < 8; ++lane) {
    const int32_t expected = lane < active ? lane + 31 : 0;
    EXPECT_EQ(expected, vec::get(Tag{}, by_stride, lane)) << "stride lane=" << lane;
    EXPECT_EQ(expected, vec::get(Tag{}, by_index, lane)) << "index lane=" << lane;
  }

  auto value = vec::fill(Tag{}, int32_t{-88});
  auto* output = reinterpret_cast<int16_t*>(guard.rw_end()) - active;
  vec::store_convert(
      Tag{}, output, value, vec::strided(1), vec::opt::first(active));
  for (vecops::nint_t lane = 0; lane < active; ++lane)
    EXPECT_EQ(int16_t{-88}, output[lane]) << "stride store lane=" << lane;
  output = reinterpret_cast<int16_t*>(guard.rw_end()) - active;
  vec::store_convert(
      Tag{}, output, value, vec::indexed(indices), vec::opt::first(active));
  for (vecops::nint_t lane = 0; lane < active; ++lane)
    EXPECT_EQ(int16_t{-88}, output[lane]) << "index store lane=" << lane;
}

#endif

} // namespace
