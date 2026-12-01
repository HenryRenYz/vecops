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

namespace {

template <typename From, typename To>
void verify_ordered_wrap_pair() {
#if defined(CPU_CAPABILITY_SVE) && !defined(HAS_FIXED_SVE_BITS)
  using FromTag = vec::ScalableTag<
      From, vec_test::details::minimum_scalable_power<From>>;
#else
  using FromTag = vec::FixedTag<From, 8>;
#endif
  using ToTag = vec::Rebind<To, FromTag>;
  auto source = vec::zeros(FromTag{});
  for (vecops::nint_t lane = 0; lane < vec::size(FromTag{}); ++lane) {
    const auto value = static_cast<From>(
        (static_cast<std::uint64_t>(lane + 1) << (sizeof(To) * 8)) |
        static_cast<std::uint64_t>(lane * 17 + 3));
    source = vec::set(FromTag{}, source, lane, value);
  }
  const auto output = vec::convert(
      ToTag{}, FromTag{}, source, vec::cvt::ordered, vec::cvt::wrap);
  for (vecops::nint_t lane = 0; lane < vec::size(ToTag{}); ++lane)
    EXPECT_EQ(::vecops::wrap_convert<To>(vec::get(FromTag{}, source, lane)),
              vec::get(ToTag{}, output, lane));
}

template <typename From>
void verify_wrap_destinations() {
  if constexpr (sizeof(From) > 1) {
    verify_ordered_wrap_pair<From, int8_t>();
    verify_ordered_wrap_pair<From, uint8_t>();
  }
  if constexpr (sizeof(From) > 2) {
    verify_ordered_wrap_pair<From, int16_t>();
    verify_ordered_wrap_pair<From, uint16_t>();
  }
  if constexpr (sizeof(From) > 4) {
    verify_ordered_wrap_pair<From, int32_t>();
    verify_ordered_wrap_pair<From, uint32_t>();
  }
}

TEST(VecConversionPolicyTest, WrapCoversEveryIntegerNarrowingPair) {
  verify_wrap_destinations<int16_t>();
  verify_wrap_destinations<uint16_t>();
  verify_wrap_destinations<int32_t>();
  verify_wrap_destinations<uint32_t>();
  verify_wrap_destinations<int64_t>();
  verify_wrap_destinations<uint64_t>();
}

} // namespace
