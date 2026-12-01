// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <random>
#include <type_traits>
#include <vector>

#include "vecops/vec/Arithmetic.h"
#include "vecops/vec/Memory.h"

namespace {

namespace vec = vecops::vec;

template <typename T>
using Unsigned = std::make_unsigned_t<T>;

template <vec::VectorTag Tag>
void verify_multiply(Tag tag) {
  using T = vec::ElementOf<Tag>;
  using U = Unsigned<T>;
#if defined(__SIZEOF_INT128__)
  using Wide = std::conditional_t<std::is_signed_v<T>, __int128_t, __uint128_t>;
#else
  static_assert(sizeof(T) <= 4);
  using Wide = std::conditional_t<std::is_signed_v<T>, std::int64_t, std::uint64_t>;
#endif
  constexpr int width = std::numeric_limits<U>::digits;
  const auto size = vec::size(tag);
  std::vector<T> a(size), b(size), lo(size), hi(size), hi_only(size);
  auto mask = vec::mfalse(tag);
  for (vecops::nint_t lane = 0; lane < size; ++lane)
    mask = vec::set(tag, mask, lane, lane % 2 == 0);
  const T edges[] = {T{0}, T{1}, std::numeric_limits<T>::min(),
      std::numeric_limits<T>::max(), vecops::bitcast<T>(static_cast<U>(~U{0}))};
  std::mt19937_64 random(406211);
  for (std::size_t sample = 0; sample < 128; ++sample) {
    for (vecops::nint_t lane = 0; lane < size; ++lane) {
      const auto index = sample + static_cast<std::size_t>(lane);
      if (sample < 25) {
        a[lane] = edges[index % 5];
        b[lane] = edges[(index / 5) % 5];
      } else {
        a[lane] = vecops::bitcast<T>(static_cast<U>(random()));
        b[lane] = vecops::bitcast<T>(static_cast<U>(random()));
      }
    }
    const auto left = vec::load(tag, a.data());
    const auto right = vec::load(tag, b.data());
    vec::Vec<Tag> low, high;
    vec::mul_lohi(tag, left, right, low, high, vec::opt::masked(mask),
                  vec::opt::merge(T{19}));
    vec::OpRequest<Tag, vec::Active::Masked, vec::Inactive::Zero> request;
    request.mask = &mask;
    const auto only_high = sample % 2 ? vec::mul_hi(tag, left, right, request)
        : vec::mul_hi(tag, left, right, vec::opt::masked(mask), vec::opt::zero);
    vec::store(tag, lo.data(), low);
    vec::store(tag, hi.data(), high);
    vec::store(tag, hi_only.data(), only_high);
    for (vecops::nint_t lane = 0; lane < size; ++lane) {
      const Wide product = static_cast<Wide>(a[lane]) * b[lane];
      const auto expected_lo = vecops::bitcast<T>(static_cast<U>(product));
      const auto expected_hi = vecops::bitcast<T>(static_cast<U>(product >> width));
      const bool active = lane % 2 == 0;
      ASSERT_EQ(lo[lane], active ? expected_lo : T{19});
      ASSERT_EQ(hi[lane], active ? expected_hi : T{19});
      ASSERT_EQ(hi_only[lane], active ? expected_hi : T{0});
    }
    vec::mul_lohi(tag, left, right, low, high);
    vec::store(tag, lo.data(), low);
    vec::store(tag, hi.data(), high);
    vec::store(tag, hi_only.data(), vec::mul_hi(tag, left, right));
    for (vecops::nint_t lane = 0; lane < size; ++lane) {
      const Wide product = static_cast<Wide>(a[lane]) * b[lane];
      const auto expected_hi = vecops::bitcast<T>(static_cast<U>(product >> width));
      ASSERT_EQ(lo[lane], vecops::bitcast<T>(static_cast<U>(product)));
      ASSERT_EQ(hi[lane], expected_hi);
      ASSERT_EQ(hi_only[lane], expected_hi);
    }
  }
}

template <typename T>
void verify_type() {
  verify_multiply(vec::ScalableTag<T>{});
  verify_multiply(vec::ScalableTag<T, 2>{});
#if !defined(CPU_CAPABILITY_SVE) || defined(HAS_FIXED_SVE_BITS)
  verify_multiply(vec::FixedTag<T, 1>{});
#endif
}

TEST(VecMultiplyHighTest, ExactProductsAndInactiveLanes) {
  verify_type<std::int8_t>();
  verify_type<std::uint8_t>();
  verify_type<std::int16_t>();
  verify_type<std::uint16_t>();
  verify_type<std::int32_t>();
  verify_type<std::uint32_t>();
#if defined(__SIZEOF_INT128__)
  verify_type<std::int64_t>();
  verify_type<std::uint64_t>();
#endif
}

} // namespace
