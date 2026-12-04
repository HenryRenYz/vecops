// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <limits>
#include <span>
#include <utility>
#include <vector>

#include "vecops/util/Bitcast.h"
#include "vecops/vec/Vec.h"

#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace {
namespace v = vecops::vec;
using v::opt::bcst;
using Tag = v::ScalableTag<float>;

template <typename T>
concept CanBorrowTemporary = requires(T value) { bcst<0>(std::move(value)); };
static_assert(!CanBorrowTemporary<std::array<float, 4>>);
static_assert(!CanBorrowTemporary<float[4]>);

template <v::VectorTag T>
void expect_same(T tag, v::Vec<T> actual, v::Vec<T> expected) {
  using E = v::ElementOf<T>;
  using Bits = std::array<unsigned char, sizeof(E)>;
  for (auto i = 0; i < v::size(tag); ++i) {
    EXPECT_EQ(vecops::bitcast<Bits>(v::get(tag, actual, i)),
              vecops::bitcast<Bits>(v::get(tag, expected, i)));
  }
}

template <v::VectorTag T>
void check_arithmetic(T tag) {
  using E = v::ElementOf<T>;
  constexpr auto elements = 16 / sizeof(E);
  std::array<E, 2 * elements> coeff{};
  coeff[elements + 1] = E{3};
  const auto x = v::iota(tag, E{2});
  const auto c = v::iota(tag, E{5});
  auto operand = bcst<elements + 1>(coeff);
  const auto broadcast = v::fill(tag, E{3});
  expect_same(tag, v::mul(tag, x, operand), v::mul(tag, x, broadcast));
  expect_same(tag, v::mul(tag, operand, x), v::mul(tag, broadcast, x));
  expect_same(tag, v::mul(tag, bcst(E{5}), operand),
              v::mul(tag, v::fill(tag, E{5}), broadcast));
  expect_same(tag, v::mul(tag, operand, operand), v::mul(tag, broadcast, broadcast));
  auto check_fma = [&](auto op) {
    expect_same(tag, op(tag, x, operand, c), op(tag, x, broadcast, c));
    expect_same(tag, op(tag, operand, x, c), op(tag, broadcast, x, c));
    expect_same(tag, op(tag, x, c, operand), op(tag, x, c, broadcast));
    expect_same(tag, op(tag, operand, bcst(E{5}), bcst(E{2})),
                op(tag, broadcast, v::fill(tag, E{5}), v::fill(tag, E{2})));
    expect_same(tag, op(tag, bcst(E{5}), operand, bcst(E{2})),
                op(tag, v::fill(tag, E{5}), broadcast, v::fill(tag, E{2})));
    expect_same(tag, op(tag, operand, operand, c), op(tag, broadcast, broadcast, c));
    const auto subset = v::mwhilelt(tag, 0, v::size(tag) / 2);
    expect_same(tag, op(tag, operand, x, c, v::opt::masked(subset)),
                op(tag, broadcast, x, c, v::opt::masked(subset)));
  };
  check_fma(v::fmadd);
  check_fma(v::fmsub);
  check_fma(v::fnmadd);
  check_fma(v::fnmsub);
}

TEST(VecBroadcastTest, DataTypesAndWordCounts) {
  check_arithmetic(v::ScalableTag<float>{});
  check_arithmetic(v::ScalableTag<double>{});
  check_arithmetic(v::ScalableTag<vecops::float16_t>{});
  check_arithmetic(v::ScalableTag<vecops::bfloat16_t>{});
  check_arithmetic(v::ScalableTag<vecops::int16_t>{});
  check_arithmetic(v::ScalableTag<vecops::uint16_t>{});
  check_arithmetic(v::ScalableTag<vecops::int32_t>{});
  check_arithmetic(v::ScalableTag<vecops::uint32_t>{});
  check_arithmetic(v::ScalableTag<vecops::int64_t>{});
  check_arithmetic(v::ScalableTag<vecops::uint64_t>{});
  check_arithmetic(v::ScalableTag<float, 1>{});
  check_arithmetic(v::ScalableTag<float, 2>{});
  check_arithmetic(v::FixedTag<float, 1>{});
}

TEST(VecBroadcastTest, ValueMaskAndTaglessOperands) {
  constexpr Tag tag{};
  const std::array<bool, 3> flags{true, false, true};
  const auto x = v::iota(tag, 5.0f);
  expect_same(tag, v::add(x, bcst(3.0f)), v::add(x, v::fill(tag, 3.0f)));
  expect_same(tag, v::blend(x, bcst<1>(flags), bcst(1.0f)), x);
  EXPECT_TRUE(v::mask_all(tag, v::mask_xor(tag, bcst<0>(flags), bcst(false))));
  EXPECT_TRUE(v::mask_all(tag, v::cmpgt(tag, x, bcst(0.0f))));
  expect_same(tag,
              v::mul(tag, x, bcst(2.0f), v::opt::masked(bcst<1>(flags)),
                     v::opt::merge(bcst(7.0f))),
              v::fill(tag, 7.0f));
  EXPECT_TRUE(v::mask_all(tag, v::cmplt(tag, x, x, v::opt::masked(bcst(false)),
                                      v::opt::merge(bcst(true)))));
  EXPECT_EQ(v::reduce_add(tag, bcst(3.0f), v::opt::masked(bcst(false))), 0.0f);
}

TEST(VecBroadcastTest, MemoryIndexAndStoreValue) {
  constexpr Tag tag{};
  std::vector<float> dest(v::size(tag), 0.0f);
  const float data[]{0.0f, 2.0f, 4.0f};
  auto x = v::load(tag, data, v::opt::indexed(bcst(vecops::int32_t{2})),
                   v::opt::masked(bcst(true)));
  expect_same(tag, x, v::fill(tag, 4.0f));
  v::store(tag, dest.data(), bcst(5.0f), v::opt::masked(bcst(false)));
  for (float lane : dest) EXPECT_EQ(lane, 0.0f);
  v::store(tag, dest.data(), bcst(5.0f));
  for (float lane : dest) EXPECT_EQ(lane, 5.0f);
}

TEST(VecBroadcastTest, FmaSpecialValues) {
  const Tag tag{};
  const float infinity = std::numeric_limits<float>::infinity();
  const float nan = vecops::bitcast<float>(std::uint32_t{0x7fc01234});
  const std::array<float, 4> coeff{-0.0f, -2.0f, infinity, nan};
  std::vector<float> inputs(v::size(tag));
  std::vector<float> addends(inputs.size());
  const std::array<float, 8> cases{
      -0.0f, 0.0f, 2.0f, -infinity, infinity, nan,
      std::numeric_limits<float>::denorm_min(), -1.0f};
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    inputs[i] = cases[i % cases.size()];
    addends[i] = cases[(i + 3) % cases.size()];
  }
  const auto x = v::load(tag, inputs.data());
  const auto c = v::load(tag, addends.data());
  auto check = [&]<std::size_t K>(auto op) {
    const auto expected = op(tag, x, v::fill(tag, coeff[K]), c);
    const auto actual = op(tag, x, bcst<K>(coeff), c);
    for (auto i = 0; i < v::size(tag); ++i) {
      const float a = v::get(tag, actual, i);
      const float e = v::get(tag, expected, i);
      if (std::isnan(e)) EXPECT_TRUE(std::isnan(a));
      else EXPECT_EQ(vecops::bitcast<std::uint32_t>(a), vecops::bitcast<std::uint32_t>(e));
    }
  };
  auto check_every_position = [&](auto op) {
    check.template operator()<0>(op);
    check.template operator()<1>(op);
    check.template operator()<2>(op);
    check.template operator()<3>(op);
  };
  check_every_position(v::fmadd);
  check_every_position(v::fmsub);
  check_every_position(v::fnmadd);
  check_every_position(v::fnmsub);
}

TEST(VecBroadcastTest, OtherOperationFamilies) {
  constexpr Tag tag{};
  using IntegerTag = v::ScalableTag<vecops::int32_t>;
  constexpr IntegerTag itag{};
  const auto keep = v::opt::masked(bcst(true));
  const auto x = v::iota(tag, 1.0f);
  const auto half = v::fill(tag, 0.5f);
  expect_same(tag, v::sqrt(tag, bcst(4.0f), keep), v::fill(tag, 2.0f));
  expect_same(tag, v::sin(tag, bcst(0.5f), v::opt::math::fast, keep),
              v::sin(tag, half, v::opt::math::fast));
  expect_same(tag, v::div(tag, x, bcst(0.5f)), v::div(tag, x, half));
  expect_same(itag, v::shl(itag, bcst(2), 3), v::fill(itag, 16));
  expect_same(itag, v::local_shuf(itag, bcst(3), v::opt::lanes<0, 0, 0, 0>),
              v::fill(itag, 3));
  expect_same(tag, v::convert(tag, itag, bcst(4)), v::fill(tag, 4.0f));
  EXPECT_TRUE(v::mask_all(tag, v::convert(tag, itag, bcst(true))));
}

#if defined(__linux__)
TEST(VecBroadcastTest, TailDoesNotReadBeyondTheTable) {
  const auto page = static_cast<std::size_t>(sysconf(_SC_PAGESIZE));
  auto* memory = mmap(nullptr, 2 * page, PROT_READ | PROT_WRITE,
                      MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(memory, MAP_FAILED);
  auto* boundary = static_cast<char*>(memory) + page;
  ASSERT_EQ(mprotect(boundary, page, PROT_NONE), 0);
  auto* values = reinterpret_cast<float*>(boundary) - 5;
  for (int i = 0; i < 5; ++i) std::construct_at(values + i, float(i + 1));
  constexpr Tag tag{};
  const auto x = v::iota(tag, 1.0f);
  const std::span<const float, 5> coefficients{values, 5};
  expect_same(tag, v::mul(tag, x, bcst<4>(coefficients)),
              v::mul(tag, x, v::fill(tag, 5.0f)));
  EXPECT_EQ(munmap(memory, 2 * page), 0);
}
#endif

} // namespace
