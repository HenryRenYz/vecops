// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

#include "vecops/vec/Vec.h"
#include "vecops/vec/details/sme/SME.h"

namespace {

using namespace vecops;

template <typename T>
VECOPS_ALWAYS_INLINE void roundtrip(
    const T* input, T* output) noexcept {
  using Tag = vec::ScalableTag<T, 0>;
  const auto pg = vec::mtrue(Tag{});
  const auto value = vec::load(Tag{}, input);
  vec::details::sme::zero_za();
  vec::details::sme::write_hor<0>(0, pg, value);
  vec::store(
      Tag{}, output,
      vec::details::sme::read_hor<0>(Tag{}, 0, pg));
}

template <typename T>
VECOPS_ALWAYS_INLINE void vertical_roundtrip(
    const T* input, T* output) noexcept {
  using Tag = vec::ScalableTag<T, 0>;
  const auto pg = vec::mtrue(Tag{});
  vec::details::sme::zero_za();
  vec::details::sme::write_ver<0>(0, pg, vec::load(Tag{}, input));
  vec::store(
      Tag{}, output,
      vec::details::sme::read_ver<0>(Tag{}, 0, pg));
}

struct HelperBody {
  const uint8_t* in8;
  const uint16_t* in16;
  const uint32_t* in32;
  const uint64_t* in64;
  uint8_t* out8;
  uint16_t* out16;
  uint32_t* out32;
  uint64_t* out64;
  uint8_t* vertical8;
  uint16_t* vertical16;
  uint32_t* vertical32;
  uint64_t* vertical64;
  uint32_t* partial32;

  VECOPS_ALWAYS_INLINE void operator()() const noexcept {
    roundtrip(in8, out8);
    roundtrip(in16, out16);
    roundtrip(in32, out32);
    roundtrip(in64, out64);

    vertical_roundtrip(in8, vertical8);
    vertical_roundtrip(in16, vertical16);
    vertical_roundtrip(in32, vertical32);
    vertical_roundtrip(in64, vertical64);

    using U32Tag = vec::ScalableTag<uint32_t, 0>;
    const auto pg32 = vec::mtrue(U32Tag{});
    const nint_t lanes = vec::size(U32Tag{});
    vec::details::sme::zero_za();
    vec::details::sme::write_hor<0>(
        0, pg32, vec::load(U32Tag{}, in32));
    const auto partial_pg = vec::mwhilelt(U32Tag{}, 0, lanes / 2);
    vec::store(
        U32Tag{}, partial32,
        vec::details::sme::read_hor<0>(U32Tag{}, 0, partial_pg));

    using F32Tag = vec::ScalableTag<vecops::float32_t, 0>;
    const auto pg_f32 = vec::mtrue(F32Tag{});
    vec::details::sme::zero_za();
    vec::details::sme::mopa<
        0, vecops::float32_t, vecops::float32_t, vecops::float32_t>(
        pg_f32, pg_f32, vec::fill(F32Tag{}, 1.0f),
        vec::fill(F32Tag{}, 2.0f));

    using F16Tag = vec::ScalableTag<vecops::float16_t, 0>;
    const auto pg_f16 = vec::mtrue(F16Tag{});
    vec::details::sme::mopa<
        0, vecops::float32_t, vecops::float16_t, vecops::float16_t>(
        pg_f16, pg_f16, vec::zeros(F16Tag{}), vec::zeros(F16Tag{}));

    using BF16Tag = vec::ScalableTag<vecops::bfloat16_t, 0>;
    const auto pg_bf16 = vec::mtrue(BF16Tag{});
    vec::details::sme::mopa<
        0, vecops::float32_t, vecops::bfloat16_t, vecops::bfloat16_t>(
        pg_bf16, pg_bf16, vec::zeros(BF16Tag{}), vec::zeros(BF16Tag{}));

    using S8Tag = vec::ScalableTag<int8_t, 0>;
    using U8Tag = vec::ScalableTag<uint8_t, 0>;
    const auto pg_s8 = vec::mtrue(S8Tag{});
    const auto pg_u8 = vec::mtrue(U8Tag{});
    const auto s8 = vec::zeros(S8Tag{});
    const auto u8 = vec::zeros(U8Tag{});
    vec::details::sme::mopa<0, int32_t, int8_t, int8_t>(
        pg_s8, pg_s8, s8, s8);
    vec::details::sme::mopa<0, int32_t, uint8_t, uint8_t>(
        pg_u8, pg_u8, u8, u8);
    vec::details::sme::mopa<0, int32_t, int8_t, uint8_t>(
        pg_s8, pg_u8, s8, u8);
    vec::details::sme::mopa<0, int32_t, uint8_t, int8_t>(
        pg_u8, pg_s8, u8, s8);

#if defined(HAS_SME_F64F64)
    using F64Tag = vec::ScalableTag<vecops::float64_t, 0>;
    const auto pg_f64 = vec::mtrue(F64Tag{});
    vec::details::sme::mopa<
        0, vecops::float64_t, vecops::float64_t, vecops::float64_t>(
        pg_f64, pg_f64, vec::zeros(F64Tag{}), vec::zeros(F64Tag{}));
#endif
  }
};

TEST(VecSMETest, ManualRegionPreservesStateAndDispatchesHelpers) {
  // The body accesses streaming lanes. The ordinary vector length in this
  // caller can be smaller or larger, so size all buffers from the SVL.
  constexpr std::size_t Canary = 1;
  const auto streaming_bytes =
      static_cast<std::size_t>(vec::details::sme::streaming_vector_bytes());
  const auto lanes8 = streaming_bytes / sizeof(uint8_t);
  const auto lanes16 = streaming_bytes / sizeof(uint16_t);
  const auto lanes32 = streaming_bytes / sizeof(uint32_t);
  const auto lanes64 = streaming_bytes / sizeof(uint64_t);

  std::vector<uint8_t> in8(lanes8 + 2 * Canary, 0xA5);
  std::vector<uint8_t> out8(lanes8 + 2 * Canary, 0xA5);
  std::vector<uint8_t> vertical8(lanes8 + 2 * Canary, 0xA5);
  std::vector<uint16_t> in16(lanes16 + 2 * Canary, 0xA5A5);
  std::vector<uint16_t> out16(lanes16 + 2 * Canary, 0xA5A5);
  std::vector<uint16_t> vertical16(lanes16 + 2 * Canary, 0xA5A5);
  std::vector<uint32_t> in32(lanes32 + 2 * Canary, 0xA5A5A5A5u);
  std::vector<uint32_t> out32(lanes32 + 2 * Canary, 0xA5A5A5A5u);
  std::vector<uint32_t> vertical32(lanes32 + 2 * Canary, 0xA5A5A5A5u);
  std::vector<uint32_t> partial32(lanes32 + 2 * Canary, 0xA5A5A5A5u);
  std::vector<uint64_t> in64(lanes64 + 2 * Canary, 0xA5A5A5A5A5A5A5A5ull);
  std::vector<uint64_t> out64(lanes64 + 2 * Canary, 0xA5A5A5A5A5A5A5A5ull);
  std::vector<uint64_t> vertical64(lanes64 + 2 * Canary, 0xA5A5A5A5A5A5A5A5ull);

  for (std::size_t i = 0; i < lanes8; ++i) in8[Canary + i] = static_cast<uint8_t>(i + 1);
  for (std::size_t i = 0; i < lanes16; ++i) in16[Canary + i] = static_cast<uint16_t>(i + 101);
  for (std::size_t i = 0; i < lanes32; ++i) in32[Canary + i] = static_cast<uint32_t>(i + 1001);
  for (std::size_t i = 0; i < lanes64; ++i) in64[Canary + i] = static_cast<uint64_t>(i + 10001);

  const auto before = vec::details::sme::read_svcr();
  vec::details::sme::with_streaming_za(HelperBody{
      in8.data() + Canary, in16.data() + Canary, in32.data() + Canary,
      in64.data() + Canary, out8.data() + Canary, out16.data() + Canary,
      out32.data() + Canary, out64.data() + Canary, vertical8.data() + Canary,
      vertical16.data() + Canary, vertical32.data() + Canary,
      vertical64.data() + Canary, partial32.data() + Canary});
  const auto after = vec::details::sme::read_svcr();

  EXPECT_EQ(before, 0u);
  EXPECT_EQ(after, before);
  EXPECT_EQ(out8[0], 0xA5);
  EXPECT_EQ(out8[lanes8 + Canary], 0xA5);
  EXPECT_EQ(out16[0], 0xA5A5);
  EXPECT_EQ(out16[lanes16 + Canary], 0xA5A5);
  EXPECT_EQ(out32[0], 0xA5A5A5A5u);
  EXPECT_EQ(out32[lanes32 + Canary], 0xA5A5A5A5u);
  EXPECT_EQ(out64[0], 0xA5A5A5A5A5A5A5A5ull);
  EXPECT_EQ(out64[lanes64 + Canary], 0xA5A5A5A5A5A5A5A5ull);
  EXPECT_EQ(vertical8.front(), 0xA5);
  EXPECT_EQ(vertical8.back(), 0xA5);
  EXPECT_EQ(vertical16.front(), 0xA5A5);
  EXPECT_EQ(vertical16.back(), 0xA5A5);
  EXPECT_EQ(vertical32.front(), 0xA5A5A5A5u);
  EXPECT_EQ(vertical32.back(), 0xA5A5A5A5u);
  EXPECT_EQ(vertical64.front(), 0xA5A5A5A5A5A5A5A5ull);
  EXPECT_EQ(vertical64.back(), 0xA5A5A5A5A5A5A5A5ull);
  EXPECT_EQ(partial32.front(), 0xA5A5A5A5u);
  EXPECT_EQ(partial32.back(), 0xA5A5A5A5u);
  for (std::size_t i = 0; i < lanes8; ++i) EXPECT_EQ(out8[Canary + i], in8[Canary + i]);
  for (std::size_t i = 0; i < lanes16; ++i) EXPECT_EQ(out16[Canary + i], in16[Canary + i]);
  for (std::size_t i = 0; i < lanes32; ++i) EXPECT_EQ(out32[Canary + i], in32[Canary + i]);
  for (std::size_t i = 0; i < lanes64; ++i) EXPECT_EQ(out64[Canary + i], in64[Canary + i]);
  for (std::size_t i = 0; i < lanes8; ++i) EXPECT_EQ(vertical8[Canary + i], in8[Canary + i]);
  for (std::size_t i = 0; i < lanes16; ++i) EXPECT_EQ(vertical16[Canary + i], in16[Canary + i]);
  for (std::size_t i = 0; i < lanes32; ++i) EXPECT_EQ(vertical32[Canary + i], in32[Canary + i]);
  for (std::size_t i = 0; i < lanes64; ++i) EXPECT_EQ(vertical64[Canary + i], in64[Canary + i]);

  // The partial predicate selects exactly half of the actual runtime lanes.
  const std::size_t active = std::max<std::size_t>(0, lanes32 / 2);
  for (std::size_t lane = 0; lane < lanes32; ++lane) {
    EXPECT_EQ(partial32[Canary + lane],
              lane < active ? in32[Canary + lane] : 0u);
  }
}

} // namespace
