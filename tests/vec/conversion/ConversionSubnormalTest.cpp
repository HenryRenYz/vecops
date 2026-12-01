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

float subnormal_f32_from_bits(uint32_t bits) {
  return vecops::bitcast<float>(bits);
}

uint32_t subnormal_f32_bits(float value) {
  return vecops::bitcast<uint32_t>(value);
}

uint16_t subnormal_bf16_rne_bits(uint32_t bits) {
  if ((bits & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;
  return static_cast<uint16_t>(
      (bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

bool is_f32_subnormal(uint32_t bits) {
  return (bits & 0x7f800000u) == 0 &&
      (bits & 0x007fffffu) != 0;
}

std::vector<uint32_t> bf16_demote_boundary_inputs() {
  std::vector<uint32_t> values = {
      0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u,
      0x00007fffu, 0x00008000u, 0x00008001u,
      0x0000ffffu, 0x00010000u, 0x00018000u,
      0x007e7fffu, 0x007e8000u, 0x007effffu,
      0x007f0000u, 0x007f7fffu, 0x007f8000u,
      0x007fffffu, 0x00800000u, 0x00808000u,
      0x3f7f7fffu, 0x3f7f8000u, 0x3f7f8001u,
      0x3f807fffu, 0x3f808000u, 0x3f808001u,
      0x7f7fffffu, 0x7f800000u, 0xff800000u,
      0x7f800001u, 0x7fffffffu, 0xff800001u,
  };
  for (uint32_t code = 0; code <= 0x80u; ++code) {
    for (uint32_t tail : {0u, 0x7fffu, 0x8000u, 0x8001u, 0xffffu}) {
      const uint32_t bits = (code << 16) | tail;
      values.push_back(bits);
      values.push_back(bits | 0x80000000u);
    }
  }
  return values;
}

template <int ScalePower>
void check_f32_to_bf16_boundaries() {
  using ToTag = vec::ScalableTag<vecops::bfloat16_t, ScalePower>;
  using FromTag = vec::Rebind<float, ToTag>;
  const auto lanes = vec::size(FromTag{});
  std::vector<float> input(static_cast<std::size_t>(lanes));
  std::vector<vecops::bfloat16_t> stored(
      static_cast<std::size_t>(lanes + 2),
      vecops::bfloat16_t::from_bits(0x3f80u));
  auto stored_gradual = stored;
  const auto values = bf16_demote_boundary_inputs();

  for (std::size_t pos = 0; pos < values.size();
       pos += static_cast<std::size_t>(lanes)) {
    for (vecops::nint_t lane = 0; lane < lanes; ++lane) {
      input[static_cast<std::size_t>(lane)] = subnormal_f32_from_bits(
          values[(pos + static_cast<std::size_t>(lane)) % values.size()]);
    }
    const auto input_v = vec::load(FromTag{}, input.data());
    constexpr auto preserve =
        vec::opt::fp::subnormals<vec::fp::Subnormals::Preserve>;
    const auto output = vec::convert(ToTag{}, FromTag{}, input_v);
    const auto gradual = vec::convert(ToTag{}, FromTag{}, input_v, preserve);
    vec::store_convert(FromTag{}, stored.data() + 1, input_v);
    EXPECT_EQ(stored.front().to_bits(), 0x3f80u);
    EXPECT_EQ(stored.back().to_bits(), 0x3f80u);
    vec::store_convert(FromTag{}, stored_gradual.data() + 1, input_v, preserve);
    const auto count = std::min(
        static_cast<std::size_t>(lanes), values.size() - pos);
    for (std::size_t lane = 0; lane < count; ++lane) {
      const uint32_t input_bits = subnormal_f32_bits(input[lane]);
      const auto converted = vec::get(
          ToTag{}, output, static_cast<vecops::nint_t>(lane));
      const uint16_t actual = converted.to_bits();
      const uint16_t stored_actual = stored[lane + 1].to_bits();
      if ((input_bits & 0x7fffffffu) > 0x7f800000u) {
        EXPECT_TRUE(std::isnan(static_cast<float>(converted)));
        EXPECT_TRUE(std::isnan(static_cast<float>(stored[lane + 1])));
        continue;
      }
      const uint16_t expected = subnormal_bf16_rne_bits(input_bits);
      EXPECT_EQ(expected, vec::get(ToTag{}, gradual,
                                  static_cast<vecops::nint_t>(lane)).to_bits());
      EXPECT_EQ(expected, stored_gradual[lane + 1].to_bits());
      if (is_f32_subnormal(input_bits)) {
        EXPECT_TRUE(actual == expected || (actual & 0x7fffu) == 0)
            << "input_bits=0x" << std::hex << input_bits;
        EXPECT_TRUE(
            stored_actual == expected || (stored_actual & 0x7fffu) == 0)
            << "stored input_bits=0x" << std::hex << input_bits;
      } else {
        EXPECT_EQ(expected, actual)
            << "input_bits=0x" << std::hex << input_bits;
        EXPECT_EQ(expected, stored_actual)
            << "stored input_bits=0x" << std::hex << input_bits;
      }
    }
  }
}

template <int ScalePower>
void check_bf16_to_f32_all_bits() {
  using FromTag = vec::ScalableTag<vecops::bfloat16_t, ScalePower>;
  using ToTag = vec::Rebind<float, FromTag>;
  const auto output_lanes = vec::size(ToTag{});
  std::vector<vecops::bfloat16_t> input(
      static_cast<std::size_t>(vec::size(FromTag{})));

  for (uint32_t base = 0; base <= 0xffffu;
       base += static_cast<uint32_t>(output_lanes)) {
    for (vecops::nint_t lane = 0; lane < vec::size(FromTag{}); ++lane) {
      input[static_cast<std::size_t>(lane)] =
          vecops::bfloat16_t::from_bits(static_cast<uint16_t>(
              std::min(0xffffu, base + static_cast<uint32_t>(lane))));
    }
    const auto loaded = vec::load(FromTag{}, input.data());
    const auto output = vec::convert(ToTag{}, FromTag{}, loaded);
    const auto fused = vec::load_convert(ToTag{}, input.data());
    const uint32_t count = std::min(
        static_cast<uint32_t>(output_lanes), 0x10000u - base);
    for (uint32_t lane = 0; lane < count; ++lane) {
      const uint32_t expected = (base + lane) << 16;
      EXPECT_EQ(expected, subnormal_f32_bits(vec::get(
          ToTag{}, output, static_cast<vecops::nint_t>(lane))));
      EXPECT_EQ(expected, subnormal_f32_bits(vec::get(
          ToTag{}, fused, static_cast<vecops::nint_t>(lane))));
    }
    if (base + static_cast<uint32_t>(output_lanes) >= 0x10000u) break;
  }
}

TEST(VecConversionSubnormalTest, Float32ToBFloat16RoundingBoundaries) {
  check_f32_to_bf16_boundaries<0>();
  check_f32_to_bf16_boundaries<-1>();
}

TEST(VecConversionSubnormalTest, BFloat16ToFloat32AllBitPatterns) {
  check_bf16_to_f32_all_bits<0>();
  check_bf16_to_f32_all_bits<-1>();
}

// The generic conversion_input() generator below stays inside a small
// in-range window, so the vector float-to-integer and float-narrowing paths
// were never fed NaN, infinities, saturation endpoints or subnormals. This
// focused catalogue drives one fixed-geometry vector per (From, To) pair
// through vec::convert and compares every lane against the scalar oracle.
// It deliberately covers representatives, not the full cartesian matrix.

/** NaN-aware exact comparison for a converted lane. */

} // namespace
