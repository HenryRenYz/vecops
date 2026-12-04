// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <type_traits>
#include "vecops/vec/ConversionMemory.h"

namespace vec_test::float_integer_saturation {
namespace vec = vecops::vec;

// Decode the IEEE input with integers so the oracle remains independent of
// both the Vec implementation and the compiler's floating-point assumptions.
template <typename From>
using IeeeBits = std::conditional_t<sizeof(From) == 4, std::uint32_t, std::uint64_t>;

template <typename To, typename From>
To reference_saturate(IeeeBits<From> bits) {
  using Bits = IeeeBits<From>;
  constexpr int fraction_bits = std::numeric_limits<From>::digits - 1;
  constexpr int exponent_bias = std::numeric_limits<From>::max_exponent - 1;
  constexpr Bits exponent_mask = static_cast<Bits>(2 * exponent_bias + 1);
  constexpr Bits implicit_bit = Bits{1} << fraction_bits;
  constexpr Bits sign_mask = Bits{1} << (8 * sizeof(Bits) - 1);
  const bool negative = (bits & sign_mask) != 0;
  const auto exponent = static_cast<int>((bits >> fraction_bits) & exponent_mask);
  const auto fraction = bits & (implicit_bit - 1);
  if (static_cast<Bits>(exponent) == exponent_mask && fraction != 0) return To{0};
  if (negative && std::is_unsigned_v<To>) return To{0};
  const int power = exponent - exponent_bias;
  if (power < 0) return To{0};
  if (power >= std::numeric_limits<To>::digits)
    return negative ? std::numeric_limits<To>::min() : std::numeric_limits<To>::max();

  const std::uint64_t significand = implicit_bit | fraction;
  const auto magnitude = power >= fraction_bits
      ? significand << (power - fraction_bits)
      : significand >> (fraction_bits - power);
  if constexpr (std::is_signed_v<To>) {
    if (negative) return static_cast<To>(-static_cast<std::int64_t>(magnitude));
  }
  return static_cast<To>(magnitude);
}

template <typename From, typename To, int Lanes>
bool verify() {
  using Tag = vec::FixedTag<From, Lanes>;
  using ToTag = vec::Rebind<To, Tag>;
  using IndexTag = vec::Rebind<int64_t, Tag>;
  constexpr auto hi = static_cast<From>(std::numeric_limits<To>::max());
  constexpr auto lo = static_cast<From>(std::numeric_limits<To>::min());
  using Bits = IeeeBits<From>;
  constexpr Bits sign = Bits{1} << (8 * sizeof(Bits) - 1);
  constexpr Bits exponent = 2 * std::numeric_limits<From>::max_exponent - 1;
  constexpr Bits infinity = exponent << (std::numeric_limits<From>::digits - 1);
  // Read the special bit patterns at runtime. Folding floating infinity or
  // NaN constants into the conversion would assume the very property being tested.
  const volatile Bits specials[] = {sign | infinity, infinity, infinity | (Bits{1} << (std::numeric_limits<From>::digits - 2))};
  const std::array<From, 13> finite_cases = {
    lo, hi,
    std::nextafter(lo, std::numeric_limits<From>::lowest()),
    std::nextafter(hi, std::numeric_limits<From>::max()),
    std::nextafter(lo, From{0}), std::nextafter(hi, From{0}),
    From{-1.9}, From{1.9}, From{-1}, From{0}, From{1},
    -std::numeric_limits<From>::max(), std::numeric_limits<From>::max()
  };
  std::array<Bits, Lanes> input_bits{};
  std::array<From, Lanes> input{};
  std::array<int64_t, Lanes> indices{};
  std::array<To, Lanes> converted{}, stored{}, indexed{};
  for (int i = 0; i < Lanes; ++i) {
    const int slot = i % 16;
    if (slot < 3) input_bits[i] = specials[slot];
    else std::memcpy(&input_bits[i], &finite_cases[slot - 3], sizeof(Bits));
    indices[i] = Lanes - i - 1;
  }
  std::memcpy(input.data(), input_bits.data(), sizeof(From) * Lanes);
  const auto value = vec::load(Tag{}, input.data());
  vec::store(ToTag{}, converted.data(), vec::convert(ToTag{}, Tag{}, value));
  vec::store_convert(Tag{}, stored.data(), value);
  const auto index = vec::load(IndexTag{}, indices.data());
  vec::store_convert(Tag{}, indexed.data(), value, vec::opt::indexed(index));
  for (int i = 0; i < Lanes; ++i) {
    const auto expected = reference_saturate<To, From>(input_bits[i]);
    if (converted[i] != expected || stored[i] != expected || indexed[indices[i]] != expected) {
      std::cerr << "conversion mismatch: source bytes=" << sizeof(From)
                << " destination bytes=" << sizeof(To) << " signed=" << std::is_signed_v<To>
                << " lanes=" << Lanes << " lane=" << i
                << " input_bits=0x" << std::hex << input_bits[i] << std::dec
                << " expected=" << +expected << " actual=" << +converted[i]
                << " stored=" << +stored[i] << " indexed=" << +indexed[indices[i]] << '\n';
      return false;
    }
  }
  return true;
}

template <typename From, typename To>
bool pair() { return verify<From, To, 16>() && verify<From, To, 64>(); }

template <typename From>
bool verify_source() {
  return pair<From, int8_t>() && pair<From, uint8_t>() &&
         pair<From, int16_t>() && pair<From, uint16_t>() &&
         pair<From, int32_t>() && pair<From, uint32_t>() &&
         pair<From, int64_t>() && pair<From, uint64_t>();
}

bool verify_float64_source();

} // namespace vec_test::float_integer_saturation
