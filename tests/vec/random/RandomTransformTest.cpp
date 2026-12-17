// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <utility>
#include <vector>

#include "vec/support/NumericalAccuracy.h"
#include "vecops/vec/Random.h"
#include "vecops/vec/Memory.h"

namespace {

namespace vec = vecops::vec;

template <typename U>
U edge_word(int index) {
  constexpr auto top = U{1} << (std::numeric_limits<U>::digits - 1);
  const U edges[] = {U{0}, U{1}, U(top / 2 - 1), U(top / 2),
      U(top - 1), U(top), U(~U{1}), U(~U{0})};
  return edges[index % 8];
}

template <typename U>
long double reference_log_probability(U bits) {
  // Form the small tail before conversion. Even ordinary 80-bit long double
  // may otherwise round a u64 midpoint at the far upper boundary to 1.
  const U complement = static_cast<U>(~bits);
  constexpr int width = std::numeric_limits<U>::digits;
  const auto tail = std::ldexp(static_cast<long double>(std::min(bits, complement)) + 0.5L,
                              -width);
  return bits < complement ? std::log(tail) : std::log1p(-tail);
}

template <typename U>
std::pair<long double, long double> reference_phase(U bits) {
  constexpr int width = std::numeric_limits<U>::digits;
  constexpr U mask = (U{1} << (width - 2)) - 1;
  const auto residue = static_cast<U>(bits & mask);
  const auto complement = static_cast<U>(mask - residue);
  const bool reflect = residue > complement;
  const int quadrant = static_cast<int>((bits >> (width - 2)) + reflect) % 4;
  constexpr long double pi = 0xc.90fdaa22168c235p-2L;
  const auto distance = std::ldexp(static_cast<long double>(std::min(residue, complement)) + 0.5L,
                                  1 - width);
  const auto phase = (reflect ? -pi : pi) * distance;
  const auto sin = std::sin(phase);
  const auto cos = std::cos(phase);
  switch (quadrant) {
    case 0: return {cos, sin};
    case 1: return {-sin, cos};
    case 2: return {-cos, -sin};
    default: return {sin, -cos};
  }
}

using vecops::test::ErrorBound;
using vecops::test::ErrorMetric;

// Generated independently from the exact midpoints using 320-bit MPFR.
// See tools/vec-math/GenerateRandomAccuracyReference.cpp.
constexpr struct {
  std::uint64_t radial;
  std::uint64_t angular;
  long double x;
  long double y;
  long double quantile;
} mpfr_u64_cases[]{
    {0x0000000000000000ULL, 0x0000000000000000ULL,
     9.492583076949755630420891985251600440e+00L, 1.616644603458149492922936194131716578e-18L,
     -9.155293772686072545996483742373583649e+00L},
    {0x0000000000000001ULL, 0xffffffffffffffffULL,
     9.376135072376926398938913014706879312e+00L, -1.596812800391472921111921782355284348e-18L,
     -9.035918848571937971830195607200422265e+00L},
    {0xffffffffffffffffULL, 0x1fffffffffffffffULL,
     1.646361269956798116970016824484888060e-10L, 1.646361269956798116409246159463032475e-10L,
     9.155293772686072545996483742373583649e+00L},
    {0xfffffffffffffffeULL, 0x3fffffffffffffffULL,
     6.868009960123683829247694986044287776e-29L, 4.032745043674663858401255775042284602e-10L,
     9.035918848571937971830195607200422265e+00L},
    {0x7fffffffffffffffULL, 0x4000000000000000ULL,
     -2.005200843150077235066566695898122537e-19L, 1.177410022515474691057611153510278136e+00L,
     -6.794229552421305962485164569998015105e-20L},
    {0x8000000000000000ULL, 0x8000000000000000ULL,
     -1.177410022515474690965527499409121139e+00L, -2.005200843150077234909742635194534230e-19L,
     6.794229552421305962485164569998015105e-20L},
    {0x8000000000000001ULL, 0xc000000000000000ULL,
     2.005200843150077234752918574490945923e-19L, -1.177410022515474690873443845307964142e+00L,
     2.038268865726391788745549370999404531e-19L},
    {0x7ffffffffffffffeULL, 0xffffffffffffffffULL,
     1.177410022515474691149694807611435133e+00L, -2.005200843150077235223390756601710843e-19L,
     -2.038268865726391788745549370999404531e-19L},
    {0x2000000000000000ULL, 0xbfffffffffffffffULL,
     -3.473109739715884925422646475460064492e-19L, -2.039333980337617935429028154925241380e+00L,
     -1.150349380376008178165093756354268943e+00L},
    {0x4000000000000000ULL, 0xc000000000000000ULL,
     2.835782227664804533389083323513282843e-19L, -1.665109222315395512641216313539037545e+00L,
     -6.744897501960817431169310656197294778e-01L},
    {0xc000000000000000ULL, 0x2000000000000000ULL,
     5.363600213026516458182226293698366477e-01L, 5.363600213026516460009133736953012380e-01L,
     6.744897501960817432875229634628848930e-01L},
    {0x07ffffffffffffffULL, 0x1000000100000000ULL,
     2.432361250780999371243174500198173828e+00L, 1.007517022833135748663532522646988765e+00L,
     -1.862731867421651455872796657768074887e+00L},
};

template <typename T, vec::Accuracy A>
constexpr ErrorBound box_bound() {
  if constexpr (sizeof(T) == 2) {
    constexpr auto estimate = std::same_as<T, vecops::float16_t> ? 8 : 4;
    return {ErrorMetric::Ulps, A == vec::Accuracy::Strict ? 1.L :
                             A == vec::Accuracy::Fast ? 2.L : double(estimate)};
  } else if constexpr (A == vec::Accuracy::Strict) {
    return {ErrorMetric::Ulps, 32};
  } else {
    return {ErrorMetric::Relative, A == vec::Accuracy::Fast ? 0x1p-12L : 0x1p-7L, 1};
  }
}

template <typename T, vec::Accuracy A>
constexpr ErrorBound inverse_bound() {
  if constexpr (sizeof(T) == 2) {
    return {ErrorMetric::Ulps, A == vec::Accuracy::Strict ? 1.L :
                             A == vec::Accuracy::Fast ? 2.L : 4.L};
  } else if constexpr (A == vec::Accuracy::Estimate) {
    return {ErrorMetric::ScaledAbsolute, 0x1p-12L};
  } else if constexpr (A == vec::Accuracy::Strict) {
    return {ErrorMetric::Ulps, sizeof(T) == 4 ? 2.L : 4.L};
  } else {
    return {ErrorMetric::Ulps, sizeof(T) == 4 ? 8.L : 32.L};
  }
}

template <vec::Accuracy A, vec::FloatingTag ToTag, vec::IntegerTag FromTag>
void verify_transforms(ToTag to, FromTag from, bool exhaustive) {
  using T = vec::ElementOf<ToTag>;
  using U = vec::ElementOf<FromTag>;
  constexpr int width = std::numeric_limits<U>::digits;
  constexpr int digits = std::numeric_limits<T>::digits;
  constexpr int closed_bits = std::min(width, digits);
  constexpr int open_bits = std::min(width, digits - 1);
  const auto size = vec::size(to);
  std::vector<U> radial(size), angular(size);
  std::vector<T> closed(size), open(size), x(size), y(size);
  std::mt19937_64 prng(630624);
  const auto exhaustive_batches = exhaustive ? (65536 + size - 1) / size : 0;
  for (vecops::nint_t batch = 0; batch < 96 + exhaustive_batches; ++batch) {
    for (vecops::nint_t lane = 0; lane < size; ++lane) {
      if (batch >= 96) {
        const auto index = (batch - 96) * size + lane;
        radial[lane] = static_cast<U>((index >> 8) & 255);
        angular[lane] = static_cast<U>(index & 255);
      } else if (batch < 64) {
        radial[lane] = edge_word<U>(batch / 8 + lane);
        angular[lane] = edge_word<U>(batch % 8 + lane);
      } else {
        radial[lane] = static_cast<U>(prng());
        angular[lane] = static_cast<U>(prng());
      }
    }
    const auto a = vec::load(from, radial.data());
    const auto b = vec::load(from, angular.data());
    if constexpr (A == vec::Accuracy::Strict) {
      vec::store(to, closed.data(), vec::uniform_closed_open(to, from, a));
      vec::store(to, open.data(), vec::uniform_open(to, from, a));
    }
    vec::Vec<ToTag> first, second;
    vec::box_muller(to, from, a, b, first, second, vec::opt::math::accuracy<A>);
    vec::store(to, x.data(), first);
    vec::store(to, y.data(), second);
    for (vecops::nint_t lane = 0; lane < size; ++lane) {
      if constexpr (A == vec::Accuracy::Strict) {
        const auto k_closed = static_cast<double>(radial[lane] >> (width - closed_bits));
        const auto k_open = static_cast<double>(radial[lane] >> (width - open_bits));
        EXPECT_EQ(double(closed[lane]), std::ldexp(k_closed, -closed_bits));
        EXPECT_EQ(double(open[lane]), std::ldexp(k_open + 0.5, -open_bits));
        EXPECT_GT(double(open[lane]), 0.0);
        EXPECT_LT(double(open[lane]), 1.0);
      }
      const auto radius = std::sqrt(-2 * reference_log_probability(radial[lane]));
      const auto [cos, sin] = reference_phase(angular[lane]);
      SCOPED_TRACE(::testing::Message() << "tier=" << int(A) << " source=" << width
                   << " output_digits=" << digits << " radial=" << +radial[lane]
                   << " angular=" << +angular[lane]);
      vecops::test::expect_error(x[lane], radius * cos, box_bound<T, A>());
      vecops::test::expect_error(y[lane], radius * sin, box_bound<T, A>());
    }
  }
}

template <typename U, typename T>
void verify_pair() {
  constexpr int shift = sizeof(U) >= sizeof(T) ? 0 : sizeof(T) / sizeof(U) == 8 ? -3
      : sizeof(T) / sizeof(U) == 4 ? -2 : -1;
  using From = vec::ScalableTag<U, shift>;
  using To = vec::Rebind<T, From>;
  verify_transforms<vec::Accuracy::Strict>(To{}, From{}, sizeof(U) == 1);
  verify_transforms<vec::Accuracy::Fast>(To{}, From{}, sizeof(U) == 1);
  verify_transforms<vec::Accuracy::Estimate>(To{}, From{}, sizeof(U) == 1);
#if !defined(CPU_CAPABILITY_SVE) || defined(HAS_FIXED_SVE_BITS)
  verify_transforms<vec::Accuracy::Strict>(
      vec::FixedTag<T, 1>{}, vec::FixedTag<U, 1>{}, false);
#endif
}

template <typename U>
void verify_formats() {
  verify_pair<U, vecops::float16_t>();
  verify_pair<U, vecops::bfloat16_t>();
  verify_pair<U, float>();
  verify_pair<U, double>();
}

TEST(VecRandomTransformTest, ExactUniformAndBoxMuller) {
  verify_formats<std::uint8_t>();
  verify_formats<std::uint16_t>();
  verify_formats<std::uint32_t>();
  verify_formats<std::uint64_t>();
}

TEST(VecRandomTransformTest, WideningPreservesFixedAndScalableLaneOrder) {
  using T = vecops::bfloat16_t;
  using U = std::uint16_t;
  using Fixed = vec::FixedTag<T, 8>;
  using FourWords = vec::ScalableTag<T, 2>;
  using Work = vec::Rebind<float, FourWords>;
  static_assert(vec::scale_power_v<Work> == 3);
#if defined(CPU_CAPABILITY_SVE) && !defined(HAS_FIXED_SVE_BITS)
  static_assert(vec::requires_vla_split_v<Work>);
  static_assert(vec::requires_vla_split_v<vec::Rebind<float, Fixed>>);
#else
  static_assert(!vec::requires_vla_split_v<Work>);
  static_assert(!vec::requires_vla_split_v<vec::Rebind<float, Fixed>>);
#endif
  verify_transforms<vec::Accuracy::Strict>(Fixed{}, vec::Rebind<U, Fixed>{}, false);
  verify_transforms<vec::Accuracy::Strict>(FourWords{}, vec::Rebind<U, FourWords>{}, false);
}

template <typename U>
long double reference_quantile(U bits) {
  constexpr int width = std::numeric_limits<U>::digits;
  constexpr long double sqrt_two = 0x1.6a09e667f3bcc908b2fb1366ea95p+0L;
  const U complement = static_cast<U>(~bits);
  const U folded = std::min(bits, complement);
  const U center_numerator = static_cast<U>(~static_cast<U>(2 * folded));
  const auto center = std::ldexp(static_cast<long double>(center_numerator), -width - 1);
  const auto tail = std::ldexp(static_cast<long double>(folded) + 0.5L, -width);

  // Solve using the small quantity on each side of the grid. Subtracting from
  // 1 or 0.5 would discard distinct u64 inputs before the bisection begins.
  long double low = 0;
  long double high = 10;
  for (int i = 0; i < std::numeric_limits<long double>::digits + width + 4; ++i) {
    const auto middle = (low + high) * 0.5L;
    if (middle == low || middle == high) break;
    const auto t = middle / sqrt_two;
    const bool too_low = center < 0.25L
        ? 0.5L * std::erf(t) < center
        : 0.5L * std::erfc(t) > tail;
    if (too_low) low = middle;
    else high = middle;
  }
  const auto magnitude = (low + high) * 0.5L;
  return bits < complement ? -magnitude : magnitude;
}

template <typename U>
struct QuantileCases {
  std::vector<U> bits;
  std::vector<long double> reference;

  QuantileCases() {
    if constexpr (sizeof(U) <= 2) {
      for (unsigned i = 0; i <= std::numeric_limits<U>::max(); ++i)
        bits.push_back(static_cast<U>(i));
    } else {
      constexpr int width = std::numeric_limits<U>::digits;
      constexpr auto half = U{1} << (width - 1);
      constexpr auto maximum = std::numeric_limits<U>::max();
      for (int exponent = 0; exponent < width - 1; ++exponent) {
        const auto step = U{1} << exponent;
        for (const U base : {step, half - step, half + step, maximum - step}) {
          bits.insert(bits.end(), {U(base - 1), base, U(base + 1)});
        }
      }
      std::mt19937_64 random(984420);
      for (int i = 0; i < 2048; ++i) bits.push_back(static_cast<U>(random()));
      std::sort(bits.begin(), bits.end());
      bits.erase(std::unique(bits.begin(), bits.end()), bits.end());
    }
    reference.reserve(bits.size());
    for (const auto x : bits) reference.push_back(reference_quantile(x));
  }
};

template <typename U, typename T, vec::Accuracy A>
void verify_quantile(const QuantileCases<U>& cases) {
  constexpr int shift = sizeof(U) >= sizeof(T) ? 0 : sizeof(T) / sizeof(U) == 8 ? -3
      : sizeof(T) / sizeof(U) == 4 ? -2 : -1;
  using From = vec::ScalableTag<U, shift>;
  using To = vec::Rebind<T, From>;
  const auto lanes = static_cast<std::size_t>(vec::size(To{}));
  std::vector<U> input(lanes);
  std::vector<T> output(lanes);
  double previous = -std::numeric_limits<double>::infinity();
  for (std::size_t offset = 0; offset < cases.bits.size(); offset += lanes) {
    for (std::size_t i = 0; i < lanes; ++i)
      input[i] = cases.bits[std::min(offset + i, cases.bits.size() - 1)];
    const auto actual = vec::gaussian_inverse_cdf(
        To{}, From{}, vec::load(From{}, input.data()), vec::opt::math::accuracy<A>);
    vec::store(To{}, output.data(), actual);
    for (std::size_t i = 0; i < lanes && offset + i < cases.bits.size(); ++i) {
      SCOPED_TRACE(::testing::Message() << "tier=" << int(A) << " bits=" << +input[i]
                   << " output_digits=" << std::numeric_limits<T>::digits);
      vecops::test::expect_error(output[i], cases.reference[offset + i], inverse_bound<T, A>());
      if constexpr (sizeof(U) <= 2) {
        EXPECT_GE(double(output[i]), previous);
        previous = double(output[i]);
      }
    }
  }
}

template <typename U, typename T>
void verify_quantile_tiers(const QuantileCases<U>& cases) {
  verify_quantile<U, T, vec::Accuracy::Strict>(cases);
  verify_quantile<U, T, vec::Accuracy::Fast>(cases);
  verify_quantile<U, T, vec::Accuracy::Estimate>(cases);
}

template <typename U>
void verify_quantile_formats() {
  const QuantileCases<U> cases;
  verify_quantile_tiers<U, vecops::float16_t>(cases);
  verify_quantile_tiers<U, vecops::bfloat16_t>(cases);
  verify_quantile_tiers<U, float>(cases);
  verify_quantile_tiers<U, double>(cases);
}

template <typename T, vec::Accuracy A>
void verify_mpfr_midpoints() {
  constexpr vec::ScalableTag<std::uint64_t> from{};
  constexpr vec::Rebind<T, decltype(from)> to{};
  for (const auto& test : mpfr_u64_cases) {
    SCOPED_TRACE(::testing::Message() << "tier=" << int(A) << " radial=" << test.radial
                 << " angular=" << test.angular);
    const auto radial = vec::fill(from, test.radial);
    const auto angular = vec::fill(from, test.angular);
    vec::Vec<decltype(to)> x, y;
    constexpr auto tier = vec::opt::math::accuracy<A>;
    vec::box_muller(to, from, radial, angular, x, y, tier);
    const auto quantile = vec::gaussian_inverse_cdf(to, from, radial, tier);
    vecops::test::expect_error(vec::get(to, x, 0), test.x, box_bound<T, A>());
    vecops::test::expect_error(vec::get(to, y, 0), test.y, box_bound<T, A>());
    vecops::test::expect_error(vec::get(to, quantile, 0), test.quantile, inverse_bound<T, A>());
  }
}

template <typename T>
void verify_mpfr_tiers() {
  verify_mpfr_midpoints<T, vec::Accuracy::Strict>();
  verify_mpfr_midpoints<T, vec::Accuracy::Fast>();
  verify_mpfr_midpoints<T, vec::Accuracy::Estimate>();
}

TEST(VecRandomTransformTest, MpfrU64MidpointReferences) {
  verify_mpfr_tiers<vecops::float16_t>();
  verify_mpfr_tiers<vecops::bfloat16_t>();
  verify_mpfr_tiers<float>();
  verify_mpfr_tiers<double>();
}

TEST(VecRandomTransformTest, InverseCdfTiers) {
  verify_quantile_formats<std::uint8_t>();
  verify_quantile_formats<std::uint16_t>();
  verify_quantile_formats<std::uint32_t>();
  verify_quantile_formats<std::uint64_t>();
}

TEST(VecRandomTransformTest, ExactU64RoundToF32AtHalfwayValues) {
  using To = vec::ScalableTag<float>;
  using From = vec::Rebind<std::uint64_t, To>;
  const auto size = vec::size(To{});
  std::vector<std::uint64_t> input(size);
  std::vector<float> center(size), tail(size);
  for (int exponent = 25; exponent <= 63; ++exponent) {
    const auto midpoint = (std::uint64_t{1} << exponent) +
        (std::uint64_t{1} << (exponent - 24));
    for (int offset : {-3, -1, 1, 3}) {
      const auto odd = midpoint + offset;
      for (vecops::nint_t lane = 0; lane < size; ++lane) {
        const auto low = ((odd >> 1) + lane) & (~std::uint64_t{0} >> 1);
        input[lane] = lane % 2 ? ~low : low;
      }
      vec::Vec<To> c, q;
      vec::details::random::midpoint_terms(
          To{}, From{}, vec::load(From{}, input.data()), c, q);
      vec::store(To{}, center.data(), c);
      vec::store(To{}, tail.data(), q);
      for (vecops::nint_t lane = 0; lane < size; ++lane) {
        const auto folded = std::min(input[lane], ~input[lane]);
        const auto q_bits = 2 * folded + 1;
        const auto c_bits = ~std::uint64_t{0} - 2 * folded;
        EXPECT_EQ(tail[lane], std::ldexp(static_cast<float>(q_bits), -65));
        const auto magnitude = std::ldexp(static_cast<float>(c_bits), -65);
        EXPECT_EQ(center[lane], lane % 2 ? magnitude : -magnitude);
      }
    }
  }
}

} // namespace
