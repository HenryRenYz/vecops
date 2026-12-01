// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT

// Generates the u64 midpoint reference rows in tests/vec/random.
// Build with a C++20 compiler and link libmpfr and libgmp.
#include <algorithm>
#include <cinttypes>
#include <cstdint>
#include <cstdio>

#define MPFR_USE_INTMAX_T
#include <mpfr.h>

namespace {

constexpr mpfr_rnd_t round_nearest = MPFR_RNDN;

void midpoint(mpfr_t out, std::uint64_t bits) {
  mpfr_set_uj(out, bits, round_nearest);
  mpfr_mul_2ui(out, out, 1, round_nearest);
  mpfr_add_ui(out, out, 1, round_nearest);
  mpfr_div_2ui(out, out, 65, round_nearest);
}

void write_box_pair(mpfr_t x, mpfr_t y, std::uint64_t radial, std::uint64_t angular) {
  mpfr_t probability, radius, angle;
  mpfr_inits2(320, probability, radius, angle, nullptr);
  midpoint(probability, radial);
  mpfr_log(radius, probability, round_nearest);
  mpfr_mul_si(radius, radius, -2, round_nearest);
  mpfr_sqrt(radius, radius, round_nearest);
  mpfr_const_pi(angle, round_nearest);
  midpoint(probability, angular);
  mpfr_mul(angle, angle, probability, round_nearest);
  mpfr_mul_2ui(angle, angle, 1, round_nearest);
  mpfr_sin_cos(y, x, angle, round_nearest);
  mpfr_mul(x, x, radius, round_nearest);
  mpfr_mul(y, y, radius, round_nearest);
  mpfr_clears(probability, radius, angle, nullptr);
}

void quantile(mpfr_t out, std::uint64_t bits) {
  mpfr_t tail, low, high, middle, error, sqrt_two;
  mpfr_inits2(320, tail, low, high, middle, error, sqrt_two, nullptr);
  mpfr_sqrt_ui(sqrt_two, 2, round_nearest);
  midpoint(tail, std::min(bits, ~bits));
  mpfr_set_ui(low, 0, round_nearest);
  mpfr_set_ui(high, 10, round_nearest);
  for (int i = 0; i < 300; ++i) {
    mpfr_add(middle, low, high, round_nearest);
    mpfr_div_2ui(middle, middle, 1, round_nearest);
    mpfr_div(error, middle, sqrt_two, round_nearest);
    mpfr_erfc(error, error, round_nearest);
    mpfr_div_2ui(error, error, 1, round_nearest);
    mpfr_set(mpfr_cmp(error, tail) > 0 ? low : high, middle, round_nearest);
  }
  mpfr_set(out, middle, round_nearest);
  if (bits < ~bits) mpfr_neg(out, out, round_nearest);
  mpfr_clears(tail, low, high, middle, error, sqrt_two, nullptr);
}

} // namespace

int main() {
  constexpr std::uint64_t half = std::uint64_t{1} << 63;
  constexpr std::uint64_t quarter = half >> 1;
  constexpr std::uint64_t eighth = quarter >> 1;
  constexpr std::uint64_t max = ~std::uint64_t{0};
  constexpr std::uint64_t inputs[][2]{
      {0, 0}, {1, max}, {max, eighth - 1}, {max - 1, quarter - 1},
      {half - 1, quarter}, {half, half}, {half + 1, quarter + half},
      {half - 2, max}, {eighth, 3 * quarter - 1}, {quarter, 3 * quarter},
      {3 * quarter, eighth}, {0x07ffffffffffffff, 0x1000000100000000}};
  mpfr_t x, y, z;
  mpfr_inits2(320, x, y, z, nullptr);
  for (const auto& pair : inputs) {
    write_box_pair(x, y, pair[0], pair[1]);
    quantile(z, pair[0]);
    std::printf("    {0x%016" PRIx64 "ULL, 0x%016" PRIx64 "ULL,\n", pair[0], pair[1]);
    mpfr_printf("     %.36RNeL, %.36RNeL,\n     %.36RNeL},\n", x, y, z);
  }
  mpfr_clears(x, y, z, nullptr);
}
