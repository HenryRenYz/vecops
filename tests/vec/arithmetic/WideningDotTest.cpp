// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <type_traits>
#include <typeinfo>

#include "vecops/vec/Memory.h"
#include "vecops/vec/WideningDot.h"
#include "vec/support/Shapes.h"

namespace vec_test::widening_dot_cases {
namespace vec = vecops::vec;

template <typename To, typename Left, typename Right>
void run_widening_dot_case();

} // namespace vec_test::widening_dot_cases

using namespace vec_test::widening_dot_cases;

TEST(WideningDotTest, EveryLegalElementCombination) {
#define VEC_DOT_CASE(To, Left, Right) run_widening_dot_case<vecops::To, vecops::Left, vecops::Right>();
#include "WideningDotTypes.def"
#undef VEC_DOT_CASE
}

// Focused regression for the existing i8 -> i16 widening-dot cases (signed
// and unsigned results). The sign-extended operands reach 0xff80/0xffff bit
// patterns whose modular products exceed INT_MAX, so both the arithmetic path
// and the reference oracle must widen before multiplying.
TEST(WideningDotTest, NarrowI8ToI16ExtremaAreModular) {
  run_widening_dot_case<vecops::int16_t, vecops::int8_t, vecops::int8_t>();
  run_widening_dot_case<vecops::uint16_t, vecops::int8_t, vecops::int8_t>();
}
