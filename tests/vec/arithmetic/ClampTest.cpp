// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

#include "vecops/vec/Arithmetic.h"
#include "vecops/vec/Memory.h"
#include "vec/support/Shapes.h"

namespace vec_test::clamp_cases {
namespace vec = vecops::vec;

template <typename T>
void run_clamp_case();

} // namespace vec_test::clamp_cases

using namespace vec_test::clamp_cases;

TEST(ClampTest, EveryElementTypeAndScalableShape) {
  vec_test::for_each_element_type([]<typename T>() { run_clamp_case<T>(); });
}
