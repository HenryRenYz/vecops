// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
// Run the independently compiled floating-point source cases.
#include "FloatIntegerSaturatingCases.h"

int main() {
  using namespace vec_test::float_integer_saturation;
  return verify_source<float>() && verify_float64_source() ? 0 : 1;
}
