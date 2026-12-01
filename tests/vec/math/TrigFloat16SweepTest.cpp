// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT

#include "TrigCases.h"

namespace vec_test::trig_cases {

void run_trig_f16_exhaustive_test() {
  run_float16_exhaustive<vec::Accuracy::Fast>();
  run_float16_exhaustive<vec::Accuracy::Estimate>();
}

} // namespace vec_test::trig_cases
