// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once

#include "ConversionMemoryTypeShapeMatrixCases.h"

namespace vec_test::conversion_memory_type_shape_matrix_cases {

template <typename From, typename To>
void run_scalable_load_conversion_test() {
  case_details::verify_scalable_pair<ConversionMemoryOperation::Load, From, To>();
}

} // namespace vec_test::conversion_memory_type_shape_matrix_cases
