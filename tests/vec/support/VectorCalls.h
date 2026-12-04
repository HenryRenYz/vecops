// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once

#include <utility>

#include "vecops/CoreDefs.h"

namespace vec_test {

// The widest test shapes expand several always-inline kernels at -O0.
// Give each operation its own stack frame so the fixture can reuse it.
template <typename Op, typename... Args>
VECOPS_NOINLINE decltype(auto) invoke_vector(Op op, Args&&... args) {
  return op(std::forward<Args>(args)...);
}

} // namespace vec_test
