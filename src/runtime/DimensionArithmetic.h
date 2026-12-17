// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once

#include "vecops/runtime/KernelAbi.h"
#include "vecops/runtime/Status.h"
#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>

namespace vecops::runtime::detail {

inline bool is_dimension_binary(std::uint32_t op) {
  return VECOPS_DIM_OP_ADD <= op && op <= VECOPS_DIM_OP_CEIL_DIV;
}

/** Signed, checked shape arithmetic. Division and remainder use Python semantics. */
inline Result<std::int64_t> dimension_binary(std::uint32_t op, std::int64_t a, std::int64_t b,
                                             std::string_view location) {
  constexpr auto min = std::numeric_limits<std::int64_t>::min();
  constexpr auto max = std::numeric_limits<std::int64_t>::max();
  auto error = [&](const char* message) { return Status(StatusCode::InvalidArgument, std::string(location) + message); };
  switch (op) {
  case VECOPS_DIM_OP_ADD:
    if ((b > 0 && a > max - b) || (b < 0 && a < min - b))
      return error(" overflows int64");
    return a + b;
  case VECOPS_DIM_OP_SUB:
    if ((b > 0 && a < min + b) || (b < 0 && a > max + b))
      return error(" overflows int64");
    return a - b;
  case VECOPS_DIM_OP_MUL:
    if ((a > 0 && ((b > 0 && a > max / b) || (b < 0 && b < min / a))) ||
        (a < 0 && ((b > 0 && a < min / b) || (b < 0 && a < max / b))))
      return error(" overflows int64");
    return a * b;
  case VECOPS_DIM_OP_MOD:
    if (!b) return error(" takes modulo zero");
    if (b == -1) return std::int64_t{0};
    if (const auto rem = a % b; rem && ((rem < 0) != (b < 0)))
      return rem + b;
    return a % b;
  case VECOPS_DIM_OP_FLOOR_DIV:
  case VECOPS_DIM_OP_CEIL_DIV: {
    if (!b) return error(" divides by zero");
    if (a == min && b == -1) return error(" overflows int64");
    const auto q = a / b;
    const auto rem = a % b;
    const bool opposite_signs = (a < 0) != (b < 0);
    return op == VECOPS_DIM_OP_FLOOR_DIV ? q - (rem != 0 && opposite_signs)
                                        : q + (rem != 0 && !opposite_signs);
  }
  case VECOPS_DIM_OP_MIN: return std::min(a, b);
  case VECOPS_DIM_OP_MAX: return std::max(a, b);
  default: return error(" has an invalid dimension operation");
  }
}

} // namespace vecops::runtime::detail
