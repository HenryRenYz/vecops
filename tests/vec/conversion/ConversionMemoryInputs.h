// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once

#include <type_traits>
#include "vecops/CoreTypes.h"

namespace vec_test::conversion_memory {

template <typename From, typename To>
From memory_conversion_input(vecops::nint_t lane) {
  if constexpr (std::same_as<From, vecops::bfloat16_t> ||
                std::same_as<From, vecops::float16_t>) {
    const float value = std::unsigned_integral<To>
        ? static_cast<float>(lane % 5) * 1.25F
        : static_cast<float>((lane % 5) - 2) * 1.25F;
    return From(value);
  } else if constexpr (std::floating_point<From>) {
    const From value = static_cast<From>(lane % 5) * static_cast<From>(1.25);
    if constexpr (std::unsigned_integral<To>) return value;
    else return value - static_cast<From>(2.5);
  } else if constexpr (std::signed_integral<From>) {
    return static_cast<From>((lane % 9) - 4);
  } else {
    return static_cast<From>(lane % 9);
  }
}

} // namespace vec_test::conversion_memory
