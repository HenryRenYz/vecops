// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT

#ifndef VECOPS_BITCAST_H
#define VECOPS_BITCAST_H

#include <bit>
#include <type_traits>

#include "vecops/CoreDefs.h"

namespace vecops {

/** Reinterpret the representation of a same-size trivially copyable value. */
template <typename TOut, typename TIn>
  requires (sizeof(TOut) == sizeof(TIn) && std::is_trivially_copyable_v<TOut>
            && std::is_trivially_copyable_v<TIn>)
VECOPS_INLINE constexpr TOut bitcast(TIn v) {
#if __has_builtin(__builtin_bit_cast)
  // Keep this a register operation even with toolchains that leave the
  // standard-library template as an out-of-line call in a large kernel.
  return __builtin_bit_cast(TOut, v);
#elif defined(__cpp_lib_bit_cast)
  return std::bit_cast<TOut>(v);
#else
#error "VecOps requires std::bit_cast or __builtin_bit_cast for constant evaluation"
#endif
}

} // namespace vecops

#endif //VECOPS_BITCAST_H
