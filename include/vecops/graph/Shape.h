// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <numeric>
#include <vector>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace vecops::graph {

/// Inclusive, aligned logical extents. Alignment does not constrain byte addresses.
struct AxisGuard {
  std::int64_t axis, minimum, maximum, alignment, source, source_axis;

  constexpr bool valid() const noexcept {
    return minimum <= maximum && maximum >= 0 && alignment > 0 &&
           (alignment & (alignment - 1)) == 0;
  }
  constexpr bool accepts(std::int64_t value, std::int64_t shared) const noexcept {
    return valid() && value >= 0 && value >= minimum && value <= maximum &&
           value % alignment == 0 && value == shared;
  }
};

/// A permutation is fixed at bind time. Ties place the unit (or empty)
/// dimensions last, preserving declaration order among indistinguishable axes.
using AxisOrder = std::vector<std::size_t>;

template<class Sizes, class Strides>
AxisOrder dense_order(const Sizes& sizes, const Strides& strides) {
  AxisOrder order(sizes.size());
  std::iota(order.begin(), order.end(), std::size_t{0});
  if (sizes.size() != strides.size()) return {};
  std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) {
    return strides[a] == strides[b] ? sizes[a] > 1 && sizes[b] <= 1 : strides[a] > strides[b];
  });
  return order;
}

/// Check all strides, including those that do not affect the storage span.
template<class Sizes, class Strides>
bool dense_layout(const Sizes& sizes, const Strides& strides, const AxisOrder& order) noexcept {
  if (sizes.size() != strides.size() || sizes.size() != order.size()) return false;
  std::int64_t stride = 1;
  for (auto it = order.rbegin(); it != order.rend(); ++it) {
    if (*it >= sizes.size()) return false;
    const auto n = sizes[*it];
    if (n < 0 || strides[*it] != stride) return false;
    if (n > 1) {
      if (n > std::numeric_limits<std::int64_t>::max() / stride) return false;
      stride *= n;
    }
  }
  return true;
}
} // namespace vecops::graph
