// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <span>
#include <utility>
#include <vector>

namespace vecops::comm::torch_bridge {

enum class LayoutInjectivity { disjoint, unproven, invalid };

/** Prove that distinct coordinates select distinct element offsets.
 *
 * The proof uses only shape and nonnegative element strides. Callers still
 * check byte spans and any overlap between distinct storage operands.
 */
inline LayoutInjectivity prove_layout_injectivity(std::span<const std::int64_t> sizes,
                                                  std::span<const std::int64_t> strides) {
  if (sizes.size() != strides.size()) return LayoutInjectivity::invalid;
  bool empty = false;
  for (std::size_t axis = 0; axis < sizes.size(); ++axis) {
    if (!std::in_range<std::size_t>(sizes[axis]) || !std::in_range<std::size_t>(strides[axis]))
      return LayoutInjectivity::invalid;
    empty |= sizes[axis] == 0;
  }
  if (empty) return LayoutInjectivity::disjoint;

  std::vector<std::pair<std::size_t, std::size_t>> axes;
  for (std::size_t axis = 0; axis < sizes.size(); ++axis) {
    if (sizes[axis] <= 1) continue;
    if (!strides[axis]) return LayoutInjectivity::invalid;
    axes.emplace_back(strides[axis], sizes[axis]);
  }
  std::sort(axes.begin(), axes.end());

  constexpr auto maximum_offset = std::numeric_limits<std::size_t>::max() - 1;
  std::size_t prefix_max = 0;
  std::size_t prefix_gcd = 0;
  bool proven = true;
  for (const auto& [stride, extent] : axes) {
    if (stride > (maximum_offset - prefix_max) / (extent - 1))
      return LayoutInjectivity::invalid;
    if (proven && stride <= prefix_max) {
      // A collision between two layers requires their stride difference to
      // be a multiple of the prefix gcd and at most the prefix's offset span.
      const auto first_possible_layer = prefix_gcd / std::gcd(prefix_gcd, stride);
      proven = first_possible_layer >= extent || first_possible_layer > prefix_max / stride;
    }
    prefix_max += (extent - 1) * stride;
    prefix_gcd = std::gcd(prefix_gcd, stride);
  }
  return proven ? LayoutInjectivity::disjoint : LayoutInjectivity::unproven;
}

} // namespace vecops::comm::torch_bridge
