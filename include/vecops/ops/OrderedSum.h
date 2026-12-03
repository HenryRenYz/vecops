// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once

#include "vecops/ops/ByteTransfer.h"

#include <algorithm>
#include <cstddef>

namespace vecops::ops {

// All peers partition the same contiguous wire payload. The last owner
// retains any tail that does not fill a cross-domain isolation block.
struct ReductionShards {
  size_t bytes;
  size_t alignment;
  size_t ranks;

  bool partitions() const noexcept { return ranks>1 && bytes/alignment>=ranks; }

  size_t boundary(size_t part) const noexcept {
    if(part==ranks)return bytes;
    const auto units=bytes/alignment;
    return ((units/ranks)*part+(units%ranks)*part/ranks)*alignment;
  }
};

/** Add rank partials in order, starting at positive zero. Each output
 * element is independent and each source row must be disjoint from output. */
template<class Row, class Initialize, class Finish>
inline void ordered_sum_float32(float* output, std::size_t count, std::size_t ranks,
                                Row row, Initialize initialize, Finish finish, std::size_t first_rank = 0) noexcept {
  constexpr std::size_t tile_elements = 2048;
  for (std::size_t first = 0; first < count;) {
    const auto size = std::min(tile_elements, count - first);
    auto* destination = output + first;
    initialize(first, destination, size * sizeof(float));
    for (std::size_t rank = first_rank; rank < ranks; ++rank) {
      const auto* source = row(rank) + first;
      for (std::size_t i = 0; i < size; ++i)
        destination[i] += source[i];
    }
    finish(first, destination, size * sizeof(float));
    first += size;
  }
}

template<class Row>
inline void ordered_sum_float32(float* output, std::size_t count, std::size_t ranks, Row row) noexcept {
  ordered_sum_float32(output, count, ranks, row,
      [](std::size_t, float* destination, std::size_t bytes) { fill_bytes(destination, 0, bytes); },
      [](std::size_t, const float*, std::size_t) {});
}

/** The cross-host fold begins at the already-reduced first host. */
template<class Row>
inline void fold_float32_partials(float* output, std::size_t count, std::size_t ranks, Row row) noexcept {
  ordered_sum_float32(output, count, ranks, row,
      [&](std::size_t first, float* destination, std::size_t bytes) {
        copy_bytes(destination, row(0) + first, bytes);
      }, [](std::size_t, const float*, std::size_t) {}, 1);
}

} // namespace vecops::ops
