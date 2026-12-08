// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#define VECOPS_RECORDABLE_KERNEL 1
#include "vecops/Kernel.h"
#include "vecops/execution/KernelPlan.h"
#include "vecops/ops/ByteLayout.h"
#include "vecops/ops/ByteTransfer.h"

#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>
#include <utility>

using namespace vecops;

void __kernel__(execution::KernelBuilder& builder, auto source, auto target, auto lanes, auto grain) {
  constexpr int rank = decltype(source)::Ndim;
  constexpr nint_t element_bytes = sizeof(typename decltype(source)::ElementType);
  constexpr nint_t parallelism = static_cast<nint_t>(spec::Parallelism);
  static_assert(rank == decltype(target)::Ndim);
  nint_t elements = 1;
  std::array<std::pair<nint_t,nint_t>, rank> target_axes;
  size_t used_axes = 0;
  for (int axis = 0; axis < rank; ++axis) {
    const nint_t size = source.size(axis);
    if (size != target.size(axis))
      throw std::invalid_argument("affine copy shape mismatch");
    if (size && elements > std::numeric_limits<nint_t>::max() / size)
      throw std::overflow_error("affine copy element count overflow");
    elements *= size;
    if (size > 1) target_axes[used_axes++] = {target.stride(axis), size};
  }
  if (!elements) return;

  // Certify the actual target metadata before any worker writes to it.
  std::sort(target_axes.begin(), target_axes.begin() + used_axes);
  nint_t extent = 1;
  for (size_t axis = 0; axis < used_axes; ++axis) {
    const auto [stride, size] = target_axes[axis];
    if (stride < extent)
      throw std::invalid_argument("affine copy target layout overlaps");
    if (stride > (std::numeric_limits<nint_t>::max() - extent) / (size - 1))
      throw std::overflow_error("affine copy target extent overflows");
    extent += (size - 1) * stride;
  }

  builder.indirect_grid<parallelism>(
    "affine transfer", meta::cint<std::numeric_limits<nint_t>::max()>, lanes,
    execution::kernel_bind(execution::read(source), execution::write(target), elements, grain),
    [](auto, const auto& item, auto source, auto target, nint_t elements, nint_t grain) VECOPS_INLINE_LAMBDA_NOEXCEPT {
      std::array<int64_t, rank> sizes, source_strides, target_strides;
      for (int axis = 0; axis < rank; ++axis) {
        sizes[axis] = source.size(axis);
        source_strides[axis] = source.stride(axis);
        target_strides[axis] = target.stride(axis);
      }
      const nint_t tile_elements = std::max<nint_t>(1, grain / element_bytes);
      const nint_t tiles = 1 + (elements - 1) / tile_elements;
      const nint_t workers = item.program_count();
      const auto cut = [&](nint_t lane) {
        const nint_t tile = (tiles / workers) * lane + std::min(lane, tiles % workers);
        return tile == tiles ? elements : tile * tile_elements;
      };
      ops::copy_byte_layout({target.data(), source.data(), sizes.data(), target_strides.data(),
                            source_strides.data(), rank, element_bytes,
                            static_cast<size_t>(cut(item.program_id())),
                            static_cast<size_t>(cut(item.program_id() + 1))}, ops::copy_bytes);
    });
}
