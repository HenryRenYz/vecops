// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
/** @file _CacheTransfer.cpp @brief Recorded CPU transfer for disjoint byte rows. */
#define VECOPS_RECORDABLE_KERNEL 1
#include "vecops/Kernel.h"
#include "vecops/execution/KernelPlan.h"
#include "vecops/execution/VectorLength.h"
#include "vecops/ops/ByteLayout.h"
#include "vecops/ops/ByteTransfer.h"
#include "vecops/ops/ByteTransferAbi.h"
#include "vecops/platform/Isolation.h"
#include <algorithm>
#include <limits>
#include <stdexcept>

using namespace vecops;

void __kernel__(execution::KernelBuilder& builder, auto source, auto target, auto lanes, auto grain) {
  constexpr nint_t parallelism = static_cast<nint_t>(spec::Parallelism);
  const nint_t rows = source.size(0), width = source.size(1);
  if (rows > 1 && target.stride(0) < width)
    throw std::invalid_argument("byte transfer target rows overlap");
  if (width && rows > std::numeric_limits<nint_t>::max() / width)
    throw std::overflow_error("byte transfer range overflows");
  builder.indirect_grid<parallelism>(
    // Logical shards remain valid if the execution provider grants fewer
    // workers than planned. The grid visits all shards on the live team.
    "transfer", meta::cint<std::numeric_limits<nint_t>::max()>, lanes,
    execution::kernel_bind(execution::read(source), execution::write(target), grain),
    [](auto, const auto& item, auto source, auto target, nint_t grain) VECOPS_INLINE_LAMBDA_NOEXCEPT {
      const nint_t width = source.size(1), bytes = source.size(0) * width;
      if (!bytes)
        return;
      const auto base = reinterpret_cast<std::uintptr_t>(target.data());
      const auto alignment = platform::isolation().line_bytes;
      const nint_t workers = item.program_count(), stride = target.stride(0);
      const auto cut = [&](nint_t lane) -> nint_t {
        if (!lane)
          return 0;
        if (lane == workers)
          return bytes;
        if (grain > 0) {
          const nint_t tiles = 1 + (bytes - 1) / grain;
          const nint_t tile = (tiles / workers) * lane + std::min(lane, tiles % workers);
          return tile == tiles ? bytes : tile * grain;
        }
        // A variable physical grant balances the full payload, without
        // concurrent writes to the same destination cache line.
        const nint_t offset = (bytes / workers) * lane + std::min(lane, bytes % workers);
        const auto address = base + (offset / width) * stride + offset % width;
        const auto aligned = address - address % alignment;
        if (aligned <= base)
          return 0;
        const nint_t delta = aligned - base;
        return source.size(0) == 1 ? delta : (delta / stride) * width + std::min(delta % stride, width);
      };
      const nint_t end = cut(item.program_id() + 1);
      for (nint_t at = cut(item.program_id()); at < end;) {
        const nint_t row = at / width, column = at % width;
        const nint_t count = std::min(width - column, end - at);
        ops::copy_bytes(target.data() + row * target.stride(0) + column,
                        source.data() + row * source.stride(0) + column, count);
        at += count;
      }
    });
}

namespace {

template<class Range,class Valid,class Copy>
int32_t run_raw(const Range* ranges,size_t count,const VecopsTeamContextV1* team,
                VecopsError* error,Valid valid,Copy copy) {
  const auto fail = [error](VecopsStatusCode code) {
    if (error && error->struct_size >= sizeof(VecopsError)) {
      error->code = code;
      error->message_required = 1;
      if (error->message && error->message_capacity) error->message[0] = 0;
    }
    return static_cast<int32_t>(code);
  };
  if (!team || team->struct_size < sizeof(VecopsTeamContextV1))
    return fail(VECOPS_STATUS_ABI_MISMATCH);
  if (team->worker_id >= team->worker_count || (count && !ranges))
    return fail(VECOPS_STATUS_INVALID_ARGUMENT);
  if (!count) return VECOPS_STATUS_OK;

  // Raw ranges enter the same compiled translation unit as the strided grid,
  // bypassing its Tensor adapter. Enforce its compiled vector-state contract.
  constexpr execution::ArmVectorLengths expected{
#if defined(VECOPS_KERNEL_SVE_BYTES)
    VECOPS_KERNEL_SVE_BYTES,
#else
    0,
#endif
#if defined(VECOPS_KERNEL_SME_BYTES)
    VECOPS_KERNEL_SME_BYTES
#else
    0
#endif
  };
  if (!execution::current_thread_vector_lengths_match(expected))
    return fail(VECOPS_STATUS_NOT_APPLICABLE);

  for (size_t index=0; index<count; ++index)
    if (!valid(ranges[index])) return fail(VECOPS_STATUS_INVALID_ARGUMENT);
  for (size_t index=0; index<count; ++index) copy(ranges[index]);
  return VECOPS_STATUS_OK;
}

} // namespace

extern "C" VECOPS_RUNTIME_EXPORT int32_t vecops_graph_byte_copy_lane_v1(
    const VecopsByteCopyRangeV1* ranges,size_t count,const VecopsTeamContextV1* team,VecopsError* error) {
  return run_raw(ranges,count,team,error,
      [](const auto& range) {return !range.bytes || (range.destination && range.source);},
      [](const auto& range) {ops::copy_bytes(range.destination,range.source,range.bytes);});
}

extern "C" VECOPS_RUNTIME_EXPORT int32_t vecops_graph_byte_layout_copy_lane_v1(
    const VecopsByteLayoutCopyV1* ranges,size_t count,const VecopsTeamContextV1* team,VecopsError* error) {
  return run_raw(ranges,count,team,error,
      [](const auto& range) {
        return range.rank && range.element_bytes && range.begin<range.end &&
            range.destination && range.source && range.sizes &&
            range.destination_strides && range.source_strides;
      },
      [](const auto& range) {
        ops::copy_byte_layout(range,[](void* output,const void* input,size_t bytes) {
          ops::copy_bytes(output,input,bytes);
        });
      });
}
