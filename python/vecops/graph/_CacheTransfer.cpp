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
#include <algorithm>
#include <stdexcept>

using namespace vecops;

void __kernel__(execution::KernelBuilder& builder, auto source, auto target) {
  constexpr nint_t workers = std::min(static_cast<nint_t>(spec::Parallelism),
                                      static_cast<nint_t>(spec::TransferWorkers));
  const nint_t rows = source.size(0);
  const nint_t width = source.size(1);
  if (rows > 1 && target.stride(0) < width)
    throw std::invalid_argument("byte transfer target rows overlap");
  const nint_t bytes = rows * width;
  builder.grid<workers>("transfer", nint_t{0}, bytes, meta::cint<65536>,
    execution::kernel_bind(execution::read(source), execution::write(target)),
    [](auto, const auto& item, auto source, auto target) VECOPS_INLINE_LAMBDA_NOEXCEPT {
      const nint_t width = source.size(1);
      for (nint_t at = item.begin(); at < item.end();) {
        const nint_t row = at / width;
        const nint_t column = at % width;
        const nint_t count = std::min(width - column, item.end() - at);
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
