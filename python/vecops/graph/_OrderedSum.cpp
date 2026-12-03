// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#define VECOPS_RECORDABLE_KERNEL 1
#include "vecops/Kernel.h"
#include "vecops/execution/KernelPlan.h"
#include "vecops/execution/VectorLength.h"
#include "vecops/ops/OrderedSum.h"
#include "vecops/ops/OrderedSumAbi.h"

#include <algorithm>
#include <stdexcept>

using namespace vecops;

void __kernel__(execution::KernelBuilder& builder, auto rows, auto output) {
  constexpr nint_t workers = std::min(static_cast<nint_t>(spec::Parallelism),
                                      static_cast<nint_t>(spec::SumWorkers));
  if (rows.size(1) != output.size(0))
    throw std::invalid_argument("ordered sum requires one output element per column");
  builder.grid<workers>("ordered_sum", nint_t{0}, output.size(0), meta::cint<2048>,
      execution::kernel_bind(execution::read(rows), execution::write(output)),
      [](auto, const auto& item, auto rows, auto output) VECOPS_INLINE_LAMBDA_NOEXCEPT {
        ops::ordered_sum_float32(output.data() + item.begin(), item.end() - item.begin(), rows.size(0),
            [&](size_t rank) { return rows.data() + rank * rows.stride(0) + item.begin(); });
      });
}

template<bool InitialPartial>
int32_t fold_lane(
    void* output, const void* const* rows, size_t ranks, size_t offset, size_t count,
    const VecopsTeamContextV1* team, VecopsError* error) {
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
  if (team->worker_id >= team->worker_count || (count && (!output || !rows || !ranks)))
    return fail(VECOPS_STATUS_INVALID_ARGUMENT);
  if (!count) return VECOPS_STATUS_OK;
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
  for (size_t rank = 0; rank < ranks; ++rank)
    if (!rows[rank]) return fail(VECOPS_STATUS_INVALID_ARGUMENT);
  const auto row = [=](size_t rank) { return static_cast<const float*>(rows[rank]) + offset; };
  auto* destination = static_cast<float*>(output);
  if constexpr (InitialPartial) ops::fold_float32_partials(destination, count, ranks, row);
  else ops::ordered_sum_float32(destination, count, ranks, row);
  return VECOPS_STATUS_OK;
}

extern "C" VECOPS_RUNTIME_EXPORT int32_t vecops_graph_ordered_sum_float32_lane_v1(
    void* output, const void* const* rows, size_t ranks, size_t offset, size_t count,
    const VecopsTeamContextV1* team, VecopsError* error) {
  return fold_lane<false>(output, rows, ranks, offset, count, team, error);
}

extern "C" VECOPS_RUNTIME_EXPORT int32_t vecops_graph_fold_float32_partials_lane_v1(
    void* output, const void* const* rows, size_t ranks, size_t offset, size_t count,
    const VecopsTeamContextV1* team, VecopsError* error) {
  return fold_lane<true>(output, rows, ranks, offset, count, team, error);
}
