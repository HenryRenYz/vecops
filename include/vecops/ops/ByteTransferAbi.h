// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#ifndef VECOPS_OPS_BYTE_TRANSFER_ABI_H
#define VECOPS_OPS_BYTE_TRANSFER_ABI_H

#include "vecops/runtime/CallAbi.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct VecopsByteCopyRangeV1 {
  void* destination;
  const void* source;
  size_t bytes;
} VecopsByteCopyRangeV1;

/**
 * Run this worker's already partitioned byte ranges in order. Preparation
 * certifies lifetimes, source/destination independence and exclusive writes
 * before the team starts. The artifact borrows all values synchronously.
 * This callback never submits work, waits for peers or enters a nested team.
 */
typedef int32_t (*VecopsByteCopyLaneFnV1)(const VecopsByteCopyRangeV1*, size_t,
                                        const VecopsTeamContextV1*, VecopsError*);

VECOPS_RUNTIME_EXPORT int32_t vecops_graph_byte_copy_lane_v1(const VecopsByteCopyRangeV1*, size_t,
                                                             const VecopsTeamContextV1*, VecopsError*);

/** One worker's interval of logical row-major elements in two strided views. */
typedef struct VecopsByteLayoutCopyV1 {
  void* destination;
  const void* source;
  const int64_t* sizes;
  const int64_t* destination_strides;
  const int64_t* source_strides;
  size_t rank;
  size_t element_bytes;
  size_t begin;
  size_t end;
} VecopsByteLayoutCopyV1;

typedef int32_t (*VecopsByteLayoutCopyLaneFnV1)(const VecopsByteLayoutCopyV1*, size_t,
                                              const VecopsTeamContextV1*, VecopsError*);

VECOPS_RUNTIME_EXPORT int32_t vecops_graph_byte_layout_copy_lane_v1(
    const VecopsByteLayoutCopyV1*, size_t, const VecopsTeamContextV1*, VecopsError*);

#ifdef __cplusplus
}
#endif
#endif
