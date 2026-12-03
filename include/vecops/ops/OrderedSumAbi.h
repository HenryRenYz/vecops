// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#ifndef VECOPS_OPS_ORDERED_SUM_ABI_H
#define VECOPS_OPS_ORDERED_SUM_ABI_H

#include "vecops/runtime/CallAbi.h"

#ifdef __cplusplus
extern "C" {
#endif

/** Sum one disjoint output lane from immutable FP32 rank rows in order.
 * The owner holds every source and output lease until the whole grid joins. */
typedef int32_t (*VecopsOrderedSumFloat32LaneFnV1)(
    void* output, const void* const* rows, size_t ranks, size_t offset, size_t count,
    const VecopsTeamContextV1* team, VecopsError* error);

#ifdef __cplusplus
}
#endif
#endif
