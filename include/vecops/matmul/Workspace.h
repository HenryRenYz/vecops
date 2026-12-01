// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#ifndef VECOPS_MATMUL_WORKSPACE_H
#define VECOPS_MATMUL_WORKSPACE_H
/** @file Workspace.h @brief Logical allocation sites shared by Matmul planning and execution. */
#include "vecops/CoreTypes.h"

namespace vecops::matmul {
/** Alignment of packed panels and microkernel scratch in the shared workspace
 * format. Planner slack and bump allocations must use the same value.
 */
inline constexpr nint_t packed_workspace_align = 64;
struct WorkspacePart {
  enum : unsigned { Backend, PackA, PackB, Auxiliary, Count };
};
} // namespace vecops::matmul
#endif
