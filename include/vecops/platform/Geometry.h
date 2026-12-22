// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#ifndef VECOPS_PLATFORM_GEOMETRY_H
#define VECOPS_PLATFORM_GEOMETRY_H

#include "vecops/runtime/KernelAbi.h"

namespace vecops::platform {
/** Capture the host's immutable cache and isolation decisions after rank binding. */
VecopsPlatformGeometry geometry();
/** Initialize a newly loaded module without repeating host probes.
 * Concurrent loads of the same module must agree on all layout decisions.
 */
int32_t bind_geometry(const VecopsPlatformGeometry* host) noexcept;
} // namespace vecops::platform
#endif
