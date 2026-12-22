// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#ifndef VECOPS_PLATFORM_ISOLATION_H
#define VECOPS_PLATFORM_ISOLATION_H

#include <cstddef>

namespace vecops::platform {

/** Byte geometry for separating independently accessed hot storage.
 * These values govern layout and stride, independent of SIMD access alignment.
 */
struct Isolation {
  bool operator==(const Isolation&) const = default;
  /** Detected data/unified cache line, with the platform cache fallback. */
  std::size_t line_bytes;
  /** Padding quantum when accessors and backing are known to be NUMA-local. */
  std::size_t intra_numa;
  /** Padding quantum for cross-domain or unknown access and backing placement. */
  std::size_t inter_numa;
};

/** Resolve once after binding. VECOPS_INTER_NUMA_BYTES can set the cross-NUMA
 * quantum to a power of two at least as large as the local isolation quantum.
 */
const Isolation& isolation();

} // namespace vecops::platform

#endif
