// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once
/** @file Copy.h
 * Prevalidated disjoint interleaved rows. Sources are compact snapshots; the
 * destination stores source p's run at row*row_stride+p*run. Callers retain
 * all pointers until the synchronous team returns. No allocation or ISA
 * discovery occurs in worker callbacks. This is byte transport, not memmove.
 */
#include <cstddef>
#include <cstdint>
#include <memory>
#include "vecops/ops/ByteTransferAbi.h"
struct VecopsThreadPoolV1;
namespace vecops::comm { struct Layout; struct Options; }
namespace vecops::comm::detail {
struct CopyRows {
  const void* const* sources;
  void* destination;
  std::size_t peers, rows, run, row_stride;
};
/** Every payload path uses vec, including contiguous/strided snapshots and
 * replicas. The ISA implementation is selected once, outside worker callbacks.
 * Ranges must be disjoint. Zero byte/row counts do not dereference pointers.
 */
struct CopyBackend {
  void (*bytes)(void*, const void*, std::size_t) noexcept;
  void (*layout)(const VecopsByteLayoutCopyV1&) noexcept;
  void (*strided)(void*, const void*, const std::size_t*, std::size_t,
                  std::size_t, std::size_t, bool) noexcept;
  void (*rows)(void*, std::uint32_t, std::uint32_t) noexcept;
  void (*fill)(void*, std::uint8_t, std::size_t) noexcept;
};
const CopyBackend& copy_backend() noexcept;

// One physical operand and its compact wire representation. The caller owns
// both ranges and holds any transport lease until the synchronous copy returns.
class CpuAffineCopy;
std::shared_ptr<const CpuAffineCopy> prepare_cpu_affine_copy(const Layout&,const Options&,bool pack);
std::size_t cpu_affine_copy_bytes(const CpuAffineCopy&) noexcept;
void run_cpu_affine_copy(const CpuAffineCopy&,void* destination,const void* source,
                         const VecopsThreadPoolV1*,std::uint32_t max_lanes,const char* trace_site);
}
