// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#ifndef VECOPS_OPS_DETAILS_BYTE_TRANSFER_ISA_H
#define VECOPS_OPS_DETAILS_BYTE_TRANSFER_ISA_H

#if defined(__linux__) && defined(__aarch64__)
#include <asm/hwcap.h>
#include <sys/auxv.h>
#endif

namespace vecops::ops::byte_transfer_details {

// Discover once during provider selection. A missing factory means that
// variant was not built into this library.
template<class Kernels>
const Kernels& select_isa(const Kernels& (*portable)() noexcept,
                         const Kernels& (*avx2)() noexcept,
                         const Kernels& (*avx512)() noexcept,
                         const Kernels& (*sve)() noexcept) noexcept {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
  if (avx512 && __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
      __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512dq") &&
      __builtin_cpu_supports("avx512cd"))
    return avx512();
  if (avx2 && __builtin_cpu_supports("avx2")) return avx2();
#else
  (void)avx2;
  (void)avx512;
#endif
#if defined(__linux__) && defined(__aarch64__)
  if (sve && (getauxval(AT_HWCAP) & HWCAP_SVE)) return sve();
#else
  (void)sve;
#endif
  return portable();
}

} // namespace vecops::ops::byte_transfer_details
#endif
