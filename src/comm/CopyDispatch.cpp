// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#include "vecops/comm/Copy.h"
#include "vecops/ops/details/ByteTransferIsa.h"

namespace vecops::comm::detail {
namespace portable { const CopyBackend& backend() noexcept; }
#if defined(VECOPS_COMM_COPY_AVX512)
namespace avx512 { const CopyBackend& backend() noexcept; }
#endif
#if defined(VECOPS_COMM_COPY_AVX2)
namespace avx2 { const CopyBackend& backend() noexcept; }
#endif
#if defined(VECOPS_COMM_COPY_SVE)
namespace sve { const CopyBackend& backend() noexcept; }
#endif

const CopyBackend& copy_backend() noexcept {
  static const auto& selected = ops::byte_transfer_details::select_isa<CopyBackend>(
      portable::backend,
#if defined(VECOPS_COMM_COPY_AVX2)
      avx2::backend,
#else
      nullptr,
#endif
#if defined(VECOPS_COMM_COPY_AVX512)
      avx512::backend,
#else
      nullptr,
#endif
#if defined(VECOPS_COMM_COPY_SVE)
      sve::backend
#else
      nullptr
#endif
  );
  return selected;
}
}
