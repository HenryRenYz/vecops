// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#include "details/HostByteTransfer.h"

namespace vecops::memory::model::details {

struct HostByteTransferKernels {
  decltype(HostByteTransfer::kernel) copy, fill;
};

}

#if defined(VECOPS_HOST_TRANSFER_VARIANT)
#include "vecops/ops/ByteTransfer.h"

namespace vecops::memory::model::details::VECOPS_HOST_TRANSFER_VARIANT {
namespace {
void copy(const HostByteTransfer& transfer) noexcept {
  ops::copy_bytes(transfer.target, transfer.source, transfer.bytes);
}

void fill(const HostByteTransfer& transfer) noexcept {
  ops::fill_bytes(transfer.target, transfer.value, transfer.bytes);
}
}

const HostByteTransferKernels& kernels() noexcept {
  static constexpr HostByteTransferKernels table{copy, fill};
  return table;
}

} // namespace vecops::memory::model::details::VECOPS_HOST_TRANSFER_VARIANT

#else
#include "vecops/ops/details/ByteTransferIsa.h"

namespace vecops::memory::model::details {
namespace portable { const HostByteTransferKernels& kernels() noexcept; }
#if defined(VECOPS_HOST_TRANSFER_AVX2)
namespace avx2 { const HostByteTransferKernels& kernels() noexcept; }
#endif
#if defined(VECOPS_HOST_TRANSFER_AVX512)
namespace avx512 { const HostByteTransferKernels& kernels() noexcept; }
#endif
#if defined(VECOPS_HOST_TRANSFER_SVE)
namespace sve { const HostByteTransferKernels& kernels() noexcept; }
#endif

namespace {
const HostByteTransferKernels& host_kernels() noexcept {
  static const auto& selected = ops::byte_transfer_details::select_isa<HostByteTransferKernels>(
      portable::kernels,
#if defined(VECOPS_HOST_TRANSFER_AVX2)
      avx2::kernels,
#else
      nullptr,
#endif
#if defined(VECOPS_HOST_TRANSFER_AVX512)
      avx512::kernels,
#else
      nullptr,
#endif
#if defined(VECOPS_HOST_TRANSFER_SVE)
      sve::kernels
#else
      nullptr
#endif
  );
  return selected;
}
} // namespace

HostByteTransfer bind_host_copy(void* target, const void* source, std::size_t bytes) noexcept {
  return {host_kernels().copy, target, source, bytes, 0};
}

HostByteTransfer bind_host_fill(void* target, std::uint8_t value, std::size_t bytes) noexcept {
  return {host_kernels().fill, target, nullptr, bytes, value};
}

} // namespace vecops::memory::model::details
#endif
