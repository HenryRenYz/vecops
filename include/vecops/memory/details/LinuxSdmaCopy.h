// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>

namespace vecops::memory::model::details {
struct DmaSpan {
  void* destination;
  const void* source;
  std::uint32_t bytes;
};
enum class DmaResult { completed, unavailable, unsafe };
/** A partial receipt never proves quiescence. Even a failed submit can
 * enqueue work. Only a full, completed receipt allows a CPU rewrite.
 * A completed query takes precedence over an expired polling deadline.
 */
enum class DmaQuery { pending, completed, failed };
constexpr std::optional<DmaResult> dma_receipt_result(
    std::size_t expected, std::size_t received, bool submit_failed,
    DmaQuery query, bool expired) noexcept {
  if (!expected || received != expected || query == DmaQuery::failed) return DmaResult::unsafe;
  if (query == DmaQuery::completed)
    return submit_failed ? DmaResult::unavailable : DmaResult::completed;
  if (expired) return DmaResult::unsafe;
  return std::nullopt;
}

/** Optional Linux SDMA channel. The owner submits and queries one receipt at
 * a time, keeping operands alive until the receipt completes.
 * An unavailable result certifies that CPU may write the same destination.
 * An unsafe result requires terminating the process before releasing operands.
 */
class SdmaCopy {
public:
  virtual ~SdmaCopy() = default;
  virtual int device() const noexcept = 0;
  virtual bool local_controller() const noexcept = 0;
  virtual void submit(std::span<const DmaSpan>, std::chrono::steady_clock::time_point) noexcept = 0;
  virtual std::optional<DmaResult> query() noexcept = 0;
};
std::unique_ptr<SdmaCopy> open_local_sdma(int rank, std::span<const std::string> allowed_devices = {});
}
