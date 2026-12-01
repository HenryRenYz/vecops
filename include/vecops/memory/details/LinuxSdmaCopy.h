// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once
#include <chrono>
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
