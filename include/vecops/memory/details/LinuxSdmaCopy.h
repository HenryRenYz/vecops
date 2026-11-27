// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once
#include <chrono>
#include <cstdint>
#include <memory>
#include <span>
#include <string>

namespace vecops::memory::model::details {
struct DmaSpan {
  void* destination;
  const void* source;
  std::uint32_t bytes;
};
enum class DmaResult { completed, unavailable, unsafe };
/** Optional Linux SDMA channel. One caller at a time, one batch in flight.
 * An unavailable result certifies that CPU may write the same destination.
 * An unsafe result requires terminating the process before releasing operands.
 */
class SdmaCopy {
public:
  virtual ~SdmaCopy() = default;
  virtual int device() const noexcept = 0;
  virtual void start(std::span<const DmaSpan>, std::chrono::steady_clock::time_point) = 0;
  virtual DmaResult finish() noexcept = 0;
};
std::unique_ptr<SdmaCopy> open_local_sdma(int rank, int progress_cpu,
                                          std::span<const std::string> allowed_devices = {});
}
