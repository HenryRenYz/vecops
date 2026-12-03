// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>

namespace vecops::memory::model::details {

// Constructed after the memory plan has certified endpoints and byte ranges.
// The engine completes this CPU kernel synchronously before publishing the
// command's completion. Devices retain their separate asynchronous contract.
struct HostByteTransfer {
  void (*kernel)(const HostByteTransfer&) noexcept;
  void* target;
  const void* source;
  std::size_t bytes;
  std::uint8_t value;

  void execute() const noexcept { kernel(*this); }
};

HostByteTransfer bind_host_copy(void* target, const void* source, std::size_t bytes) noexcept;
HostByteTransfer bind_host_fill(void* target, std::uint8_t value, std::size_t bytes) noexcept;

} // namespace vecops::memory::model::details
