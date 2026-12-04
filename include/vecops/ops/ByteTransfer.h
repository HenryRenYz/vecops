// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#ifndef VECOPS_OPS_BYTE_TRANSFER_H
#define VECOPS_OPS_BYTE_TRANSFER_H

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>

#include "vecops/vec/Memory.h"

namespace vecops::ops {

namespace byte_transfer_details {

VECOPS_ALWAYS_INLINE void copy_forward(void* destination, const void* source, std::size_t bytes) noexcept {
  auto* out = static_cast<std::uint8_t*>(destination);
  const auto* in = static_cast<const std::uint8_t*>(source);
  const auto tag = vec::ScalableTag<std::uint8_t,0>{};
  const auto width = static_cast<std::size_t>(vec::size(tag));
  while (bytes >= 4 * width) {
    const auto a = vec::load(tag, in);
    const auto b = vec::load(tag, in + width);
    const auto c = vec::load(tag, in + 2 * width);
    const auto d = vec::load(tag, in + 3 * width);
    vec::store(tag, out, a);
    vec::store(tag, out + width, b);
    vec::store(tag, out + 2 * width, c);
    vec::store(tag, out + 3 * width, d);
    in += 4 * width;
    out += 4 * width;
    bytes -= 4 * width;
  }
  while (bytes) {
    const auto count = std::min(width, bytes);
    const auto active = vec::opt::first(static_cast<nint_t>(count));
    const auto value = vec::load(tag, in, active, vec::opt::zero);
    vec::store(tag, out, value, active);
    in += count;
    out += count;
    bytes -= count;
  }
}

} // namespace byte_transfer_details

/**
 * Copy bytes without interpreting their element type or alignment. The caller
 * must prove the two ranges are physically disjoint, including mapped aliases.
 * Empty ranges accept null pointers. This is a leaf for CPU kernel bodies.
 */
VECOPS_ALWAYS_INLINE void copy_bytes(void* destination, const void* source, std::size_t bytes) noexcept {
  byte_transfer_details::copy_forward(destination, source, bytes);
}

/**
 * Move overlapping bytes within one virtual mapping. Distinct virtual aliases
 * of the same physical backing require ordered staging chosen by the caller.
 */
VECOPS_ALWAYS_INLINE void move_bytes(void* destination, const void* source, std::size_t bytes) noexcept {
  if (!bytes || destination == source) return;
  const auto out_address = reinterpret_cast<std::uintptr_t>(destination);
  const auto in_address = reinterpret_cast<std::uintptr_t>(source);
  if (out_address < in_address || out_address - in_address >= bytes) {
    // Forward traversal is safe when moving towards lower addresses.
    byte_transfer_details::copy_forward(destination, source, bytes);
    return;
  }
  auto* out = static_cast<std::uint8_t*>(destination);
  const auto* in = static_cast<const std::uint8_t*>(source);
  const auto tag = vec::ScalableTag<std::uint8_t,0>{};
  const auto width = static_cast<std::size_t>(vec::size(tag));
  while (bytes >= width) {
    bytes -= width;
    const auto value = vec::load(tag, in + bytes);
    vec::store(tag, out + bytes, value);
  }
  if (bytes) {
    const auto active = vec::opt::first(static_cast<nint_t>(bytes));
    const auto value = vec::load(tag, in, active, vec::opt::zero);
    vec::store(tag, out, value, active);
  }
}

/** Fill the writable range with one repeated byte without interpreting its dtype. */
VECOPS_ALWAYS_INLINE void fill_bytes(void* destination, std::uint8_t byte, std::size_t bytes) noexcept {
  auto* out = static_cast<std::uint8_t*>(destination);
  const auto tag = vec::ScalableTag<std::uint8_t,0>{};
  const auto width = static_cast<std::size_t>(vec::size(tag));
  const auto value = vec::fill(tag, byte);
  // Keep constant-fill specializations inside the selected VecOps kernel.
  // GCC can otherwise turn even an explicit SIMD zero-store loop into a
  // call to memset after inlining. This fence only constrains the compiler.
  while (bytes >= 4 * width) {
    vec::store(tag, out, value);
    vec::store(tag, out + width, value);
    vec::store(tag, out + 2 * width, value);
    vec::store(tag, out + 3 * width, value);
    std::atomic_signal_fence(std::memory_order_seq_cst);
    out += 4 * width;
    bytes -= 4 * width;
  }
  while (bytes >= width) {
    vec::store(tag, out, value);
    std::atomic_signal_fence(std::memory_order_seq_cst);
    out += width;
    bytes -= width;
  }
  if (bytes) vec::store(tag, out, value, vec::opt::first(static_cast<nint_t>(bytes)));
}

} // namespace vecops::ops
#endif
