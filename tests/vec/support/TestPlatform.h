// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#ifndef VECOPS_TESTS_VEC_TESTPLATFORM_H
#define VECOPS_TESTS_VEC_TESTPLATFORM_H

/**
 * @file TestPlatform.h
 * @brief Small runtime-safe platform fixtures shared by the vec memory tests.
 *
 * The helpers here exist so tests stop baking fixed geometry into their
 * storage. Two primitives are provided:
 *
 * - GuardPageStorage: one read/write page followed by a PROT_NONE guard page.
 *   Tests address elements from rw_end() backwards so an over-read or
 *   over-write faults instead of silently succeeding. This works for any
 *   runtime vector length because the accessed window is computed by the
 *   caller, not the fixture.
 * - AlignedBuffer<T>: heap storage aligned to a runtime byte count, used for
 *   the mem::aligned contract whose required alignment is
 *   vec::memory_alignment(tag) (which grows past 64 bytes on wide VLA SVE).
 *
 * Deliberately minimal: no allocator policy, no typed views, no canary logic.
 * Later tasks reuse GuardPageStorage / AlignedBuffer instead of copying the
 * mmap/mprotect and alignment sequences.
 */

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <new>
#include <utility>

#include <sys/mman.h>
#include <unistd.h>

#include "vecops/vec/VecBase.h"

namespace vec_test {

/** Alignment promised by vec::mem::aligned for @p tag. */
template <vecops::vec::VectorTag Tag>
inline std::size_t runtime_alignment(Tag tag = {}) {
  return static_cast<std::size_t>(vecops::vec::memory_alignment(tag));
}

/**
 * Whether the native mem::aligned contract of @p tag is satisfiable.
 *
 * mem::aligned promises vec::memory_alignment(tag) byte alignment. On a
 * fixed SVE word that is not a power of two (e.g. 48 bytes for a 384-bit f64
 * word) no C++ allocation can provide that alignment, so tests must skip the
 * aligned precondition instead of constructing an impossible address.
 */
template <vecops::vec::VectorTag Tag>
inline bool has_power_of_two_memory_alignment(Tag tag = {}) {
  return std::has_single_bit(
      static_cast<std::uint64_t>(vecops::vec::memory_alignment(tag)));
}

/**
 * RAII mapping of one read/write page immediately followed by one PROT_NONE
 * guard page.
 *
 * The read/write window is exactly one system page. Callers select the valid
 * element window themselves: the last readable byte is rw_end() - 1, so a
 * load/store that steps past the runtime vector size into the guard page
 * faults, regardless of how many bytes a native word happens to occupy.
 */
class GuardPageStorage {
 public:
  GuardPageStorage() {
    const long queried = ::sysconf(_SC_PAGESIZE);
    page_size_ = queried > 0 ? queried : 4096;
    mapping_bytes_ = static_cast<std::size_t>(page_size_) * 2;
    void* mapping = ::mmap(
        nullptr, mapping_bytes_, PROT_READ | PROT_WRITE,
        MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mapping == MAP_FAILED) {
      mapping_ = nullptr;
      return;
    }
    if (::mprotect(
            static_cast<std::byte*>(mapping) + page_size_,
            static_cast<std::size_t>(page_size_), PROT_NONE) != 0) {
      ::munmap(mapping, mapping_bytes_);
      mapping_ = nullptr;
      return;
    }
    mapping_ = mapping;
  }

  ~GuardPageStorage() {
    if (mapping_ != nullptr) ::munmap(mapping_, mapping_bytes_);
  }

  GuardPageStorage(const GuardPageStorage&) = delete;
  GuardPageStorage& operator=(const GuardPageStorage&) = delete;

  bool valid() const noexcept { return mapping_ != nullptr; }
  long page_size() const noexcept { return page_size_; }

  std::byte* rw_begin() const noexcept {
    return static_cast<std::byte*>(mapping_);
  }
  /** First address inside the PROT_NONE guard page. */
  std::byte* rw_end() const noexcept { return rw_begin() + page_size_; }
  std::byte* guard_begin() const noexcept { return rw_end(); }
  std::size_t rw_bytes() const noexcept {
    return static_cast<std::size_t>(page_size_);
  }

 private:
  void* mapping_ = nullptr;
  std::size_t mapping_bytes_ = 0;
  long page_size_ = 0;
};

/**
 * Runtime-aligned element buffer.
 *
 * Unlike alignas(64), the alignment is supplied at construction (usually
 * vec_test::runtime_alignment(tag)) so the mem::aligned contract is satisfied
 * even when one native word exceeds 64 bytes.
 *
 * The requested contract is normalized to a legal C++ allocation alignment
 * with std::bit_ceil (never below alignof(T)); C++ requires the value passed
 * to std::align_val_t to be a power of two, and a 384-bit fixed-SVE word
 * yields 48, which would otherwise throw std::bad_alloc. requested_alignment()
 * reports the raw contract, alignment() the actual allocation alignment.
 */
template <typename T>
class AlignedBuffer {
 public:
  AlignedBuffer(std::size_t count, std::size_t alignment)
      : count_(count),
        requested_alignment_(std::max(alignment, alignof(T))),
        alignment_(std::bit_ceil(requested_alignment_)) {
    if (count_ != 0) {
      data_ = static_cast<T*>(
          ::operator new(count_ * sizeof(T), std::align_val_t(alignment_)));
    }
  }

  ~AlignedBuffer() {
    if (data_ != nullptr) {
      ::operator delete(data_, std::align_val_t(alignment_));
    }
  }

  AlignedBuffer(const AlignedBuffer&) = delete;
  AlignedBuffer& operator=(const AlignedBuffer&) = delete;

  T* data() noexcept { return data_; }
  const T* data() const noexcept { return data_; }
  std::size_t size() const noexcept { return count_; }
  /** Actual allocation alignment (power of two, >= alignof(T)). */
  std::size_t alignment() const noexcept { return alignment_; }
  /** Raw alignment contract requested at construction. */
  std::size_t requested_alignment() const noexcept {
    return requested_alignment_;
  }

  T& operator[](std::size_t index) noexcept { return data_[index]; }
  const T& operator[](std::size_t index) const noexcept { return data_[index]; }

  T* begin() noexcept { return data_; }
  T* end() noexcept { return data_ + count_; }

 private:
  T* data_ = nullptr;
  std::size_t count_ = 0;
  std::size_t requested_alignment_ = alignof(T);
  std::size_t alignment_ = alignof(T);
};

} // namespace vec_test

#endif // VECOPS_TESTS_VEC_TESTPLATFORM_H
