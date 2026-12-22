// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
/** @file KernelPacking.h
 * @brief Packed panel geometry, storage checks and cache hints for source kernels.
 */
#pragma once

#include "vecops/execution/KernelSupport.h"
#include "vecops/platform/CacheInfo.h"
#include "vecops/vec/SVE.h"
namespace vecops_dsl {
// Concrete storage formats selected by the DSL target before C++ emission.
template<std::integral T> VECOPS_ALWAYS_INLINE bool packed_svl_matches(T bytes) noexcept {
#if defined(HAS_SME)
  return bytes > 0 && std::cmp_equal(bytes, vecops_dsl::streaming_lanes<std::uint8_t>());
#else
  (void)bytes;
  return false;
#endif
}
template<std::size_t Rank, class T>
VECOPS_ALWAYS_INLINE bool packed_storage_valid(const T* base, vecops::nint_t offset, vecops::nint_t required,
                                                const std::array<vecops::nint_t, Rank>& shape,
                                                const std::array<vecops::nint_t, Rank>& strides) noexcept {
  vecops::nint_t capacity = 1;
  for (std::size_t axis = Rank; axis-- > 0;) {
    if (shape[axis] < 0 || strides[axis] != capacity ||
        __builtin_mul_overflow(capacity, shape[axis], &capacity)) return false;
  }
  if (offset < 0 || required < 0 || required > capacity) return false;
  if (capacity == 0) return true;
  const auto end = (static_cast<unsigned __int128>(offset) + capacity) * sizeof(T);
  const auto address = reinterpret_cast<std::uintptr_t>(base);
  return base != nullptr && address % alignof(T) == 0 &&
         end <= static_cast<std::uintmax_t>(highest<std::ptrdiff_t>) &&
         end <= highest<std::uintptr_t> - address;
}
template<class T, int Format> VECOPS_ALWAYS_INLINE vecops::nint_t pack_panel() noexcept {
  if constexpr (Format == 1) {
#if defined(HAS_AMX_TILE)
    return 16;
#else
    return 0;
#endif
  }
  else if constexpr (Format == 2) {
#if defined(HAS_SME)
    if constexpr (sizeof(T) == 8) return 2 * vecops::vec::sme::streaming_lanes<T>();
    else return 2 * vecops::vec::sme::streaming_lanes<vecops::float32_t>();
#else
    return 0;
#endif
  } else return 1;
}
template<class T, int Format> inline constexpr vecops::nint_t pack_group =
    Format == 0 ? 1 : (sizeof(T) > 4 ? 1 : 4 / sizeof(T));
template<class T, int Format> VECOPS_ALWAYS_INLINE vecops::nint_t pack_kblock() noexcept {
  if constexpr (Format == 1) return 64 / sizeof(T);
  else return pack_group<T, Format>;
}
VECOPS_ALWAYS_INLINE __int128 packed_element_count(vecops::nint_t s, vecops::nint_t k,
                                                     vecops::nint_t panel, vecops::nint_t block) noexcept {
  return ((static_cast<__int128>(s) + panel - 1) / panel) * panel
       * ((static_cast<__int128>(k) + block - 1) / block) * block;
}
template<class T, int Format> VECOPS_ALWAYS_INLINE bool pack_size_fits(vecops::nint_t s, vecops::nint_t k) noexcept {
  const auto panel = pack_panel<T, Format>(), block = pack_kblock<T, Format>();
  return s >= 0 && k >= 0 && panel > 0 && block > 0
      && packed_element_count(s, k, panel, block) <= highest<vecops::nint_t> / sizeof(T);
}
template<class T, int Format> inline vecops::nint_t pack_size(vecops::nint_t s, vecops::nint_t k) {
  const auto panel = pack_panel<T, Format>(), block = pack_kblock<T, Format>();
  if (s < 0 || k < 0 || panel <= 0 || block <= 0) throw std::invalid_argument("invalid packed matrix extents/target");
  const auto count = packed_element_count(s, k, panel, block);
  if (count > highest<vecops::nint_t> / sizeof(T))
    throw std::overflow_error("packed matrix extent overflow");
  return static_cast<vecops::nint_t>(count);
}
template<class T, int Format, bool SideB>
VECOPS_ALWAYS_INLINE vecops::nint_t pack_offset(vecops::nint_t s, vecops::nint_t k,
                                              vecops::nint_t spatial, vecops::nint_t logical_k) noexcept {
  if constexpr (Format == 0) return s * logical_k + k;
  else {
    const auto panel = pack_panel<T, Format>(), block = pack_kblock<T, Format>();
    const auto groups = logical_k / block + (logical_k % block != 0);
    constexpr auto kp = pack_group<T, Format>;
    if constexpr (Format == 1 && !SideB)
      return ((s / panel) * groups + k / block) * panel * block + (s % panel) * block + k % block;
    else
      return ((s / panel) * groups + k / block) * panel * block
           + (k % block / kp) * panel * kp + (s % panel) * kp + k % kp;
  }
}
template<class T, vecops::vec::VectorTag Tag>
VECOPS_ALWAYS_INLINE vecops::vec::Vec<Tag> load_amx_a_panel(
    Tag tag, const T* source, vecops::nint_t spatial, vecops::nint_t k,
    vecops::nint_t extent_k, vecops::nint_t active) {
  using namespace vecops::vec;
  constexpr auto lanes = size(Tag{});
  const auto block = pack_kblock<T, 1>();
  const auto first = std::min(active, block - k % block);
  if (active <= 0) return zeros(tag);
  if (first == active)
    return load_convert(tag, source + pack_offset<T, 1, false>(spatial, k, 0, extent_k), opt::first(active));
  if constexpr (num_words(Tag{}) > 1) {
    using Part = Half<Tag>;
    constexpr auto split = size(Part{});
    if (first == split) {
      const auto lo = load_convert(Part{}, source + pack_offset<T, 1, false>(spatial, k, 0, extent_k), opt::first(split));
      const auto hi = load_amx_a_panel(Part{}, source, spatial, k + split, extent_k, active - split);
      return concat(tag, lo, hi);
    }
  }
  alignas(64) std::array<T, lanes> reordered;
  constexpr FixedTag<T, lanes> copy_tag{};
  for (vecops::nint_t done = 0; done < active;) {
    const auto absolute = k + done;
    const auto count = std::min(active - done, block - absolute % block);
    const auto mask = opt::first(count);
    const auto* part = source + pack_offset<T, 1, false>(spatial, absolute, 0, extent_k);
    store(copy_tag, reordered.data() + done, load(copy_tag, part, mask), mask);
    done += count;
  }
  return load_convert(tag, reordered.data(), opt::first(active));
}
} // namespace vecops_dsl
