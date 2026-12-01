// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#ifndef VECOPS_RUNTIME_DETAIL_CONTROL_SLOTS_H
#define VECOPS_RUNTIME_DETAIL_CONTROL_SLOTS_H

#include <algorithm>
#include <array>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>

namespace vecops::runtime::detail {

/** Own independently accessed controls at runtime-selected byte boundaries.
 * A control owns every padding byte up to the next slot. Control alignment
 * is at least its natural alignment, even if that exceeds isolation.
 */
template <class... T>
class ControlSlots {
  static_assert(sizeof...(T) > 0 && (std::is_nothrow_default_constructible_v<T> && ...));

public:
  explicit ControlSlots(std::size_t isolation)
    : alignment_(std::max({isolation, alignof(T)...})) {
    std::size_t end = 0;
    std::size_t index = 0;
    for (const auto bytes : {sizeof(T)...}) {
      offsets_[index++] = end;
      if (bytes > std::numeric_limits<std::size_t>::max() - (alignment_ - 1))
        throw std::overflow_error("control slot size overflow");
      const auto stride = (bytes + alignment_ - 1) & ~(alignment_ - 1);
      if (stride > std::numeric_limits<std::size_t>::max() - end)
        throw std::overflow_error("control layout size overflow");
      end += stride;
    }
    data_ = static_cast<std::byte*>(::operator new(end, std::align_val_t(alignment_)));
    [&]<std::size_t... I>(std::index_sequence<I...>) {
      (std::construct_at(pointer<I>()), ...);
    }(std::index_sequence_for<T...>{});
  }

  ~ControlSlots() {
    [&]<std::size_t... I>(std::index_sequence<I...>) {
      (std::destroy_at(pointer<sizeof...(T) - 1 - I>()), ...);
    }(std::index_sequence_for<T...>{});
    ::operator delete(data_, std::align_val_t(alignment_));
  }

  ControlSlots(const ControlSlots&) = delete;
  ControlSlots& operator=(const ControlSlots&) = delete;

  template <std::size_t I>
  auto& get() noexcept { return *pointer<I>(); }

private:
  template <std::size_t I>
  auto* pointer() noexcept {
    using Type = std::tuple_element_t<I, std::tuple<T...>>;
    return reinterpret_cast<Type*>(data_ + offsets_[I]);
  }

  std::array<std::size_t, sizeof...(T)> offsets_{};
  std::size_t alignment_;
  std::byte* data_;
};

} // namespace vecops::runtime::detail

#endif
