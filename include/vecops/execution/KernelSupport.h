// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
/** @file KernelSupport.h
 * @brief Checked scalar, vector and layout primitives for generated source kernels.
 *
 * This header is shared by standalone sources and the compiler's ordinary
 * and streaming prefixes. Per-program workspace macros do not belong here.
 */
#pragma once

#include "vecops/execution/WorkspaceContext.h"
#include "vecops/Kernel.h"
#include "vecops/vec/Vec.h"
#include "vecops/vec/ConversionMemory.h"
#include "vecops/vec/SME.h"
#include "vecops/vec/AMX.h"
#include "vecops/execution/Resources.h"
#include "vecops/execution/Grid.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>
#include <array>
#include <memory>
#include <new>
#include <concepts>
#include <utility>
#include <tuple>
namespace vecops_dsl {

/// A computation that consumes only the base pointer has no layout ABI.
/// Deliberately provide no size, stride, indexing or tensor conversions:
/// an undeclared descriptor dependency must fail at instantiation.
template <typename T>
struct DataArgument {
  T* pointer;
  constexpr T* data() const noexcept { return pointer; }
};

// Give the initializer a constant-evaluation context. A constexpr member
// function called from an ordinary expression can still become a runtime
// call, clobbering live SIMD registers in a generated loop.
template<class T> inline constexpr T infinity = std::numeric_limits<T>::infinity();
template<class T> inline constexpr T quiet_nan = std::numeric_limits<T>::quiet_NaN();
template<class T> inline constexpr T lowest = std::numeric_limits<T>::lowest();
template<class T> inline constexpr T highest = std::numeric_limits<T>::max();
// Each closure type is specific to one kernel specialization and call site.
// Internal linkage prevents cross-kernel/shared-library helper interposition.
// Keep the call boundary even when its body is visible to the optimizer.
template<class F>
static VECOPS_NOINLINE void private_call(F&& body) { body(); }
// Reference-returning std::min/max can leave calls and stack temporaries in
// vector loops. Keep the ordered comparison and first-operand tie rule, which
// also preserve the scalar std::min/max behavior for NaN and signed zero.
template<class T>
VECOPS_ALWAYS_INLINE constexpr T min_value(T a, T b) noexcept { return b < a ? b : a; }
template<class T>
VECOPS_ALWAYS_INLINE constexpr T max_value(T a, T b) noexcept { return a < b ? b : a; }
template<std::integral T>
VECOPS_ALWAYS_INLINE constexpr T clamp_value(T a, T lo, T hi) noexcept {
  return min_value(max_value(a, lo), hi);
}
// A JIT artifact belongs to the caller's captured VL/SVL. Keep LLVM Vec types
// sizeless (VL may differ from SVL), but expose constant loop bounds in the
// execution domain selected by the emitter. Standalone C++ keeps runtime size.
#if defined(HAS_SME)
template <class T>
VECOPS_ALWAYS_INLINE vecops::nint_t streaming_lanes() {
#if defined(VECOPS_KERNEL_SME_BYTES)
  // The adapter rejects a different caller SVL before entering this kernel.
  // Keep streaming geometry independent of the ordinary SVE width: treating
  // it as runtime defeats panel-address strength reduction inside MOPA loops.
  return VECOPS_KERNEL_SME_BYTES / sizeof(T);
#else
  return vecops::vec::sme::streaming_lanes<T>();
#endif
}
#endif
template <vecops::vec::VectorTag Tag, bool Streaming = false>
VECOPS_ALWAYS_INLINE constexpr vecops::nint_t vector_size(Tag tag) {
  if constexpr (vecops::vec::is_fixed_tag_v<Tag>) {
    return vecops::vec::fixed_lanes_v<Tag>;
  } else {
#if defined(CPU_CAPABILITY_SVE) && defined(VECOPS_KERNEL_SVE_BYTES)
#if defined(VECOPS_KERNEL_SME_BYTES)
    constexpr auto bytes = Streaming ? VECOPS_KERNEL_SME_BYTES : VECOPS_KERNEL_SVE_BYTES;
#else
    constexpr auto bytes = VECOPS_KERNEL_SVE_BYTES;
#endif
    constexpr auto native = bytes / sizeof(vecops::vec::ElementOf<Tag>);
    constexpr auto power = vecops::vec::scale_power_v<Tag>;
    if constexpr (power >= 0) return native << power;
    else return native >> (-power);
#else
    return vecops::vec::size(tag);
#endif
  }
}
inline void memory_event(const VecopsAllocationObserverV1* observer, const void* pointer,
                         std::size_t bytes, const char* site, uint32_t action) noexcept {
  if (!observer || observer->struct_size < offsetof(VecopsAllocationObserverV1,on_memory_event) +
      sizeof(observer->on_memory_event) || !observer->on_memory_event) return;
  const VecopsMemoryEventV1 event{sizeof(VecopsMemoryEventV1), action, pointer, bytes, site};
  observer->on_memory_event(observer->user_context, &event);
}
struct TraceScope {
  const VecopsAllocationObserverV1* observer;
  const char* site;
  TraceScope(const VecopsAllocationObserverV1* o, const char* s) : observer(o),site(s) {
    memory_event(observer,nullptr,0,site,2);
  }
  ~TraceScope() { memory_event(observer,nullptr,0,site,3); }
};
// Pointwise math can observe a rounded-up tail. Its unused lanes need a
// valid placeholder for debug contracts, even after earlier arithmetic.
template <vecops::vec::VectorTag Tag>
VECOPS_ALWAYS_INLINE vecops::vec::Vec<Tag> math_zero_inactive_lanes(
    Tag tag, vecops::vec::Vec<Tag> value, vecops::nint_t active) {
#ifndef NDEBUG
  return vecops::vec::blend(tag, vecops::vec::zeros(tag),
      vecops::vec::mwhilelt(tag, 0, active), value);
#else
  return value;
#endif
}
template <vecops::vec::VectorTag Tag, class Op, class... Options>
VECOPS_ALWAYS_INLINE vecops::vec::Vec<Tag> math_words(
    Tag tag, vecops::vec::Vec<Tag> value, Op op, Options... options) {
  if constexpr (vecops::vec::num_words(Tag{}) > 1) {
    using Half = vecops::vec::Half<Tag>;
    auto low = math_words(Half{}, vecops::vec::lower(tag, value), op, options...);
    auto high = math_words(Half{}, vecops::vec::upper(tag, value), op, options...);
    return vecops::vec::concat(tag, low, high);
  } else {
    return op(tag, value, options...);
  }
}
VECOPS_ALWAYS_INLINE bool full_group(std::int64_t start, std::int64_t stop, std::int64_t step, int count) {
  auto last = static_cast<__int128>(start) + static_cast<__int128>(step) * (count - 1);
  return step > 0 ? start < stop && last < stop : start > stop && last > stop;
}
VECOPS_ALWAYS_INLINE bool full_vectors(std::int64_t start, std::int64_t stop, std::int64_t width, int count) {
  return static_cast<__int128>(start) + static_cast<__int128>(width) * count <= stop;
}
[[maybe_unused, noreturn]] static VECOPS_NOINLINE void reject_broadcast_extents() {
  throw std::invalid_argument("incompatible DSL broadcast extents");
}
VECOPS_ALWAYS_INLINE void check_broadcast(std::int64_t source, std::int64_t destination) {
  if (source != 1 && source != destination) [[unlikely]]
    reject_broadcast_extents();
}
VECOPS_ALWAYS_INLINE std::int64_t broadcast_dim(std::int64_t a, std::int64_t b) {
  if (a == 1) return b;
  if (b != 1 && a != b) [[unlikely]]
    reject_broadcast_extents();
  return a;
}
inline constexpr std::size_t scratch_alignment = 64;
VECOPS_ALWAYS_INLINE bool scratch_add_fits(std::int64_t left, std::int64_t right) noexcept {
  std::int64_t value;
  return !__builtin_add_overflow(left, right, &value);
}
VECOPS_ALWAYS_INLINE bool scratch_sub_fits(std::int64_t left, std::int64_t right) noexcept {
  std::int64_t value;
  return !__builtin_sub_overflow(left, right, &value);
}
VECOPS_ALWAYS_INLINE bool scratch_mul_fits(std::int64_t left, std::int64_t right) noexcept {
  std::int64_t value;
  return !__builtin_mul_overflow(left, right, &value);
}
inline std::int64_t scratch_add(std::int64_t left, std::int64_t right) {
  std::int64_t value;
  if (__builtin_add_overflow(left, right, &value))
    throw std::overflow_error("DSL scratch capacity overflow");
  return value;
}
inline std::int64_t scratch_sub(std::int64_t left, std::int64_t right) {
  std::int64_t value;
  if (__builtin_sub_overflow(left, right, &value))
    throw std::overflow_error("DSL scratch capacity overflow");
  return value;
}
inline std::int64_t scratch_mul(std::int64_t left, std::int64_t right) {
  std::int64_t value;
  if (__builtin_mul_overflow(left, right, &value))
    throw std::overflow_error("DSL scratch capacity overflow");
  return value;
}
template <std::size_t Count> struct ScratchBindings {
  std::array<vecops::execution::BoundBufferSlot, Count> slots;
  vecops::nint_t worker_capacity;
};
template <typename T>
inline vecops::nint_t scratch_bytes(std::size_t elements) {
  if (elements > static_cast<std::size_t>(highest<vecops::nint_t>) / sizeof(T))
    throw std::overflow_error("DSL scratch byte size overflow");
  return static_cast<vecops::nint_t>(elements * sizeof(T));
}
template <typename T> struct ScratchStorage {
  T* pointer;
  std::size_t capacity;

  VECOPS_ALWAYS_INLINE T* data() const noexcept { return pointer; }
  void require(std::size_t count) const {
    if (count > capacity || (count != 0 && pointer == nullptr))
      throw std::logic_error("DSL scratch exceeds the planned capacity");
  }
};
template <typename T>
inline ScratchStorage<T> scratch(const vecops::execution::BoundBufferSlot& slot, vecops::nint_t lane) {
  // A merged team declares descriptors before entering each phase. Lanes
  // outside a phase's active subset have no storage and never use its view.
  if (lane < 0 || lane >= slot.replicas)
    return {nullptr, 0};
  return {static_cast<T*>(slot.replica(lane)), static_cast<std::size_t>(slot.bytes) / sizeof(T)};
}
inline std::int64_t lanes(std::int64_t native, int power) {
  if (power < 0) {
    auto divisor = std::int64_t{1} << -power;
    if (native % divisor || native < divisor)
      throw std::invalid_argument("nonintegral virtual subword extent");
    return native / divisor;
  }
  std::int64_t result;
  if (__builtin_mul_overflow(native, std::int64_t{1} << power, &result))
    throw std::overflow_error("virtual vector extent overflow");
  return result;
}
struct Span { std::uintptr_t first, last; };
VECOPS_ALWAYS_INLINE Span span(const void* pointer, std::initializer_list<std::int64_t> shape,
                 std::initializer_list<std::int64_t> strides, std::size_t element) {
  std::int64_t lo = 0, hi = 0;
  auto stride = strides.begin();
  for (auto extent : shape) {
    if (!extent) return {0, 0};
    if (extent < 0) throw std::invalid_argument("negative DSL view extent");
    auto s = *stride++;
    std::int64_t delta;
    if (__builtin_mul_overflow(extent - 1, s, &delta) ||
        __builtin_add_overflow(lo, min_value<std::int64_t>(0, delta), &lo) ||
        __builtin_add_overflow(hi, max_value<std::int64_t>(0, delta), &hi))
      throw std::overflow_error("DSL view span overflow");
  }
  std::int64_t low_bytes, high_bytes;
  if (__builtin_mul_overflow(lo, static_cast<std::int64_t>(element), &low_bytes) ||
      __builtin_add_overflow(hi, std::int64_t{1}, &hi) ||
      __builtin_mul_overflow(hi, static_cast<std::int64_t>(element), &high_bytes))
    throw std::overflow_error("DSL view byte span overflow");
  auto base = reinterpret_cast<std::uintptr_t>(pointer);
  return {base + low_bytes, base + high_bytes};
}
VECOPS_ALWAYS_INLINE bool overlap(Span a, Span b) {
  return a.first < b.last && b.first < a.last && a.first != a.last && b.first != b.last;
}
template<std::size_t Rank>
VECOPS_ALWAYS_INLINE void check_writable(std::initializer_list<std::int64_t> shape,
                           std::initializer_list<std::int64_t> strides) {
  // Sufficient non-overlap proof, conservative for unusual interleaved layouts.
  // Broadcast input is allowed; racing/ambiguous scatter output is not.
  std::array<std::pair<std::int64_t, std::int64_t>, Rank> axes{};
  std::size_t count = 0;
  auto stride = strides.begin();
  for (auto extent : shape) {
    auto s = *stride++;
    if (!extent) return;
    if (extent < 0 || s == lowest<std::int64_t>)
      throw std::invalid_argument("invalid writable DSL view");
    if (extent > 1) axes[count++] = {std::abs(s), extent};
  }
  if constexpr (Rank == 2) {
    // A variable active-axis count obscures the two-element bound from some
    // compilers' std::sort implementation. One compare/swap is sufficient;
    // equal strides cannot satisfy the proof for two nontrivial extents.
    if (count == 2 && axes[1].first < axes[0].first)
      std::swap(axes[0], axes[1]);
  } else if constexpr (Rank > 2) {
    std::sort(axes.begin(), axes.begin() + count);
  }
  std::int64_t covered = 1;
  for (std::size_t axis = 0; axis < count; ++axis) {
    auto [stride, extent] = axes[axis];
    std::int64_t delta;
    if (stride < covered) throw std::invalid_argument("overlapping DSL output layout");
    if (__builtin_mul_overflow(extent - 1, stride, &delta) ||
        __builtin_add_overflow(covered, delta, &covered))
      throw std::overflow_error("DSL writable span overflow");
  }
}
template<std::size_t Rank>
VECOPS_ALWAYS_INLINE bool grid_layout_safe(std::initializer_list<std::int64_t> shape,
                             std::initializer_list<std::int64_t> strides) {
  try { check_writable<Rank>(shape,strides); return true; }
  catch (const std::invalid_argument&) { return false; }
}
[[maybe_unused, noreturn]] static VECOPS_NOINLINE void reject_integer_division() {
  throw std::invalid_argument("DSL integer division by zero or overflow");
}
[[maybe_unused, noreturn]] static VECOPS_NOINLINE void reject_modulo_zero() {
  throw std::invalid_argument("DSL modulo by zero");
}
// SVE pays for an outlined metadata call with live scalable registers.
// AMX has no such call-site spill in the profiled loops and benefits from
// keeping generic checked division out of its large matrix recipes.
#if defined(CPU_CAPABILITY_SVE)
#define VECOPS_DSL_DIVISION_INLINE VECOPS_ALWAYS_INLINE
#else
#define VECOPS_DSL_DIVISION_INLINE inline
#endif
VECOPS_DSL_DIVISION_INLINE std::int64_t floordiv(std::int64_t a, std::int64_t b) {
  if (!b || (a == lowest<std::int64_t> && b == -1)) [[unlikely]]
    reject_integer_division();
  auto q = a / b; auto r = a % b;
  return q - ((r != 0) && ((r < 0) != (b < 0)));
}
VECOPS_DSL_DIVISION_INLINE std::int64_t mod(std::int64_t a, std::int64_t b) {
  if (!b) [[unlikely]] reject_modulo_zero();
  if (b == -1) return 0;
  auto r = a % b; return r && ((r < 0) != (b < 0)) ? r + b : r;
}
VECOPS_DSL_DIVISION_INLINE std::int64_t ceildiv(std::int64_t a, std::int64_t b) {
  auto q = floordiv(a, b); return q + (mod(a, b) != 0);
}
// A positive constant divisor cannot trigger either exceptional division
// case. Keep this small, nonthrowing specialization inline: on 920f-4 the
// general helper stayed outlined (cost 190, threshold 45), losing constant
// division strength reduction and taking ~31% of a packed K-tail dot sample.
// Signed numerators still need Python floor/remainder semantics; do not
// substitute truncating division or assume arbitrary user indices positive.
template<std::int64_t Divisor>
VECOPS_ALWAYS_INLINE std::int64_t floordiv_positive(std::int64_t a) noexcept {
  static_assert(Divisor > 0);
  return a / Divisor - (a % Divisor < 0);
}
template<std::int64_t Divisor>
VECOPS_ALWAYS_INLINE std::int64_t mod_positive(std::int64_t a) noexcept {
  static_assert(Divisor > 0);
  const auto r = a % Divisor;
  return r < 0 ? r + Divisor : r;
}
template<std::int64_t Divisor>
VECOPS_ALWAYS_INLINE std::int64_t ceildiv_positive(std::int64_t a) noexcept {
  static_assert(Divisor > 0);
  return a / Divisor + (a % Divisor > 0);
}
template<std::unsigned_integral T> VECOPS_DSL_DIVISION_INLINE T floordiv(T a, T b) {
  if (!b) [[unlikely]] throw std::invalid_argument("DSL integer division by zero");
  return a / b;
}
template<std::unsigned_integral T> VECOPS_DSL_DIVISION_INLINE T mod(T a, T b) {
  if (!b) [[unlikely]] reject_modulo_zero();
  return a % b;
}
template<std::floating_point T> inline T mod(T a, T b) {
  if (b == 0) throw std::invalid_argument("DSL modulo by zero");
  auto r = std::fmod(a, b);
  if (r != 0 && std::signbit(r) != std::signbit(b)) r += b;
  return r != 0 ? r : std::copysign(T{0}, b);
}
template<std::floating_point T> inline T floordiv(T a, T b) {
  if (b == 0) throw std::invalid_argument("DSL floor division by zero");
  auto r = std::fmod(a, b);
  auto q = (a - r) / b;
  if (r != 0 && std::signbit(r) != std::signbit(b)) q -= 1;
  if (q == 0) return std::copysign(T{0}, a / b);
  auto floor = std::floor(q);
  return q - floor > T{0.5} ? floor + 1 : floor;
}
template<std::unsigned_integral T> VECOPS_DSL_DIVISION_INLINE T ceildiv(T a, T b) {
  return floordiv(a, b) + (mod(a, b) != 0);
}
#undef VECOPS_DSL_DIVISION_INLINE
VECOPS_ALWAYS_INLINE std::size_t checked_count(std::int64_t count) {
  if (count < 0) throw std::invalid_argument("negative DSL scratch extent");
  return static_cast<std::size_t>(count);
}
VECOPS_ALWAYS_INLINE std::size_t checked_shape(std::initializer_list<std::int64_t> shape) {
  std::int64_t count = 1;
  for (auto n : shape) {
    if (n < 0 || __builtin_mul_overflow(count, n, &count))
      throw std::overflow_error("DSL scratch shape overflow");
  }
  return checked_count(count);
}
// Metadata ranks are known when emitting a kernel. Pass the dimensions as
// values so even a large generated function cannot outline initializer_list
// begin/end calls or expose a temporary dimension array across vector work.
// The fold evaluates each dimension once, in order, retaining negative-size
// and signed-product overflow checks (including products after a zero axis).
template<std::integral... Extents>
VECOPS_ALWAYS_INLINE std::size_t checked_shape(Extents... shape) {
  std::int64_t count = 1;
  auto axis = [&](std::int64_t n) VECOPS_INLINE_LAMBDA {
    if (n < 0 || __builtin_mul_overflow(count, n, &count))
      throw std::overflow_error("DSL scratch shape overflow");
  };
  (axis(shape), ...);
  return checked_count(count);
}
inline vecops::nint_t grid_count(std::initializer_list<std::int64_t> shape) {
  const auto count=checked_shape(shape);
  if (count>static_cast<std::size_t>(highest<vecops::nint_t>))
    throw std::overflow_error("DSL grid count overflow");
  return static_cast<vecops::nint_t>(count);
}
template<std::integral T>
inline vecops::nint_t grid_worker_limit(T limit) {
  if (!std::in_range<std::uint32_t>(limit)) throw std::invalid_argument("invalid DSL grid worker limit");
  return static_cast<vecops::nint_t>(limit);
}
template<std::integral T>
inline vecops::nint_t grid_workers(vecops::nint_t programs, vecops::nint_t capacity, T limit) {
  const auto cap = grid_worker_limit(limit);
  return std::min(programs, cap == 0 ? capacity : std::min(capacity, cap));
}
}

namespace vecops_dsl {
VECOPS_ALWAYS_INLINE bool try_root_span(const void* pointer,
    std::initializer_list<std::int64_t> shape,
    std::initializer_list<std::int64_t> strides, std::size_t element,
    Span& result, std::int64_t offset = 0) noexcept {
  if (shape.size() != strides.size()) return false;
  std::int64_t lo = offset, hi = offset;
  auto stride = strides.begin();
  for (auto extent : shape) {
    if (extent < 0) return false;
    if (!extent) { result = {0, 0}; return true; }
    std::int64_t delta;
    if (__builtin_mul_overflow(extent - 1, *stride++, &delta)
        || __builtin_add_overflow(lo, min_value<std::int64_t>(0, delta), &lo)
        || __builtin_add_overflow(hi, max_value<std::int64_t>(0, delta), &hi)) return false;
  }
  std::int64_t low_bytes, high_bytes;
  if (!pointer || __builtin_mul_overflow(lo, static_cast<std::int64_t>(element), &low_bytes)
      || __builtin_add_overflow(hi, std::int64_t{1}, &hi)
      || __builtin_mul_overflow(hi, static_cast<std::int64_t>(element), &high_bytes)) return false;
  const auto base = static_cast<__int128>(reinterpret_cast<std::uintptr_t>(pointer));
  const auto first = base + low_bytes, last = base + high_bytes;
  const auto limit = static_cast<__int128>(highest<std::uintptr_t>);
  if (first < 0 || last < first || last > limit) return false;
  result = {static_cast<std::uintptr_t>(first), static_cast<std::uintptr_t>(last)};
  return true;
}
VECOPS_ALWAYS_INLINE bool try_disjoint_roots(const void* a,
    std::initializer_list<std::int64_t> a_shape,
    std::initializer_list<std::int64_t> a_strides, std::size_t a_element,
    const void* b, std::initializer_list<std::int64_t> b_shape,
    std::initializer_list<std::int64_t> b_strides, std::size_t b_element,
    std::int64_t a_offset = 0, std::int64_t b_offset = 0) noexcept {
  Span first, second;
  return try_root_span(a, a_shape, a_strides, a_element, first, a_offset)
      && try_root_span(b, b_shape, b_strides, b_element, second, b_offset)
      && !overlap(first, second);
}
}

namespace vecops_dsl {
// DSL F32/F64 require one rounding even when a target's ordinary Vec CPO
// has a split multiply/add implementation. The hardware paths keep the CPO.
template <bool NegateProduct, bool NegateAddend, vecops::vec::VectorTag Tag, class Op>
VECOPS_ALWAYS_INLINE vecops::vec::Vec<Tag> fused_vector(
    Tag tag, Op op, vecops::vec::Vec<Tag> a, vecops::vec::Vec<Tag> b,
    vecops::vec::Vec<Tag> c, vecops::nint_t active, vecops::vec::Mask<Tag> mask,
    vecops::vec::Vec<Tag> inactive) {
#if defined(CPU_CAPABILITY_SVE) || (defined(HAS_FMA) && !defined(CPU_CAPABILITY_GENERIC))
  return op(tag, a, b, c, vecops::vec::opt::masked(mask), vecops::vec::opt::merge(inactive));
#else
  for (vecops::nint_t lane = 0; lane < active; ++lane) {
    if (!vecops::vec::get(tag, mask, lane)) continue;
    auto x = vecops::vec::get(tag, a, lane);
    auto y = vecops::vec::get(tag, b, lane);
    auto z = vecops::vec::get(tag, c, lane);
    if constexpr (NegateProduct) x = -x;
    if constexpr (NegateAddend) z = -z;
    inactive = vecops::vec::set(tag, inactive, lane, std::fma(x, y, z));
  }
  return inactive;
#endif
}

template <bool NegateProduct, bool NegateAddend, vecops::vec::VectorTag Tag, class Op>
VECOPS_ALWAYS_INLINE vecops::vec::Vec<Tag> fused_vector(
    Tag tag, Op op, vecops::vec::Vec<Tag> a, vecops::vec::Vec<Tag> b,
    vecops::vec::Vec<Tag> c, vecops::nint_t active) {
#if defined(CPU_CAPABILITY_SVE) || (defined(HAS_FMA) && !defined(CPU_CAPABILITY_GENERIC))
  return op(tag, a, b, c);
#else
  return fused_vector<NegateProduct, NegateAddend>(
      tag, op, a, b, c, active, vecops::vec::mwhilelt(tag, 0, active), a);
#endif
}
}
