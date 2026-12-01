// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#ifndef VECOPS_TESTS_VEC_SHAPES_H
#define VECOPS_TESTS_VEC_SHAPES_H

#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <type_traits>
#include <utility>

#include "FloatingPointTest.h"
#include "TestTypes.h"
#include "vecops/vec/VecBase.h"

namespace vec_test {

template <typename Visitor>
void for_each_element_type(Visitor&& visitor) {
  AllElements::for_each(std::forward<Visitor>(visitor));
}

namespace details {

consteval int floor_log2(vecops::nint_t value) {
  int result = 0;
  while (value > 1) {
    value >>= 1;
    ++result;
  }
  return result;
}

/**
 * Bytes occupied by the smallest legal ScalableTag word for T.
 *
 * The bound is the architectural minimum native word: 16 bytes for sizeless
 * SVE (matching the vector-length-independent subword guard in
 * `sve/Types.h`) and the compilation's fixed width otherwise. Wider runtime
 * VLs only add subword powers above this floor; instantiating a power below it
 * would trip the backend's "subword contains no lanes" static_assert, so the
 * visitor must never reach past this floor merely to cover 1-lane shapes.
 */
template <typename T>
inline constexpr vecops::nint_t minimum_scalable_word_bytes =
#if defined(CPU_CAPABILITY_SVE) && !defined(HAS_FIXED_SVE_BITS)
    16;
#elif defined(CPU_CAPABILITY_SVE) && defined(HAS_FIXED_SVE_BITS)
    FIXED_SVE_BITS / 8;
#else
    VEC_WIDTH / 8;
#endif

template <typename T>
inline constexpr int minimum_scalable_power =
    -floor_log2(minimum_scalable_word_bytes<T> /
                static_cast<vecops::nint_t>(sizeof(T)));

inline constexpr int maximum_scalable_power = VEC_MAX_POW;

static_assert(floor_log2(16) == 4);
static_assert(floor_log2(1) == 0);
static_assert(floor_log2(64) == 6);
static_assert(minimum_scalable_power<vecops::int8_t> <= maximum_scalable_power);
static_assert(minimum_scalable_power<vecops::float64_t> <= maximum_scalable_power);

/** Native word lane count of T under the actual runtime vector length. */
template <typename T>
inline vecops::nint_t runtime_word_lanes() {
  return vecops::vec::native_word_size(vecops::vec::ScalableTag<T, 0>{});
}

template <typename T, int Power, int Last, typename Visitor>
void visit_scalable_powers(Visitor& visitor) {
  visitor.template operator()<vecops::vec::ScalableTag<T, Power>>();
  if constexpr (Power < Last)
    visit_scalable_powers<T, Power + 1, Last>(visitor);
}

template <typename From, typename To, int Power, int Last, typename Visitor>
void visit_scalable_conversion_powers(Visitor& visitor) {
  using FromTag = vecops::vec::ScalableTag<From, Power>;
  using ToTag = vecops::vec::Rebind<To, FromTag>;
  constexpr int to_power = vecops::vec::scale_power_v<ToTag>;
  if constexpr (
      to_power >= minimum_scalable_power<To> &&
      to_power <= maximum_scalable_power)
    visitor.template operator()<FromTag, ToTag>();
  if constexpr (Power < Last)
    visit_scalable_conversion_powers<From, To, Power + 1, Last>(visitor);
}

template <typename From, typename To, vecops::nint_t N, typename Visitor>
void visit_fixed_conversion_powers(Visitor& visitor) {
  using FromTag = vecops::vec::FixedTag<From, N>;
  using ToTag = vecops::vec::Rebind<To, FromTag>;
  constexpr auto from_words = vecops::vec::num_words(FromTag{});
  constexpr auto to_words = vecops::vec::num_words(ToTag{});
  if constexpr (from_words <= 32 && to_words <= 32)
    visitor.template operator()<FromTag, ToTag>();
  if constexpr (from_words < 32 && to_words < 32)
    visit_fixed_conversion_powers<From, To, N * 2>(visitor);
}

/** Counts actual visitor invocations for the scalable enumerators. */
template <typename Visitor>
struct SingleShapeCountingVisitor {
  Visitor& visitor;
  int& visits;
  template <typename Tag>
  void operator()() {
    ++visits;
    visitor.template operator()<Tag>();
  }
};

template <typename Visitor>
struct PairShapeCountingVisitor {
  Visitor& visitor;
  int& visits;
  template <typename FromTag, typename ToTag>
  void operator()() {
    ++visits;
    visitor.template operator()<FromTag, ToTag>();
  }
};

} // namespace details

/**
 * Visits every backend-supported scalable shape.
 *
 * The enumeration starts at the architectural minimum word size, so it
 * includes one-lane subwords wherever the backend can express them and never
 * instantiates a below-floor power (which would be an illegal tag). The
 * wrapper asserts that at least one shape was visited so a mis-scaled helper
 * cannot silently pass a test.
 */
template <typename T, typename Visitor>
void for_each_scalable_shape(Visitor&& visitor) {
  auto& stable_visitor = visitor;
  int visits = 0;
  details::SingleShapeCountingVisitor<Visitor> counting{stable_visitor, visits};
  details::visit_scalable_powers<
      T, details::minimum_scalable_power<T>,
      details::maximum_scalable_power>(counting);
  EXPECT_GT(visits, 0) << "scalable shape visitor invoked no shapes";
}

/** Visits every scalable From/To pair whose two representations are supported. */
template <typename From, typename To, typename Visitor>
void for_each_scalable_conversion_shape(Visitor&& visitor) {
  auto& stable_visitor = visitor;
  int visits = 0;
  details::PairShapeCountingVisitor<Visitor> counting{stable_visitor, visits};
  details::visit_scalable_conversion_powers<
      From, To, details::minimum_scalable_power<From>,
      details::maximum_scalable_power>(counting);
  EXPECT_GT(visits, 0) << "scalable conversion visitor invoked no shapes";
}

/** Shapes on which every orthogonal Options population is instantiated. */
template <vecops::vec::VectorTag Tag>
inline constexpr bool exhaustive_options_shape = [] {
  if constexpr (vecops::vec::is_scalable_tag_v<Tag>) {
    using T = vecops::vec::ElementOf<Tag>;
    constexpr int power = vecops::vec::scale_power_v<Tag>;
    return power == details::minimum_scalable_power<T> ||
        power == 0 || power == details::maximum_scalable_power;
  } else {
    return true;
  }
}();

/**
 * Visits every legal power-of-two FixedTag extent through 32 physical words.
 *
 * Sizeless SVE cannot materialize a FixedTag Vec, so the enumeration is
 * compiled out there; on every other backend it is guaranteed to invoke the
 * visitor at least once.
 */
template <typename From, typename To, typename Visitor>
void for_each_fixed_conversion_shape(Visitor&& visitor) {
#if !defined(CPU_CAPABILITY_SVE) || defined(HAS_FIXED_SVE_BITS)
  auto& stable_visitor = visitor;
  int visits = 0;
  details::PairShapeCountingVisitor<Visitor> counting{stable_visitor, visits};
  details::visit_fixed_conversion_powers<From, To, 1>(counting);
  EXPECT_GT(visits, 0) << "fixed conversion visitor invoked no shapes";
#else
  (void)visitor; // sizeless SVE has no FixedTag Vec representation
#endif
}

} // namespace vec_test

#endif // VECOPS_TESTS_VEC_SHAPES_H
