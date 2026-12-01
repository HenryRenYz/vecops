// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <typeinfo>
#include <vector>

#include "vecops/vec/ConversionMemory.h"
#include "vecops/util/ScalarConvert.h"
#include "vec/support/Shapes.h"
#include "vec/support/TestPlatform.h"

namespace vec = vecops::vec;

namespace {

#if !defined(CPU_CAPABILITY_SVE) || defined(HAS_FIXED_SVE_BITS)
template <typename Tag, typename From, typename... Options>
concept AcceptsLoadConvert = requires(
    Tag tag, const From* pointer, Options... options) {
  vec::load_convert(tag, pointer, options...);
};

template <typename Tag, typename To, typename... Options>
concept AcceptsStoreConvert = requires(
    Tag tag, To* pointer, vec::Vec<Tag> value, Options... options) {
  vec::store_convert(tag, pointer, value, options...);
};

using ConstraintTag = vec::FixedTag<int32_t, 8>;
using ConstraintMemoryTag = vec::Rebind<int16_t, ConstraintTag>;
using ConstraintIndices = vec::Vec<vec::Rebind<int32_t, ConstraintTag>>;
using ConstraintIndexed = vec::opt::Indexed<ConstraintIndices>;
// Cross a physical-word boundary so the negative check remains meaningful on
// fixed-length SVE, where all one-word i32 FixedTags share SVEFixedVector<i32>
// and therefore intentionally erase their subword logical extent.
using WrongConstraintIndices = vec::Vec<vec::FixedTag<int32_t, 32>>;
using WrongConstraintIndexed = vec::opt::Indexed<WrongConstraintIndices>;
static_assert(AcceptsLoadConvert<ConstraintTag, int16_t>);
static_assert(AcceptsLoadConvert<ConstraintTag, int16_t, ConstraintIndexed>);
static_assert(AcceptsStoreConvert<ConstraintTag, int16_t, ConstraintIndexed>);
static_assert(AcceptsLoadConvert<
              ConstraintTag, int16_t, decltype(vec::strided(3))>);
static_assert(!AcceptsLoadConvert<
              ConstraintTag, int16_t, ConstraintIndexed,
              vec::mem::Aligned>);
static_assert(!AcceptsStoreConvert<
              ConstraintTag, int16_t, ConstraintIndexed,
              decltype(vec::strided(3))>);
static_assert(!AcceptsLoadConvert<
              ConstraintTag, int16_t, WrongConstraintIndexed>);
static_assert(AcceptsLoadConvert<
              ConstraintTag, int16_t, vec::cvt::Ordered,
              vec::cvt::Saturate, vec::mem::Aligned,
              vec::mem::NonTemporal>);
static_assert(!AcceptsLoadConvert<
              ConstraintTag, int16_t, vec::mem::Split>);
static_assert(!AcceptsLoadConvert<
              ConstraintTag, int16_t, vec::cvt::Ordered,
              vec::cvt::Unordered>);
static_assert(!AcceptsLoadConvert<
              ConstraintTag, int16_t, vec::opt::Zero>);
static_assert(AcceptsLoadConvert<
              ConstraintTag, int16_t, vec::opt::First,
              vec::opt::ScalarMerge<int32_t>>);
#if !defined(CPU_CAPABILITY_SVE)
// SVE predicates with the same physical shape intentionally share one raw
// type, so a Mask does not retain enough Tag identity for this negative
// compile-time check. Explicit source/destination Tags still drive dispatch.
static_assert(!AcceptsLoadConvert<
              ConstraintTag, int16_t,
              vec::opt::Masked<vec::Mask<ConstraintMemoryTag>>>);
#endif
static_assert(AcceptsLoadConvert<
              ConstraintTag, int16_t, vec::cvt::Unordered,
              vec::opt::Masked<vec::Mask<ConstraintMemoryTag>>>);
static_assert(!AcceptsStoreConvert<
              ConstraintTag, int16_t, vec::opt::Zero>);
static_assert(AcceptsStoreConvert<
              ConstraintTag, int16_t, vec::mem::Split>);
static_assert(AcceptsStoreConvert<
              ConstraintTag, int16_t, vec::mem::Split,
              vec::mem::Aligned>);
static_assert(AcceptsStoreConvert<
              ConstraintTag, int16_t, vec::mem::Split,
              vec::mem::Aligned, vec::mem::NonTemporal>);
static_assert(!AcceptsStoreConvert<
              ConstraintTag, int16_t, vec::mem::Split,
              vec::cvt::Wrap>);
static_assert(!AcceptsStoreConvert<
              ConstraintTag, float, vec::cvt::Wrap>);
#endif

} // namespace
