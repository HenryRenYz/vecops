// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

#include "vecops/vec/Memory.h"
#include "vec/support/Shapes.h"
#include "vec/support/VectorCalls.h"
#include "vec/support/TestPlatform.h"

namespace vec_test::memory_cases {
namespace vec = vecops::vec;

template <typename T>
void run_consecutive_memory_test();
enum class IndexedLoadRange { Subword, UpToFourWords, EightAndSixteenWords };
enum class IndexedLoadCase {
  Index32,
  Index32NonTemporal,
  StaticStride,
  DynamicStride,
  MaskedIndex32,
  Index64,
  Index64NonTemporal,
  Scale1,
  Scale2,
  Scale4,
  Scale8,
};

template <typename T, IndexedLoadRange Range>
void run_indexed_loads_test();
template <typename T, IndexedLoadCase Case>
void run_widest_indexed_load_test();
template <typename T>
void run_indexed_stores_test();
template <typename T>
void run_filtered_access_test();
template <typename T>
void run_filtered_indexed_access_test();
template <typename T>
void run_fixed_sve_memory_test();
void run_repeated_addressing_test();
void run_first_counts_test();
void run_initializer_list_test();

namespace case_details {

template <typename T>
T memory_value(int seed) {
  if constexpr (std::same_as<T, vecops::bfloat16_t>) {
    const float scalar = static_cast<float>(seed) + 0.25F;
    const uint32_t bits = ::vecops::bitcast<uint32_t>(scalar);
    const uint32_t bias = ((bits >> 16) & 1U) + uint32_t{0x7fff};
    return vecops::bfloat16_t::from_bits(
        static_cast<uint16_t>((bits + bias) >> 16));
  }
  else if constexpr (std::same_as<T, vecops::float16_t>)
    return T(static_cast<float>(seed) + 0.25F);
  else if constexpr (std::floating_point<T>)
    return static_cast<T>(seed) + static_cast<T>(0.25);
  else if constexpr (std::signed_integral<T>)
    return static_cast<T>((seed % 61) - 30);
  else
    return static_cast<T>((seed * 3 + 1) % 127);
}

template <bool FullOptions = true, vec::VectorTag Tag>
void verify_memory_shape(Tag tag) {
  using T = vec::ElementOf<Tag>;
  constexpr std::size_t capacity = 4096;
  ASSERT_LT(static_cast<std::size_t>(vec::size(tag) + 2), capacity);
  // mem::aligned promises vec::memory_alignment(tag) byte alignment. On a
  // fixed SVE word that is not a power of two (e.g. 48 bytes for a 384-bit
  // word) no C++ allocation can satisfy the precondition, so the aligned case
  // is skipped rather than given an impossible address.
  if (!vec_test::has_power_of_two_memory_alignment(tag)) {
    GTEST_SKIP() << "mem::aligned contract is "
                 << vec_test::runtime_alignment(tag)
                 << " bytes (not a power of two); no satisfiable aligned "
                    "address for this geometry";
  }
  // The mem::aligned contract grows past 64 bytes on wide VLA SVE; alignas(64)
  // would under-promise there.
  const std::size_t alignment = vec_test::runtime_alignment(tag);
  vec_test::AlignedBuffer<T> input(capacity, alignment);
  vec_test::AlignedBuffer<T> output(capacity, alignment);
  for (std::size_t lane = 0; lane < capacity; ++lane) {
    input[lane] = memory_value<T>(static_cast<int>(lane + 3));
    output[lane] = memory_value<T>(901);
  }

  const auto unaligned = vec::load(tag, input.data() + 1);
  const auto aligned = vec::load(tag, input.data(), vec::mem::aligned);
  const auto explicit_unmasked =
      vec::load(tag, input.data(), vec::opt::unmasked);
  for (vecops::nint_t lane = 0; lane < vec::size(tag); ++lane) {
    EXPECT_TRUE(vec_test::values_identical(
        input[static_cast<std::size_t>(lane + 1)],
        vec::get(tag, unaligned, lane)));
    EXPECT_TRUE(vec_test::values_identical(
        input[static_cast<std::size_t>(lane)],
        vec::get(tag, aligned, lane)));
    EXPECT_TRUE(vec_test::values_identical(
        vec::get(tag, aligned, lane),
        vec::get(tag, explicit_unmasked, lane)));
  }

  vec::store(tag, output.data() + 1, unaligned);
  for (vecops::nint_t lane = 0; lane < vec::size(tag); ++lane) {
    EXPECT_TRUE(vec_test::values_identical(
        input[static_cast<std::size_t>(lane + 1)],
        output[static_cast<std::size_t>(lane + 1)]));
  }
  EXPECT_TRUE(vec_test::values_identical(memory_value<T>(901), output[0]));

  std::fill(output.begin(), output.end(), memory_value<T>(901));
  vec::store(
      tag, output.data(), explicit_unmasked, vec::opt::unmasked);
  for (vecops::nint_t lane = 0; lane < vec::size(tag); ++lane) {
    EXPECT_TRUE(vec_test::values_identical(
        input[static_cast<std::size_t>(lane)],
        output[static_cast<std::size_t>(lane)]));
  }

  if constexpr (!FullOptions) return;
  auto mask = vec::mfalse(tag);
  auto vector_merge = vec::zeros(tag);
  for (vecops::nint_t lane = 0; lane < vec::size(tag); ++lane) {
    mask = vec::set(tag, mask, lane, lane % 3 != 0);
    vector_merge = vec::set(
        tag, vector_merge, lane, memory_value<T>(lane + 500));
  }
  const T scalar_merge = memory_value<T>(777);
  const auto zero = vec::load(
      tag, input.data(), vec::opt::masked(mask), vec::opt::zero);
  const auto scalar = vec::load(
      tag, input.data(), vec::opt::merge(scalar_merge),
      vec::opt::masked(mask));
  const auto vector = vec::load(
      tag, input.data(), vec::opt::masked(mask),
      vec::opt::merge(vector_merge));
  for (vecops::nint_t lane = 0; lane < vec::size(tag); ++lane) {
    const bool active = lane % 3 != 0;
    EXPECT_TRUE(vec_test::values_identical(
        active ? input[static_cast<std::size_t>(lane)] : T{},
        vec::get(tag, zero, lane)));
    EXPECT_TRUE(vec_test::values_identical(
        active ? input[static_cast<std::size_t>(lane)] : scalar_merge,
        vec::get(tag, scalar, lane)));
    EXPECT_TRUE(vec_test::values_identical(
        active ? input[static_cast<std::size_t>(lane)]
               : vec::get(tag, vector_merge, lane),
        vec::get(tag, vector, lane)));
  }
  const std::array<vecops::nint_t, 4> first_counts{
      0, 1, std::max<vecops::nint_t>(0, vec::size(tag) - 1), vec::size(tag)};
  for (const auto first_count : first_counts) {
    const auto first = vec::load(
        tag, input.data(), vec::opt::first(first_count),
        vec::opt::merge(scalar_merge));
    for (vecops::nint_t lane = 0; lane < vec::size(tag); ++lane)
      EXPECT_TRUE(vec_test::values_identical(
          lane < first_count ? input[static_cast<std::size_t>(lane)]
                             : scalar_merge,
          vec::get(tag, first, lane))) << "first=" << first_count;
  }

  std::fill(output.begin(), output.end(), memory_value<T>(901));
  vec::store(tag, output.data(), vector, vec::opt::masked(mask));
  for (vecops::nint_t lane = 0; lane < vec::size(tag); ++lane) {
    const T expected = lane % 3 != 0
        ? vec::get(tag, vector, lane) : memory_value<T>(901);
    EXPECT_TRUE(vec_test::values_identical(
        expected, output[static_cast<std::size_t>(lane)]));
  }

  const auto filtered_stream = vec::load(
      tag, input.data(), vec::mem::non_temporal,
      vec::opt::masked(mask), vec::opt::merge(vector_merge));
  for (vecops::nint_t lane = 0; lane < vec::size(tag); ++lane) {
    EXPECT_TRUE(vec_test::values_identical(
        vec::get(tag, vector, lane),
        vec::get(tag, filtered_stream, lane)));
  }

  std::fill(output.begin(), output.end(), memory_value<T>(901));
  vec::store(
      tag, output.data(), vector, vec::mem::non_temporal,
      vec::opt::masked(mask));
  for (vecops::nint_t lane = 0; lane < vec::size(tag); ++lane) {
    const T expected = lane % 3 != 0
        ? vec::get(tag, vector, lane) : memory_value<T>(901);
    EXPECT_TRUE(vec_test::values_identical(
        expected, output[static_cast<std::size_t>(lane)]));
  }

  for (const auto first_count : first_counts) {
    std::fill(output.begin(), output.end(), memory_value<T>(901));
    vec::store(tag, output.data(), aligned, vec::opt::first(first_count));
    for (vecops::nint_t lane = 0; lane < vec::size(tag); ++lane) {
      const T expected = lane < first_count
          ? vec::get(tag, aligned, lane) : memory_value<T>(901);
      EXPECT_TRUE(vec_test::values_identical(
          expected, output[static_cast<std::size_t>(lane)]));
    }
  }

  const auto streamed = vec::load(
      tag, input.data(), vec::mem::aligned, vec::mem::non_temporal);
  vec::store(
      tag, output.data(), streamed,
      vec::mem::aligned, vec::mem::non_temporal);
  for (vecops::nint_t lane = 0; lane < vec::size(tag); ++lane) {
    EXPECT_TRUE(vec_test::values_identical(
        input[static_cast<std::size_t>(lane)],
        output[static_cast<std::size_t>(lane)]));
  }
}

template <int Scale, vec::VectorTag Tag>
void verify_scaled_indexed_load(Tag tag) {
  using T = vec::ElementOf<Tag>;
  using IndexTag = vec::Rebind<int32_t, Tag>;
  const auto lanes = static_cast<std::size_t>(vec::size(tag));
  const auto last_index = (lanes - 1) * 16 + 9;
  const auto bytes = last_index * Scale + sizeof(T);
  std::vector<std::byte> storage(bytes);
  std::vector<int32_t> index_values(lanes);
  for (vecops::nint_t lane = 0; lane < vec::size(tag); ++lane) {
    const int32_t index = static_cast<int32_t>(lane * 16 + 9);
    index_values[static_cast<std::size_t>(lane)] = index;
    const T expected = memory_value<T>(static_cast<int>(lane + 81));
    std::memcpy(
        storage.data() + static_cast<std::size_t>(index * Scale),
        &expected, sizeof(expected));
  }
  const auto indices = invoke_vector(vec::load, IndexTag{}, index_values.data());
  const auto loaded = invoke_vector(vec::load,
      tag, reinterpret_cast<const T*>(storage.data()),
      vec::indexed(indices, vec::scale<Scale>));
  for (vecops::nint_t lane = 0; lane < vec::size(tag); ++lane) {
    EXPECT_TRUE(vec_test::values_identical(
        memory_value<T>(static_cast<int>(lane + 81)),
        invoke_vector(vec::get, tag, loaded, lane)));
  }
}

template <typename Index, vec::VectorTag Tag>
inline constexpr bool memory_index_shape_supported = [] {
#if defined(CPU_CAPABILITY_SVE) && !defined(HAS_FIXED_SVE_BITS)
  return vec::scale_power_v<vec::Rebind<Index, Tag>> <= 2;
#else
  return true;
#endif
}();

template <IndexedLoadCase Case, vec::VectorTag Tag>
void verify_indexed_load(Tag tag) {
  if constexpr (Case == IndexedLoadCase::Scale1) {
    verify_scaled_indexed_load<1>(tag);
  } else if constexpr (Case == IndexedLoadCase::Scale2) {
    verify_scaled_indexed_load<2>(tag);
  } else if constexpr (Case == IndexedLoadCase::Scale4) {
    verify_scaled_indexed_load<4>(tag);
  } else if constexpr (Case == IndexedLoadCase::Scale8) {
    verify_scaled_indexed_load<8>(tag);
  } else {
    using T = vec::ElementOf<Tag>;
    constexpr bool wide_index = Case == IndexedLoadCase::Index64 ||
                                Case == IndexedLoadCase::Index64NonTemporal;
    using Index = std::conditional_t<wide_index, int64_t, int32_t>;
    if constexpr (memory_index_shape_supported<Index, Tag>) {
      const auto lanes = static_cast<std::size_t>(vec::size(tag));
      const auto capacity = std::max<std::size_t>(20, (lanes - 1) * 7 + 4);
      std::vector<T> input(capacity);
      for (std::size_t i = 0; i < capacity; ++i)
        input[i] = memory_value<T>(static_cast<int>(i + 17));

      if constexpr (Case == IndexedLoadCase::StaticStride ||
                    Case == IndexedLoadCase::DynamicStride) {
        const auto stride = [] {
          if constexpr (Case == IndexedLoadCase::StaticStride)
            return vec::strided(vecops::meta::cint<7>);
          else
            return vec::strided(vecops::meta::dyn<1>(7));
        }();
        const auto loaded = invoke_vector(vec::load, tag, input.data(), stride);
        for (std::size_t lane = 0; lane < lanes; ++lane)
          EXPECT_TRUE(vec_test::values_identical(
              input[lane * 7], invoke_vector(vec::get, tag, loaded, lane)));
      } else {
        using IndexTag = vec::Rebind<Index, Tag>;
        std::vector<Index> offsets(lanes);
        for (std::size_t lane = 0; lane < lanes; ++lane)
          offsets[lane] = static_cast<Index>(lane * 7 + 3);
        const auto indices = invoke_vector(vec::load, IndexTag{}, offsets.data());
        const auto addressing = vec::indexed(indices);
        const T merge = memory_value<T>(701);
        const auto loaded = [&]() VECOPS_INLINE_LAMBDA {
          if constexpr (Case == IndexedLoadCase::MaskedIndex32) {
            auto mask = vec::mfalse(tag);
            for (std::size_t lane = 0; lane < lanes; ++lane)
              mask = vec::set(tag, mask, lane, lane % 2 == 0);
            return invoke_vector(
                vec::load, tag, input.data(), addressing,
                vec::opt::masked(mask), vec::opt::merge(merge));
          } else if constexpr (Case == IndexedLoadCase::Index32NonTemporal ||
                               Case == IndexedLoadCase::Index64NonTemporal) {
            return invoke_vector(vec::load, tag, input.data(), addressing, vec::mem::non_temporal);
          } else {
            return invoke_vector(vec::load, tag, input.data(), addressing);
          }
        }();
        for (std::size_t lane = 0; lane < lanes; ++lane) {
          const T expected = Case == IndexedLoadCase::MaskedIndex32 && lane % 2 != 0
              ? merge : input[static_cast<std::size_t>(offsets[lane])];
          EXPECT_TRUE(vec_test::values_identical(expected, invoke_vector(vec::get, tag, loaded, lane)));
        }
      }
    }
  }
}

template <int Scale, vec::VectorTag Tag>
void verify_scaled_indexed_store(Tag tag) {
  using T = vec::ElementOf<Tag>;
  using IndexTag = vec::Rebind<int32_t, Tag>;
  const auto lanes = static_cast<std::size_t>(vec::size(tag));
  const auto last_index = (lanes - 1) * 16 + 9;
  const auto bytes = last_index * Scale + sizeof(T);
  std::vector<std::byte> storage(bytes);
  std::vector<int32_t> index_values(lanes);
  std::vector<T> values(lanes);
  for (vecops::nint_t lane = 0; lane < vec::size(tag); ++lane) {
    index_values[static_cast<std::size_t>(lane)] =
        static_cast<int32_t>(lane * 16 + 9);
    values[static_cast<std::size_t>(lane)] =
        memory_value<T>(static_cast<int>(lane + 181));
  }
  const auto indices = vec::load(IndexTag{}, index_values.data());
  const auto stored = vec::load(tag, values.data());
  vec::store(
      tag, reinterpret_cast<T*>(storage.data()), stored,
      vec::indexed(indices, vec::scale<Scale>));
  for (vecops::nint_t lane = 0; lane < vec::size(tag); ++lane) {
    T actual;
    std::memcpy(
        &actual,
        storage.data() + static_cast<std::size_t>(
                             index_values[static_cast<std::size_t>(lane)] *
                             Scale),
        sizeof(actual));
    EXPECT_TRUE(vec_test::values_identical(
        values[static_cast<std::size_t>(lane)], actual));
  }
}

template <vec::VectorTag Tag>
void verify_indexed_stores(Tag tag) {
  using T = vec::ElementOf<Tag>;
  const auto lanes = static_cast<std::size_t>(vec::size(tag));
  const auto capacity = std::max<std::size_t>(20, (lanes - 1) * 7 + 4);
  const T untouched = memory_value<T>(991);
  std::vector<T> values(lanes);
  std::vector<T> output(capacity);
  std::vector<int32_t> indices32_values(lanes);
  std::vector<int64_t> indices64_values(lanes);
  for (vecops::nint_t lane = 0; lane < vec::size(tag); ++lane) {
    values[static_cast<std::size_t>(lane)] =
        memory_value<T>(static_cast<int>(lane + 271));
    const auto index = lane * 7 + 3;
    indices32_values[static_cast<std::size_t>(lane)] =
        static_cast<int32_t>(index);
    indices64_values[static_cast<std::size_t>(lane)] =
        static_cast<int64_t>(index);
  }
  const auto value = vec::load(tag, values.data());
  using I32Tag = vec::Rebind<int32_t, Tag>;
  const auto indices32 = vec::load(I32Tag{}, indices32_values.data());
  auto mask = vec::mfalse(tag);
  for (vecops::nint_t lane = 0; lane < vec::size(tag); ++lane)
    mask = vec::set(tag, mask, lane, lane % 2 == 0);

  std::fill(output.begin(), output.end(), untouched);
  vec::store(tag, output.data(), value, vec::indexed(indices32));
  for (vecops::nint_t lane = 0; lane < vec::size(tag); ++lane)
    EXPECT_TRUE(vec_test::values_identical(
        values[static_cast<std::size_t>(lane)],
        output[static_cast<std::size_t>(indices32_values[lane])]));

  std::fill(output.begin(), output.end(), untouched);
  std::vector<int32_t> duplicate_index_values(lanes, 19);
  const auto duplicate_indices =
      vec::load(I32Tag{}, duplicate_index_values.data());
  vec::store(tag, output.data(), value, vec::indexed(duplicate_indices));
  // The write order for duplicate scatter indices is not part of the contract
  // (docs/Vec.md), so the slot must merely hold one of the values written by
  // some lane, not specifically the last lane's.
  bool duplicate_matches_a_lane = false;
  for (vecops::nint_t lane = 0; lane < vec::size(tag); ++lane) {
    if (vec_test::values_identical(values[static_cast<std::size_t>(lane)],
                                   output[19]))
      duplicate_matches_a_lane = true;
  }
  EXPECT_TRUE(duplicate_matches_a_lane)
      << "duplicate scatter slot is not any written lane value";
  for (std::size_t i = 0; i < output.size(); ++i) {
    if (i != 19) {
      EXPECT_TRUE(vec_test::values_identical(untouched, output[i]))
          << "duplicate scatter wrote an unrelated slot " << i;
    }
  }

  std::fill(output.begin(), output.end(), untouched);
  vec::store(
      tag, output.data(), value, vec::indexed(indices32),
      vec::opt::masked(mask), vec::mem::non_temporal);
  for (vecops::nint_t lane = 0; lane < vec::size(tag); ++lane)
    EXPECT_TRUE(vec_test::values_identical(
        lane % 2 == 0 ? values[static_cast<std::size_t>(lane)] : untouched,
        output[static_cast<std::size_t>(indices32_values[lane])]));

  std::fill(output.begin(), output.end(), untouched);
  vec::store(tag, output.data(), value, vec::strided(vecops::meta::cint<7>));
  for (vecops::nint_t lane = 0; lane < vec::size(tag); ++lane)
    EXPECT_TRUE(vec_test::values_identical(
        values[static_cast<std::size_t>(lane)],
        output[static_cast<std::size_t>(lane * 7)]));

  std::fill(output.begin(), output.end(), untouched);
  vec::store(
      tag, output.data(), value,
      vec::strided(vecops::meta::dyn<1>(7)));
  for (vecops::nint_t lane = 0; lane < vec::size(tag); ++lane)
    EXPECT_TRUE(vec_test::values_identical(
        values[static_cast<std::size_t>(lane)],
        output[static_cast<std::size_t>(lane * 7)]));

  if constexpr (memory_index_shape_supported<int64_t, Tag>) {
    using I64Tag = vec::Rebind<int64_t, Tag>;
    const auto indices64 = vec::load(I64Tag{}, indices64_values.data());
    std::fill(output.begin(), output.end(), untouched);
    vec::store(tag, output.data(), value, vec::indexed(indices64));
    for (vecops::nint_t lane = 0; lane < vec::size(tag); ++lane)
      EXPECT_TRUE(vec_test::values_identical(
          values[static_cast<std::size_t>(lane)],
          output[static_cast<std::size_t>(indices64_values[lane])]));
  }

  verify_scaled_indexed_store<1>(tag);
  verify_scaled_indexed_store<2>(tag);
  verify_scaled_indexed_store<4>(tag);
  verify_scaled_indexed_store<8>(tag);
}

} // namespace case_details

using namespace case_details;

template <typename T>
void run_consecutive_memory_test() {
  vec_test::for_each_scalable_shape<T>([]<vec::VectorTag Tag>() {
    verify_memory_shape<vec_test::exhaustive_options_shape<Tag>>(Tag{});
  });
}

template <typename T, int Power, IndexedLoadCase... Cases>
void run_indexed_load_cases() {
  if constexpr (
      Power >= vec_test::details::minimum_scalable_power<T> &&
      Power <= vec_test::details::maximum_scalable_power) {
    using Tag = vec::ScalableTag<T, Power>;
    if constexpr (memory_index_shape_supported<int32_t, Tag>)
      (verify_indexed_load<Cases>(Tag{}), ...);
  }
}

template <typename T, int Power>
void run_all_indexed_load_cases() {
  run_indexed_load_cases<T, Power,
      IndexedLoadCase::Index32, IndexedLoadCase::Index32NonTemporal,
      IndexedLoadCase::StaticStride, IndexedLoadCase::DynamicStride,
      IndexedLoadCase::MaskedIndex32,
      IndexedLoadCase::Index64, IndexedLoadCase::Index64NonTemporal,
      IndexedLoadCase::Scale1, IndexedLoadCase::Scale2,
      IndexedLoadCase::Scale4, IndexedLoadCase::Scale8>();
}

template <typename T, IndexedLoadRange Range>
void run_indexed_loads_test() {
  if constexpr (Range == IndexedLoadRange::Subword) {
    []<std::size_t... I>(std::index_sequence<I...>) {
      (run_all_indexed_load_cases<T, static_cast<int>(I) - 6>(), ...);
    }(std::make_index_sequence<6>{});
  } else if constexpr (Range == IndexedLoadRange::UpToFourWords) {
    run_all_indexed_load_cases<T, 0>();
    run_all_indexed_load_cases<T, 1>();
    run_all_indexed_load_cases<T, 2>();
  } else {
    run_all_indexed_load_cases<T, 3>();
    run_all_indexed_load_cases<T, 4>();
  }
}

template <typename T, IndexedLoadCase Case>
void run_widest_indexed_load_test() {
  run_indexed_load_cases<T, 5, Case>();
}

template <typename T>
void run_indexed_stores_test() {
  vec_test::for_each_scalable_shape<T>([]<vec::VectorTag Tag>() {
    if constexpr (memory_index_shape_supported<int32_t, Tag>)
      verify_indexed_stores(Tag{});
  });
}

template <typename T>
void run_filtered_access_test() {
  vec::ScalableTag<T, 0> tag;
  vec_test::GuardPageStorage guard;
  ASSERT_TRUE(guard.valid());
  const long page_size = guard.page_size();
  ASSERT_GT(page_size, 0);

  const vecops::nint_t active_count =
      std::max<vecops::nint_t>(1, vec::size(tag) / 2);
  auto* pointer = reinterpret_cast<T*>(guard.rw_end()) - active_count;
  for (vecops::nint_t lane = 0; lane < active_count; ++lane)
    pointer[lane] = memory_value<T>(lane + 11);

  auto prefix = vec::mfalse(tag);
  for (vecops::nint_t lane = 0; lane < active_count; ++lane)
    prefix = vec::set(tag, prefix, lane, true);
  const auto by_count = vec::load(
      tag, pointer, vec::opt::first(active_count));
  const auto by_mask = vec::load(
      tag, pointer, vec::opt::masked(prefix));
  for (vecops::nint_t lane = 0; lane < vec::size(tag); ++lane) {
    const T expected = lane < active_count
        ? memory_value<T>(lane + 11) : T{};
    EXPECT_TRUE(vec_test::values_identical(
        expected, vec::get(tag, by_count, lane)));
    EXPECT_TRUE(vec_test::values_identical(
        expected, vec::get(tag, by_mask, lane)));
  }

  vec::store(tag, pointer, by_count, vec::opt::first(active_count));
  vec::store(tag, pointer, by_mask, vec::opt::masked(prefix));
}

template <typename T, typename Index>
void verify_filtered_indexed_access() {
  using Tag = vec::ScalableTag<T>;
  using IndexTag = vec::Rebind<Index, Tag>;
  Tag tag;
  vec_test::GuardPageStorage guard;
  ASSERT_TRUE(guard.valid());
  const long page_size = guard.page_size();
  ASSERT_GT(page_size, 0);
  auto* pointer = reinterpret_cast<T*>(guard.rw_begin());
  const int32_t protected_index = static_cast<int32_t>(page_size / sizeof(T));
  // Active lane 0 addresses the last element of the read/write page, so an
  // over-reading gather or over-writing scatter steps into the guard page and
  // faults instead of silently succeeding.
  const int32_t boundary_index = protected_index - 1;
  // Inactive lanes address a valid, observable sentinel slot: a masked access
  // must leave it byte-for-byte untouched.
  const int32_t inactive_index = protected_index - 2;
  std::array<Index, 4096> index_values{};
  ASSERT_LT(static_cast<std::size_t>(vec::size(tag)), index_values.size());
  const vecops::nint_t active_count =
      std::max<vecops::nint_t>(1, vec::size(tag) / 2);
  auto mask = vec::mfalse(tag);
  const T inactive_sentinel = memory_value<T>(909);
  pointer[inactive_index] = inactive_sentinel;
  for (vecops::nint_t lane = 0; lane < vec::size(tag); ++lane) {
    const bool active = lane < active_count;
    auto& index = index_values[static_cast<std::size_t>(lane)];
    index = active ? (lane == 0 ? boundary_index : lane) : inactive_index;
    if constexpr (sizeof(Index) == 8) {
      if (!active && lane % 3 == 1) index = std::numeric_limits<Index>::max();
      if (!active && lane % 3 == 2) index = std::numeric_limits<Index>::min();
    }
    mask = vec::set(tag, mask, lane, active);
    if (active)
      pointer[index_values[static_cast<std::size_t>(lane)]] =
          memory_value<T>(lane + 11);
  }
  const auto indices = vec::load(IndexTag{}, index_values.data());

  const auto loaded = vec::load(
      tag, pointer, vec::indexed(indices), vec::opt::masked(mask));
  for (vecops::nint_t lane = 0; lane < vec::size(tag); ++lane) {
    const T expected =
        lane < active_count ? memory_value<T>(lane + 11) : T{};
    EXPECT_TRUE(
        vec_test::values_identical(expected, vec::get(tag, loaded, lane)))
        << "loaded lane=" << lane;
  }

  auto updated = vec::zeros(tag);
  for (vecops::nint_t lane = 0; lane < vec::size(tag); ++lane)
    updated = vec::set(tag, updated, lane, memory_value<T>(lane + 301));
  vec::store(
      tag, pointer, updated, vec::indexed(indices), vec::opt::masked(mask));
  for (vecops::nint_t lane = 0; lane < vec::size(tag); ++lane) {
    if (lane < active_count) {
      EXPECT_TRUE(vec_test::values_identical(
          vec::get(tag, updated, lane),
          pointer[static_cast<std::size_t>(index_values[lane])]))
          << "stored lane=" << lane;
    }
  }
  EXPECT_TRUE(
      vec_test::values_identical(inactive_sentinel, pointer[inactive_index]))
      << "masked indexed store wrote an inactive address";
}

template <typename T>
void run_filtered_indexed_access_test() {
  verify_filtered_indexed_access<T, int32_t>();
#if defined(ARCH_X86_FAMILY)
  if constexpr (sizeof(T) < 4)
    verify_filtered_indexed_access<T, int64_t>();
#endif
}


#if defined(CPU_CAPABILITY_SVE) && defined(HAS_FIXED_SVE_BITS)
template <typename T>
void run_fixed_sve_memory_test() {
  if constexpr (!std::same_as<T, vecops::float32_t>) {
    GTEST_SKIP() << "f32 is the representative >4-word memory type";
  } else {
    constexpr vecops::nint_t word_lanes =
        FIXED_SVE_BITS / 8 / static_cast<vecops::nint_t>(sizeof(T));
    constexpr vecops::nint_t lanes = static_cast<vecops::nint_t>(
        std::bit_ceil(static_cast<std::uint64_t>(word_lanes * 4 + 1)));
    using Tag = vec::FixedTag<T, lanes>;
    EXPECT_GT(vec::num_words(Tag{}), 4);
    verify_memory_shape<false>(Tag{});
    verify_indexed_load<IndexedLoadCase::Index32>(Tag{});
    verify_indexed_load<IndexedLoadCase::Index32NonTemporal>(Tag{});
    verify_indexed_load<IndexedLoadCase::StaticStride>(Tag{});
    verify_indexed_load<IndexedLoadCase::DynamicStride>(Tag{});
    verify_indexed_load<IndexedLoadCase::MaskedIndex32>(Tag{});
    verify_indexed_load<IndexedLoadCase::Index64>(Tag{});
    verify_indexed_load<IndexedLoadCase::Index64NonTemporal>(Tag{});
    verify_indexed_load<IndexedLoadCase::Scale1>(Tag{});
    verify_indexed_load<IndexedLoadCase::Scale2>(Tag{});
    verify_indexed_load<IndexedLoadCase::Scale4>(Tag{});
    verify_indexed_load<IndexedLoadCase::Scale8>(Tag{});
    verify_indexed_stores(Tag{});
  }
}
#endif

} // namespace vec_test::memory_cases
