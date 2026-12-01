// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT

#include "MemoryCases.h"

namespace vec_test::memory_cases {

void run_repeated_addressing_test() {
  using Tag = vec::ScalableTag<int32_t>;
  using IndexTag = vec::Rebind<int32_t, Tag>;
  constexpr std::size_t capacity = 4096;
  std::array<int32_t, capacity> input{};
  std::array<int32_t, capacity> output{};
  std::array<int32_t, capacity> index_values{};
  for (std::size_t i = 0; i < capacity; ++i)
    input[i] = static_cast<int32_t>(i * 13 + 7);
  const auto zero_stride = vec::load(Tag{}, input.data(), vec::strided(0));
  auto* reverse_base = input.data() + vec::size(Tag{}) - 1;
  const auto negative_stride = vec::load(
      Tag{}, reverse_base, vec::strided(-1));
  for (vecops::nint_t lane = 0; lane < vec::size(Tag{}); ++lane) {
    EXPECT_EQ(input[0], vec::get(Tag{}, zero_stride, lane));
    EXPECT_EQ(input[static_cast<std::size_t>(vec::size(Tag{}) - 1 - lane)],
              vec::get(Tag{}, negative_stride, lane));
    index_values[static_cast<std::size_t>(lane)] = lane % 3 == 0
        ? 0 : static_cast<int32_t>(vec::size(Tag{}) - 1 - lane);
  }
  const auto indices = vec::load(IndexTag{}, index_values.data());
  const auto indexed = vec::load(Tag{}, input.data(), vec::indexed(indices));
  for (vecops::nint_t lane = 0; lane < vec::size(Tag{}); ++lane)
    EXPECT_EQ(input[static_cast<std::size_t>(index_values[lane])],
              vec::get(Tag{}, indexed, lane));
  const auto values = vec::load(Tag{}, input.data());
  auto* reverse_output = output.data() + vec::size(Tag{}) - 1;
  vec::store(Tag{}, reverse_output, values, vec::strided(-1));
  for (vecops::nint_t lane = 0; lane < vec::size(Tag{}); ++lane)
    EXPECT_EQ(input[static_cast<std::size_t>(lane)],
              output[static_cast<std::size_t>(vec::size(Tag{}) - 1 - lane)]);
}

void run_first_counts_test() {
  using Tag = vec::ScalableTag<int32_t>;
  std::array<int32_t, 4096> storage{};
  for (vecops::nint_t lane = 0; lane < vec::size(Tag{}); ++lane)
    storage[static_cast<std::size_t>(lane)] =
        static_cast<int32_t>(lane + 11);
  const auto empty = vec::load(
      Tag{}, storage.data(), vec::opt::first(-1));
  const auto full = vec::load(
      Tag{}, storage.data(), vec::opt::first(vec::size(Tag{}) + 1));
  for (vecops::nint_t lane = 0; lane < vec::size(Tag{}); ++lane) {
    EXPECT_EQ(vec::get(Tag{}, empty, lane), 0);
    EXPECT_EQ(
        vec::get(Tag{}, full, lane),
        storage[static_cast<std::size_t>(lane)]);
  }

  std::array<int32_t, 4096> output;
  output.fill(-1);
  const auto value = vec::fill(Tag{}, int32_t{37});
  vec::store(Tag{}, output.data(), value, vec::opt::first(-1));
  for (vecops::nint_t lane = 0; lane < vec::size(Tag{}); ++lane)
    EXPECT_EQ(output[static_cast<std::size_t>(lane)], -1);
  vec::store(
      Tag{}, output.data(), value,
      vec::opt::first(vec::size(Tag{}) + 1));
  for (vecops::nint_t lane = 0; lane < vec::size(Tag{}); ++lane)
    EXPECT_EQ(output[static_cast<std::size_t>(lane)], 37);
}

void run_initializer_list_test() {
  using Tag = vec::ScalableTag<float>;
  // One logical vector never exceeds the widest runtime VL this compilation
  // can see, so the backing array is sized from MAX_VEC_WIDTH rather than a
  // literal 16 that underflows once VL grows past 512 bits.
  constexpr std::size_t max_lanes =
      static_cast<std::size_t>(MAX_VEC_WIDTH / 8) / sizeof(float);
  []<std::size_t... I>(std::index_sequence<I...>) {
    const auto value = vec::load(Tag{}, {static_cast<float>(I + 1)...});
    ASSERT_GE(vec::size(Tag{}), 1);
    ASSERT_LE(static_cast<std::size_t>(vec::size(Tag{})), sizeof...(I));
    for (vecops::nint_t lane = 0; lane < vec::size(Tag{}); ++lane)
      EXPECT_EQ(vec::get(Tag{}, value, lane), static_cast<float>(lane + 1));
  }(std::make_index_sequence<max_lanes>{});
}

template <typename Tag>
concept AcceptsAlignedNonTemporalLoad =
    requires(Tag tag, const vec::ElementOf<Tag>* pointer) {
      vec::load(tag, pointer, vec::mem::aligned, vec::mem::non_temporal);
    };

template <typename Tag>
concept AcceptsUnalignedNonTemporalLoad =
    requires(Tag tag, const vec::ElementOf<Tag>* pointer) {
      vec::load(tag, pointer, vec::mem::non_temporal);
    };

template <typename Tag>
concept AcceptsFilteredNonTemporalLoad =
    requires(Tag tag, const vec::ElementOf<Tag>* pointer, vec::Mask<Tag> mask) {
      vec::load(tag, pointer, vec::mem::non_temporal, vec::opt::masked(mask));
    };

template <typename Tag>
concept AcceptsDuplicateAlignment =
    requires(Tag tag, const vec::ElementOf<Tag>* pointer) {
      vec::load(tag, pointer, vec::mem::aligned, vec::mem::unaligned);
    };

template <typename Tag>
concept AcceptsStorePopulation =
    requires(Tag tag, vec::ElementOf<Tag>* pointer, vec::Vec<Tag> value) {
      vec::store(tag, pointer, value, vec::opt::zero);
    };

template <typename Tag>
concept AcceptsRawIndexedMask = requires(
    Tag tag, const vec::ElementOf<Tag>* pointer,
    vec::Vec<vec::Rebind<int32_t, Tag>> indices, vec::Mask<Tag> mask) {
  vec::load(tag, pointer, vec::indexed(indices), mask);
};

template <typename Tag>
concept AcceptsDuplicateIndexedActive = requires(
    Tag tag, const vec::ElementOf<Tag>* pointer,
    vec::Vec<vec::Rebind<int32_t, Tag>> indices, vec::Mask<Tag> mask) {
  vec::load(
      tag, pointer, vec::indexed(indices),
      vec::opt::masked(mask), vec::opt::first(1));
};

template <typename Tag>
concept AcceptsIndexedStorePopulation = requires(
    Tag tag, vec::ElementOf<Tag>* pointer,
    vec::Vec<vec::Rebind<int32_t, Tag>> indices, vec::Vec<Tag> value) {
  vec::store(tag, pointer, value, vec::indexed(indices), vec::opt::zero);
};

template <typename Tag>
concept AcceptsNonTemporalIndexedAccess = requires(
    Tag tag, vec::ElementOf<Tag>* pointer,
    vec::Vec<vec::Rebind<int32_t, Tag>> indices, vec::Vec<Tag> value) {
  vec::load(tag, pointer, vec::indexed(indices), vec::mem::non_temporal);
  vec::store(
      tag, pointer, value, vec::indexed(indices), vec::mem::non_temporal);
};

using ConstraintTag = vec::ScalableTag<float>;
static_assert(AcceptsAlignedNonTemporalLoad<ConstraintTag>);
static_assert(AcceptsUnalignedNonTemporalLoad<ConstraintTag>);
static_assert(AcceptsFilteredNonTemporalLoad<ConstraintTag>);
static_assert(!AcceptsDuplicateAlignment<ConstraintTag>);
static_assert(!AcceptsStorePopulation<ConstraintTag>);
static_assert(!AcceptsRawIndexedMask<ConstraintTag>);
static_assert(!AcceptsDuplicateIndexedActive<ConstraintTag>);
static_assert(!AcceptsIndexedStorePopulation<ConstraintTag>);
static_assert(AcceptsNonTemporalIndexedAccess<ConstraintTag>);

} // namespace vec_test::memory_cases
