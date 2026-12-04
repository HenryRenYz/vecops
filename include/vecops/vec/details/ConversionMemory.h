// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#ifndef VECOPS_VEC_DETAILS_CONVERSION_MEMORY_H
#define VECOPS_VEC_DETAILS_CONVERSION_MEMORY_H

/**
 * @file ConversionMemory.h
 * @brief Memory-conversion infrastructure: options detection traits
 * (IsConversionMemoryLayoutOption etc.), options validation, and the
 * GenericImpl fallback for load_convert and store_convert operations.
 */

#include <type_traits>
#include <utility>
#include <cstring>
#include <tuple>

#include "vecops/util/ScalarConvert.h"
#include "vecops/vec/Options.h"

namespace vecops::vec::details {

template <VectorTag LogicalTag, Element Other>
consteval bool memory_rebind_supported() {
  using MemoryTag = Rebind<Other, LogicalTag>;
  if constexpr (is_fixed_tag_v<LogicalTag>) {
#if defined(CPU_CAPABILITY_SVE) && !defined(HAS_FIXED_SVE_BITS)
    // Fixed VLA blocks must fit every architectural VL. Wider memory-side
    // rebinds use the existing lane-preserving scalar boundary, not an invalid
    // sizeless aggregate. The logical compute block still stays in registers.
    return fixed_lanes_v<LogicalTag> * sizeof(Other) <= 16;
#else
    return true;
#endif
  } else {
    // A below-word memory-side Tag is already handled by the existing
    // predicate/subword lowering.  Recursive partitioning is needed only
    // when rebinding would require more backend words than can be represented
    // (for example int8/P2 requested from double/P5 memory on SVE).
    return scale_power_v<MemoryTag> <= VEC_MAX_POW;
  }
}

template <VectorTag LogicalTag, Element Other, bool MemorySide>
struct MemoryConversionMask {
  using type = Mask<LogicalTag>;
};

template <VectorTag LogicalTag, Element Other>
struct MemoryConversionMask<LogicalTag, Other, true> {
  using type = Mask<Rebind<Other, LogicalTag>>;
};


/* **************************************************************************** */
//                  Option validation for memory conversions                  //
/* **************************************************************************** */

template <typename T>
struct IsConversionMemoryLayoutOption : std::bool_constant<
    IsOrderedOption<T>::value || IsUnorderedOption<T>::value> {};

template <typename T>
struct IsConversionMemoryValueOption : std::bool_constant<
    IsSaturateOption<T>::value || IsWrapOption<T>::value> {};

template <VectorTag LogicalTag, Element Other, bool IsStore, typename Option>
inline constexpr bool is_memory_conversion_option_for_v = [] {
  using Clean = std::remove_cvref_t<Option>;
  using MemoryTag = Rebind<Other, LogicalTag>;
  if constexpr (
      IsConversionMemoryLayoutOption<Clean>::value ||
      IsConversionMemoryValueOption<Clean>::value ||
      IsMemoryAlignmentOption<Clean>::value ||
      IsMemoryTemporalityOption<Clean>::value ||
      IsResourcesOption<Clean>::value ||
      IsConversionMemoryPackingOption<Clean>::value ||
      IsUnmaskedOption<Clean>::value ||
      IsFirstOption<Clean>::value || IsZeroOption<Clean>::value ||
      (IsStore && preserves_subnormals_v<Clean>)) {
    return true;
  } else if constexpr (IsMemoryAddressingOption<Clean>::value) {
    return is_memory_addressing_option_for_v<LogicalTag, Clean>;
  } else if constexpr (IsMaskedOption<Clean>::value) {
    using MaskType = typename IsMaskedOption<Clean>::Value;
    if constexpr (memory_rebind_supported<LogicalTag, Other>()) {
      return std::same_as<MaskType, Mask<LogicalTag>> ||
          std::same_as<MaskType, Mask<MemoryTag>>;
    } else {
      // The recursively lowered boundary has no representable memory-side
      // vector/mask.  Its public active predicate therefore remains in the
      // caller's logical Tag domain, including for unordered conversion.
      return std::same_as<MaskType, Mask<LogicalTag>>;
    }
  } else if constexpr (!IsStore && IsVectorMergeOption<Clean>::value) {
    return std::same_as<
        typename IsVectorMergeOption<Clean>::Value, Vec<LogicalTag>>;
  } else if constexpr (!IsStore && IsScalarMergeOption<Clean>::value) {
    return std::same_as<
        typename IsScalarMergeOption<Clean>::Value, ElementOf<LogicalTag>>;
  } else {
    return false;
  }
}();

template <VectorTag LogicalTag, Element Other, bool IsStore, typename... Options>
consteval bool valid_memory_conversion_options() {
  using Input = std::conditional_t<IsStore, ElementOf<LogicalTag>, Other>;
  using Output = std::conditional_t<IsStore, Other, ElementOf<LogicalTag>>;
  using MemoryTag = Rebind<Other, LogicalTag>;
  constexpr std::size_t layout_count =
      option_count_v<IsConversionMemoryLayoutOption, Options...>;
  constexpr std::size_t value_count =
      option_count_v<IsConversionMemoryValueOption, Options...>;
  constexpr std::size_t alignment_count =
      option_count_v<IsMemoryAlignmentOption, Options...>;
  constexpr std::size_t temporality_count =
      option_count_v<IsMemoryTemporalityOption, Options...>;
  constexpr std::size_t indexed_count =
      option_count_v<IsIndexedOption, Options...>;
  constexpr std::size_t strided_count =
      option_count_v<IsStridedOption, Options...>;
  constexpr std::size_t resources_count =
      option_count_v<IsResourcesOption, Options...>;
  constexpr std::size_t packing_count =
      option_count_v<IsConversionMemoryPackingOption, Options...>;
  constexpr std::size_t active_count =
      option_count_v<IsMemoryActiveOption, Options...>;
  constexpr std::size_t population_count =
      option_count_v<IsMemoryPopulationOption, Options...>;
  constexpr bool unordered = option_count_v<IsUnorderedOption, Options...> == 1;
  constexpr bool wraps = option_count_v<IsWrapOption, Options...> == 1;
  constexpr bool split = option_count_v<IsSplitOption, Options...> == 1;
  constexpr bool mask_type_matches = [] {
    bool valid = true;
    ([&]<typename Option>() {
      using Clean = std::remove_cvref_t<Option>;
      if constexpr (IsMaskedOption<Clean>::value) {
        using Actual = typename IsMaskedOption<Clean>::Value;
        using Expected = typename MemoryConversionMask<
            LogicalTag, Other,
            unordered && memory_rebind_supported<LogicalTag, Other>()>::type;
        valid = std::same_as<Actual, Expected>;
      }
    }.template operator()<Options>(), ...);
    return valid;
  }();

  if constexpr (!(is_memory_conversion_option_for_v<
                    LogicalTag, Other, IsStore, Options> && ...)) {
    return false;
  } else {
    const bool unique = layout_count <= 1 && value_count <= 1 &&
        alignment_count <= 1 && temporality_count <= 1 &&
        indexed_count <= 1 && strided_count <= 1 && resources_count <= 1 &&
        indexed_count + strided_count <= 1 &&
        ((indexed_count + strided_count == 0) || alignment_count == 0) &&
        packing_count <= 1 && active_count <= 1 && population_count <= 1;
    const bool valid_population = population_count == 0 ||
        (!IsStore && !unordered && active_count == 1);
    const bool valid_wrap = !wraps ||
        (std::integral<Input> && std::integral<Output> &&
         sizeof(Output) < sizeof(Input));
    const bool valid_packing = !split || (IsStore && !unordered && !wraps);
    constexpr auto subnormals = option_count_v<IsPreserveSubnormalsOption, Options...>;
    const bool valid_subnormals = subnormals == 0 ||
        (subnormals == 1 && IsStore && std::same_as<Input, float32_t> &&
         std::same_as<Output, bfloat16_t> && !unordered &&
         indexed_count == 0 && strided_count == 0 &&
         memory_rebind_supported<LogicalTag, Other>());
    return unique && mask_type_matches && valid_population &&
        valid_wrap && valid_packing && valid_subnormals;
  }
}

template <template <typename> typename Predicate, typename Default,
          typename... Options>
VECOPS_ALWAYS_INLINE constexpr decltype(auto) memory_conversion_option_or(
    Default&& default_value, Options&&... options) {
  if constexpr (option_count_v<Predicate, Options...> == 0)
    return std::forward<Default>(default_value);
  else
    return find_option<Predicate>(std::forward<Options>(options)...);
}

template <bool IsStore, VectorTag Tag, typename Option>
VECOPS_ALWAYS_INLINE auto retain_identity_memory_option(Option&& option) {
  using Clean = std::remove_cvref_t<Option>;
  if constexpr (is_memory_option_for_v<Tag, IsStore, Clean>) {
    return std::forward_as_tuple(std::forward<Option>(option));
  } else {
    return std::tuple<>{};
  }
}

template <typename F, typename Tuple, std::size_t... I>
VECOPS_ALWAYS_INLINE decltype(auto) apply_identity_memory_options_impl(
    F&& fn, Tuple&& options, std::index_sequence<I...>) {
  return std::forward<F>(fn)(
      std::get<I>(std::forward<Tuple>(options))...);
}

/**
 * Drops conversion-only policy dimensions before an identity conversion is
 * forwarded to LoadOp or StoreOp. Active, population, addressing, alignment,
 * and temporality options retain their value category and original order.
 * An already valid memory option pack is forwarded directly.
 */
template <bool IsStore, VectorTag Tag, typename F, typename... Options>
VECOPS_ALWAYS_INLINE decltype(auto) apply_identity_memory_options(
    F&& fn, Options&&... options) {
  if constexpr ((is_memory_option_for_v<Tag, IsStore, std::remove_cvref_t<Options>> && ...)) {
    return std::forward<F>(fn)(std::forward<Options>(options)...);
  } else {
    auto retained = std::tuple_cat(
        retain_identity_memory_option<IsStore, Tag>(
            std::forward<Options>(options))...);
    return apply_identity_memory_options_impl(
        std::forward<F>(fn), std::move(retained),
        std::make_index_sequence<
            std::tuple_size_v<decltype(retained)>>{});
  }
}

/** Gradual f32-to-bf16 conversion followed by an ordinary contiguous store. */
template <VectorTag FromTag, typename... Options>
VECOPS_ALWAYS_INLINE void store_gradual_bf16(
    FromTag from, bfloat16_t* pointer, Vec<FromTag> value, Options&&... options) {
  using ToTag = Rebind<bfloat16_t, FromTag>;
  constexpr ToTag to{};
  const auto narrowed = convert(
      to, from, value, opt::fp::preserve_subnormals);
  const auto alignment = memory_conversion_option_or<IsMemoryAlignmentOption>(
      mem::unaligned, std::forward<Options>(options)...);
  const auto temporality = memory_conversion_option_or<IsMemoryTemporalityOption>(
      mem::temporal, std::forward<Options>(options)...);
  const auto write = [&](auto... resources) VECOPS_INLINE_LAMBDA {
    if constexpr (option_count_v<IsMaskedOption, Options...> == 1) {
      const auto mask = convert(
          to, from, find_option<IsMaskedOption>(options...).value);
      store(to, pointer, narrowed, opt::masked(mask), alignment, temporality,
            resources...);
    } else if constexpr (option_count_v<IsFirstOption, Options...> == 1) {
      store(to, pointer, narrowed, find_option<IsFirstOption>(options...),
            alignment, temporality, resources...);
    } else {
      store(to, pointer, narrowed, alignment, temporality, resources...);
    }
  };
  if constexpr (option_count_v<IsResourcesOption, Options...> == 1)
    write(find_option<IsResourcesOption>(options...));
  else
    write();
}

template <VectorTag ToTag, Element From, typename... Options>
VECOPS_ALWAYS_INLINE Vec<ToTag> execute_load_convert_options(
    LoadConvertOp op, ToTag to, const From* pointer, Options&&... options);

template <VectorTag FromTag, Element To, typename... Options>
VECOPS_ALWAYS_INLINE void execute_store_convert_options(
    StoreConvertOp op, FromTag from, To* pointer, Vec<FromTag> value,
    Options&&... options);

template <typename Backend, VectorTag ToTag>
struct GenericImpl<Backend, LoadConvertOp, ToTag> {
  template <Element From, typename Layout, typename ValuePolicy,
            typename Alignment, typename Temporality>
  static VECOPS_ALWAYS_INLINE Vec<ToTag> call(
      LoadConvertOp, ToTag to, const From* pointer, Layout layout,
      ValuePolicy value_policy, Alignment alignment,
      Temporality temporality) {
    using FromTag = Rebind<From, ToTag>;
    const auto loaded = execute_load_options(
        LoadOp{}, FromTag{}, pointer, alignment, temporality);
    return convert(
        to, FromTag{}, loaded, layout, value_policy);
  }

  template <Element From, typename Layout, typename ValuePolicy,
            typename Alignment, typename Temporality>
  static VECOPS_ALWAYS_INLINE Vec<ToTag> call(
      LoadConvertOp, ToTag to, const From* pointer,
      Mask<Rebind<From, ToTag>> memory_mask, Layout layout,
      ValuePolicy value_policy, Alignment alignment,
      Temporality temporality) {
    using FromTag = Rebind<From, ToTag>;
    const auto loaded = execute_load_options(
        LoadOp{}, FromTag{}, pointer, opt::masked(memory_mask),
        opt::zero, alignment, temporality);
    return convert(
        to, FromTag{}, loaded, layout, value_policy);
  }

  template <Element From, typename Layout, typename ValuePolicy,
            typename Alignment, typename Temporality>
  static VECOPS_ALWAYS_INLINE Vec<ToTag> call(
      LoadConvertOp op, ToTag to, const From* pointer,
      Mask<ToTag> output_mask, Vec<ToTag> inactive, Layout layout,
      ValuePolicy value_policy, Alignment alignment,
      Temporality temporality) {
    using FromTag = Rebind<From, ToTag>;
    const auto memory_mask = convert(
        FromTag{}, to, output_mask);
    const auto converted = call(
        op, to, pointer, memory_mask, layout, value_policy,
        alignment, temporality);
    return blend(to, inactive, output_mask, converted);
  }
};

template <typename Backend, VectorTag FromTag>
struct GenericImpl<Backend, StoreConvertOp, FromTag> {
  template <Element To, typename Layout, typename ValuePolicy,
            typename Alignment, typename Temporality, typename Packing>
  static VECOPS_ALWAYS_INLINE void call(
      StoreConvertOp, FromTag from, To* pointer, Vec<FromTag> value,
      Layout layout, ValuePolicy value_policy, Alignment alignment,
      Temporality temporality, Packing) {
    using ToTag = Rebind<To, FromTag>;
    const auto converted = convert(
        ToTag{}, from, value, layout, value_policy);
    execute_store_options(
        StoreOp{}, ToTag{}, pointer, converted, alignment, temporality);
  }

  template <Element To, MaskValue MaskValueType, typename Layout,
            typename ValuePolicy, typename Alignment, typename Temporality,
            typename Packing>
  static VECOPS_ALWAYS_INLINE void call(
      StoreConvertOp, FromTag from, To* pointer, Vec<FromTag> value,
      MaskValueType mask, Layout layout, ValuePolicy value_policy,
      Alignment alignment, Temporality temporality, Packing packing) {
    using ToTag = Rebind<To, FromTag>;
    const auto converted = convert(
        ToTag{}, from, value, layout, value_policy);
    const auto memory_mask = [&]() VECOPS_INLINE_LAMBDA {
      // The layout determines the mask domain. Different logical Tags can
      // have the same representation (e.g. every single-word SVE mask is
      // svbool_t), so representation equality cannot identify a memory mask.
      // Ordered receives caller-logical lanes; unordered receives memory
      // lanes, matching the public converting-memory contract.
      if constexpr (std::same_as<Layout, cvt::Unordered>)
        return mask;
      else
        return convert(ToTag{}, from, mask);
    }();
    execute_store_options(
        StoreOp{}, ToTag{}, pointer, converted, opt::masked(memory_mask),
        alignment, temporality);
    (void)packing;
  }
};

template <Element To, typename From, typename... Options>
VECOPS_ALWAYS_INLINE To boundary_scalar_convert(
    From value, Options&&...) {
  if constexpr (option_count_v<IsWrapOption, Options...> == 1) {
    return ::vecops::wrap_convert<To>(value);
  } else {
    return ::vecops::convert<To>(value);
  }
}

template <VectorTag Tag, typename... Options>
VECOPS_ALWAYS_INLINE bool boundary_lane_active(
    Tag tag, nint_t lane, Options&&... options) {
  if constexpr (option_count_v<IsMaskedOption, Options...> == 1) {
    const auto& masked = find_option<IsMaskedOption>(options...);
    return get(tag, masked.value, lane);
  } else if constexpr (option_count_v<IsFirstOption, Options...> == 1) {
    const nint_t count = find_option<IsFirstOption>(options...).count;
    return lane < count;
  } else {
    return true;
  }
}

template <Element Memory, VectorTag Tag, typename... Options>
VECOPS_ALWAYS_INLINE const Memory* boundary_memory_address(
    Tag, const Memory* pointer, nint_t lane, Options&&... options) {
  if constexpr (option_count_v<IsIndexedOption, Options...> == 1) {
    const auto& indexed = find_option<IsIndexedOption>(options...);
    using Indexed = std::remove_cvref_t<decltype(indexed)>;
    using IndexTag = VecToTag<typename IsIndexedOption<Indexed>::Value>;
    const nint_t index = static_cast<nint_t>(
        get(IndexTag{}, indexed.indices, lane));
    if constexpr (IsIndexedOption<Indexed>::scale == 0) {
      return pointer + index;
    } else {
      const auto* bytes = reinterpret_cast<const unsigned char*>(pointer);
      return reinterpret_cast<const Memory*>(
          bytes + index * IsIndexedOption<Indexed>::scale);
    }
  } else if constexpr (option_count_v<IsStridedOption, Options...> == 1) {
    const auto& strided = find_option<IsStridedOption>(options...);
    return pointer + lane * static_cast<nint_t>(strided.stride);
  } else {
    return pointer + lane;
  }
}

template <Element Memory, VectorTag Tag, typename... Options>
VECOPS_ALWAYS_INLINE Memory* boundary_memory_address(
    Tag tag, Memory* pointer, nint_t lane, Options&&... options) {
  return const_cast<Memory*>(boundary_memory_address(
      tag, static_cast<const Memory*>(pointer), lane, options...));
}

template <VectorTag ToTag, Element From, typename... Options>
VECOPS_ALWAYS_INLINE Vec<ToTag> execute_large_load_convert_contiguous(
    ToTag to, const From* pointer, Options&&... options) {
  if constexpr (memory_rebind_supported<ToTag, From>()) {
    return execute_load_convert_options(
        LoadConvertOp{}, to, pointer, std::forward<Options>(options)...);
  } else {
    using HalfTag = Half<ToTag>;
    auto lower_value = execute_large_load_convert_contiguous(
        HalfTag{}, pointer, options...);
    const nint_t half_lanes = size(HalfTag{});
    auto upper_value = execute_large_load_convert_contiguous(
        HalfTag{}, pointer + half_lanes, options...);
    return concat(to, lower_value, upper_value);
  }
}

template <VectorTag FromTag, Element To, typename... Options>
VECOPS_ALWAYS_INLINE void execute_large_store_convert_contiguous(
    FromTag from, To* pointer, Vec<FromTag> value, Options&&... options) {
  if constexpr (memory_rebind_supported<FromTag, To>()) {
    execute_store_convert_options(
        StoreConvertOp{}, from, pointer, value,
        std::forward<Options>(options)...);
  } else {
    using HalfTag = Half<FromTag>;
    execute_large_store_convert_contiguous(
        HalfTag{}, pointer, lower(from, value), options...);
    const nint_t half_lanes = size(HalfTag{});
    execute_large_store_convert_contiguous(
        HalfTag{}, pointer + half_lanes,
        upper(from, value), options...);
  }
}

template <VectorTag ToTag, Element From, typename... Options>
VECOPS_ALWAYS_INLINE Vec<ToTag> execute_large_load_convert(
    ToTag to, const From* pointer, Options&&... options) {
  constexpr bool full_contiguous =
      option_count_v<IsMemoryAddressingOption, Options...> == 0 &&
      option_count_v<IsMaskedOption, Options...> == 0 &&
      option_count_v<IsFirstOption, Options...> == 0;
  if constexpr (full_contiguous) {
    return execute_large_load_convert_contiguous(
        to, pointer, std::forward<Options>(options)...);
  }

  Vec<ToTag> result;
  if constexpr (option_count_v<IsVectorMergeOption, Options...> == 1) {
    result = find_option<IsVectorMergeOption>(options...).value;
  } else if constexpr (option_count_v<IsScalarMergeOption, Options...> == 1) {
    result = fill(to, find_option<IsScalarMergeOption>(options...).value);
  } else {
    result = zeros(to);
  }

  for (nint_t lane = 0; lane < size(to); ++lane) {
    if (!boundary_lane_active(to, lane, options...)) continue;
    From scalar;
    const From* address = boundary_memory_address(
        to, pointer, lane, options...);
    std::memcpy(&scalar, address, sizeof(From));
    result = set(
        to, result, lane,
        boundary_scalar_convert<ElementOf<ToTag>>(scalar, options...));
  }
  return result;
}

template <VectorTag FromTag, Element To, typename... Options>
VECOPS_ALWAYS_INLINE void execute_large_store_convert(
    FromTag from,
    To* pointer,
    Vec<FromTag> value,
    Options&&... options) {
  constexpr bool full_contiguous =
      option_count_v<IsMemoryAddressingOption, Options...> == 0 &&
      option_count_v<IsMaskedOption, Options...> == 0 &&
      option_count_v<IsFirstOption, Options...> == 0;
  if constexpr (full_contiguous) {
    execute_large_store_convert_contiguous(
        from, pointer, value, std::forward<Options>(options)...);
    return;
  }

  for (nint_t lane = 0; lane < size(from); ++lane) {
    if (!boundary_lane_active(from, lane, options...)) continue;
    const To scalar = boundary_scalar_convert<To>(
        get(from, value, lane), options...);
    To* address = boundary_memory_address(
        from, pointer, lane, options...);
    std::memcpy(address, &scalar, sizeof(To));
  }
}

template <VectorTag ToTag, Element From, typename... Options>
VECOPS_ALWAYS_INLINE Vec<ToTag> execute_load_convert_options(
    LoadConvertOp op, ToTag to, const From* pointer, Options&&... options) {
  constexpr std::size_t active_count =
      option_count_v<IsMemoryActiveOption, Options...>;
  constexpr std::size_t population_count =
      option_count_v<IsMemoryPopulationOption, Options...>;
  constexpr bool unordered = option_count_v<IsUnorderedOption, Options...> == 1;
  constexpr std::size_t addressing_count =
      option_count_v<IsMemoryAddressingOption, Options...>;
  using FromTag = Rebind<From, ToTag>;

  auto invoke = [&](auto layout, auto value_policy, auto alignment,
                    auto temporality) VECOPS_INLINE_LAMBDA -> Vec<ToTag> {
    if constexpr (
        active_count == 0 ||
        option_count_v<IsUnmaskedOption, Options...> == 1) {
      return execute(
          op, to, pointer, layout, value_policy, alignment, temporality);
    } else if constexpr (unordered) {
      Mask<FromTag> mask;
      if constexpr (option_count_v<IsMaskedOption, Options...> == 1) {
        mask = find_option<IsMaskedOption>(
            std::forward<Options>(options)...).value;
      } else {
        const nint_t count = find_option<IsFirstOption>(
            std::forward<Options>(options)...).count;
        mask = mwhilelt(FromTag{}, 0, count);
      }
      return execute(
          op, to, pointer, mask, layout, value_policy,
          alignment, temporality);
    } else {
      Mask<ToTag> mask;
      if constexpr (option_count_v<IsMaskedOption, Options...> == 1) {
        mask = find_option<IsMaskedOption>(
            std::forward<Options>(options)...).value;
      } else {
        const nint_t count = find_option<IsFirstOption>(
            std::forward<Options>(options)...).count;
        mask = mwhilelt(to, 0, count);
      }
      Vec<ToTag> inactive;
      if constexpr (population_count == 0 ||
                    option_count_v<IsZeroOption, Options...> == 1) {
        inactive = zeros(to);
      } else if constexpr (
          option_count_v<IsVectorMergeOption, Options...> == 1) {
        inactive = find_option<IsVectorMergeOption>(
            std::forward<Options>(options)...).value;
      } else {
        inactive = fill(
            to, find_option<IsScalarMergeOption>(
                    std::forward<Options>(options)...).value);
      }
      return execute(
          op, to, pointer, mask, inactive, layout, value_policy,
          alignment, temporality);
    }
  };

  auto invoke_with_access = [&](auto access) VECOPS_INLINE_LAMBDA
      -> Vec<ToTag> {
    return invoke(
        memory_conversion_option_or<IsConversionMemoryLayoutOption>(
            cvt::ordered, std::forward<Options>(options)...),
        memory_conversion_option_or<IsConversionMemoryValueOption>(
            cvt::saturate, std::forward<Options>(options)...),
        access,
        memory_conversion_option_or<IsMemoryTemporalityOption>(
            mem::temporal, std::forward<Options>(options)...));
  };
  if constexpr (addressing_count == 1) {
    const auto addressing = find_option<IsMemoryAddressingOption>(
        std::forward<Options>(options)...);
    if constexpr (IsStridedOption<
                      std::remove_cvref_t<decltype(addressing)>>::value) {
      auto indices = make_strided_indices<CurrentBackend>(
          to, static_cast<nint_t>(addressing.stride));
      return invoke_with_access(opt::indexed(indices));
    } else {
      return invoke_with_access(addressing);
    }
  } else {
    return invoke_with_access(
        memory_conversion_option_or<IsMemoryAlignmentOption>(
            mem::unaligned, std::forward<Options>(options)...));
  }
}

template <VectorTag FromTag, Element To, typename... Options>
VECOPS_ALWAYS_INLINE void execute_store_convert_options(
    StoreConvertOp op, FromTag from, To* pointer, Vec<FromTag> value,
    Options&&... options) {
  constexpr std::size_t active_count =
      option_count_v<IsMemoryActiveOption, Options...>;
  constexpr bool unordered = option_count_v<IsUnorderedOption, Options...> == 1;
  constexpr std::size_t addressing_count =
      option_count_v<IsMemoryAddressingOption, Options...>;
  using ToTag = Rebind<To, FromTag>;

  auto invoke = [&](auto layout, auto value_policy, auto alignment,
                    auto temporality, auto packing) VECOPS_INLINE_LAMBDA {
    if constexpr (
        active_count == 0 ||
        option_count_v<IsUnmaskedOption, Options...> == 1) {
      execute(
          op, from, pointer, value, layout, value_policy,
          alignment, temporality, packing);
    } else if constexpr (unordered) {
      Mask<ToTag> mask;
      if constexpr (option_count_v<IsMaskedOption, Options...> == 1) {
        mask = find_option<IsMaskedOption>(
            std::forward<Options>(options)...).value;
      } else {
        const nint_t count = find_option<IsFirstOption>(
            std::forward<Options>(options)...).count;
        mask = mwhilelt(ToTag{}, 0, count);
      }
      execute(
          op, from, pointer, value, mask, layout, value_policy,
          alignment, temporality, packing);
    } else {
      Mask<FromTag> mask;
      if constexpr (option_count_v<IsMaskedOption, Options...> == 1) {
        mask = find_option<IsMaskedOption>(
            std::forward<Options>(options)...).value;
      } else {
        const nint_t count = find_option<IsFirstOption>(
            std::forward<Options>(options)...).count;
        mask = mwhilelt(from, 0, count);
      }
      execute(
          op, from, pointer, value, mask, layout, value_policy,
          alignment, temporality, packing);
    }
  };

  auto invoke_with_access = [&](auto access) VECOPS_INLINE_LAMBDA {
    invoke(
        memory_conversion_option_or<IsConversionMemoryLayoutOption>(
            cvt::ordered, std::forward<Options>(options)...),
        memory_conversion_option_or<IsConversionMemoryValueOption>(
            cvt::saturate, std::forward<Options>(options)...),
        access,
        memory_conversion_option_or<IsMemoryTemporalityOption>(
            mem::temporal, std::forward<Options>(options)...),
        memory_conversion_option_or<IsConversionMemoryPackingOption>(
            mem::packed, std::forward<Options>(options)...));
  };
  if constexpr (addressing_count == 1) {
    const auto addressing = find_option<IsMemoryAddressingOption>(
        std::forward<Options>(options)...);
    if constexpr (IsStridedOption<
                      std::remove_cvref_t<decltype(addressing)>>::value) {
      auto indices = make_strided_indices<CurrentBackend>(
          from, static_cast<nint_t>(addressing.stride));
      invoke_with_access(opt::indexed(indices));
    } else {
      invoke_with_access(addressing);
    }
  } else {
    invoke_with_access(memory_conversion_option_or<IsMemoryAlignmentOption>(
        mem::unaligned, std::forward<Options>(options)...));
  }
}

/* **************************************************************************** */
//    Request-driven conversion-memory execution                                //
/* **************************************************************************** */

template <typename Request>
VECOPS_ALWAYS_INLINE Vec<typename Request::TagType>
execute_scalar_load_convert_request(
    typename Request::TagType to,
    const typename Request::FromElement* pointer,
    const Request& request) {
  using ToTag = typename Request::TagType;
  using To = ElementOf<ToTag>;
  using From = typename Request::FromElement;
  using ValuePolicy = typename Request::ValuePolicyOption;
  Vec<ToTag> result = [&]() VECOPS_INLINE_LAMBDA -> Vec<ToTag> {
    if constexpr (Request::populate_kind == Populate::MergeVector) {
      return *request.merge_vector;
    } else if constexpr (Request::populate_kind == Populate::MergeScalar) {
      return fill(to, request.merge_scalar);
    } else {
      return zeros(to);
    }
  }();
  for (nint_t lane = 0; lane < size(to); ++lane) {
    if (!request_lane_active(
            typename Request::MaskTag{}, request, lane)) continue;
    From scalar;
    const From* address = request_memory_address(
        to, pointer, request, lane);
    std::memcpy(&scalar, address, sizeof(From));
    result = set(
        to, result, lane,
        boundary_scalar_convert<To>(scalar, ValuePolicy{}));
  }
  return result;
}

template <typename Request>
VECOPS_ALWAYS_INLINE void execute_scalar_store_convert_request(
    typename Request::TagType from,
    typename Request::ToElement* pointer,
    Vec<typename Request::TagType> value,
    const Request& request) {
  using To = typename Request::ToElement;
  using ValuePolicy = typename Request::ValuePolicyOption;
  for (nint_t lane = 0; lane < size(from); ++lane) {
    if (!request_lane_active(
            typename Request::MaskTag{}, request, lane)) continue;
    const To scalar = boundary_scalar_convert<To>(
        get(from, value, lane), ValuePolicy{});
    To* address = request_memory_address(from, pointer, request, lane);
    std::memcpy(address, &scalar, sizeof(To));
  }
}

/** Preserve an unordered conversion's native lane permutation when a strided
 * memory access cannot use its i32 address sequence. This boundary is entered
 * only for a representable memory-side Tag: scalarize the addresses, not the
 * conversion. Ordered conversion retains the cheaper lane-preserving path.
 */
template <typename Request>
VECOPS_ALWAYS_INLINE Vec<typename Request::TagType>
execute_wide_stride_load_convert_request(
    typename Request::TagType to,
    const typename Request::FromElement* pointer,
    const Request& request) {
  using ToTag = typename Request::TagType;
  using From = typename Request::FromElement;
  using FromTag = Rebind<From, ToTag>;
  using Layout = typename Request::LayoutOption;
  using ValuePolicy = typename Request::ValuePolicyOption;
  if constexpr (!std::same_as<Layout, cvt::Unordered>) {
    return execute_scalar_load_convert_request(to, pointer, request);
  } else {
    const auto loaded = [&]() VECOPS_INLINE_LAMBDA -> Vec<FromTag> {
      if constexpr (std::same_as<CurrentBackend, SVEBackend> &&
                    strided_indices_supported<ToTag, int64_t>()) {
        const auto indices = make_wide_strided_indices(to, request.stride);
        using MemoryRequest = LoadRequest<FromTag, Request::active_kind,
            Addressing::Indexed, Populate::Zero,
            typename Request::AlignmentOption,
            typename Request::TemporalityOption, Request::index_scale,
            Vec<Rebind<int64_t, FromTag>>, typename Request::ActiveResources>;
        const auto access = copy_indexed_request_fields<MemoryRequest>(request, indices);
        return load(FromTag{}, pointer, access);
      } else {
        auto result = zeros(FromTag{});
        for (nint_t lane = 0; lane < size(to); ++lane) {
          if (!request_lane_active(FromTag{}, request, lane)) continue;
          From scalar;
          const From* address = request_memory_address(to, pointer, request, lane);
          std::memcpy(&scalar, address, sizeof(From));
          result = set(FromTag{}, result, lane, scalar);
        }
        return result;
      }
    }();
    const auto converted = convert(to, FromTag{}, loaded, Layout{}, ValuePolicy{});
    if constexpr (Request::populate_kind == Populate::Zero ||
                  Request::active_kind == Active::Unmasked) {
      return converted;
    } else {
      const auto memory_mask = [&]() VECOPS_INLINE_LAMBDA {
        if constexpr (Request::active_kind == Active::First)
          return mwhilelt(FromTag{}, 0, request.first_count);
        else
          return *request.mask;
      }();
      // Match the resolved-request population contract used by the native
      // converting-memory path; the population itself lives in output lanes.
      const auto output_mask = convert(to, FromTag{}, memory_mask);
      if constexpr (Request::populate_kind == Populate::MergeVector)
        return blend(to, *request.merge_vector, output_mask, converted);
      else
        return blend(to, fill(to, request.merge_scalar), output_mask, converted);
    }
  }
}

/** Store counterpart of execute_wide_stride_load_convert_request. Masking
 * for unordered conversion is in memory-side lanes after the permutation.
 */
template <typename Request>
VECOPS_ALWAYS_INLINE void execute_wide_stride_store_convert_request(
    typename Request::TagType from,
    typename Request::ToElement* pointer,
    Vec<typename Request::TagType> value,
    const Request& request) {
  using FromTag = typename Request::TagType;
  using To = typename Request::ToElement;
  using ToTag = Rebind<To, FromTag>;
  using Layout = typename Request::LayoutOption;
  using ValuePolicy = typename Request::ValuePolicyOption;
  if constexpr (!std::same_as<Layout, cvt::Unordered>) {
    execute_scalar_store_convert_request(from, pointer, value, request);
  } else {
    const auto converted = convert(ToTag{}, from, value, Layout{}, ValuePolicy{});
    if constexpr (std::same_as<CurrentBackend, SVEBackend> &&
                  strided_indices_supported<FromTag, int64_t>()) {
      const auto indices = make_wide_strided_indices(from, request.stride);
      using MemoryRequest = StoreRequest<ToTag, Request::active_kind,
          Addressing::Indexed, typename Request::AlignmentOption,
          typename Request::TemporalityOption, Request::index_scale,
          Vec<Rebind<int64_t, ToTag>>, typename Request::ActiveResources>;
      const auto access = copy_indexed_request_fields<MemoryRequest>(request, indices);
      store(ToTag{}, pointer, converted, access);
    } else {
      for (nint_t lane = 0; lane < size(from); ++lane) {
        if (!request_lane_active(ToTag{}, request, lane)) continue;
        const To scalar = get(ToTag{}, converted, lane);
        To* address = request_memory_address(from, pointer, request, lane);
        std::memcpy(address, &scalar, sizeof(To));
      }
    }
  }
}

/**
 * Executes a converting load from a resolved LoadConvertRequest. The emitted
 * operations match the equivalent option-pack call exactly: addressing rides
 * in the alignment slot, ordered masks live in the output domain, unordered
 * masks in the memory-side domain.
 */
template <typename Request>
VECOPS_ALWAYS_INLINE Vec<typename Request::TagType>
execute_load_convert_request(
    LoadConvertOp op, typename Request::TagType to,
    const typename Request::FromElement* pointer, const Request& request) {
  using ToTag = typename Request::TagType;
  using From = typename Request::FromElement;
  using FromTag = Rebind<From, ToTag>;
  using Layout = typename Request::LayoutOption;
  using ValuePolicy = typename Request::ValuePolicyOption;
  using Alignment = typename Request::AlignmentOption;
  using Temporality = typename Request::TemporalityOption;
  constexpr Active A = Request::active_kind;
  constexpr Addressing Addr = Request::addressing_kind;
  constexpr Populate P = Request::populate_kind;
  constexpr bool Unordered = std::same_as<Layout, cvt::Unordered>;

  if constexpr ((Addr == Addressing::Strided && !strided_indices_supported<ToTag>()) ||
                (Addr != Addressing::Contiguous &&
                 scalarize_indexed_memory_v<CurrentBackend, typename Request::ActiveResources>)) {
    return execute_scalar_load_convert_request(to, pointer, request);
  } else {
    if constexpr (Addr == Addressing::Strided) {
      if (!strided_indices_fit<From>(to, request)) [[unlikely]] {
        if constexpr (!Unordered && std::same_as<CurrentBackend, SVEBackend> &&
                      strided_indices_supported<ToTag, int64_t>()) {
          const auto indices = make_wide_strided_indices(to, request.stride);
          return load_convert(to, pointer, reindex_request(request, indices));
        } else {
          return execute_wide_stride_load_convert_request(to, pointer, request);
        }
      }
    }
    // Addressing rides in the alignment slot (see LoadConvertRequest); only
    // its construction differs between indexed, strided, and contiguous.
    auto dispatch = [&](auto access) VECOPS_INLINE_LAMBDA -> Vec<ToTag> {
      if constexpr (A == Active::Unmasked) {
        return execute(op, to, pointer, Layout{}, ValuePolicy{}, access, Temporality{});
      } else if constexpr (Unordered) {
        const auto memory_mask = [&]() VECOPS_INLINE_LAMBDA {
          if constexpr (A == Active::First) {
            return mwhilelt(FromTag{}, 0, request.first_count);
          } else {
            return *request.mask;
          }
        }();
        auto converted = execute(op, to, pointer, memory_mask, Layout{}, ValuePolicy{}, access, Temporality{});
        if constexpr (P == Populate::Zero) {
          return converted;
        } else {
          // Public unordered load-convert deliberately has no population
          // option, but DataAccess carries a logical output-domain population
          // through its resolved request. Convert the memory mask back to that
          // domain before blending; otherwise inactive widened lanes retain the
          // backend's zero fill (which, for example, corrupts max reductions of
          // entirely negative BF16 tails).
          const auto output_mask = convert(to, FromTag{}, memory_mask);
          if constexpr (P == Populate::MergeVector) {
            return blend(to, *request.merge_vector, output_mask, converted);
          } else {
            static_assert(P == Populate::MergeScalar);
            return blend(to, fill(to, request.merge_scalar), output_mask, converted);
          }
        }
      } else {
        const Mask<ToTag> mask = [&]() VECOPS_INLINE_LAMBDA {
          if constexpr (A == Active::First) {
            return mwhilelt(to, 0, request.first_count);
          } else {
            return *request.mask;
          }
        }();
        if constexpr (P == Populate::MergeVector) {
          return execute(op, to, pointer, mask, *request.merge_vector, Layout{}, ValuePolicy{}, access, Temporality{});
        } else if constexpr (P == Populate::MergeScalar) {
          return execute(op, to, pointer, mask, fill(to, request.merge_scalar), Layout{}, ValuePolicy{}, access,
                         Temporality{});
        } else {
          static_assert(P == Populate::Zero);
          return execute(op, to, pointer, mask, zeros(to), Layout{}, ValuePolicy{}, access, Temporality{});
        }
      }
    };

    if constexpr (Addr == Addressing::Indexed) {
      opt::Indexed<typename Request::IndexVectorType, Request::index_scale> addressing{*request.indices};
      return dispatch(addressing);
    } else if constexpr (Addr == Addressing::Strided) {
      const auto indices = make_strided_indices<CurrentBackend>(to, request.stride);
      opt::Indexed<Vec<Rebind<int32_t, ToTag>>, Request::index_scale> addressing{indices};
      return dispatch(addressing);
    } else {
      return dispatch(Alignment{});
    }
  }
}

/** Executes a converting store from a resolved StoreConvertRequest. */
template <typename Request>
VECOPS_ALWAYS_INLINE void execute_store_convert_request(StoreConvertOp op, typename Request::TagType from,
                                                        typename Request::ToElement* pointer,
                                                        Vec<typename Request::TagType> value, const Request& request) {
  using FromTag = typename Request::TagType;
  using To = typename Request::ToElement;
  using ToTag = Rebind<To, FromTag>;
  using Layout = typename Request::LayoutOption;
  using ValuePolicy = typename Request::ValuePolicyOption;
  using Alignment = typename Request::AlignmentOption;
  using Temporality = typename Request::TemporalityOption;
  using Packing = typename Request::PackingOption;
  constexpr Active A = Request::active_kind;
  constexpr Addressing Addr = Request::addressing_kind;
  constexpr bool Unordered = std::same_as<Layout, cvt::Unordered>;

  if constexpr ((Addr == Addressing::Strided && !strided_indices_supported<FromTag>()) ||
                (Addr != Addressing::Contiguous &&
                 scalarize_indexed_memory_v<CurrentBackend, typename Request::ActiveResources>)) {
    execute_scalar_store_convert_request(from, pointer, value, request);
  } else {
    if constexpr (Addr == Addressing::Strided) {
      if (!strided_indices_fit<To>(from, request)) [[unlikely]] {
        if constexpr (!Unordered && std::same_as<CurrentBackend, SVEBackend> &&
                      strided_indices_supported<FromTag, int64_t>()) {
          const auto indices = make_wide_strided_indices(from, request.stride);
          store_convert(from, pointer, value, reindex_request(request, indices));
        } else {
          execute_wide_stride_store_convert_request(from, pointer, value, request);
        }
        return;
      }
    }
    auto dispatch = [&](auto access) VECOPS_INLINE_LAMBDA {
      if constexpr (A == Active::Unmasked) {
        execute(op, from, pointer, value, Layout{}, ValuePolicy{}, access, Temporality{}, Packing{});
      } else {
        const auto mask = [&]() VECOPS_INLINE_LAMBDA {
          if constexpr (A == Active::First) {
            if constexpr (Unordered) {
              return mwhilelt(ToTag{}, 0, request.first_count);
            } else {
              return mwhilelt(from, 0, request.first_count);
            }
          } else {
            return *request.mask;
          }
        }();
        execute(op, from, pointer, value, mask, Layout{}, ValuePolicy{}, access, Temporality{}, Packing{});
      }
    };

    if constexpr (Addr == Addressing::Indexed) {
      opt::Indexed<typename Request::IndexVectorType, Request::index_scale> addressing{*request.indices};
      dispatch(addressing);
    } else if constexpr (Addr == Addressing::Strided) {
      const auto indices = make_strided_indices<CurrentBackend>(from, request.stride);
      opt::Indexed<Vec<Rebind<int32_t, FromTag>>, Request::index_scale> addressing{indices};
      dispatch(addressing);
    } else {
      dispatch(Alignment{});
    }
  }
}

} // namespace vecops::vec::details

#endif // VECOPS_VEC_DETAILS_CONVERSION_MEMORY_H
