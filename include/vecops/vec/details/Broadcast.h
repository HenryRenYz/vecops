// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#ifndef VECOPS_VEC_DETAILS_BROADCAST_H
#define VECOPS_VEC_DETAILS_BROADCAST_H

#include "vecops/vec/Options.h"

namespace vecops::vec::details {

template <typename T>
inline constexpr bool is_broadcast_operand_v = false;
template <typename T>
inline constexpr bool is_broadcast_operand_v<opt::BroadcastValue<T>> = true;
template <std::size_t K, typename T, std::size_t N>
inline constexpr bool is_broadcast_operand_v<opt::BroadcastElement<K, T, N>> =
    true;

template <typename T>
concept BroadcastOperand = is_broadcast_operand_v<std::remove_cvref_t<T>>;

template <typename Tag, typename V>
concept VectorOperand =
    VectorTag<Tag> &&
    (std::same_as<std::remove_cvref_t<V>, Vec<Tag>> ||
     (BroadcastOperand<V> &&
      std::is_convertible_v<typename std::remove_cvref_t<V>::Element,
                            ElementOf<Tag>>));

template <typename Tag, typename M>
concept MaskOperand =
    VectorTag<Tag> &&
    (std::same_as<std::remove_cvref_t<M>, Mask<Tag>> ||
     (BroadcastOperand<M> &&
      std::same_as<typename std::remove_cvref_t<M>::Element, bool>));

template <typename... Args>
struct BroadcastTagOf { using type = void; };
template <typename V, typename... Rest>
struct BroadcastTagOf<V, Rest...> : BroadcastTagOf<Rest...> {};
template <TagInferableVector V, typename... Rest>
struct BroadcastTagOf<V, Rest...> { using type = VecToTag<V>; };

template <typename... Args>
using BroadcastTag = typename BroadcastTagOf<std::remove_cvref_t<Args>...>::type;

template <typename Tag, typename... Args>
concept BroadcastVectorOperands =
    (BroadcastOperand<Args> || ...) && (VectorOperand<Tag, Args> && ...);

// Basic.h owns the implementations so fill and mfill are already visible.
template <VectorTag Tag, typename V>
  requires VectorOperand<Tag, V>
VECOPS_ALWAYS_INLINE Vec<Tag> bind_vec(Tag tag, V value);

template <VectorTag Tag, typename M>
  requires MaskOperand<Tag, M>
VECOPS_ALWAYS_INLINE Mask<Tag> bind_mask(Tag tag, M value);

template <VectorTag Tag, BroadcastOperand B>
  requires (MaskOperand<Tag, B> || VectorOperand<Tag, B>)
VECOPS_ALWAYS_INLINE auto bind_value(Tag tag, B value) {
  if constexpr (MaskOperand<Tag, B>) return bind_mask(tag, value);
  else return bind_vec(tag, value);
}

template <VectorTag Tag, typename V>
VECOPS_ALWAYS_INLINE decltype(auto) bind_optional_vec(Tag tag, V&& value) {
  if constexpr (BroadcastOperand<V>) return bind_vec(tag, value);
  else return std::forward<V>(value);
}

template <typename T>
inline constexpr bool broadcast_mask_option_v = false;
template <typename B>
inline constexpr bool broadcast_mask_option_v<opt::BroadcastMasked<B>> = true;
template <typename T>
inline constexpr bool broadcast_merge_option_v = false;
template <typename B>
inline constexpr bool broadcast_merge_option_v<opt::BroadcastMerge<B>> = true;
template <typename T>
inline constexpr bool broadcast_index_option_v = false;
template <typename B, int S>
inline constexpr bool broadcast_index_option_v<opt::BroadcastIndexed<B, S>> =
    true;
template <typename... Options>
inline constexpr bool has_broadcast_options_v =
    ((broadcast_mask_option_v<std::remove_cvref_t<Options>> ||
      broadcast_merge_option_v<std::remove_cvref_t<Options>> ||
      broadcast_index_option_v<std::remove_cvref_t<Options>>) || ...);

template <VectorTag Tag, bool MaskResult, typename Option, VectorTag MaskTag>
struct BoundBroadcastOption { using type = Option; };
template <VectorTag Tag, bool MaskResult, typename B, VectorTag MaskTag>
struct BoundBroadcastOption<Tag, MaskResult, opt::BroadcastMasked<B>, MaskTag> {
  using type = opt::Masked<Mask<MaskTag>>;
};
template <VectorTag Tag, typename B, VectorTag MaskTag>
struct BoundBroadcastOption<Tag, false, opt::BroadcastMerge<B>, MaskTag> {
  using type = opt::ScalarMerge<ElementOf<Tag>>;
};
template <VectorTag Tag, typename B, VectorTag MaskTag>
struct BoundBroadcastOption<Tag, true, opt::BroadcastMerge<B>, MaskTag> {
  using type = opt::MaskMerge<Mask<Tag>>;
};
template <VectorTag Tag, bool MaskResult, typename B, int S, VectorTag MaskTag>
struct BoundBroadcastOption<Tag, MaskResult, opt::BroadcastIndexed<B, S>, MaskTag> {
  using type = opt::Indexed<Vec<Rebind<typename B::Element, Tag>>, S>;
};

template <VectorTag Tag, bool MaskResult, typename Option, VectorTag MaskTag = Tag>
using BroadcastOptionType =
    typename BoundBroadcastOption<Tag, MaskResult, std::remove_cvref_t<Option>, MaskTag>::type;

// Keep a materialized mask or inactive value alive until its option has been
// consumed. Sizeless predicates cannot be stored in option objects.
template <bool MaskResult, typename MaskTag = void, VectorTag Tag,
          typename Invoke, typename... Options>
VECOPS_ALWAYS_INLINE decltype(auto) with_broadcast_options(
    Tag tag, Invoke&& invoke, Options&&... options);

template <bool MaskResult, typename MaskTag, VectorTag Tag, typename Invoke,
          typename First, typename... Rest>
VECOPS_ALWAYS_INLINE decltype(auto) bind_broadcast_options(
    Tag tag, Invoke&& invoke, First&& first, Rest&&... rest) {
  auto next = [&](auto&& bound) -> decltype(auto) {
    return with_broadcast_options<MaskResult, MaskTag>(tag, [&](auto&&... tail) -> decltype(auto) {
      return invoke(std::forward<decltype(bound)>(bound),
                    std::forward<decltype(tail)>(tail)...);
    }, std::forward<Rest>(rest)...);
  };
  using Option = std::remove_cvref_t<First>;
  if constexpr (broadcast_mask_option_v<Option>) {
    using Domain = std::conditional_t<std::same_as<MaskTag, void>, Tag, MaskTag>;
    const auto mask = bind_mask(Domain{}, first.value);
    return next(opt::masked(mask));
  } else if constexpr (broadcast_merge_option_v<Option>) {
    if constexpr (MaskResult) {
      const auto mask = bind_mask(tag, first.value);
      return next(opt::merge(mask));
    } else {
      static_assert(VectorOperand<Tag, decltype(first.value)>,
                    "bcst merge must be broadcastable in the output domain");
      return next(opt::merge(static_cast<ElementOf<Tag>>(first.value.scalar())));
    }
  } else if constexpr (broadcast_index_option_v<Option>) {
    using B = std::remove_cvref_t<decltype(first.value)>;
    const auto indices = bind_vec(Rebind<typename B::Element, Tag>{}, first.value);
    return next(opt::Indexed<std::remove_cv_t<decltype(indices)>, Option::scale>{
        indices});
  } else {
    return next(std::forward<First>(first));
  }
}

template <bool MaskResult, typename MaskTag, VectorTag Tag,
          typename Invoke, typename... Options>
VECOPS_ALWAYS_INLINE decltype(auto) with_broadcast_options(
    Tag tag, Invoke&& invoke, Options&&... options) {
  if constexpr (has_broadcast_options_v<Options...>) {
    return bind_broadcast_options<MaskResult, MaskTag>(
        tag, std::forward<Invoke>(invoke), std::forward<Options>(options)...);
  } else {
    return std::forward<Invoke>(invoke)(std::forward<Options>(options)...);
  }
}

/** Optional backend lowering for an operation that consumes a coefficient. */
template <typename Backend, typename Op>
struct NativeBroadcast {};

template <typename Op, typename Tag, typename... V>
concept NativeBroadcastCall = requires(Op op, Tag tag, V... values) {
  NativeBroadcast<CurrentBackend, std::remove_cvref_t<Op>>::call(op, tag, values...);
};

template <typename... Options>
inline constexpr bool broadcast_explicit_unmasked_v =
    sizeof...(Options) == 1 &&
    (std::same_as<std::remove_cvref_t<Options>, opt::Unmasked> && ...);

template <typename Op, VectorTag Tag, typename... V>
  requires NativeBroadcastCall<Op, Tag, V...>
VECOPS_ALWAYS_INLINE decltype(auto) call_native_broadcast(
    Op op, Tag tag, V... values) {
  return NativeBroadcast<CurrentBackend, Op>::call(op, tag, values...);
}

} // namespace vecops::vec::details

// Use at the public option entry, before constructing any borrowed request.
#define VECOPS_VEC_BIND_BROADCAST_OPTIONS(MaskResult, Tag, ...)             \
  if constexpr (details::has_broadcast_options_v<Options...>) {             \
    return details::with_broadcast_options<MaskResult>(                     \
        Tag, [&](auto&&... bound) -> decltype(auto) {                       \
          return (*this)(Tag, __VA_ARGS__,                                  \
                         std::forward<decltype(bound)>(bound)...);          \
        }, std::forward<Options>(options)...);                              \
  } else

#define VECOPS_VEC_BROADCAST_MASK_QUERY(ResultType)                         \
  template <VectorTag Tag, details::BroadcastOperand M>                     \
    requires details::MaskOperand<Tag, M>                                   \
  VECOPS_ALWAYS_INLINE ResultType operator()(Tag tag, M value) const {      \
    return (*this)(tag, details::bind_mask(tag, value));                    \
  }

// The operation family defines its tag constraint and arity. These overloads
// only participate when at least one of the value positions contains bcst.
#define VECOPS_VEC_BROADCAST_UNARY(TagConstraint)                           \
  template <TagConstraint Tag, typename Arg1, typename... Options>          \
    requires details::BroadcastVectorOperands<Tag, Arg1>                    \
  VECOPS_ALWAYS_INLINE decltype(auto) operator()(                           \
      Tag tag, Arg1 a, Options&&... options) const {                        \
    return (*this)(tag, details::bind_vec(tag, a),                          \
                   std::forward<Options>(options)...);                      \
  }

#define VECOPS_VEC_BROADCAST_BINARY(TagConstraint)                          \
  template <TagConstraint Tag, typename Arg1, typename Arg2, typename... Options>\
    requires details::BroadcastVectorOperands<Tag, Arg1, Arg2>              \
  VECOPS_ALWAYS_INLINE decltype(auto) operator()(                           \
      Tag tag, Arg1 a, Arg2 b, Options&&... options) const {                \
    if constexpr ((sizeof...(Options) == 0 ||                               \
                   details::broadcast_explicit_unmasked_v<Options...>) &&   \
                  details::NativeBroadcastCall<decltype(*this), Tag,        \
                                               Arg1, Arg2>) {               \
      return details::call_native_broadcast(*this, tag, a, b);              \
    } else {                                                                \
      return (*this)(tag, details::bind_vec(tag, a),                        \
                     details::bind_vec(tag, b),                             \
                     std::forward<Options>(options)...);                    \
    }                                                                       \
  }                                                                         \
  template <typename Arg1, typename Arg2, typename... Options>              \
    requires ((details::BroadcastOperand<Arg1> || details::BroadcastOperand<Arg2>) &&\
              TagConstraint<details::BroadcastTag<Arg1, Arg2>> &&           \
              details::BroadcastVectorOperands<                             \
                  details::BroadcastTag<Arg1, Arg2>, Arg1, Arg2>)           \
  VECOPS_ALWAYS_INLINE decltype(auto) operator()(                           \
      Arg1 a, Arg2 b, Options&&... options) const {                         \
    return (*this)(details::BroadcastTag<Arg1, Arg2>{}, a, b,               \
                   std::forward<Options>(options)...);                      \
  }

#define VECOPS_VEC_BROADCAST_TERNARY(TagConstraint)                         \
  template <TagConstraint Tag, typename Arg1, typename Arg2, typename Arg3, \
            typename... Options>                                            \
    requires details::BroadcastVectorOperands<Tag, Arg1, Arg2, Arg3>        \
  VECOPS_ALWAYS_INLINE decltype(auto) operator()(                           \
      Tag tag, Arg1 a, Arg2 b, Arg3 c, Options&&... options) const {        \
    if constexpr ((sizeof...(Options) == 0 ||                               \
                   details::broadcast_explicit_unmasked_v<Options...>) &&   \
                  details::NativeBroadcastCall<decltype(*this), Tag,        \
                                               Arg1, Arg2, Arg3>) {         \
      return details::call_native_broadcast(*this, tag, a, b, c);           \
    } else {                                                                \
      return (*this)(tag, details::bind_vec(tag, a),                        \
                     details::bind_vec(tag, b), details::bind_vec(tag, c),  \
                     std::forward<Options>(options)...);                    \
    }                                                                       \
  }                                                                         \
  template <typename Arg1, typename Arg2, typename Arg3, typename... Options>\
    requires ((details::BroadcastOperand<Arg1> || details::BroadcastOperand<Arg2> ||\
               details::BroadcastOperand<Arg3>) &&                          \
              TagConstraint<details::BroadcastTag<Arg1, Arg2, Arg3>> &&     \
              details::BroadcastVectorOperands<                             \
                  details::BroadcastTag<Arg1, Arg2, Arg3>, Arg1, Arg2, Arg3>)\
  VECOPS_ALWAYS_INLINE decltype(auto) operator()(                           \
      Arg1 a, Arg2 b, Arg3 c, Options&&... options) const {                 \
    return (*this)(details::BroadcastTag<Arg1, Arg2, Arg3>{}, a, b, c,      \
                   std::forward<Options>(options)...);                      \
  }

#endif // VECOPS_VEC_DETAILS_BROADCAST_H
