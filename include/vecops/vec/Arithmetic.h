// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#ifndef VECOPS_VEC_ARITHMETIC_H
#define VECOPS_VEC_ARITHMETIC_H

#include "vecops/vec/Basic.h"
#include "vecops/vec/Request.h"

namespace vecops::vec {

namespace details {

/** Internal dispatch tokens selected by opt::saturate. */
struct SaturatedAddOp {};
struct SaturatedSubOp {};

} // namespace details

/* **************************************************************************** */
//    Binary arithmetic: add, sub, mul, div                               //
/* **************************************************************************** */

struct AddOp {
  VECOPS_VEC_BROADCAST_BINARY(VectorTag)

  template <VectorTag Tag>
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(
      Tag tag, Vec<Tag> a, Vec<Tag> b) const;

  template <VectorTag Tag, typename... Options>
    requires (sizeof...(Options) > 0)
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(
      Tag tag, Vec<Tag> a, Vec<Tag> b, Options&&... options) const;
  template <VectorTag Tag, Active A, Inactive I>
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(
      Tag tag, Vec<Tag> a, Vec<Tag> b,
      const OpRequest<Tag, A, I>& request) const;

  template <TagInferableVector V, typename... Options>
  VECOPS_ALWAYS_INLINE V operator()(
      V a, V b, Options&&... options) const {
    return (*this)(
        VecToTag<V>{}, a, b, std::forward<Options>(options)...);
  }

  /**
   * Low-layer masked entry used by option dispatchers and backends:
   * (tag, values..., mask, inactive, policy) bypasses option parsing.
   */
  template <VectorTag Tag, typename Policy>
    requires (details::arithmetic_inactive_policy<Policy>)
  inline Vec<Tag> operator()(
      Tag tag, Vec<Tag> a, Vec<Tag> b, Mask<Tag> mask,
      Vec<Tag> inactive, Policy policy) const {
    return details::execute(*this, tag, a, b, mask, inactive, policy);
  }

  /**
   * Word-level entry for multi-word Tags; single-word Tags resolve to the
   * whole-Tag overloads above via execute()'s word_count == 1 branch. Used
   * by backend implementations and shared helpers.
   */
  template <VectorTag Tag>
    requires (details::multi_word_tag_v<Tag>)
  inline NativeWordVec<Tag> operator()(
      Tag tag, NativeWordVec<Tag> a, NativeWordVec<Tag> b) const {
    return details::execute_word<0, details::CurrentBackend>(*this, tag, a, b);
  }
};

struct SubOp {
  VECOPS_VEC_BROADCAST_BINARY(VectorTag)

  template <VectorTag Tag>
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(
      Tag tag, Vec<Tag> a, Vec<Tag> b) const;

  template <VectorTag Tag, typename... Options>
    requires (sizeof...(Options) > 0)
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(
      Tag tag, Vec<Tag> a, Vec<Tag> b, Options&&... options) const;
  template <VectorTag Tag, Active A, Inactive I>
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(
      Tag tag, Vec<Tag> a, Vec<Tag> b,
      const OpRequest<Tag, A, I>& request) const;

  template <TagInferableVector V, typename... Options>
  VECOPS_ALWAYS_INLINE V operator()(
      V a, V b, Options&&... options) const {
    return (*this)(
        VecToTag<V>{}, a, b, std::forward<Options>(options)...);
  }

  /**
   * Low-layer masked entry used by option dispatchers and backends:
   * (tag, values..., mask, inactive, policy) bypasses option parsing.
   */
  template <VectorTag Tag, typename Policy>
    requires (details::arithmetic_inactive_policy<Policy>)
  inline Vec<Tag> operator()(
      Tag tag, Vec<Tag> a, Vec<Tag> b, Mask<Tag> mask,
      Vec<Tag> inactive, Policy policy) const {
    return details::execute(*this, tag, a, b, mask, inactive, policy);
  }

  /**
   * Word-level entry for multi-word Tags; single-word Tags resolve to the
   * whole-Tag overloads above via execute()'s word_count == 1 branch. Used
   * by backend implementations and shared helpers.
   */
  template <VectorTag Tag>
    requires (details::multi_word_tag_v<Tag>)
  inline NativeWordVec<Tag> operator()(
      Tag tag, NativeWordVec<Tag> a, NativeWordVec<Tag> b) const {
    return details::execute_word<0, details::CurrentBackend>(*this, tag, a, b);
  }
};

struct MulOp {
  VECOPS_VEC_BROADCAST_BINARY(VectorTag)

  template <VectorTag Tag>
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(
      Tag tag, Vec<Tag> a, Vec<Tag> b) const;

  template <VectorTag Tag, typename... Options>
    requires (sizeof...(Options) > 0)
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(
      Tag tag, Vec<Tag> a, Vec<Tag> b, Options&&... options) const;
  template <VectorTag Tag, Active A, Inactive I>
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(
      Tag tag, Vec<Tag> a, Vec<Tag> b,
      const OpRequest<Tag, A, I>& request) const;

  template <TagInferableVector V, typename... Options>
  VECOPS_ALWAYS_INLINE V operator()(
      V a, V b, Options&&... options) const {
    return (*this)(
        VecToTag<V>{}, a, b, std::forward<Options>(options)...);
  }

  /**
   * Low-layer masked entry used by option dispatchers and backends:
   * (tag, values..., mask, inactive, policy) bypasses option parsing.
   */
  template <VectorTag Tag, typename Policy>
    requires (details::arithmetic_inactive_policy<Policy>)
  inline Vec<Tag> operator()(
      Tag tag, Vec<Tag> a, Vec<Tag> b, Mask<Tag> mask,
      Vec<Tag> inactive, Policy policy) const {
    return details::execute(*this, tag, a, b, mask, inactive, policy);
  }

  /**
   * Word-level entry for multi-word Tags; single-word Tags resolve to the
   * whole-Tag overloads above via execute()'s word_count == 1 branch. Used
   * by backend implementations and shared helpers.
   */
  template <VectorTag Tag>
    requires (details::multi_word_tag_v<Tag>)
  inline NativeWordVec<Tag> operator()(
      Tag tag, NativeWordVec<Tag> a, NativeWordVec<Tag> b) const {
    return details::execute_word<0, details::CurrentBackend>(*this, tag, a, b);
  }
};

/** High element-width half of the exact signed or unsigned lane product. */
struct MulHiOp {
  template <typename A, typename B, typename... Options>
    requires ((details::BroadcastOperand<A> || details::BroadcastOperand<B>) &&
              VectorTag<details::BroadcastTag<A, B>> &&
              std::integral<ElementOf<details::BroadcastTag<A, B>>> &&
              details::BroadcastVectorOperands<details::BroadcastTag<A, B>, A, B>)
  VECOPS_ALWAYS_INLINE auto operator()(A a, B b, Options&&... options) const {
    return (*this)(details::BroadcastTag<A, B>{}, a, b,
                   std::forward<Options>(options)...);
  }

  template <VectorTag Tag, typename A, typename B, typename... Options>
    requires (std::integral<ElementOf<Tag>> && details::BroadcastVectorOperands<Tag, A, B>)
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(Tag tag, A a, B b, Options&&... options) const {
    return (*this)(tag, details::bind_vec(tag, a), details::bind_vec(tag, b),
                   std::forward<Options>(options)...);
  }

  template <VectorTag Tag>
    requires std::integral<ElementOf<Tag>>
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(
      Tag tag, Vec<Tag> a, Vec<Tag> b) const;

  /** Same masked population options as mul. */
  template <VectorTag Tag, typename... Options>
    requires (std::integral<ElementOf<Tag>> && sizeof...(Options) > 0)
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(
      Tag tag, Vec<Tag> a, Vec<Tag> b, Options&&... options) const;

  template <VectorTag Tag, Active A, Inactive I>
    requires std::integral<ElementOf<Tag>>
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(
      Tag tag, Vec<Tag> a, Vec<Tag> b, OpRequest<Tag, A, I> request) const;

  template <TagInferableVector V, typename... Options>
    requires std::integral<ElementOf<VecToTag<V>>>
  VECOPS_ALWAYS_INLINE V operator()(
      V a, V b, Options&&... options) const {
    return (*this)(VecToTag<V>{}, a, b, std::forward<Options>(options)...);
  }

  template <VectorTag Tag>
    requires (std::integral<ElementOf<Tag>> && details::multi_word_tag_v<Tag>)
  VECOPS_ALWAYS_INLINE NativeWordVec<Tag> operator()(
      Tag tag, NativeWordVec<Tag> a, NativeWordVec<Tag> b) const {
    return details::execute_word<0, details::CurrentBackend>(*this, tag, a, b);
  }
};

/**
 * Both halves of the exact integer lane product. The low half has modulo
 * 2^W semantics, where W is the element width. The high half uses the
 * operands' signedness. The two output references must be distinct.
 */
struct MulLoHiOp {
  template <typename A, typename B, IntegerVectorValue V, typename... Options>
    requires details::BroadcastVectorOperands<VecToTag<V>, A, B>
  VECOPS_ALWAYS_INLINE void operator()(
      A a, B b, V& lo, V& hi, Options&&... options) const {
    (*this)(VecToTag<V>{}, a, b, lo, hi, std::forward<Options>(options)...);
  }

  template <VectorTag Tag, typename A, typename B, typename... Options>
    requires (std::integral<ElementOf<Tag>> && details::BroadcastVectorOperands<Tag, A, B>)
  VECOPS_ALWAYS_INLINE void operator()(
      Tag tag, A a, B b, Vec<Tag>& lo, Vec<Tag>& hi, Options&&... options) const {
    (*this)(tag, details::bind_vec(tag, a), details::bind_vec(tag, b), lo, hi,
            std::forward<Options>(options)...);
  }

  template <VectorTag Tag>
    requires std::integral<ElementOf<Tag>>
  VECOPS_ALWAYS_INLINE void operator()(
      Tag tag, Vec<Tag> a, Vec<Tag> b, Vec<Tag>& lo, Vec<Tag>& hi) const;

  /** With opt::masked, both outputs use the same population policy as mul. */
  template <VectorTag Tag, typename... Options>
    requires (std::integral<ElementOf<Tag>> && sizeof...(Options) > 0)
  VECOPS_ALWAYS_INLINE void operator()(
      Tag tag, Vec<Tag> a, Vec<Tag> b, Vec<Tag>& lo, Vec<Tag>& hi,
      Options&&... options) const;

  template <TagInferableVector V, typename... Options>
    requires std::integral<ElementOf<VecToTag<V>>>
  VECOPS_ALWAYS_INLINE void operator()(
      V a, V b, V& lo, V& hi, Options&&... options) const {
    (*this)(VecToTag<V>{}, a, b, lo, hi, std::forward<Options>(options)...);
  }

  template <VectorTag Tag>
    requires (std::integral<ElementOf<Tag>> && details::multi_word_tag_v<Tag>)
  VECOPS_ALWAYS_INLINE void operator()(
      Tag tag, NativeWordVec<Tag> a, NativeWordVec<Tag> b,
      NativeWordVec<Tag>& lo, NativeWordVec<Tag>& hi) const {
    details::execute_word<0, details::CurrentBackend>(*this, tag, a, b, lo, hi);
  }
};

struct DivOp {
  VECOPS_VEC_BROADCAST_BINARY(FloatingTag)

  template <FloatingTag Tag>
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(
      Tag tag, Vec<Tag> a, Vec<Tag> b) const;

  template <FloatingTag Tag, typename... Options>
    requires (sizeof...(Options) > 0)
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(
      Tag tag, Vec<Tag> a, Vec<Tag> b, Options&&... options) const;
  template <FloatingTag Tag, Active A, Inactive I>
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(
      Tag tag, Vec<Tag> a, Vec<Tag> b,
      const OpRequest<Tag, A, I>& request) const;

  template <FloatingVectorValue V, typename... Options>
  VECOPS_ALWAYS_INLINE V operator()(
      V a, V b, Options&&... options) const {
    return (*this)(
        VecToTag<V>{}, a, b, std::forward<Options>(options)...);
  }

  /** Low-layer masked entry; see AddOp for the protocol. */
  template <FloatingTag Tag, typename Policy>
    requires (details::arithmetic_inactive_policy<Policy>)
  inline Vec<Tag> operator()(
      Tag tag, Vec<Tag> a, Vec<Tag> b, Mask<Tag> mask,
      Vec<Tag> inactive, Policy policy) const {
    return details::execute(*this, tag, a, b, mask, inactive, policy);
  }

  /** Word-level entry for multi-word Tags; see AddOp. */
  template <FloatingTag Tag>
    requires (details::multi_word_tag_v<Tag>)
  inline NativeWordVec<Tag> operator()(
      Tag tag, NativeWordVec<Tag> a, NativeWordVec<Tag> b) const {
    return details::execute_word<0, details::CurrentBackend>(*this, tag, a, b);
  }
};

/** Copies only the IEEE sign bit of sign into magnitude. */
struct CopySignOp {
  VECOPS_VEC_BROADCAST_BINARY(FloatingTag)

  template <FloatingTag Tag>
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(
      Tag tag, Vec<Tag> magnitude, Vec<Tag> sign) const;

  template <FloatingTag Tag, typename... Options>
    requires (sizeof...(Options) > 0)
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(
      Tag tag, Vec<Tag> magnitude, Vec<Tag> sign,
      Options&&... options) const;

  template <FloatingTag Tag, Active A, Inactive I>
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(
      Tag tag, Vec<Tag> magnitude, Vec<Tag> sign,
      const OpRequest<Tag, A, I>& request) const;

  template <FloatingVectorValue V, typename... Options>
  VECOPS_ALWAYS_INLINE V operator()(
      V magnitude, V sign, Options&&... options) const {
    return (*this)(
        VecToTag<V>{}, magnitude, sign,
        std::forward<Options>(options)...);
  }

  template <FloatingTag Tag, typename Policy>
    requires (details::arithmetic_inactive_policy<Policy>)
  inline Vec<Tag> operator()(
      Tag tag, Vec<Tag> magnitude, Vec<Tag> sign, Mask<Tag> mask,
      Vec<Tag> inactive, Policy policy) const {
    return details::execute(
        *this, tag, magnitude, sign, mask, inactive, policy);
  }

  template <FloatingTag Tag>
    requires (details::multi_word_tag_v<Tag>)
  inline NativeWordVec<Tag> operator()(
      Tag tag, NativeWordVec<Tag> magnitude,
      NativeWordVec<Tag> sign) const {
    return details::execute_word<0, details::CurrentBackend>(
        *this, tag, magnitude, sign);
  }
};

/* **************************************************************************** */
//    Extrema: min, max                                                   //
/* **************************************************************************** */

#define VECOPS_VEC_DECLARE_EXTREMA_OP(OpType)                           \
  struct OpType {                                                       \
    VECOPS_VEC_BROADCAST_BINARY(VectorTag) \
    template <VectorTag Tag>                                           \
    VECOPS_ALWAYS_INLINE Vec<Tag> operator()(                           \
        Tag tag, Vec<Tag> a, Vec<Tag> b) const;                         \
    template <VectorTag Tag, typename... Options>                       \
      requires (sizeof...(Options) > 0)                                \
    VECOPS_ALWAYS_INLINE Vec<Tag> operator()(                           \
        Tag tag, Vec<Tag> a, Vec<Tag> b, Options&&... options) const; \
    template <VectorTag Tag, Active A, Inactive I>                       \
    VECOPS_ALWAYS_INLINE Vec<Tag> operator()(                           \
        Tag tag, Vec<Tag> a, Vec<Tag> b,                                          \
        const OpRequest<Tag, A, I>& request) const;   \
    template <TagInferableVector V, typename... Options>                \
    VECOPS_ALWAYS_INLINE V operator()(                                  \
        V a, V b, Options&&... options) const {                         \
      return (*this)(                                                   \
          VecToTag<V>{}, a, b, std::forward<Options>(options)...);     \
    }                                                                   \
    template <VectorTag Tag, typename Policy>                           \
      requires (details::arithmetic_inactive_policy<Policy>)            \
    inline Vec<Tag> operator()(                           \
        Tag tag, Vec<Tag> a, Vec<Tag> b, Mask<Tag> mask,                \
        Vec<Tag> inactive, Policy policy) const {                      \
      return details::execute(                                          \
          *this, tag, a, b, mask, inactive, policy);                    \
    }                                                                   \
    template <VectorTag Tag>                                            \
      requires (details::multi_word_tag_v<Tag>)                         \
    inline NativeWordVec<Tag> operator()(                \
        Tag tag, NativeWordVec<Tag> a, NativeWordVec<Tag> b) const {   \
      return details::execute_word<0, details::CurrentBackend>(                 \
          *this, tag, a, b);                                            \
    }                                                                   \
  }

VECOPS_VEC_DECLARE_EXTREMA_OP(MinOp);
VECOPS_VEC_DECLARE_EXTREMA_OP(MaxOp);

#undef VECOPS_VEC_DECLARE_EXTREMA_OP

/* **************************************************************************** */
//    Clamp                                                                     //
/* **************************************************************************** */

struct ClampOp {
  VECOPS_VEC_BROADCAST_TERNARY(VectorTag)

  template <VectorTag Tag>
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(
      Tag tag, Vec<Tag> value, Vec<Tag> lower, Vec<Tag> upper) const;

  template <VectorTag Tag, typename... Options>
    requires (sizeof...(Options) > 0)
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(
      Tag tag, Vec<Tag> value, Vec<Tag> lower, Vec<Tag> upper,
      Options&&... options) const;

  template <VectorTag Tag, Active A, Inactive I>
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(
      Tag tag, Vec<Tag> value, Vec<Tag> lower, Vec<Tag> upper,
      const OpRequest<Tag, A, I>& request) const;

  template <TagInferableVector V, typename... Options>
  VECOPS_ALWAYS_INLINE V operator()(
      V value, V lower, V upper, Options&&... options) const {
    return (*this)(
        VecToTag<V>{}, value, lower, upper,
        std::forward<Options>(options)...);
  }

  template <VectorTag Tag, typename Policy>
    requires (details::arithmetic_inactive_policy<Policy>)
  inline Vec<Tag> operator()(
      Tag tag, Vec<Tag> value, Vec<Tag> lower, Vec<Tag> upper,
      Mask<Tag> mask, Vec<Tag> inactive, Policy policy) const {
    return details::execute(
        *this, tag, value, lower, upper, mask, inactive, policy);
  }

  template <VectorTag Tag>
    requires (details::multi_word_tag_v<Tag>)
  inline NativeWordVec<Tag> operator()(
      Tag tag, NativeWordVec<Tag> value, NativeWordVec<Tag> lower,
      NativeWordVec<Tag> upper) const {
    return details::execute_word<0, details::CurrentBackend>(
        *this, tag, value, lower, upper);
  }
};

/* **************************************************************************** */
//    Unary arithmetic: neg, abs                                          //
/* **************************************************************************** */

#define VECOPS_VEC_DECLARE_UNARY_ARITHMETIC_OP(OpType)                 \
  struct OpType {                                                       \
    VECOPS_VEC_BROADCAST_UNARY(VectorTag) \
    template <VectorTag Tag>                                           \
    VECOPS_ALWAYS_INLINE Vec<Tag> operator()(                           \
        Tag tag, Vec<Tag> value) const;                                 \
    template <VectorTag Tag, typename... Options>                       \
      requires (sizeof...(Options) > 0)                                \
    VECOPS_ALWAYS_INLINE Vec<Tag> operator()(                           \
        Tag tag, Vec<Tag> value, Options&&... options) const; \
    template <VectorTag Tag, Active A, Inactive I>                       \
    VECOPS_ALWAYS_INLINE Vec<Tag> operator()(                           \
        Tag tag, Vec<Tag> value,                                          \
        const OpRequest<Tag, A, I>& request) const;           \
    template <TagInferableVector V, typename... Options>                \
    VECOPS_ALWAYS_INLINE V operator()(                                  \
        V value, Options&&... options) const {                          \
      return (*this)(                                                   \
          VecToTag<V>{}, value, std::forward<Options>(options)...);    \
    }                                                                   \
    template <VectorTag Tag, typename Policy>                           \
      requires (details::arithmetic_inactive_policy<Policy>)            \
    inline Vec<Tag> operator()(                           \
        Tag tag, Vec<Tag> value, Mask<Tag> mask,                        \
        Vec<Tag> inactive, Policy policy) const {                      \
      return details::execute(                                          \
          *this, tag, value, mask, inactive, policy);                   \
    }                                                                   \
    template <VectorTag Tag>                                            \
      requires (details::multi_word_tag_v<Tag>)                         \
    inline NativeWordVec<Tag> operator()(                \
        Tag tag, NativeWordVec<Tag> value) const {                     \
      return details::execute_word<0, details::CurrentBackend>(                 \
          *this, tag, value);                                           \
    }                                                                   \
  }

VECOPS_VEC_DECLARE_UNARY_ARITHMETIC_OP(NegOp);
VECOPS_VEC_DECLARE_UNARY_ARITHMETIC_OP(AbsOp);

#undef VECOPS_VEC_DECLARE_UNARY_ARITHMETIC_OP

/* **************************************************************************** */
//    Floating-point unary: sqrt                                           //
/* **************************************************************************** */

#define VECOPS_VEC_DECLARE_FLOATING_UNARY_OP(OpType)                   \
  struct OpType {                                                       \
    VECOPS_VEC_BROADCAST_UNARY(FloatingTag) \
    template <FloatingTag Tag>                                         \
    VECOPS_ALWAYS_INLINE Vec<Tag> operator()(                           \
        Tag tag, Vec<Tag> value) const;                                 \
    template <FloatingTag Tag, typename... Options>                     \
      requires (sizeof...(Options) > 0)                                \
    VECOPS_ALWAYS_INLINE Vec<Tag> operator()(                           \
        Tag tag, Vec<Tag> value, Options&&... options) const; \
    template <FloatingTag Tag, Active A, Inactive I>                       \
    VECOPS_ALWAYS_INLINE Vec<Tag> operator()(                           \
        Tag tag, Vec<Tag> value,                                          \
        const OpRequest<Tag, A, I>& request) const;           \
    template <FloatingVectorValue V, typename... Options>               \
    VECOPS_ALWAYS_INLINE V operator()(                                  \
        V value, Options&&... options) const {                          \
      return (*this)(                                                   \
          VecToTag<V>{}, value, std::forward<Options>(options)...);    \
    }                                                                   \
    template <FloatingTag Tag, typename Policy>                         \
      requires (details::arithmetic_inactive_policy<Policy>)            \
    inline Vec<Tag> operator()(                           \
        Tag tag, Vec<Tag> value, Mask<Tag> mask,                        \
        Vec<Tag> inactive, Policy policy) const {                      \
      return details::execute(                                          \
          *this, tag, value, mask, inactive, policy);                   \
    }                                                                   \
    template <FloatingTag Tag>                                          \
      requires (details::multi_word_tag_v<Tag>)                         \
    inline NativeWordVec<Tag> operator()(                \
        Tag tag, NativeWordVec<Tag> value) const {                     \
      return details::execute_word<0, details::CurrentBackend>(                 \
          *this, tag, value);                                           \
    }                                                                   \
  }

VECOPS_VEC_DECLARE_FLOATING_UNARY_OP(SqrtOp);
#undef VECOPS_VEC_DECLARE_FLOATING_UNARY_OP

/* **************************************************************************** */
//    Fused multiply-add: fmadd, fmsub, fnmadd, fnmsub                   //
/* **************************************************************************** */

#define VECOPS_VEC_DECLARE_FMA_OP(OpType)                               \
  struct OpType {                                                       \
    VECOPS_VEC_BROADCAST_TERNARY(VectorTag) \
    template <VectorTag Tag>                                           \
    VECOPS_ALWAYS_INLINE Vec<Tag> operator()(                           \
        Tag tag, Vec<Tag> a, Vec<Tag> b, Vec<Tag> c) const;             \
    template <VectorTag Tag, typename... Options>                       \
      requires (sizeof...(Options) > 0)                                \
    VECOPS_ALWAYS_INLINE Vec<Tag> operator()(                           \
        Tag tag, Vec<Tag> a, Vec<Tag> b, Vec<Tag> c,                    \
        Options&&... options) const; \
    template <VectorTag Tag, Active A, Inactive I>                       \
    VECOPS_ALWAYS_INLINE Vec<Tag> operator()(                           \
        Tag tag, Vec<Tag> a, Vec<Tag> b, Vec<Tag> c,                    \
        const OpRequest<Tag, A, I>& request) const;                                    \
    template <TagInferableVector V, typename... Options>                \
    VECOPS_ALWAYS_INLINE V operator()(                                  \
        V a, V b, V c, Options&&... options) const {                    \
      return (*this)(                                                   \
          VecToTag<V>{}, a, b, c, std::forward<Options>(options)...);  \
    }                                                                   \
    template <VectorTag Tag, typename Policy>                           \
      requires (details::arithmetic_inactive_policy<Policy>)            \
    inline Vec<Tag> operator()(                           \
        Tag tag, Vec<Tag> a, Vec<Tag> b, Vec<Tag> c, Mask<Tag> mask,    \
        Vec<Tag> inactive, Policy policy) const {                      \
      return details::execute(                                          \
          *this, tag, a, b, c, mask, inactive, policy);                 \
    }                                                                   \
    template <VectorTag Tag>                                            \
      requires (details::multi_word_tag_v<Tag>)                         \
    inline NativeWordVec<Tag> operator()(                \
        Tag tag, NativeWordVec<Tag> a, NativeWordVec<Tag> b,            \
        NativeWordVec<Tag> c) const {                                  \
      return details::execute_word<0, details::CurrentBackend>(                 \
          *this, tag, a, b, c);                                         \
    }                                                                   \
  }

VECOPS_VEC_DECLARE_FMA_OP(FmaddOp);
VECOPS_VEC_DECLARE_FMA_OP(FmsubOp);
VECOPS_VEC_DECLARE_FMA_OP(FnmaddOp);
VECOPS_VEC_DECLARE_FMA_OP(FnmsubOp);

#undef VECOPS_VEC_DECLARE_FMA_OP

/**
 * Public entry-point variables. Declared before the backend includes below so
 * that details-layer implementations can call them by their short names
 * (details/Basic.h already follows this layout for fill/zeros/blend). The
 * operator() definitions live after the backend includes: backends must be
 * able to specialize dispatch before those definitions instantiate them.
 */
inline constexpr AddOp add{};
inline constexpr SubOp sub{};
inline constexpr MulOp mul{};
inline constexpr MulHiOp mul_hi{};
inline constexpr MulLoHiOp mul_lohi{};
inline constexpr DivOp div{};
inline constexpr CopySignOp copysign{};
inline constexpr MinOp min{};
inline constexpr MaxOp max{};
inline constexpr ClampOp clamp{};
inline constexpr NegOp neg{};
inline constexpr AbsOp abs{};
inline constexpr SqrtOp sqrt{};
inline constexpr FmaddOp fmadd{};
inline constexpr FmsubOp fmsub{};
inline constexpr FnmaddOp fnmadd{};
inline constexpr FnmsubOp fnmsub{};

} // namespace vecops::vec

#include "vecops/vec/details/Dispatch.h"
#include "vecops/vec/details/Arithmetic.h"
#include "vecops/vec/details/scalar/Arithmetic.h"

#if defined(ARCH_X86_FAMILY) && !defined(CPU_CAPABILITY_GENERIC)
#include "vecops/vec/details/x86/Arithmetic.h"
#include "vecops/vec/details/x86/Multiply.h"
#elif defined(CPU_CAPABILITY_SVE)
#include "vecops/vec/details/sve/Arithmetic.h"
#include "vecops/vec/details/sve/BroadcastArithmetic.h"
#endif

namespace vecops::vec {

/**
 * Computes r[i] = a[i] + b[i] for every logical lane 0 <= i < size(tag).
 *
 * Integer addition wraps modulo 2^bits by default. opt::saturate instead
 * evaluates the mathematical sum and clamps it to the integer element type's
 * range; opt::wrap explicitly selects the default. The overflow options are
 * invalid for floating Tags. float16_t and bfloat16_t results are rounded back
 * to their respective element formats. Multi-word Tags are automatically
 * batched unless a backend supplies a whole-Tag NativeImpl.
 *
 * @see sub, mul, div for other arithmetic operations.
 * @see opt::masked, opt::zero, opt::merge for masking options.
 */
template <VectorTag Tag>
VECOPS_ALWAYS_INLINE Vec<Tag> AddOp::operator()(
    Tag tag, Vec<Tag> a, Vec<Tag> b) const {
  return details::execute(*this, tag, a, b);
}


/**
 * Computes r[i] = a[i] + b[i] in lanes selected by exactly one
 * opt::masked(mask) option. Inactive lanes come from a by default,
 * ElementOf<Tag>{} with opt::zero, or the scalar/vector supplied by one
 * opt::merge(value). opt::zero and opt::merge are mutually exclusive.
 *
 * Integer addition wraps modulo 2^bits unless opt::saturate is present.
 * opt::wrap and opt::saturate are mutually exclusive; either can be the only
 * option, in which case the call is unmasked. Floating-point arithmetic
 * follows the backend's native format and rounding behavior; float16_t and
 * bfloat16_t are rounded back to their element formats.
 */
template <VectorTag Tag, typename... Options>
  requires (sizeof...(Options) > 0)
VECOPS_ALWAYS_INLINE Vec<Tag> AddOp::operator()(
    Tag tag, Vec<Tag> a, Vec<Tag> b, Options&&... options) const {
  VECOPS_VEC_BIND_BROADCAST_OPTIONS(false, tag, a, b)
  return details::execute_add_sub_options(
      *this, details::SaturatedAddOp{}, tag, a, b,
      std::forward<Options>(options)...);
}
template <VectorTag Tag, Active A, Inactive I>
VECOPS_ALWAYS_INLINE Vec<Tag> AddOp::operator()(
    Tag tag, Vec<Tag> a, Vec<Tag> b,
    const OpRequest<Tag, A, I>& request) const {
  return details::execute_arithmetic_request(*this, tag, a, b, request);
}

/**
 * Computes r[i] = a[i] - b[i] for every logical lane 0 <= i < size(tag).
 *
 * Integer subtraction wraps modulo 2^bits by default. opt::saturate clamps the
 * mathematical difference to the integer element type's range, while
 * opt::wrap explicitly selects the default. Floating-point arithmetic follows
 * the backend's native format and rounding behavior; float16_t and bfloat16_t
 * are rounded back to their element formats.
 */
template <VectorTag Tag>
VECOPS_ALWAYS_INLINE Vec<Tag> SubOp::operator()(
    Tag tag, Vec<Tag> a, Vec<Tag> b) const {
  return details::execute(*this, tag, a, b);
}

/**
 * Computes r[i] = a[i] - b[i] in lanes selected by exactly one
 * opt::masked(mask) option. Inactive lanes come from a by default, zero with
 * opt::zero, or one scalar/vector opt::merge(value). The population options
 * are mutually exclusive. Integer subtraction wraps modulo 2^bits unless
 * opt::saturate is present; an overflow-policy-only call is unmasked. Floating
 * results use the same format and rounding behavior as unmasked subtraction.
 */
template <VectorTag Tag, typename... Options>
  requires (sizeof...(Options) > 0)
VECOPS_ALWAYS_INLINE Vec<Tag> SubOp::operator()(
    Tag tag, Vec<Tag> a, Vec<Tag> b, Options&&... options) const {
  VECOPS_VEC_BIND_BROADCAST_OPTIONS(false, tag, a, b)
  return details::execute_add_sub_options(
      *this, details::SaturatedSubOp{}, tag, a, b,
      std::forward<Options>(options)...);
}
template <VectorTag Tag, Active A, Inactive I>
VECOPS_ALWAYS_INLINE Vec<Tag> SubOp::operator()(
    Tag tag, Vec<Tag> a, Vec<Tag> b,
    const OpRequest<Tag, A, I>& request) const {
  return details::execute_arithmetic_request(*this, tag, a, b, request);
}

/**
 * Computes r[i] = a[i] * b[i] for every logical lane 0 <= i < size(tag).
 *
 * Integer multiplication returns the low element-width bits (modulo 2^bits).
 * Floating-point arithmetic follows the backend's native format and rounding
 * behavior; float16_t and bfloat16_t are rounded back to their formats.
 */
template <VectorTag Tag>
VECOPS_ALWAYS_INLINE Vec<Tag> MulOp::operator()(
    Tag tag, Vec<Tag> a, Vec<Tag> b) const {
  return details::execute(*this, tag, a, b);
}

/**
 * Computes r[i] = a[i] * b[i] in lanes selected by exactly one
 * opt::masked(mask) option. Inactive lanes come from a by default, zero with
 * opt::zero, or one scalar/vector opt::merge(value). The population options
 * are mutually exclusive. Integer multiplication is modulo 2^bits; floating
 * results use the same format and rounding behavior as unmasked multiplication.
 */
template <VectorTag Tag, typename... Options>
  requires (sizeof...(Options) > 0)
VECOPS_ALWAYS_INLINE Vec<Tag> MulOp::operator()(
    Tag tag, Vec<Tag> a, Vec<Tag> b, Options&&... options) const {
  VECOPS_VEC_BIND_BROADCAST_OPTIONS(false, tag, a, b)
  return details::execute_arithmetic_options(
      *this, tag, a, b, std::forward<Options>(options)...);
}
template <VectorTag Tag, Active A, Inactive I>
VECOPS_ALWAYS_INLINE Vec<Tag> MulOp::operator()(
    Tag tag, Vec<Tag> a, Vec<Tag> b,
    const OpRequest<Tag, A, I>& request) const {
  return details::execute_arithmetic_request(*this, tag, a, b, request);
}

template <VectorTag Tag>
  requires std::integral<ElementOf<Tag>>
VECOPS_ALWAYS_INLINE Vec<Tag> MulHiOp::operator()(
    Tag tag, Vec<Tag> a, Vec<Tag> b) const {
  return details::execute(*this, tag, a, b);
}

template <VectorTag Tag, typename... Options>
  requires (std::integral<ElementOf<Tag>> && sizeof...(Options) > 0)
VECOPS_ALWAYS_INLINE Vec<Tag> MulHiOp::operator()(
    Tag tag, Vec<Tag> a, Vec<Tag> b, Options&&... options) const {
  VECOPS_VEC_BIND_BROADCAST_OPTIONS(false, tag, a, b)
  return details::execute_arithmetic_options(
      *this, tag, a, b, std::forward<Options>(options)...);
}

template <VectorTag Tag, Active A, Inactive I>
  requires std::integral<ElementOf<Tag>>
VECOPS_ALWAYS_INLINE Vec<Tag> MulHiOp::operator()(
    Tag tag, Vec<Tag> a, Vec<Tag> b, OpRequest<Tag, A, I> request) const {
  return details::execute_arithmetic_request(*this, tag, a, b, request);
}

template <VectorTag Tag>
  requires std::integral<ElementOf<Tag>>
VECOPS_ALWAYS_INLINE void MulLoHiOp::operator()(
    Tag tag, Vec<Tag> a, Vec<Tag> b, Vec<Tag>& lo, Vec<Tag>& hi) const {
  details::execute(*this, tag, a, b, lo, hi);
}

template <VectorTag Tag, typename... Options>
  requires (std::integral<ElementOf<Tag>> && sizeof...(Options) > 0)
VECOPS_ALWAYS_INLINE void MulLoHiOp::operator()(
    Tag tag, Vec<Tag> a, Vec<Tag> b, Vec<Tag>& lo, Vec<Tag>& hi,
    Options&&... options) const {
  VECOPS_VEC_BIND_BROADCAST_OPTIONS(false, tag, a, b, lo, hi)
  details::execute_mul_lohi_options(
      *this, tag, a, b, lo, hi, std::forward<Options>(options)...);
}

/**
 * Computes floating-point r[i] = a[i] / b[i] in every logical lane.
 *
 * Only floating-point Tags are supported (FloatingTag constraint). Division
 * by zero produces a backend-dependent result (typically infinity or NaN).
 * Integer division is not available; use shr for power-of-two division.
 *
 * @see Math.h rcp for a reciprocal with selectable accuracy.
 */
template <FloatingTag Tag>
VECOPS_ALWAYS_INLINE Vec<Tag> DivOp::operator()(
    Tag tag, Vec<Tag> a, Vec<Tag> b) const {
  return details::execute(*this, tag, a, b);
}

/**
 * Computes division in lanes selected by exactly one `opt::masked(mask)`.
 * Inactive lanes preserve a by default, or use `opt::zero` / scalar-or-vector
 * `opt::merge`.
 */
template <FloatingTag Tag, typename... Options>
  requires (sizeof...(Options) > 0)
VECOPS_ALWAYS_INLINE Vec<Tag> DivOp::operator()(
    Tag tag, Vec<Tag> a, Vec<Tag> b, Options&&... options) const {
  VECOPS_VEC_BIND_BROADCAST_OPTIONS(false, tag, a, b)
  return details::execute_arithmetic_options(
      *this, tag, a, b, std::forward<Options>(options)...);
}
template <FloatingTag Tag, Active A, Inactive I>
VECOPS_ALWAYS_INLINE Vec<Tag> DivOp::operator()(
    Tag tag, Vec<Tag> a, Vec<Tag> b,
    const OpRequest<Tag, A, I>& request) const {
  return details::execute_arithmetic_request(*this, tag, a, b, request);
}

/**
 * Returns magnitude with its sign bit replaced by sign's sign bit. The
 * remaining exponent and significand bits are copied unchanged, including
 * NaN payloads and signed-zero magnitude bits.
 */
template <FloatingTag Tag>
VECOPS_ALWAYS_INLINE Vec<Tag> CopySignOp::operator()(
    Tag tag, Vec<Tag> magnitude, Vec<Tag> sign) const {
  return details::execute(*this, tag, magnitude, sign);
}

template <FloatingTag Tag, typename... Options>
  requires (sizeof...(Options) > 0)
VECOPS_ALWAYS_INLINE Vec<Tag> CopySignOp::operator()(
    Tag tag, Vec<Tag> magnitude, Vec<Tag> sign,
    Options&&... options) const {
  VECOPS_VEC_BIND_BROADCAST_OPTIONS(false, tag, magnitude, sign)
  return details::execute_arithmetic_options(
      *this, tag, magnitude, sign,
      std::forward<Options>(options)...);
}

template <FloatingTag Tag, Active A, Inactive I>
VECOPS_ALWAYS_INLINE Vec<Tag> CopySignOp::operator()(
    Tag tag, Vec<Tag> magnitude, Vec<Tag> sign,
    const OpRequest<Tag, A, I>& request) const {
  return details::execute_arithmetic_request(
      *this, tag, magnitude, sign, request);
}


#define VECOPS_VEC_DEFINE_EXTREMA_OP(OpType, Name)                     \
  template <VectorTag Tag>                                             \
  VECOPS_ALWAYS_INLINE Vec<Tag> OpType::operator()(                    \
      Tag tag, Vec<Tag> a, Vec<Tag> b) const {                         \
    return details::execute(*this, tag, a, b);                         \
  }                                                                    \
  template <VectorTag Tag, typename... Options>                        \
    requires (sizeof...(Options) > 0)                                 \
  VECOPS_ALWAYS_INLINE Vec<Tag> OpType::operator()(                    \
      Tag tag, Vec<Tag> a, Vec<Tag> b, Options&&... options) const {   \
    VECOPS_VEC_BIND_BROADCAST_OPTIONS(false, tag, a, b) \
    return details::execute_arithmetic_options(                        \
        *this, tag, a, b, std::forward<Options>(options)...);          \
  }                                                                    \
  template <VectorTag Tag, Active A, Inactive I>                       \
  VECOPS_ALWAYS_INLINE Vec<Tag> OpType::operator()(                    \
      Tag tag, Vec<Tag> a, Vec<Tag> b,                                 \
      const OpRequest<Tag, A, I>& request) const {                     \
    return details::execute_arithmetic_request(                        \
        *this, tag, a, b, request);                                    \
  }                                                                    \
/**
 * Computes the lane-wise minimum. Floating NaN and signed-zero selection
 * follows the active backend, matching the legacy operation. Filtered calls
 * require exactly one opt::masked(mask); inactive lanes preserve a by
 * default, or use opt::zero or one scalar/vector opt::merge value.
 */
VECOPS_VEC_DEFINE_EXTREMA_OP(MinOp, min);

/**
 * Computes the lane-wise maximum. Floating NaN and signed-zero selection
 * follows the active backend, matching the legacy operation. Filtered calls
 * require exactly one opt::masked(mask); inactive lanes preserve a by
 * default, or use opt::zero or one scalar/vector opt::merge value.
 */
VECOPS_VEC_DEFINE_EXTREMA_OP(MaxOp, max);

#undef VECOPS_VEC_DEFINE_EXTREMA_OP

/**
 * Computes `r[i] = min(max(value[i], lower[i]), upper[i])` lane-wise.
 * Bounds are not required to be ordered; the expression above defines the
 * result when `lower[i] > upper[i]`. Floating NaN and signed-zero selection
 * follows the active backend's `max` followed by `min` semantics.
 *
 * Filtered calls require exactly one `opt::masked(mask)`. Inactive lanes
 * preserve `value` by default, or use `opt::zero` or one scalar/vector
 * `opt::merge` value.
 */
template <VectorTag Tag>
VECOPS_ALWAYS_INLINE Vec<Tag> ClampOp::operator()(
    Tag tag, Vec<Tag> value, Vec<Tag> lower, Vec<Tag> upper) const {
  return details::execute(*this, tag, value, lower, upper);
}

template <VectorTag Tag, typename... Options>
  requires (sizeof...(Options) > 0)
VECOPS_ALWAYS_INLINE Vec<Tag> ClampOp::operator()(
    Tag tag, Vec<Tag> value, Vec<Tag> lower, Vec<Tag> upper,
    Options&&... options) const {
  VECOPS_VEC_BIND_BROADCAST_OPTIONS(false, tag, value, lower, upper)
  return details::execute_ternary_arithmetic_options(
      *this, tag, value, lower, upper,
      std::forward<Options>(options)...);
}

template <VectorTag Tag, Active A, Inactive I>
VECOPS_ALWAYS_INLINE Vec<Tag> ClampOp::operator()(
    Tag tag, Vec<Tag> value, Vec<Tag> lower, Vec<Tag> upper,
    const OpRequest<Tag, A, I>& request) const {
  return details::execute_ternary_arithmetic_request(
      *this, tag, value, lower, upper, request);
}

#define VECOPS_VEC_DEFINE_UNARY_ARITHMETIC_OP(OpType, Name)            \
  template <VectorTag Tag>                                             \
  VECOPS_ALWAYS_INLINE Vec<Tag> OpType::operator()(                    \
      Tag tag, Vec<Tag> value) const {                                 \
    return details::execute(*this, tag, value);                        \
  }                                                                    \
  template <VectorTag Tag, typename... Options>                        \
    requires (sizeof...(Options) > 0)                                 \
  VECOPS_ALWAYS_INLINE Vec<Tag> OpType::operator()(                    \
      Tag tag, Vec<Tag> value, Options&&... options) const {           \
    VECOPS_VEC_BIND_BROADCAST_OPTIONS(false, tag, value) \
    return details::execute_unary_arithmetic_options(                  \
        *this, tag, value, std::forward<Options>(options)...);         \
  }                                                                    \
  template <VectorTag Tag, Active A, Inactive I>                       \
  VECOPS_ALWAYS_INLINE Vec<Tag> OpType::operator()(                    \
      Tag tag, Vec<Tag> value,                                        \
      const OpRequest<Tag, A, I>& request) const {                     \
    return details::execute_unary_arithmetic_request(                  \
        *this, tag, value, request);                                  \
  }                                                                    \

/**
 * Toggles the sign of every lane. Floating values are transformed by toggling
 * only the sign bit, preserving zero signs and NaN payload bits. Integer
 * negation is modulo the element width. Filtered calls require exactly one
 * opt::masked(mask); inactive lanes preserve value by default or use
 * opt::zero / one scalar-or-vector opt::merge.
 */
VECOPS_VEC_DEFINE_UNARY_ARITHMETIC_OP(NegOp, neg);

/**
 * Clears the sign bit of floating lanes and computes modular integer absolute
 * value; consequently abs(INT_MIN) retains the INT_MIN bit pattern. Unsigned
 * lanes are unchanged. Filtered calls use the same Options population policy
 * as neg and never accept a positional mask/default argument.
 */
VECOPS_VEC_DEFINE_UNARY_ARITHMETIC_OP(AbsOp, abs);

/**
 * Computes the square root of every floating-point lane. Filtered calls
 * require exactly one opt::masked(mask); inactive lanes preserve the input by
 * default or use opt::zero / one scalar-or-vector opt::merge.
 */
template <FloatingTag Tag>
VECOPS_ALWAYS_INLINE Vec<Tag> SqrtOp::operator()(
    Tag tag, Vec<Tag> value) const {
  return details::execute(*this, tag, value);
}
template <FloatingTag Tag, typename... Options>
  requires (sizeof...(Options) > 0)
VECOPS_ALWAYS_INLINE Vec<Tag> SqrtOp::operator()(
    Tag tag, Vec<Tag> value, Options&&... options) const {
  VECOPS_VEC_BIND_BROADCAST_OPTIONS(false, tag, value)
  return details::execute_unary_arithmetic_options(
      *this, tag, value, std::forward<Options>(options)...);
}

#undef VECOPS_VEC_DEFINE_UNARY_ARITHMETIC_OP

#define VECOPS_VEC_DEFINE_FMA_OP(OpType, Name)                          \
  template <VectorTag Tag>                                               \
  VECOPS_ALWAYS_INLINE Vec<Tag> OpType::operator()(                      \
      Tag tag, Vec<Tag> a, Vec<Tag> b, Vec<Tag> c) const {              \
    return details::execute(*this, tag, a, b, c);                       \
  }                                                                      \
  template <VectorTag Tag, typename... Options>                          \
    requires (sizeof...(Options) > 0)                                    \
  VECOPS_ALWAYS_INLINE Vec<Tag> OpType::operator()(                      \
      Tag tag, Vec<Tag> a, Vec<Tag> b, Vec<Tag> c,                      \
      Options&&... options) const {                                      \
    VECOPS_VEC_BIND_BROADCAST_OPTIONS(false, tag, a, b, c) \
    return details::execute_ternary_arithmetic_options(                 \
        *this, tag, a, b, c, std::forward<Options>(options)...);        \
  }                                                                      \
  template <VectorTag Tag, Active A, Inactive I>                         \
  VECOPS_ALWAYS_INLINE Vec<Tag> OpType::operator()(                      \
      Tag tag, Vec<Tag> a, Vec<Tag> b, Vec<Tag> c,                       \
      const OpRequest<Tag, A, I>& request) const {                       \
    return details::execute_ternary_arithmetic_request(                  \
        *this, tag, a, b, c, request);                                   \
  }                                                                      \

/**
 * Computes r[i] = a[i] * b[i] + c[i]. A backend-native fused instruction is
 * used when available; fallback paths may round the product separately
 * (no single-rounding guarantee). Integer lanes wrap modulo 2^bits.
 * Filtered calls require exactly one opt::masked(mask); inactive lanes
 * preserve a by default, or use opt::zero or one scalar/vector opt::merge.
 *
 * @see fmsub, fnmadd, fnmsub for other FMA variants.
 * @see mul, add for separate multiply-add.
 */
VECOPS_VEC_DEFINE_FMA_OP(FmaddOp, fmadd);

/**
 * Computes r[i] = a[i] * b[i] - c[i], with backend-native fusion when
 * available and modulo integer arithmetic. Filtered calls require exactly one
 * opt::masked(mask); inactive lanes preserve a by default, or use opt::zero
 * or one scalar/vector opt::merge value.
 *
 * @see fmadd, fnmadd, fnmsub for other FMA variants.
 */
VECOPS_VEC_DEFINE_FMA_OP(FmsubOp, fmsub);

/**
 * Computes r[i] = -(a[i] * b[i]) + c[i], with backend-native fusion when
 * available and modulo integer arithmetic. Filtered calls require exactly one
 * opt::masked(mask); inactive lanes preserve a by default, or use opt::zero
 * or one scalar/vector opt::merge value.
 *
 * @see fmadd, fmsub, fnmsub for other FMA variants.
 */
VECOPS_VEC_DEFINE_FMA_OP(FnmaddOp, fnmadd);

/**
 * Computes r[i] = -(a[i] * b[i]) - c[i], with backend-native fusion when
 * available and modulo integer arithmetic. Filtered calls require exactly one
 * opt::masked(mask); inactive lanes preserve a by default, or use opt::zero
 * or one scalar/vector opt::merge value. Fallback paths preserve IEEE signed
 * zero when negating a rounded product.
 *
 * @see fmadd, fmsub, fnmadd for other FMA variants.
 */
VECOPS_VEC_DEFINE_FMA_OP(FnmsubOp, fnmsub);

#undef VECOPS_VEC_DEFINE_FMA_OP

} // namespace vecops::vec

#endif // VECOPS_VEC_ARITHMETIC_H
