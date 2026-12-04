// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#ifndef VECOPS_VEC_BASIC_H
#define VECOPS_VEC_BASIC_H

#include <cassert>
#include <limits>
#include <type_traits>
#include <utility>

#include "vecops/vec/Options.h"
#include "vecops/vec/details/Broadcast.h"

namespace vecops::vec {

namespace details {

/** Number of leading lanes satisfying a+i < b, or a+i <= b. */
template <bool Inclusive>
VECOPS_ALWAYS_INLINE constexpr nint_t while_prefix_count(
    nint_t a, nint_t b, nint_t lane_base, nint_t valid_lanes) {
  using U = std::make_unsigned_t<nint_t>;
  if (valid_lanes <= 0 || lane_base < 0) return 0;
  if constexpr (Inclusive) {
    if (a > b) return 0;
  } else {
    if (a >= b) return 0;
  }

  // The signed comparison above proves that the mathematical distance is
  // nonnegative. Unsigned subtraction then represents that distance without
  // overflowing even for [nint_t::min, nint_t::max].
  const U distance = static_cast<U>(b) - static_cast<U>(a);
  const U base = static_cast<U>(lane_base);
  const U valid = static_cast<U>(valid_lanes);
  if constexpr (Inclusive) {
    if (distance < base) return 0;
    const U after_base = distance - base;
    return after_base >= valid - 1
        ? valid_lanes
        : static_cast<nint_t>(after_base + 1);
  } else {
    if (distance <= base) return 0;
    const U after_base = distance - base;
    return after_base >= valid
        ? valid_lanes
        : static_cast<nint_t>(after_base);
  }
}

} // namespace details

/* **************************************************************************** */
//    Initialization: fill, mfill, zeros, mtrue, mfalse                    //
/* **************************************************************************** */

struct FillOp {
  template <VectorTag Tag>
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(
      Tag tag, ElementOf<Tag> value) const;

  template <VectorTag Tag, typename... Options>
    requires (sizeof...(Options) > 0)
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(
      Tag tag, ElementOf<Tag> value, Options&&... options) const;
};

struct MaskFillOp {
  template <VectorTag Tag>
  VECOPS_ALWAYS_INLINE Mask<Tag> operator()(Tag tag, bool value) const;
};

/* **************************************************************************** */
//    Mask generation: mwhilelt, mwhilege, mwhilele, mwhilegt             //
/* **************************************************************************** */

struct MaskWhileLtOp {
  template <VectorTag Tag>
  VECOPS_ALWAYS_INLINE Mask<Tag> operator()(
      Tag tag, nint_t a, nint_t b) const;
};

struct MaskWhileGeOp {
  template <VectorTag Tag>
  VECOPS_ALWAYS_INLINE Mask<Tag> operator()(
      Tag tag, nint_t a, nint_t b) const;
};

/* **************************************************************************** */
//    Blend and mask logic: blend, mask_and/or/xor/andnot/not             //
/* **************************************************************************** */

struct BlendOp {
  template <VectorTag Tag, typename A, typename M, typename B>
    requires ((details::BroadcastOperand<A> || details::BroadcastOperand<M> ||
               details::BroadcastOperand<B>) &&
              details::VectorOperand<Tag, A> && details::MaskOperand<Tag, M> &&
              details::VectorOperand<Tag, B>)
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(Tag tag, A a, M mask, B b) const {
    return (*this)(tag, details::bind_vec(tag, a), details::bind_mask(tag, mask),
                   details::bind_vec(tag, b));
  }

  template <typename A, typename M, typename B>
    requires ((details::BroadcastOperand<A> || details::BroadcastOperand<M> ||
               details::BroadcastOperand<B>) &&
              VectorTag<details::BroadcastTag<A, B>> &&
              details::VectorOperand<details::BroadcastTag<A, B>, A> &&
              details::MaskOperand<details::BroadcastTag<A, B>, M> &&
              details::VectorOperand<details::BroadcastTag<A, B>, B>)
  VECOPS_ALWAYS_INLINE auto operator()(A a, M mask, B b) const {
    return (*this)(details::BroadcastTag<A, B>{}, a, mask, b);
  }

  template <VectorTag Tag>
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(
      Tag tag, Vec<Tag> false_value, Mask<Tag> mask,
      Vec<Tag> true_value) const;

  template <TagInferableVector V>
  VECOPS_ALWAYS_INLINE V operator()(
      V false_value, Mask<VecToTag<V>> mask, V true_value) const {
    return (*this)(VecToTag<V>{}, false_value, mask, true_value);
  }

  /**
   * Word-level entry for multi-word Tags; single-word Tags resolve to the
   * whole-Tag overload above via execute()'s word_count == 1 branch. Used by
   * backend implementations and shared masked-path helpers.
   */
  template <VectorTag Tag>
    requires (details::multi_word_tag_v<Tag>)
  inline NativeWordVec<Tag> operator()(
      Tag tag, NativeWordVec<Tag> false_value, NativeWordMask<Tag> mask,
      NativeWordVec<Tag> true_value) const {
    return details::execute_word<0, details::CurrentBackend>(
        *this, tag, false_value, mask, true_value);
  }
};

struct MaskAndOp {
  template <VectorTag Tag, typename A, typename B>
    requires ((details::BroadcastOperand<A> || details::BroadcastOperand<B>) &&
              details::MaskOperand<Tag, A> && details::MaskOperand<Tag, B>)
  VECOPS_ALWAYS_INLINE Mask<Tag> operator()(Tag tag, A a, B b) const {
    return (*this)(tag, details::bind_mask(tag, a), details::bind_mask(tag, b));
  }

  template <VectorTag Tag>
  VECOPS_ALWAYS_INLINE Mask<Tag> operator()(
      Tag tag, Mask<Tag> a, Mask<Tag> b) const;
};

struct MaskOrOp {
  template <VectorTag Tag, typename A, typename B>
    requires ((details::BroadcastOperand<A> || details::BroadcastOperand<B>) &&
              details::MaskOperand<Tag, A> && details::MaskOperand<Tag, B>)
  VECOPS_ALWAYS_INLINE Mask<Tag> operator()(Tag tag, A a, B b) const {
    return (*this)(tag, details::bind_mask(tag, a), details::bind_mask(tag, b));
  }

  template <VectorTag Tag>
  VECOPS_ALWAYS_INLINE Mask<Tag> operator()(
      Tag tag, Mask<Tag> a, Mask<Tag> b) const;
};

struct MaskXorOp {
  template <VectorTag Tag, typename A, typename B>
    requires ((details::BroadcastOperand<A> || details::BroadcastOperand<B>) &&
              details::MaskOperand<Tag, A> && details::MaskOperand<Tag, B>)
  VECOPS_ALWAYS_INLINE Mask<Tag> operator()(Tag tag, A a, B b) const {
    return (*this)(tag, details::bind_mask(tag, a), details::bind_mask(tag, b));
  }

  template <VectorTag Tag>
  VECOPS_ALWAYS_INLINE Mask<Tag> operator()(
      Tag tag, Mask<Tag> a, Mask<Tag> b) const;
};

struct MaskAndNotOp {
  template <VectorTag Tag, typename A, typename B>
    requires ((details::BroadcastOperand<A> || details::BroadcastOperand<B>) &&
              details::MaskOperand<Tag, A> && details::MaskOperand<Tag, B>)
  VECOPS_ALWAYS_INLINE Mask<Tag> operator()(Tag tag, A a, B b) const {
    return (*this)(tag, details::bind_mask(tag, a), details::bind_mask(tag, b));
  }

  template <VectorTag Tag>
  VECOPS_ALWAYS_INLINE Mask<Tag> operator()(
      Tag tag, Mask<Tag> a, Mask<Tag> b) const;
};

struct MaskNotOp {
  template <VectorTag Tag, details::BroadcastOperand M>
    requires details::MaskOperand<Tag, M>
  VECOPS_ALWAYS_INLINE Mask<Tag> operator()(Tag tag, M value) const {
    return (*this)(tag, details::bind_mask(tag, value));
  }

  template <VectorTag Tag>
  VECOPS_ALWAYS_INLINE Mask<Tag> operator()(
      Tag tag, Mask<Tag> value) const;
};

/* **************************************************************************** */
//    Mask queries: mask_all/any/none/count/first/last                   //
/* **************************************************************************** */

#define VECOPS_VEC_DECLARE_MASK_QUERY(OpType, ResultType)                \
  struct OpType {                                                        \
    VECOPS_VEC_BROADCAST_MASK_QUERY(ResultType) \
    template <VectorTag Tag>                                             \
    VECOPS_ALWAYS_INLINE ResultType operator()(                          \
        Tag tag, Mask<Tag> value) const;                                 \
  }

VECOPS_VEC_DECLARE_MASK_QUERY(MaskAllOp, bool);
VECOPS_VEC_DECLARE_MASK_QUERY(MaskAnyOp, bool);
VECOPS_VEC_DECLARE_MASK_QUERY(MaskCountOp, nint_t);
VECOPS_VEC_DECLARE_MASK_QUERY(MaskFirstOp, nint_t);
VECOPS_VEC_DECLARE_MASK_QUERY(MaskLastOp, nint_t);

#undef VECOPS_VEC_DECLARE_MASK_QUERY

struct MaskNoneOp {
  template <VectorTag Tag, details::BroadcastOperand M>
    requires details::MaskOperand<Tag, M>
  VECOPS_ALWAYS_INLINE bool operator()(Tag tag, M value) const {
    return (*this)(tag, details::bind_mask(tag, value));
  }

  template <VectorTag Tag>
  VECOPS_ALWAYS_INLINE bool operator()(
      Tag tag, Mask<Tag> value) const;
};

/* **************************************************************************** */
//    Lane access: get, set, bitcast                                      //
/* **************************************************************************** */

struct GetVecLaneOp {};
struct SetVecLaneOp {};
struct GetMaskLaneOp {};
struct SetMaskLaneOp {};

struct GetOp {
  template <VectorTag Tag, details::BroadcastOperand B>
    requires (details::MaskOperand<Tag, B> || details::VectorOperand<Tag, B>)
  VECOPS_ALWAYS_INLINE auto operator()(Tag tag, B value, nint_t index) const {
    return (*this)(tag, details::bind_value(tag, value), index);
  }

  template <VectorTag Tag>
  VECOPS_ALWAYS_INLINE ElementOf<Tag> operator()(
      Tag tag, Vec<Tag> value, nint_t index) const;

  template <VectorTag Tag>
  VECOPS_ALWAYS_INLINE bool operator()(
      Tag tag, Mask<Tag> value, nint_t index) const;

  template <TagInferableVector V>
  VECOPS_ALWAYS_INLINE ElementOf<VecToTag<V>> operator()(
      V value, nint_t index) const {
    return (*this)(VecToTag<V>{}, value, index);
  }
};

struct SetOp {
  template <VectorTag Tag, details::BroadcastOperand B, typename Lane>
    requires (details::MaskOperand<Tag, B> || details::VectorOperand<Tag, B>)
  VECOPS_ALWAYS_INLINE auto operator()(Tag tag, B value, nint_t index, Lane lane) const {
    return (*this)(tag, details::bind_value(tag, value), index, lane);
  }

  template <VectorTag Tag>
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(
      Tag tag, Vec<Tag> value, nint_t index, ElementOf<Tag> lane) const;

  template <VectorTag Tag>
  VECOPS_ALWAYS_INLINE Mask<Tag> operator()(
      Tag tag, Mask<Tag> value, nint_t index, bool lane) const;

  template <TagInferableVector V>
  VECOPS_ALWAYS_INLINE V operator()(
      V value, nint_t index, ElementOf<VecToTag<V>> lane) const {
    return (*this)(VecToTag<V>{}, value, index, lane);
  }
};

struct BitCastOp {
  template <VectorTag To, VectorTag From, details::BroadcastOperand B>
    requires details::VectorOperand<From, B>
  VECOPS_ALWAYS_INLINE Vec<To> operator()(To to, From from, B value) const {
    return (*this)(to, from, details::bind_vec(from, value));
  }

  template <VectorTag ToTag, VectorTag FromTag>
  VECOPS_ALWAYS_INLINE Vec<ToTag> operator()(
      ToTag to, FromTag from, Vec<FromTag> value) const;

  /**
   * Word-level two-argument entry matching the backend word specializations,
   * which deduce the source element format from the concrete word type
   * instead of taking a FromTag (an alias cannot be deduced). The public
   * whole-Tag form stays three-argument (to, from, value); the arities keep
   * the two entries apart.
   */
  template <VectorTag ToTag, typename FromWord>
  VECOPS_ALWAYS_INLINE NativeWordVec<ToTag> operator()(
      ToTag to, FromWord value) const {
    return details::execute_word<0, details::CurrentBackend>(*this, to, value);
  }
};

namespace details {
struct ResizeBitCastOp {};
} // namespace details

/* **************************************************************************** */
//    Data rearrangement: lower, upper, concat                            //
/* **************************************************************************** */

struct LowerOp {
  template <VectorTag Tag, details::BroadcastOperand B>
    requires (details::MaskOperand<Tag, B> || details::VectorOperand<Tag, B>)
  VECOPS_ALWAYS_INLINE auto operator()(Tag tag, B value) const {
    return (*this)(tag, details::bind_value(tag, value));
  }

  template <VectorTag Tag>
  VECOPS_ALWAYS_INLINE Vec<Half<Tag>> operator()(
      Tag tag, Vec<Tag> value) const;

  template <VectorTag Tag>
  VECOPS_ALWAYS_INLINE Mask<Half<Tag>> operator()(
      Tag tag, Mask<Tag> value) const;
};

struct UpperOp {
  template <VectorTag Tag, details::BroadcastOperand B>
    requires (details::MaskOperand<Tag, B> || details::VectorOperand<Tag, B>)
  VECOPS_ALWAYS_INLINE auto operator()(Tag tag, B value) const {
    return (*this)(tag, details::bind_value(tag, value));
  }

  template <VectorTag Tag>
  VECOPS_ALWAYS_INLINE Vec<Half<Tag>> operator()(
      Tag tag, Vec<Tag> value) const;

  template <VectorTag Tag>
  VECOPS_ALWAYS_INLINE Mask<Half<Tag>> operator()(
      Tag tag, Mask<Tag> value) const;
};

struct ConcatOp {
  template <VectorTag Tag, typename A, typename B>
    requires ((details::BroadcastOperand<A> || details::BroadcastOperand<B>) &&
              ((details::VectorOperand<Half<Tag>, A> && details::VectorOperand<Half<Tag>, B>) ||
               (details::MaskOperand<Half<Tag>, A> && details::MaskOperand<Half<Tag>, B>)))
  VECOPS_ALWAYS_INLINE auto operator()(Tag tag, A a, B b) const {
    constexpr Half<Tag> half{};
    if constexpr (details::MaskOperand<Half<Tag>, A> && details::MaskOperand<Half<Tag>, B>)
      return (*this)(tag, details::bind_mask(half, a), details::bind_mask(half, b));
    else
      return (*this)(tag, details::bind_vec(half, a), details::bind_vec(half, b));
  }

  template <VectorTag Tag>
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(
      Tag tag, Vec<Half<Tag>> lower_value,
      Vec<Half<Tag>> upper_value) const;

  template <VectorTag Tag>
  VECOPS_ALWAYS_INLINE Mask<Tag> operator()(
      Tag tag, Mask<Half<Tag>> lower_value,
      Mask<Half<Tag>> upper_value) const;
};

/* **************************************************************************** */
//    Element selection: even, odd, concat_even, concat_odd              //
/* **************************************************************************** */

struct EvenOp {
  VECOPS_VEC_BROADCAST_UNARY(VectorTag)

  template <VectorTag Tag>
  VECOPS_ALWAYS_INLINE Vec<Half<Tag>> operator()(
      Tag tag, Vec<Tag> value) const;
};

struct OddOp {
  VECOPS_VEC_BROADCAST_UNARY(VectorTag)

  template <VectorTag Tag>
  VECOPS_ALWAYS_INLINE Vec<Half<Tag>> operator()(
      Tag tag, Vec<Tag> value) const;
};

struct ConcatEvenOp {
  VECOPS_VEC_BROADCAST_BINARY(VectorTag)

  template <VectorTag Tag>
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(
      Tag tag, Vec<Tag> a, Vec<Tag> b) const;
};

struct ConcatOddOp {
  VECOPS_VEC_BROADCAST_BINARY(VectorTag)

  template <VectorTag Tag>
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(
      Tag tag, Vec<Tag> a, Vec<Tag> b) const;
};

/* **************************************************************************** */
//    Interleaving: interleave, interleave_even/odd, local_interleave     //
/* **************************************************************************** */

struct InterleaveOp {
  template <VectorTag Tag, typename A, typename B>
    requires ((details::BroadcastOperand<A> || details::BroadcastOperand<B>) &&
              (details::VectorOperand<Half<Tag>, A> && details::VectorOperand<Half<Tag>, B>))
  VECOPS_ALWAYS_INLINE auto operator()(Tag tag, A a, B b) const {
    constexpr Half<Tag> half{};
    return (*this)(tag, details::bind_vec(half, a), details::bind_vec(half, b));
  }

  template <VectorTag Tag>
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(
      Tag tag, Vec<Half<Tag>> a, Vec<Half<Tag>> b) const;
};

struct InterleaveEvenOp {
  VECOPS_VEC_BROADCAST_BINARY(VectorTag)

  template <VectorTag Tag>
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(
      Tag tag, Vec<Tag> a, Vec<Tag> b) const;

  template <TagInferableVector V>
  VECOPS_ALWAYS_INLINE V operator()(V a, V b) const {
    return (*this)(VecToTag<V>{}, a, b);
  }
};

struct InterleaveOddOp {
  VECOPS_VEC_BROADCAST_BINARY(VectorTag)

  template <VectorTag Tag>
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(
      Tag tag, Vec<Tag> a, Vec<Tag> b) const;

  template <TagInferableVector V>
  VECOPS_ALWAYS_INLINE V operator()(V a, V b) const {
    return (*this)(VecToTag<V>{}, a, b);
  }
};

struct LocalInterleaveLowerOp {
  VECOPS_VEC_BROADCAST_BINARY(VectorTag)

  template <VectorTag Tag>
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(
      Tag tag, Vec<Tag> a, Vec<Tag> b) const;

  template <TagInferableVector V>
  VECOPS_ALWAYS_INLINE V operator()(V a, V b) const {
    return (*this)(VecToTag<V>{}, a, b);
  }
};

struct LocalInterleaveUpperOp {
  VECOPS_VEC_BROADCAST_BINARY(VectorTag)

  template <VectorTag Tag>
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(
      Tag tag, Vec<Tag> a, Vec<Tag> b) const;

  template <TagInferableVector V>
  VECOPS_ALWAYS_INLINE V operator()(V a, V b) const {
    return (*this)(VecToTag<V>{}, a, b);
  }
};

/* **************************************************************************** */
//    Permutation: shuf, local_shuf                                       //
/* **************************************************************************** */

struct ShuffleOp {
  template <TagInferableVector V, details::BroadcastOperand I>
    requires details::VectorOperand<IndexTag<VecToTag<V>>, I>
  VECOPS_ALWAYS_INLINE V operator()(V value, I indices) const {
    return (*this)(VecToTag<V>{}, value, indices);
  }

  template <VectorTag Tag, typename A, typename I>
    requires ((details::BroadcastOperand<A> || details::BroadcastOperand<I>) &&
              details::VectorOperand<Tag, A> && details::VectorOperand<IndexTag<Tag>, I>)
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(Tag tag, A a, I indices) const {
    return (*this)(tag, details::bind_vec(tag, a),
                   details::bind_vec(IndexTag<Tag>{}, indices));
  }

  template <VectorTag Tag>
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(
      Tag tag, Vec<Tag> value, Vec<IndexTag<Tag>> indices) const;

  template <TagInferableVector V>
  VECOPS_ALWAYS_INLINE V operator()(
      V value, Vec<IndexTag<VecToTag<V>>> indices) const {
    return (*this)(VecToTag<V>{}, value, indices);
  }
};

namespace details {
struct LocalShufflePatternOp {};
}

struct LocalShuffleOp {
  template <TagInferableVector V, details::BroadcastOperand I>
    requires details::VectorOperand<IndexTag<VecToTag<V>>, I>
  VECOPS_ALWAYS_INLINE V operator()(V value, I indices) const {
    return (*this)(VecToTag<V>{}, value, indices);
  }

  template <VectorTag Tag, details::BroadcastOperand B, typename... Indices>
    requires (details::VectorOperand<Tag, B> && sizeof...(Indices) > 0 &&
              (!details::VectorOperand<IndexTag<Tag>, Indices> && ...))
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(Tag tag, B value, Indices... indices) const {
    return (*this)(tag, details::bind_vec(tag, value), indices...);
  }

  template <VectorTag Tag, typename A, typename I>
    requires ((details::BroadcastOperand<A> || details::BroadcastOperand<I>) &&
              details::VectorOperand<Tag, A> && details::VectorOperand<IndexTag<Tag>, I>)
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(Tag tag, A a, I indices) const {
    return (*this)(tag, details::bind_vec(tag, a),
                   details::bind_vec(IndexTag<Tag>{}, indices));
  }

  template <VectorTag Tag>
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(
      Tag tag, Vec<Tag> value, Vec<IndexTag<Tag>> indices) const;

  template <int... Indices, VectorTag Tag>
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(
      Tag tag, Vec<Tag> value, opt::LaneOrder<Indices...>) const;

  template <VectorTag Tag, typename... Indices>
    requires (std::integral<std::remove_cvref_t<Indices>> && ...)
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(
      Tag tag, Vec<Tag> value, Indices... indices) const;

  template <TagInferableVector V>
  VECOPS_ALWAYS_INLINE V operator()(
      V value, Vec<IndexTag<VecToTag<V>>> indices) const {
    return (*this)(VecToTag<V>{}, value, indices);
  }

  template <int... Indices, TagInferableVector V>
  VECOPS_ALWAYS_INLINE V operator()(
      V value, opt::LaneOrder<Indices...> order) const {
    return (*this)(VecToTag<V>{}, value, order);
  }

  template <TagInferableVector V, typename... Indices>
    requires (std::integral<std::remove_cvref_t<Indices>> && ...)
  VECOPS_ALWAYS_INLINE V operator()(V value, Indices... indices) const {
    return (*this)(VecToTag<V>{}, value, indices...);
  }
};

inline constexpr FillOp fill{};
inline constexpr MaskFillOp mfill{};
inline constexpr MaskWhileLtOp mwhilelt{};
inline constexpr MaskWhileGeOp mwhilege{};
inline constexpr BlendOp blend{};
inline constexpr MaskAndOp mask_and{};
inline constexpr MaskOrOp mask_or{};
inline constexpr MaskXorOp mask_xor{};
inline constexpr MaskAndNotOp mask_andnot{};
inline constexpr MaskNotOp mask_not{};
inline constexpr MaskAllOp mask_all{};
inline constexpr MaskAnyOp mask_any{};
inline constexpr MaskNoneOp mask_none{};
inline constexpr MaskCountOp mask_count{};
inline constexpr MaskFirstOp mask_first{};
inline constexpr MaskLastOp mask_last{};
inline constexpr GetOp get{};
inline constexpr SetOp set{};
inline constexpr BitCastOp bitcast{};
inline constexpr LowerOp lower{};
inline constexpr UpperOp upper{};
inline constexpr ConcatOp concat{};
inline constexpr EvenOp even{};
inline constexpr OddOp odd{};
inline constexpr ConcatEvenOp concat_even{};
inline constexpr ConcatOddOp concat_odd{};
inline constexpr InterleaveOp interleave{};
inline constexpr InterleaveEvenOp interleave_even{};
inline constexpr InterleaveOddOp interleave_odd{};
inline constexpr LocalInterleaveLowerOp local_interleave_lower{};
inline constexpr LocalInterleaveUpperOp local_interleave_upper{};
inline constexpr ShuffleOp shuf{};
inline constexpr LocalShuffleOp local_shuf{};

struct ZerosOp {
  /**
   * Returns a vector with result[i] = ElementOf<Tag>{} for every logical lane.
   * @see fill for filling with a specific value.
   */
  template <VectorTag Tag>
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(Tag tag) const {
    return fill(tag, ElementOf<Tag>{});
  }
};

struct MaskTrueOp {
  /**
   * Returns a mask whose every logical lane is true.
   * @see mfill for filling with a specific bool.
   */
  template <VectorTag Tag>
  VECOPS_ALWAYS_INLINE Mask<Tag> operator()(Tag tag) const {
    return mfill(tag, true);
  }
};

struct MaskFalseOp {
  /**
   * Returns a mask whose every logical lane is false.
   * @see mfill for filling with a specific bool.
   */
  template <VectorTag Tag>
  VECOPS_ALWAYS_INLINE Mask<Tag> operator()(Tag tag) const {
    return mfill(tag, false);
  }
};

struct MaskWhileLeOp {
  /**
   * Returns mask i = (a + i <= b) for 0 <= i < size(tag).
   * The comparison uses mathematical integer addition and is overflow-safe
   * for every nint_t a and b.
   * @see mwhilelt for strict less-than.
   * @see mwhilege for greater-or-equal.
   */
  template <VectorTag Tag>
  VECOPS_ALWAYS_INLINE Mask<Tag> operator()(
      Tag tag, nint_t a, nint_t b) const {
    const nint_t count = details::while_prefix_count<true>(
        a, b, 0, size(tag));
    return mwhilelt(tag, 0, count);
  }
};

struct MaskWhileGtOp {
  /**
   * Returns mask i = (a + i > b) for 0 <= i < size(tag).
   * The comparison uses mathematical integer addition and is overflow-safe
   * for every nint_t a and b.
   * @see mwhilege for greater-or-equal.
   * @see mwhilelt for strict less-than.
   */
  template <VectorTag Tag>
  VECOPS_ALWAYS_INLINE Mask<Tag> operator()(
      Tag tag, nint_t a, nint_t b) const {
    const nint_t count = details::while_prefix_count<true>(
        a, b, 0, size(tag));
    return mwhilege(tag, 0, count);
  }
};

inline constexpr ZerosOp zeros{};
inline constexpr MaskTrueOp mtrue{};
inline constexpr MaskFalseOp mfalse{};
inline constexpr MaskWhileLeOp mwhilele{};
inline constexpr MaskWhileGtOp mwhilegt{};

} // namespace vecops::vec

// Backend specializations must precede the operator() definitions below so
// that details::execute() can resolve them during template instantiation.
#include "vecops/vec/details/Dispatch.h"
#include "vecops/vec/details/Basic.h"
#include "vecops/vec/details/scalar/Basic.h"

#if defined(ARCH_X86_FAMILY) && !defined(CPU_CAPABILITY_GENERIC)
#include "vecops/vec/details/x86/Basic.h"
#elif defined(CPU_CAPABILITY_SVE)
#include "vecops/vec/details/sve/Basic.h"
#endif

namespace vecops::vec::details {

/**
 * Runtime-lane word access shared by the lane APIs, the generic memory
 * indexed paths, and the conversion fallback. Expands the lane's word ordinal
 * to a compile-time index and reads through the backend word op.
 */
template <typename Backend, VectorTag Tag>
VECOPS_ALWAYS_INLINE ElementOf<Tag> get_vec_lane_at(
    Tag tag, Vec<Tag> value, nint_t lane) {
  const nint_t word_lanes = native_word_size(tag);
  return visit_runtime_word<Backend>(
      tag, lane / word_lanes, [&]<nint_t Index>() VECOPS_INLINE_LAMBDA {
        return execute_word<Index, Backend>(
            GetVecLaneOp{}, tag,
            ::vecops::vec::get_word<Index>(tag, value),
            lane % word_lanes);
      });
}

template <typename Backend, VectorTag Tag>
VECOPS_ALWAYS_INLINE bool get_mask_lane_at(
    Tag tag, Mask<Tag> value, nint_t lane) {
  const nint_t word_lanes = native_word_size(tag);
  return visit_runtime_word<Backend>(
      tag, lane / word_lanes, [&]<nint_t Index>() VECOPS_INLINE_LAMBDA {
        return execute_word<Index, Backend>(
            GetMaskLaneOp{}, tag,
            ::vecops::vec::get_word<Index>(tag, value),
            lane % word_lanes);
      });
}

} // namespace vecops::vec::details

namespace vecops::vec {

/**
 * Returns a vector with result[i] = value for every logical lane.
 *
 * Floating-point values, including NaN payloads, infinities, subnormals and
 * signed zero, are copied bit-for-bit from value into every lane.
 *
 * @see zeros for zero-filled vectors.
 * @see mfill for mask fill.
 */
template <VectorTag Tag>
VECOPS_ALWAYS_INLINE Vec<Tag> FillOp::operator()(
    Tag tag, ElementOf<Tag> value) const {
  return details::execute(*this, tag, value);
}

/**
 * Returns a conditionally filled vector.
 *
 * `opt::unmasked` activates every lane.
 * `opt::masked(mask)` activates lane i when mask[i] is true.
 * `opt::first(count)` activates 0 <= i < clamp(count, 0, size(tag)).
 * Inactive lanes are zero unless exactly one `opt::merge(vector_or_scalar)`
 * option is present. The active selectors are mutually exclusive.
 */
template <VectorTag Tag, typename... Options>
  requires (sizeof...(Options) > 0)
VECOPS_ALWAYS_INLINE Vec<Tag> FillOp::operator()(
    Tag tag, ElementOf<Tag> value, Options&&... options) const {
  VECOPS_VEC_BIND_BROADCAST_OPTIONS(false, tag, value) {
    static_assert(
        (details::is_fill_option_for_v<Tag, Options> && ...),
        "fill received an option with the wrong kind or value type");
    constexpr std::size_t masked_count =
        (std::size_t{0} + ... + std::size_t{details::is_masked_option_v<Options>});
    constexpr std::size_t unmasked_count =
        details::option_count_v<details::IsUnmaskedOption, Options...>;
    constexpr std::size_t first_count =
        (std::size_t{0} + ... + std::size_t{details::is_first_option_v<Options>});
    constexpr std::size_t vector_merge_count =
        (std::size_t{0} + ... +
         std::size_t{details::is_vector_merge_option_v<Options>});
    constexpr std::size_t scalar_merge_count =
        (std::size_t{0} + ... +
         std::size_t{details::is_scalar_merge_option_v<Options>});
    static_assert(
        masked_count + unmasked_count + first_count == 1,
        "fill requires exactly one active-lane option");
    static_assert(
        masked_count * unmasked_count == 0,
        "opt::masked and opt::unmasked are mutually exclusive");
    static_assert(
        vector_merge_count + scalar_merge_count <= 1,
        "fill accepts at most one merge option");

    const auto active_value = fill(tag, value);
    const auto inactive_value = [&]() VECOPS_INLINE_LAMBDA -> Vec<Tag> {
      if constexpr (vector_merge_count == 1) {
        return details::find_option<details::IsVectorMergeOption>(
            std::forward<Options>(options)...).value;
      } else if constexpr (scalar_merge_count == 1) {
        return fill(
            tag,
            details::find_option<details::IsScalarMergeOption>(
                std::forward<Options>(options)...).value);
      } else {
        return zeros(tag);
      }
    }();

    if constexpr (unmasked_count == 1) {
      return active_value;
    } else if constexpr (masked_count == 1) {
      return blend(
          tag,
          inactive_value,
          details::find_option<details::IsMaskedOption>(
              std::forward<Options>(options)...).value,
          active_value);
    } else {
      const nint_t requested =
          details::find_option<details::IsFirstOption>(
              std::forward<Options>(options)...).count;
      const nint_t count = requested < 0
          ? 0
          : (requested > size(tag) ? size(tag) : requested);
      return blend(tag, inactive_value, mwhilelt(tag, 0, count), active_value);
    }
  }
}

/** Returns a mask with result[i] = value for every logical lane. */
template <VectorTag Tag>
VECOPS_ALWAYS_INLINE Mask<Tag> MaskFillOp::operator()(
    Tag tag, bool value) const {
  return details::execute(*this, tag, value);
}

/** Returns a mask with result[i] = (a + i < b). */
template <VectorTag Tag>
VECOPS_ALWAYS_INLINE Mask<Tag> MaskWhileLtOp::operator()(
    Tag tag, nint_t a, nint_t b) const {
  return details::execute(*this, tag, a, b);
}

/** Returns a mask with result[i] = (a + i >= b). */
template <VectorTag Tag>
VECOPS_ALWAYS_INLINE Mask<Tag> MaskWhileGeOp::operator()(
    Tag tag, nint_t a, nint_t b) const {
  return details::execute(*this, tag, a, b);
}

/** Returns result[i] = mask[i] ? true_value[i] : false_value[i]. */
template <VectorTag Tag>
VECOPS_ALWAYS_INLINE Vec<Tag> BlendOp::operator()(
    Tag tag, Vec<Tag> false_value, Mask<Tag> mask,
    Vec<Tag> true_value) const {
  return details::execute(*this, tag, false_value, mask, true_value);
}

#define VECOPS_VEC_DEFINE_MASK_BINARY_CALL(OpType)                        \
  template <VectorTag Tag>                                                \
  VECOPS_ALWAYS_INLINE Mask<Tag> OpType::operator()(                       \
      Tag tag, Mask<Tag> a, Mask<Tag> b) const {                          \
    return details::execute(*this, tag, a, b);                            \
  }

/** Returns result[i] = a[i] && b[i]. */
VECOPS_VEC_DEFINE_MASK_BINARY_CALL(MaskAndOp)
/** Returns result[i] = a[i] || b[i]. */
VECOPS_VEC_DEFINE_MASK_BINARY_CALL(MaskOrOp)
/** Returns result[i] = (a[i] != b[i]). */
VECOPS_VEC_DEFINE_MASK_BINARY_CALL(MaskXorOp)
/** Returns result[i] = (!a[i]) && b[i]. */
VECOPS_VEC_DEFINE_MASK_BINARY_CALL(MaskAndNotOp)

#undef VECOPS_VEC_DEFINE_MASK_BINARY_CALL

/** Returns result[i] = !value[i]. */
template <VectorTag Tag>
VECOPS_ALWAYS_INLINE Mask<Tag> MaskNotOp::operator()(
    Tag tag, Mask<Tag> value) const {
  return details::execute(*this, tag, value);
}

/** Returns true exactly when every logical mask lane is true. */
template <VectorTag Tag>
VECOPS_ALWAYS_INLINE bool MaskAllOp::operator()(
    Tag tag, Mask<Tag> value) const {
  return details::execute(*this, tag, value);
}

/** Returns true exactly when at least one logical mask lane is true. */
template <VectorTag Tag>
VECOPS_ALWAYS_INLINE bool MaskAnyOp::operator()(
    Tag tag, Mask<Tag> value) const {
  return details::execute(*this, tag, value);
}

/** Returns true exactly when every logical mask lane is false. */
template <VectorTag Tag>
VECOPS_ALWAYS_INLINE bool MaskNoneOp::operator()(
    Tag tag, Mask<Tag> value) const {
  return !mask_any(tag, value);
}

/** Returns the number of true logical mask lanes. */
template <VectorTag Tag>
VECOPS_ALWAYS_INLINE nint_t MaskCountOp::operator()(
    Tag tag, Mask<Tag> value) const {
  return details::execute(*this, tag, value);
}

/** Returns the lowest true lane index, or -1 when the mask is empty. */
template <VectorTag Tag>
VECOPS_ALWAYS_INLINE nint_t MaskFirstOp::operator()(
    Tag tag, Mask<Tag> value) const {
  return details::execute(*this, tag, value);
}

/** Returns the highest true lane index, or -1 when the mask is empty. */
template <VectorTag Tag>
VECOPS_ALWAYS_INLINE nint_t MaskLastOp::operator()(
    Tag tag, Mask<Tag> value) const {
  return details::execute(*this, tag, value);
}

/** Returns value[index], where 0 <= index < size(tag). */
template <VectorTag Tag>
VECOPS_ALWAYS_INLINE ElementOf<Tag> GetOp::operator()(
    Tag tag, Vec<Tag> value, nint_t index) const {
  assert(index >= 0 && index < size(tag));
  const nint_t word_lanes = native_word_size(tag);
  return details::execute_word<0, details::CurrentBackend>(
      GetVecLaneOp{}, tag,
      get_word(tag, value, index / word_lanes), index % word_lanes);
}

/** Returns mask[index], where 0 <= index < size(tag). */
template <VectorTag Tag>
VECOPS_ALWAYS_INLINE bool GetOp::operator()(
    Tag tag, Mask<Tag> value, nint_t index) const {
  assert(index >= 0 && index < size(tag));
  const nint_t word_lanes = native_word_size(tag);
  return details::execute_word<0, details::CurrentBackend>(
      GetMaskLaneOp{}, tag,
      get_word(tag, value, index / word_lanes), index % word_lanes);
}

/**
 * Returns value with result[index] = lane and every other logical lane
 * unchanged. The index must satisfy 0 <= index < size(tag).
 */
template <VectorTag Tag>
VECOPS_ALWAYS_INLINE Vec<Tag> SetOp::operator()(
    Tag tag, Vec<Tag> value, nint_t index, ElementOf<Tag> lane) const {
  assert(index >= 0 && index < size(tag));
  const nint_t word_lanes = native_word_size(tag);
  const nint_t ordinal = index / word_lanes;
  auto word = get_word(tag, value, ordinal);
  word = details::execute_word<0, details::CurrentBackend>(
      SetVecLaneOp{}, tag, word, index % word_lanes, lane);
  return set_word(tag, value, ordinal, word);
}

/**
 * Returns mask with result[index] = lane and every other logical lane
 * unchanged. The index must satisfy 0 <= index < size(tag).
 */
template <VectorTag Tag>
VECOPS_ALWAYS_INLINE Mask<Tag> SetOp::operator()(
    Tag tag, Mask<Tag> value, nint_t index, bool lane) const {
  assert(index >= 0 && index < size(tag));
  const nint_t word_lanes = native_word_size(tag);
  const nint_t ordinal = index / word_lanes;
  auto word = get_word(tag, value, ordinal);
  word = details::execute_word<0, details::CurrentBackend>(
      SetMaskLaneOp{}, tag, word, index % word_lanes, lane);
  return set_word(tag, value, ordinal, word);
}

/**
 * Reinterprets the low-order logical byte sequence without conversion.
 *
 * Byte and bit order are unchanged; only the lane partition and element
 * interpretation become those of ToTag. If the destination is smaller, high
 * source bytes are discarded. If it is larger, high destination bytes are
 * zero-filled. Fixed and scalable descriptors may not be mixed.
 */
template <VectorTag ToTag, VectorTag FromTag>
VECOPS_ALWAYS_INLINE Vec<ToTag> BitCastOp::operator()(
    ToTag to, FromTag from, Vec<FromTag> value) const {
  static_assert(
      is_fixed_tag_v<ToTag> == is_fixed_tag_v<FromTag>,
      "bitcast cannot mix fixed and scalable descriptors");
  if constexpr (details::same_logical_bytes_v<ToTag, FromTag>) {
    return details::execute(*this, to, from, value);
  } else {
    return details::execute(
        details::ResizeBitCastOp{}, to, from, value);
  }
}

/** Returns result[i] = value[i] for 0 <= i < size(tag) / 2.
 * @see upper for the complementary half.
 */
template <VectorTag Tag>
VECOPS_ALWAYS_INLINE Vec<Half<Tag>> LowerOp::operator()(
    Tag tag, Vec<Tag> value) const {
  return details::execute(*this, tag, value);
}

/** Returns result[i] = mask[i] for 0 <= i < size(tag) / 2.
 * @see UpperOp for the complementary mask half.
 */
template <VectorTag Tag>
VECOPS_ALWAYS_INLINE Mask<Half<Tag>> LowerOp::operator()(
    Tag tag, Mask<Tag> value) const {
  return details::execute(*this, tag, value);
}

/** Returns result[i] = value[i + size(tag) / 2].
 * @see lower for the complementary half.
 */
template <VectorTag Tag>
VECOPS_ALWAYS_INLINE Vec<Half<Tag>> UpperOp::operator()(
    Tag tag, Vec<Tag> value) const {
  return details::execute(*this, tag, value);
}

/** Returns result[i] = mask[i + size(tag) / 2]. */
template <VectorTag Tag>
VECOPS_ALWAYS_INLINE Mask<Half<Tag>> UpperOp::operator()(
    Tag tag, Mask<Tag> value) const {
  return details::execute(*this, tag, value);
}

/**
 * Concatenates two half vectors: result[i] = lower_value[i] in the lower
 * half, and result[i] = upper_value[i - size(tag)/2] in the upper half.
 */
template <VectorTag Tag>
VECOPS_ALWAYS_INLINE Vec<Tag> ConcatOp::operator()(
    Tag tag, Vec<Half<Tag>> lower_value,
    Vec<Half<Tag>> upper_value) const {
  return details::execute(*this, tag, lower_value, upper_value);
}

/** Concatenates two masks with the same lane ordering as vector concat. */
template <VectorTag Tag>
VECOPS_ALWAYS_INLINE Mask<Tag> ConcatOp::operator()(
    Tag tag, Mask<Half<Tag>> lower_value,
    Mask<Half<Tag>> upper_value) const {
  return details::execute(*this, tag, lower_value, upper_value);
}

/** Returns result[i] = value[2*i].
 * @see odd for the complementary selection.
 */
template <VectorTag Tag>
VECOPS_ALWAYS_INLINE Vec<Half<Tag>> EvenOp::operator()(
    Tag tag, Vec<Tag> value) const {
  return details::execute(*this, tag, value);
}

/** Returns result[i] = value[2*i + 1].
 * @see even for the complementary selection.
 */
template <VectorTag Tag>
VECOPS_ALWAYS_INLINE Vec<Half<Tag>> OddOp::operator()(
    Tag tag, Vec<Tag> value) const {
  return details::execute(*this, tag, value);
}

/** Returns concat(tag, even(tag, a), even(tag, b)).
 * @see concat_odd for the odd-lane variant.
 * @see even for the per-vector selection.
 */
template <VectorTag Tag>
VECOPS_ALWAYS_INLINE Vec<Tag> ConcatEvenOp::operator()(
    Tag tag, Vec<Tag> a, Vec<Tag> b) const {
  return details::execute(*this, tag, a, b);
}

/** Returns concat(tag, odd(tag, a), odd(tag, b)).
 * @see concat_even for the even-lane variant.
 */
template <VectorTag Tag>
VECOPS_ALWAYS_INLINE Vec<Tag> ConcatOddOp::operator()(
    Tag tag, Vec<Tag> a, Vec<Tag> b) const {
  return details::execute(*this, tag, a, b);
}

/** Returns result[2*i] = a[i] and result[2*i+1] = b[i].
 * @see interleave_even, interleave_odd for paired-input interleaving.
 */
template <VectorTag Tag>
VECOPS_ALWAYS_INLINE Vec<Tag> InterleaveOp::operator()(
    Tag tag, Vec<Half<Tag>> a, Vec<Half<Tag>> b) const {
  return details::execute(*this, tag, a, b);
}

/** Returns each pair as {a[2*k], b[2*k]}. */
template <VectorTag Tag>
VECOPS_ALWAYS_INLINE Vec<Tag> InterleaveEvenOp::operator()(
    Tag tag, Vec<Tag> a, Vec<Tag> b) const {
  return details::execute(*this, tag, a, b);
}

/** Returns each pair as {a[2*k+1], b[2*k+1]}. */
template <VectorTag Tag>
VECOPS_ALWAYS_INLINE Vec<Tag> InterleaveOddOp::operator()(
    Tag tag, Vec<Tag> a, Vec<Tag> b) const {
  return details::execute(*this, tag, a, b);
}

/**
 * Within every 16-byte block, interleaves the lower half of a with the lower
 * half of b. Blocks do not exchange lanes.
 */
template <VectorTag Tag>
VECOPS_ALWAYS_INLINE Vec<Tag> LocalInterleaveLowerOp::operator()(
    Tag tag, Vec<Tag> a, Vec<Tag> b) const {
  return details::execute(*this, tag, a, b);
}

/**
 * Within every 16-byte block, interleaves the upper half of a with the upper
 * half of b. Blocks do not exchange lanes.
 */
template <VectorTag Tag>
VECOPS_ALWAYS_INLINE Vec<Tag> LocalInterleaveUpperOp::operator()(
    Tag tag, Vec<Tag> a, Vec<Tag> b) const {
  return details::execute(*this, tag, a, b);
}

/**
 * Permutes lanes independently in each physical word. If W is
 * native_word_size(tag), result[k*W+i] = value[k*W+indices[k*W+i]]. Every
 * index must be in [0, W); words never exchange lanes.
 */
template <VectorTag Tag>
VECOPS_ALWAYS_INLINE Vec<Tag> ShuffleOp::operator()(
    Tag tag, Vec<Tag> value, Vec<IndexTag<Tag>> indices) const {
  return details::execute(*this, tag, value, indices);
}

/**
 * Permutes independently in each 16-byte block. For B=16/sizeof(T),
 * result[k*B+i] = value[k*B+indices[k*B+i]. Every index must be in [0, B).
 * Unlike shuf, blocks never exchange lanes across word boundaries.
 *
 * @see shuf for word-granularity permutation.
 * @see opt::LaneOrder for compile-time index specification.
 */
template <VectorTag Tag>
VECOPS_ALWAYS_INLINE Vec<Tag> LocalShuffleOp::operator()(
    Tag tag, Vec<Tag> value, Vec<IndexTag<Tag>> indices) const {
  return details::execute(*this, tag, value, indices);
}

/**
 * Compile-time local shuffle. Indices are written in result-lane order and
 * the same 16-byte pattern is repeated in every block.
 */
template <int... Indices, VectorTag Tag>
VECOPS_ALWAYS_INLINE Vec<Tag> LocalShuffleOp::operator()(
    Tag tag, Vec<Tag> value, opt::LaneOrder<Indices...>) const {
  static_assert(
      sizeof...(Indices) == 16 / sizeof(ElementOf<Tag>),
      "local shuffle requires one index per lane in a 16-byte block");
  static_assert(
      ((Indices >= 0 && Indices < static_cast<int>(sizeof...(Indices))) && ...),
      "local shuffle index is outside its 16-byte block");
  alignas(16) static constexpr IndexElement<ElementOf<Tag>> pattern[]{
      static_cast<IndexElement<ElementOf<Tag>>>(Indices)...};
  return details::execute(details::LocalShufflePatternOp{}, tag, value, pattern);
}

/** Runtime-scalar form of the repeating 16-byte local shuffle pattern. */
template <VectorTag Tag, typename... Indices>
  requires (std::integral<std::remove_cvref_t<Indices>> && ...)
VECOPS_ALWAYS_INLINE Vec<Tag> LocalShuffleOp::operator()(
    Tag tag, Vec<Tag> value, Indices... indices) const {
  constexpr nint_t pattern_lanes =
      16 / static_cast<nint_t>(sizeof(ElementOf<Tag>));
  static_assert(
      sizeof...(Indices) == static_cast<std::size_t>(pattern_lanes),
      "local shuffle requires one index per lane in a 16-byte block");
  assert(((static_cast<std::uintmax_t>(indices) <
           static_cast<std::uintmax_t>(pattern_lanes)) && ...));
  alignas(16) const IndexElement<ElementOf<Tag>> pattern[] = {
      static_cast<IndexElement<ElementOf<Tag>>>(indices)...};
  return details::execute(details::LocalShufflePatternOp{}, tag, value, pattern);
}

namespace details {

template <VectorTag Tag, typename V>
  requires VectorOperand<Tag, V>
VECOPS_ALWAYS_INLINE Vec<Tag> bind_vec(Tag tag, V value) {
  if constexpr (BroadcastOperand<V>) return fill(tag, value.scalar());
  else return value;
}

template <VectorTag Tag, typename M>
  requires MaskOperand<Tag, M>
VECOPS_ALWAYS_INLINE Mask<Tag> bind_mask(Tag tag, M value) {
  if constexpr (BroadcastOperand<M>) return mfill(tag, value.scalar());
  else return value;
}

} // namespace details
} // namespace vecops::vec

#endif // VECOPS_VEC_BASIC_H
