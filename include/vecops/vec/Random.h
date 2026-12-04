// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#ifndef VECOPS_VEC_RANDOM_H
#define VECOPS_VEC_RANDOM_H

#include <concepts>
#include <cstddef>
#include <type_traits>
#include <utility>

#include "vecops/vec/AES.h"
#include "vecops/vec/Options.h"
#include "vecops/vec/details/random/Tags.h"

/** @file Random.h
 * @brief Stateless counter rounds and integer-to-sample vector transforms.
 */

namespace vecops::vec {

namespace details::random {
template <typename... Options>
consteval bool valid_aes_counter_options();

template <typename KeyAt, typename Tag>
concept CounterKeys = requires(const KeyAt& keys) {
  requires std::same_as<Vec<Tag>, std::remove_cvref_t<decltype(keys(std::size_t{}))>>;
};
} // namespace details::random
/** Tags with one unsigned 32- or 64-bit counter word per logical lane. */
template <typename Tag>
concept CounterTag = details::random::CounterTag<Tag>;

struct Threefry2Op {
  template <details::random::CounterTag Tag, typename... Keys>
    requires (sizeof...(Keys) == 2 && details::BroadcastVectorOperands<Tag, Keys...>)
  VECOPS_ALWAYS_INLINE void operator()(Tag tag, Vec<Tag>& x0, Vec<Tag>& x1,
                                      Keys... keys) const {
    (*this)(tag, x0, x1, details::bind_vec(tag, keys)...);
  }

  template <details::random::CounterTag Tag>
  VECOPS_ALWAYS_INLINE void operator()(
      Tag tag, Vec<Tag>& x0, Vec<Tag>& x1, Vec<Tag> k0, Vec<Tag> k1) const;
};

struct Threefry4Op {
  template <details::random::CounterTag Tag, typename... Keys>
    requires (sizeof...(Keys) == 4 && details::BroadcastVectorOperands<Tag, Keys...>)
  VECOPS_ALWAYS_INLINE void operator()(Tag tag, Vec<Tag>& x0, Vec<Tag>& x1, Vec<Tag>& x2, Vec<Tag>& x3,
                                      Keys... keys) const {
    (*this)(tag, x0, x1, x2, x3, details::bind_vec(tag, keys)...);
  }

  template <details::random::CounterTag Tag>
  VECOPS_ALWAYS_INLINE void operator()(
      Tag tag, Vec<Tag>& x0, Vec<Tag>& x1, Vec<Tag>& x2, Vec<Tag>& x3,
      Vec<Tag> k0, Vec<Tag> k1, Vec<Tag> k2, Vec<Tag> k3) const;
};

struct Philox2Op {
  template <details::random::CounterTag Tag, typename... Keys>
    requires (sizeof...(Keys) == 1 && details::BroadcastVectorOperands<Tag, Keys...>)
  VECOPS_ALWAYS_INLINE void operator()(Tag tag, Vec<Tag>& x0, Vec<Tag>& x1,
                                      Keys... keys) const {
    (*this)(tag, x0, x1, details::bind_vec(tag, keys)...);
  }

  template <details::random::CounterTag Tag>
  VECOPS_ALWAYS_INLINE void operator()(
      Tag tag, Vec<Tag>& x0, Vec<Tag>& x1, Vec<Tag> key) const;
};

struct Philox4Op {
  template <details::random::CounterTag Tag, typename... Keys>
    requires (sizeof...(Keys) == 2 && details::BroadcastVectorOperands<Tag, Keys...>)
  VECOPS_ALWAYS_INLINE void operator()(Tag tag, Vec<Tag>& x0, Vec<Tag>& x1, Vec<Tag>& x2, Vec<Tag>& x3,
                                      Keys... keys) const {
    (*this)(tag, x0, x1, x2, x3, details::bind_vec(tag, keys)...);
  }

  template <details::random::CounterTag Tag>
  VECOPS_ALWAYS_INLINE void operator()(
      Tag tag, Vec<Tag>& x0, Vec<Tag>& x1, Vec<Tag>& x2, Vec<Tag>& x3,
      Vec<Tag> k0, Vec<Tag> k1) const;
};

struct AesCounterOp {
  template <aes::BlockTag Tag, details::BroadcastOperand B, typename KeyAt,
            typename... Options>
    requires details::VectorOperand<Tag, B>
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(
      Tag tag, B counter, const KeyAt& keys, Options... options) const {
    return (*this)(tag, details::bind_vec(tag, counter), keys, options...);
  }

  template <aes::BlockTag Tag, details::random::CounterKeys<Tag> KeyAt, typename... Options>
    requires (details::random::valid_aes_counter_options<Options...>())
  VECOPS_ALWAYS_INLINE Vec<Tag> operator()(
      Tag tag, Vec<Tag> counter, const KeyAt& key_at, Options... options) const;
};

template <bool Open>
struct UniformOp {
  template <VectorTag To, VectorTag From, details::BroadcastOperand B>
    requires (details::random::UniformTags<To, From> && details::VectorOperand<From, B>)
  VECOPS_ALWAYS_INLINE Vec<To> operator()(
      To to, From from, B bits) const {
    return (*this)(to, from, details::bind_vec(from, bits));
  }

  template <typename ToTag, typename FromTag>
    requires details::random::UniformTags<ToTag, FromTag>
  VECOPS_ALWAYS_INLINE Vec<ToTag> operator()(
      ToTag to, FromTag from, Vec<FromTag> bits) const;
};

struct BoxMullerOp {
  template <VectorTag To, VectorTag From, typename A, typename B,
            Accuracy Tier = Accuracy::Strict>
    requires (details::random::UniformTags<To, From> &&
              details::BroadcastVectorOperands<From, A, B>)
  VECOPS_ALWAYS_INLINE void operator()(
      To to, From from, A a, B b, Vec<To>& x, Vec<To>& y,
      opt::math::AccuracyOption<Tier> accuracy = {}) const {
    (*this)(to, from, details::bind_vec(from, a), details::bind_vec(from, b), x, y,
            accuracy);
  }

  template <typename ToTag, typename FromTag, Accuracy A = Accuracy::Strict>
    requires details::random::UniformTags<ToTag, FromTag>
  VECOPS_ALWAYS_INLINE void operator()(
      ToTag to, FromTag from, Vec<FromTag> radial_bits, Vec<FromTag> angular_bits,
      Vec<ToTag>& x, Vec<ToTag>& y, opt::math::AccuracyOption<A> accuracy = {}) const;
};

struct GaussianInverseCdfOp {
  template <VectorTag To, VectorTag From, details::BroadcastOperand B, typename... Options>
    requires (details::random::UniformTags<To, From> && details::VectorOperand<From, B>)
  VECOPS_ALWAYS_INLINE Vec<To> operator()(
      To to, From from, B bits, Options... options) const {
    return (*this)(to, from, details::bind_vec(from, bits), options...);
  }

  template <typename ToTag, typename FromTag, Accuracy A = Accuracy::Strict>
    requires details::random::UniformTags<ToTag, FromTag>
  VECOPS_ALWAYS_INLINE Vec<ToTag> operator()(
      ToTag to, FromTag from, Vec<FromTag> bits,
      opt::math::AccuracyOption<A> accuracy = {}) const;
};

/** Random123 Threefry2x32 or Threefry2x64, 20 rounds.
 * Each lane uses the corresponding counter and key words. Overwrites the two
 * distinct state vectors in place. Keys are passed by value.
 */
inline constexpr Threefry2Op threefry2{};
/** Random123 Threefry4x32 or Threefry4x64, 20 rounds, using four distinct
 * state vectors and four per-lane key words.
 */
inline constexpr Threefry4Op threefry4{};
/** Random123 Philox2x32 or Philox2x64, 10 rounds, using two distinct state
 * vectors and one per-lane key word.
 */
inline constexpr Philox2Op philox2{};
/** Random123 Philox4x32 or Philox4x64, 10 rounds, using four distinct state
 * vectors and two per-lane key words.
 */
inline constexpr Philox4Op philox4{};

/** Encrypts byte-serialized 128-bit counters with a pre-expanded AES key.
 * The caller defines the counter encoding. For R rounds, key_at(r) returns a
 * Vec<Tag> of per-block round keys and is called once for each r from 0 to R
 * in ascending order. Defaults to 10 rounds. Use opt::random::rounds<12> or
 * rounds<14> for AES-192 or AES-256. Pass aes::shared_key when each key vector
 * repeats the same 16-byte key in every block. Options may appear in either order.
 */
inline constexpr AesCounterOp aes_counter{};

/** Exact k * 2^-b on [0, 1). b is the smaller of the source bit width and
 * the destination significand width. k consists of the high b source bits.
 * Both Tags describe the same logical lanes. Inputs are u8/u16/u32/u64 and
 * outputs are f16/bf16/f32/f64, subject to backend Tag size limits.
 */
inline constexpr UniformOp<false> uniform_closed_open{};
/** Exact (k + 1/2) * 2^-b on (0, 1). Uses the same rule as
 * uniform_closed_open with one fewer destination significand bit.
 */
inline constexpr UniformOp<true> uniform_open{};

/** Box–Muller on two full-width integer midpoint uniforms.
 * For each lane, let p = (radial_bits + 1/2) * 2^-W and
 * q = (angular_bits + 1/2) * 2^-W, where W is the source width. Writes
 * sqrt(-2*log(p))*cos(2*pi*q) to x and sqrt(-2*log(p))*sin(2*pi*q) to y.
 * The output references must be distinct. Tag support is as for uniform_open.
 * The angular midpoint is folded in the integer domain before it is
 * evaluated with the principal-interval sincospi kernel.
 * Select the tier with opt::math::accuracy<A> or its named options.
 *
 * | Output | Strict (default) | Fast | Estimate |
 * |---|---|---|---|
 * | f32, f64 | 32 ULP | relative error <= 2^-12 | relative error <= 2^-7 |
 * | f16, bf16 | 1 ULP | 2 ULP | 8 ULP (f16), 4 ULP (bf16) |
 *
 * Bounds apply separately to each output in IEEE round-to-nearest mode with
 * gradual underflow. ULP distance counts representable steps from the
 * correctly rounded reference. The relative bounds apply to normal nonzero
 * outputs and compare against the exact component. If a wide-format result
 * is subnormal, Fast and Estimate use a 1 ULP bound. Narrow-format outputs
 * round from f32. Zero results retain the component's sign.
 */
inline constexpr BoxMullerOp box_muller{};

/** Standard-normal quantile of p = (bits + 1/2) * 2^-W, where W is the
 * full source width. Center and tail distances are formed independently so
 * the transform also resolves integer midpoints next to 0, 1/2, and 1.
 * Tag support is as for uniform_open. Select the tier with
 * opt::math::accuracy<A> or its named options.
 *
 * | Output | Strict (default) | Fast | Estimate |
 * |---|---|---|---|
 * | f32, f64 | 2 / 4 ULP | 8 / 32 ULP | abs(error) <= 2^-12 * max(1, abs(exact)) |
 * | f16, bf16 | 1 ULP | 2 ULP | 4 ULP |
 *
 * Bounds refer to the destination in IEEE round-to-nearest mode with gradual
 * underflow. ULP distance counts representable steps from the correctly
 * rounded reference. Underflowed zero has the sign of p - 1/2.
 */
inline constexpr GaussianInverseCdfOp gaussian_inverse_cdf{};

} // namespace vecops::vec

#include "vecops/vec/details/Random.h"
#if defined(ARCH_X86_FAMILY) && defined(HAS_AES_NI) && !defined(HAS_VAES) && \
    !defined(CPU_CAPABILITY_GENERIC) && VEC_WIDTH > 128
#include "vecops/vec/details/x86/random/AesCounter.h"
#elif defined(CPU_CAPABILITY_SVE) && (defined(HAS_SVE2_AES) || defined(HAS_SVE_AES2) || \
    (defined(HAS_AES) && defined(__ARM_NEON_SVE_BRIDGE)))
#include "vecops/vec/details/sve/random/AesCounter.h"
#endif

namespace vecops::vec {

template <details::random::CounterTag Tag>
VECOPS_ALWAYS_INLINE void Threefry2Op::operator()(
    Tag tag, Vec<Tag>& x0, Vec<Tag>& x1, Vec<Tag> k0, Vec<Tag> k1) const {
  details::random::map_counter2(tag, details::random::Threefry2{}, x0, x1,
      std::make_index_sequence<num_words(Tag{})>{}, k0, k1);
}

template <details::random::CounterTag Tag>
VECOPS_ALWAYS_INLINE void Threefry4Op::operator()(
    Tag tag, Vec<Tag>& x0, Vec<Tag>& x1, Vec<Tag>& x2, Vec<Tag>& x3,
    Vec<Tag> k0, Vec<Tag> k1, Vec<Tag> k2, Vec<Tag> k3) const {
  details::random::map_counter4(tag, details::random::Threefry4{}, x0, x1, x2, x3,
      std::make_index_sequence<num_words(Tag{})>{}, k0, k1, k2, k3);
}

template <details::random::CounterTag Tag>
VECOPS_ALWAYS_INLINE void Philox2Op::operator()(
    Tag tag, Vec<Tag>& x0, Vec<Tag>& x1, Vec<Tag> key) const {
  details::random::map_counter2(tag, details::random::Philox2{}, x0, x1,
      std::make_index_sequence<num_words(Tag{})>{}, key);
}

template <details::random::CounterTag Tag>
VECOPS_ALWAYS_INLINE void Philox4Op::operator()(
    Tag tag, Vec<Tag>& x0, Vec<Tag>& x1, Vec<Tag>& x2, Vec<Tag>& x3,
    Vec<Tag> k0, Vec<Tag> k1) const {
  details::random::map_counter4(tag, details::random::Philox4{}, x0, x1, x2, x3,
      std::make_index_sequence<num_words(Tag{})>{}, k0, k1);
}

template <aes::BlockTag Tag, details::random::CounterKeys<Tag> KeyAt, typename... Options>
  requires (details::random::valid_aes_counter_options<Options...>())
VECOPS_ALWAYS_INLINE Vec<Tag> AesCounterOp::operator()(
    Tag tag, Vec<Tag> counter, const KeyAt& key_at, Options...) const {
  constexpr auto rounds = details::random::selected_aes_counter_rounds<Options...>();
  constexpr auto middle = std::make_index_sequence<rounds - 1>{};
#if defined(ARCH_X86_FAMILY) && defined(HAS_AES_NI) && !defined(HAS_VAES) && \
    !defined(CPU_CAPABILITY_GENERIC) && VEC_WIDTH > 128
  if constexpr (native_word_bytes(Tag{}) > 16) {
    return details::random::aes_counter_aesni(tag, counter, key_at, middle,
        std::make_index_sequence<size(Tag{}) / 16>{});
  }
#elif defined(CPU_CAPABILITY_SVE) && (defined(HAS_SVE2_AES) || defined(HAS_SVE_AES2) || \
    (defined(HAS_AES) && defined(__ARM_NEON_SVE_BRIDGE)))
  {
    constexpr bool shared =
#if defined(HAS_SVE_AES2)
        (std::same_as<Options, aes::SharedKey> || ...);
#else
        false;
#endif
    return details::random::aes_counter_sve<shared>(tag, counter, key_at, middle);
  }
#endif
  return details::random::aes_counter_rounds(tag, counter, key_at, middle);
}

template <bool Open>
template <typename ToTag, typename FromTag>
  requires details::random::UniformTags<ToTag, FromTag>
VECOPS_ALWAYS_INLINE Vec<ToTag> UniformOp<Open>::operator()(
    ToTag to, FromTag from, Vec<FromTag> bits) const {
  return details::random::exact_uniform<Open>(to, from, bits);
}

template <typename ToTag, typename FromTag, Accuracy A>
  requires details::random::UniformTags<ToTag, FromTag>
VECOPS_ALWAYS_INLINE void BoxMullerOp::operator()(
    ToTag to, FromTag from, Vec<FromTag> radial_bits, Vec<FromTag> angular_bits,
    Vec<ToTag>& x, Vec<ToTag>& y, opt::math::AccuracyOption<A>) const {
  details::random::box_muller<A>(to, from, radial_bits, angular_bits, x, y);
}

template <typename ToTag, typename FromTag, Accuracy A>
  requires details::random::UniformTags<ToTag, FromTag>
VECOPS_ALWAYS_INLINE Vec<ToTag> GaussianInverseCdfOp::operator()(
    ToTag to, FromTag from, Vec<FromTag> bits, opt::math::AccuracyOption<A>) const {
  return details::random::gaussian_inverse_cdf<A>(to, from, bits);
}

} // namespace vecops::vec

#endif // VECOPS_VEC_RANDOM_H
