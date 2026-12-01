// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT

#include "vecops/vec/AES.h"
#include "vecops/vec/Memory.h"

namespace vec = vecops::vec;
namespace aes = vec::aes;
using Byte = vecops::uint8_t;
using Narrow = vec::FixedTag<Byte, 16>;
using Wide = vec::ScalableTag<Byte>;

template <class Tag, class Op>
void round_probe(Tag tag, Op op, const Byte* state, const Byte* key, Byte* out) {
  vec::store(tag, out, op(tag, vec::load(tag, state), vec::load(tag, key)));
}

extern "C" void aes_round_narrow(const Byte* state, const Byte* key, Byte* out) {
  round_probe(Narrow{}, aes::enc_round, state, key, out);
}

extern "C" void aes_round_wide(const Byte* state, const Byte* key, Byte* out) {
  round_probe(Wide{}, aes::enc_round, state, key, out);
}

extern "C" void aes_inverse_columns(const Byte* state, Byte* out) {
  const Wide tag{};
  vec::store(tag, out, aes::inv_mix_columns(tag, vec::load(tag, state)));
}

extern "C" void aes_expand(const std::array<Byte, 16>* key,
                           std::array<std::array<Byte, 16>, 11>* out) {
  *out = aes::expand_key(*key);
}

#if defined(HAS_SVE_AES2)
template <int Power, class Op>
void shared_round_probe(Op op, const Byte* state, const Byte* key, Byte* out) {
  const vec::ScalableTag<Byte, Power> tag{};
  vec::store(tag, out, op(tag, vec::load(tag, state), vec::load(tag, key),
                        aes::before_key, aes::shared_key));
}
extern "C" void aes_shared_enc2(const Byte* s, const Byte* k, Byte* o) {
  shared_round_probe<1>(aes::enc_round, s, k, o);
}
extern "C" void aes_shared_dec2(const Byte* s, const Byte* k, Byte* o) {
  shared_round_probe<1>(aes::dec_round, s, k, o);
}
extern "C" void aes_shared_enc4(const Byte* s, const Byte* k, Byte* o) {
  shared_round_probe<2>(aes::enc_last, s, k, o);
}
extern "C" void aes_shared_dec4(const Byte* s, const Byte* k, Byte* o) {
  shared_round_probe<2>(aes::dec_last, s, k, o);
}
#endif
