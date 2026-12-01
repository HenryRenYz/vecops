// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <string_view>
#include <vector>

#include "vecops/vec/Random.h"
#include "vecops/vec/AES.h"
#include "vecops/vec/Bit.h"
#include "vecops/vec/Memory.h"

namespace {

namespace vec = vecops::vec;
namespace aes = vec::aes;
using Byte = vecops::uint8_t;
using Block = std::array<Byte, 16>;

using OptionTestTag = vec::FixedTag<Byte, 16>;

struct OptionTestKeys {
  vec::Vec<OptionTestTag> operator()(std::size_t) const;
};

template <typename... Options>
concept AcceptsCounterOptions = requires(
    vec::Vec<OptionTestTag> block, OptionTestKeys keys, Options... options) {
  vec::aes_counter(OptionTestTag{}, block, keys, options...);
};

static_assert(AcceptsCounterOptions<aes::SharedKey, vec::opt::random::Rounds<12>>);
static_assert(AcceptsCounterOptions<vec::opt::random::Rounds<14>, aes::SharedKey>);
static_assert(!AcceptsCounterOptions<vec::opt::random::Rounds<11>>);
static_assert(!AcceptsCounterOptions<vec::opt::random::Rounds<0>>);
static_assert(!AcceptsCounterOptions<vec::opt::random::Rounds<10>, vec::opt::random::Rounds<12>>);
static_assert(!AcceptsCounterOptions<aes::SharedKey, aes::SharedKey>);
static_assert(!AcceptsCounterOptions<vec::opt::Unmasked>);

constexpr Block block(std::string_view hex) {
  const auto nibble = [](char digit) {
    return digit < 'a' ? digit - '0' : digit - 'a' + 10;
  };
  Block result{};
  for (std::size_t i = 0; i < result.size(); ++i)
    result[i] = static_cast<Byte>(16 * nibble(hex[2 * i]) + nibble(hex[2 * i + 1]));
  return result;
}

// AES-128 FIPS 197 examples and SP 800-38A F.1.1 ECB known answers.
// https://csrc.nist.gov/pubs/fips/197/final
// https://csrc.nist.gov/pubs/sp/800/38/a/final
constexpr std::array round_keys{
    std::array{
        block("000102030405060708090a0b0c0d0e0f"),
        block("d6aa74fdd2af72fadaa678f1d6ab76fe"),
        block("b692cf0b643dbdf1be9bc5006830b3fe"),
        block("b6ff744ed2c2c9bf6c590cbf0469bf41"),
        block("47f7f7bc95353e03f96c32bcfd058dfd"),
        block("3caaa3e8a99f9deb50f3af57adf622aa"),
        block("5e390f7df7a69296a7553dc10aa31f6b"),
        block("14f9701ae35fe28c440adf4d4ea9c026"),
        block("47438735a41c65b9e016baf4aebf7ad2"),
        block("549932d1f08557681093ed9cbe2c974e"),
        block("13111d7fe3944a17f307a78b4d2b30c5"),
    },
    std::array{
        block("2b7e151628aed2a6abf7158809cf4f3c"),
        block("a0fafe1788542cb123a339392a6c7605"),
        block("f2c295f27a96b9435935807a7359f67f"),
        block("3d80477d4716fe3e1e237e446d7a883b"),
        block("ef44a541a8525b7fb671253bdb0bad00"),
        block("d4d1c6f87c839d87caf2b8bc11f915bc"),
        block("6d88a37a110b3efddbf98641ca0093fd"),
        block("4e54f70e5f5fc9f384a64fb24ea6dc4f"),
        block("ead27321b58dbad2312bf5607f8d292f"),
        block("ac7766f319fadc2128d12941575c006e"),
        block("d014f9a8c9ee2589e13f0cc8b6630ca6"),
    },
};

constexpr std::array plaintext{
    block("00112233445566778899aabbccddeeff"),
    block("6bc1bee22e409f96e93d7e117393172a"),
    block("ae2d8a571e03ac9c9eb76fac45af8e51"),
    block("30c81c46a35ce411e5fbc1191a0a52ef"),
    block("f69f2445df4f9b17ad2b417be66c3710"),
};
constexpr std::array ciphertext{
    block("69c4e0d86a7b0430d8cdb78070b4c55a"),
    block("3ad77bb40d7a3660a89ecaf32466ef97"),
    block("f5d3d58503b9699de785895a96fdbaaf"),
    block("43b1cd7f598ece23881b00e3ed030688"),
    block("7b0c785e27e8ad3f8223207104725dd4"),
};

template <aes::BlockTag Tag>
void check_cipher(Tag tag) {
  const auto lanes = static_cast<std::size_t>(vec::size(tag));
  std::vector<Byte> input(lanes), cipher(lanes), key(lanes), actual(lanes);
  for (std::size_t i = 0; i < lanes; ++i) {
    const auto example = (i / 16) % plaintext.size();
    input[i] = plaintext[example][i % 16];
    cipher[i] = ciphertext[example][i % 16];
  }
  const auto load_key = [&](std::size_t round) {
    for (std::size_t i = 0; i < lanes; ++i) {
      const auto schedule = ((i / 16) % plaintext.size()) != 0;
      key[i] = round_keys[schedule][round][i % 16];
    }
    return vec::load(tag, key.data());
  };

  auto state = vec::aes_counter(tag, vec::load(tag, input.data()), load_key);
  vec::store(tag, actual.data(), state);
  ASSERT_EQ(actual, cipher);

  state = vec::bit_xor(tag, state, load_key(10));
  for (std::size_t round = 9; round > 0; --round)
    state = aes::dec_round(tag, state, aes::inv_mix_columns(tag, load_key(round)));
  state = aes::dec_last(tag, state, load_key(0));
  vec::store(tag, actual.data(), state);
  ASSERT_EQ(actual, input);
}

TEST(VecAES, FixedRoundAndColumnsKnownAnswers) {
  using Tag = vec::FixedTag<Byte, 16>;
  static_assert(aes::BlockTag<Tag>);
  static_assert(!aes::BlockTag<vec::FixedTag<Byte, 8>>);
  static_assert(!aes::BlockTag<vec::FixedTag<vecops::int8_t, 16>>);
  const Tag tag{};
  const auto start = block("00102030405060708090a0b0c0d0e0f0");
  const auto next = block("89d810e8855ace682d1843d8cb128fe4");
  Block actual;
  vec::store(tag, actual.data(), aes::enc_round(
      tag, vec::load(tag, start.data()), vec::load(tag, round_keys[0][1].data())));
  EXPECT_EQ(actual, next);

  const auto shift_rows = block("6353e08c0960e104cd70b751bacad0e7");
  const auto mixed = block("5f72641557f5bc92f7be3b291db9f91a");
  const auto result = aes::mix_columns(tag, vec::load(tag, shift_rows.data()));
  vec::store(tag, actual.data(), result);
  EXPECT_EQ(actual, mixed);
  vec::store(tag, actual.data(), aes::inv_mix_columns(result));
  EXPECT_EQ(actual, shift_rows);

  const auto key = vec::load(tag, round_keys[0][0].data());
  const auto before = vec::load(tag, plaintext[0].data());
  const auto after = vec::bit_xor(tag, before, key);
  const auto zero = vec::fill(tag, Byte{0});
  const auto check_key_order = [&](auto operation) {
    Block reference;
    vec::store(tag, reference.data(), operation(tag, after, zero));
    vec::store(tag, actual.data(), operation(tag, before, key, aes::before_key));
    EXPECT_EQ(actual, reference);
  };
  check_key_order(aes::enc_round);
  check_key_order(aes::enc_last);
  check_key_order(aes::dec_round);
  check_key_order(aes::dec_last);

  check_cipher(tag);
}

TEST(VecAES, DistinctBlocksAndKeys) {
  check_cipher(vec::ScalableTag<Byte, 0>{});
  check_cipher(vec::ScalableTag<Byte, 1>{});
  check_cipher(vec::ScalableTag<Byte, 2>{});
#if !defined(CPU_CAPABILITY_SVE) || defined(HAS_FIXED_SVE_BITS)
  check_cipher(vec::FixedTag<Byte, 32>{});
  check_cipher(vec::FixedTag<Byte, 64>{});
  check_cipher(vec::FixedTag<Byte, 128>{});
#endif
}

template <int Scale>
void check_shared_schedule() {
  const vec::ScalableTag<Byte, Scale> tag{};
  const auto lanes = static_cast<std::size_t>(vec::size(tag));
  std::vector<Byte> input(lanes), keys(lanes), actual(lanes), expected(lanes);
  for (std::size_t i = 0; i < lanes; ++i)
    input[i] = static_cast<Byte>((i * 37) ^ (i / 16));
  const auto expanded = aes::expand_key(round_keys[0][0]);
  auto key_at = [&](std::size_t round) {
    for (std::size_t i = 0; i < lanes; ++i) keys[i] = expanded[round][i % 16];
    return vec::load(tag, keys.data());
  };

  const auto state = vec::load(tag, input.data());
  const auto key = key_at(0);
  auto compare = [&](auto op) {
    vec::store(tag, expected.data(), op(tag, state, key, aes::before_key));
    vec::store(tag, actual.data(), op(tag, state, key, aes::before_key, aes::shared_key));
    EXPECT_EQ(actual, expected);
  };
  compare(aes::enc_round);
  compare(aes::enc_last);
  compare(aes::dec_round);
  compare(aes::dec_last);

  vec::store(tag, expected.data(), vec::aes_counter(tag, state, key_at));
  vec::store(tag, actual.data(),
      vec::aes_counter(tag, state, key_at, aes::shared_key));
  EXPECT_EQ(actual, expected);
}

TEST(VecAES, SharedScheduleUsesTheSameRoundSemantics) {
  check_shared_schedule<0>();
  check_shared_schedule<1>();
  check_shared_schedule<2>();
}

TEST(VecAES, ExtendedKeySchedules) {
  // FIPS 197 key expansion for incremental-byte AES-192 and AES-256 keys.
  // The round keys and ciphertexts were also checked with OpenSSL.
  constexpr std::array aes192{
      block("000102030405060708090a0b0c0d0e0f"),
      block("10111213141516175846f2f95c43f4fe"),
      block("544afef55847f0fa4856e2e95c43f4fe"),
      block("40f949b31cbabd4d48f043b810b7b342"),
      block("58e151ab04a2a5557effb5416245080c"),
      block("2ab54bb43a02f8f662e3a95d66410c08"),
      block("f501857297448d7ebdf1c6ca87f33e3c"),
      block("e510976183519b6934157c9ea351f1e0"),
      block("1ea0372a995309167c439e77ff12051e"),
      block("dd7e0e887e2fff68608fc842f9dcc154"),
      block("859f5f237a8d5a3dc0c02952beefd63a"),
      block("de601e7827bcdf2ca223800fd8aeda32"),
      block("a4970a331a78dc09c418c271e3a41d5d"),
  };
  constexpr std::array aes256{
      block("000102030405060708090a0b0c0d0e0f"),
      block("101112131415161718191a1b1c1d1e1f"),
      block("a573c29fa176c498a97fce93a572c09c"),
      block("1651a8cd0244beda1a5da4c10640bade"),
      block("ae87dff00ff11b68a68ed5fb03fc1567"),
      block("6de1f1486fa54f9275f8eb5373b8518d"),
      block("c656827fc9a799176f294cec6cd5598b"),
      block("3de23a75524775e727bf9eb45407cf39"),
      block("0bdc905fc27b0948ad5245a4c1871c2f"),
      block("45f5a66017b2d387300d4d33640a820a"),
      block("7ccff71cbeb4fe5413e6bbf0d261a7df"),
      block("f01afafee7a82979d7a5644ab3afe640"),
      block("2541fe719bf500258813bbd55a721c0a"),
      block("4e5a6699a9f24fe07e572baacdf8cdea"),
      block("24fc79ccbf0979e9371ac23c6d68de36"),
  };
  const auto check = []<std::size_t Keys>(
      const std::array<Block, Keys>& schedule, Block expected) {
    const vec::FixedTag<Byte, 16> tag{};
    std::size_t next_round = 0;
    const auto key_at = [&](std::size_t round) {
      EXPECT_EQ(round, next_round++);
      return vec::load(tag, schedule[round].data());
    };
    Block actual;
    const auto state = vec::load(tag, plaintext[0].data());
    vec::store(tag, actual.data(),
        vec::aes_counter(tag, state, key_at, vec::opt::random::rounds<Keys - 1>));
    EXPECT_EQ(actual, expected);
    EXPECT_EQ(next_round, Keys);
    next_round = 0;
    vec::store(tag, actual.data(), vec::aes_counter(
        tag, state, key_at, aes::shared_key, vec::opt::random::rounds<Keys - 1>));
    EXPECT_EQ(actual, expected);
    EXPECT_EQ(next_round, Keys);
  };
  EXPECT_EQ(aes::expand_key(round_keys[0][0]), round_keys[0]);
  EXPECT_EQ(aes::expand_key(round_keys[1][0]), round_keys[1]);
  std::array<Byte, 24> key192;
  std::array<Byte, 32> key256;
  for (std::size_t i = 0; i < key256.size(); ++i) key256[i] = static_cast<Byte>(i);
  for (std::size_t i = 0; i < key192.size(); ++i) key192[i] = key256[i];
  EXPECT_EQ(aes::expand_key(key192), aes192);
  EXPECT_EQ(aes::expand_key(key256), aes256);
  check(aes192, block("dda97ca4864cdfe06eaf70a0ec0d7191"));
  check(aes256, block("8ea2b7ca516745bfeafc49904b496089"));
}

} // namespace
