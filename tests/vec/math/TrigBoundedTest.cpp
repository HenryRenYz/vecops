// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT

#include "vecops/util/Bitcast.h"
#include <random>
#include <vector>

#include "TrigCases.h"

namespace vec_test::trig_cases {
namespace {

namespace v = vecops::vec;
using v::Accuracy;
using v::TrigKind;
using v::TrigUnit;

struct Reference {
  long double sine;
  long double cosine;
  long double tangent;
};

template <TrigUnit Unit>
Reference bounded_reference(long double x) {
  if constexpr (Unit == TrigUnit::Radians) {
    return {std::sin(x), std::cos(x), std::tan(x)};
  } else {
    constexpr long double pi = 0xc.90fdaa22168c235p-2L;
    if (std::abs(x) <= 0.25L) {
      const auto r = pi * x;
      return {std::sin(r), std::cos(r), std::tan(r)};
    }
    const auto r = pi * (0.5L - std::abs(x));
    return {std::copysign(std::cos(r), x), std::sin(r),
            std::copysign(1.0L / std::tan(r), x)};
  }
}

template <TrigUnit Unit, bool Fold>
constexpr auto bounded_interval() {
  if constexpr (Unit == TrigUnit::Radians) {
    if constexpr (Fold) return v::fp::radians_pi_over_2;
    else return v::fp::radians_pi_over_4;
  } else {
    constexpr double limit = Fold ? 0.5 : 0.25;
    return v::fp::interval<-limit, limit>;
  }
}

template <typename T, typename Interval>
std::vector<T> bounded_inputs(Interval) {
  using U = case_details::UIntOf<T>;
  std::vector<T> inputs;
  const auto append = [&](T x) {
    const long double value = case_details::as_double(x);
    if (value >= Interval::lower && value <= Interval::upper) inputs.push_back(x);
  };
  if constexpr (sizeof(T) == 2) {
    for (std::uint32_t bits = 0; bits < 65536; ++bits)
      append(T::from_bits(static_cast<U>(bits)));
  } else {
    std::mt19937_64 rng(630624);
    const auto quarter = Interval::upper > 1.0L || Interval::upper == 0.5L
        ? Interval::upper / 2 : Interval::upper;
    for (const long double boundary : {0.0L, quarter, Interval::upper}) {
      const auto bits = vecops::bitcast<U>(static_cast<T>(boundary));
      constexpr auto sign = U{1} << (sizeof(T) * 8 - 1);
      for (int offset = -128; offset <= 128; ++offset) {
        if (bits == 0 && offset < 0) continue;
        const auto adjacent = static_cast<U>(bits + offset);
        append(vecops::bitcast<T>(adjacent));
        append(vecops::bitcast<T>(adjacent | sign));
      }
    }
    const auto upper = vecops::bitcast<U>(static_cast<T>(Interval::upper));
    for (int i = 0; i < 4096; ++i) {
      append(static_cast<T>(Interval::upper * (2 * std::generate_canonical<long double, 64>(rng) - 1)));
      const auto bits = static_cast<U>(rng() % upper);
      append(vecops::bitcast<T>(bits));
      append(-vecops::bitcast<T>(bits));
    }
  }
  return inputs;
}

template <TrigUnit Unit, Accuracy Tier, v::FloatingTag Tag, typename Interval>
void check_bounded(Tag tag, Interval, const std::vector<v::ElementOf<Tag>>& input) {
  using T = v::ElementOf<Tag>;
  constexpr auto accuracy = v::opt::math::accuracy<Tier>;
  constexpr auto assumption = v::opt::assume(Interval{});
  const auto lanes = v::size(tag);
  std::vector<T> in(lanes), sin(lanes), cos(lanes), tan(lanes), fused_s(lanes), fused_c(lanes);
  for (std::size_t i = 0; i < input.size(); i += lanes) {
    for (vecops::nint_t j = 0; j < lanes; ++j)
      in[j] = i + j < input.size() ? input[i + j] : T(0);
    const auto x = v::load(tag, in.data());
    v::Vec<Tag> s, c;
    const auto evaluate = [&](auto... options) {
      v::store(tag, sin.data(), v::TrigCpo<TrigKind::Sin, Unit>{}(tag, x, accuracy, assumption, options...));
      v::store(tag, cos.data(), v::TrigCpo<TrigKind::Cos, Unit>{}(tag, x, accuracy, assumption, options...));
      v::store(tag, tan.data(), v::TrigCpo<TrigKind::Tan, Unit>{}(tag, x, accuracy, assumption, options...));
      v::SinCosCpo<Unit>{}(tag, x, s, c, accuracy, assumption, options...);
    };
    if constexpr (std::same_as<T, vecops::bfloat16_t>)
      evaluate(v::opt::fp::preserve_subnormals);
    else
      evaluate();
    v::store(tag, fused_s.data(), s);
    v::store(tag, fused_c.data(), c);
    for (vecops::nint_t j = 0; j < lanes; ++j) {
      const auto value = case_details::as_double(in[j]);
      const auto expected = bounded_reference<Unit>(value);
      case_details::expect_trig_reference<Tier>(in[j], sin[j], expected.sine);
      case_details::expect_trig_reference<Tier>(in[j], cos[j], expected.cosine);
      case_details::expect_trig_reference<Tier>(in[j], tan[j], expected.tangent);
      case_details::expect_trig_reference<Tier>(in[j], fused_s[j], expected.sine);
      case_details::expect_trig_reference<Tier>(in[j], fused_c[j], expected.cosine);
      if (value == 0 || (Unit == TrigUnit::Pi && std::abs(value) == 0.5)) {
        EXPECT_TRUE(values_identical(sin[j], T(static_cast<double>(expected.sine))));
        EXPECT_TRUE(values_identical(cos[j], T(static_cast<double>(expected.cosine))));
        EXPECT_TRUE(values_identical(tan[j], T(static_cast<double>(expected.tangent))));
        EXPECT_TRUE(values_identical(sin[j], fused_s[j]));
        EXPECT_TRUE(values_identical(cos[j], fused_c[j]));
      }
    }
  }
}

template <typename T, TrigUnit Unit, bool Fold>
void check_all_tiers() {
  constexpr auto interval = bounded_interval<Unit, Fold>();
  const auto inputs = bounded_inputs<T>(interval);
  const v::ScalableTag<T> tag{};
  check_bounded<Unit, Accuracy::Strict>(tag, interval, inputs);
  check_bounded<Unit, Accuracy::Fast>(tag, interval, inputs);
  check_bounded<Unit, Accuracy::Estimate>(tag, interval, inputs);
}

template <typename T>
class BoundedTrigTest : public ::testing::Test {};

TYPED_TEST_SUITE(BoundedTrigTest, FloatingElementTypes, ElementTypeName);

TYPED_TEST(BoundedTrigTest, RadianAndPiUnitContracts) {
  check_all_tiers<TypeParam, TrigUnit::Radians, false>();
  check_all_tiers<TypeParam, TrigUnit::Radians, true>();
  check_all_tiers<TypeParam, TrigUnit::Pi, false>();
  check_all_tiers<TypeParam, TrigUnit::Pi, true>();
}

TEST(BoundedTrigTest, AssumptionsApplyOnlyToActiveLanes) {
  const v::ScalableTag<float, 1> tag{};
  const auto mask = v::mwhilelt(tag, 0, 1);
  const auto input = v::blend(tag, v::fill(tag, 100.0f), mask, v::fill(tag, -0.0f));
  constexpr auto bound = v::opt::assume(v::fp::radians_pi_over_4);

  const auto result = v::sin(tag, input, bound, v::opt::first(1), v::opt::zero);
  EXPECT_TRUE(values_identical(v::get(tag, result, 0), -0.0f));
  v::Vec<decltype(tag)> sine, cosine;
  v::sincos(tag, input, sine, cosine, v::opt::masked(mask), bound);
  EXPECT_TRUE(values_identical(v::get(tag, sine, 0), -0.0f));
  EXPECT_EQ(v::get(tag, cosine, 0), 1.0f);
  EXPECT_EQ(v::get(tag, result, 1), 0.0f);
  EXPECT_EQ(v::get(tag, sine, 1), 100.0f);
  EXPECT_EQ(v::get(tag, cosine, 1), 100.0f);
}

} // namespace
} // namespace vec_test::trig_cases
