// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "vecops/vec/Vec.h"

namespace v = vecops::vec;
using Tag = v::ScalableTag<float>;
constexpr Tag tag{};

template <bool Broadcast, std::size_t K>
VECOPS_ALWAYS_INLINE auto coefficient(const std::array<float, 4>& coefficients) {
  if constexpr (Broadcast) return v::opt::bcst<K>(coefficients);
  else return v::fill(tag, coefficients[K]);
}

template <bool Broadcast, bool Four>
VECOPS_NOINLINE void apply(float* __restrict out, const float* __restrict in,
                           const std::array<float, 4>& __restrict coefficients,
                           std::size_t count) {
  const auto lanes = static_cast<std::size_t>(v::size(tag));
  for (std::size_t i = 0; i < count; i += lanes) {
    const auto x = v::load(tag, in + i);
    auto r = v::mul(tag, x, coefficient<Broadcast, 0>(coefficients));
    if constexpr (Four) {
      r = v::fmadd(tag, x, coefficient<Broadcast, 1>(coefficients), r);
      r = v::fmadd(tag, r, coefficient<Broadcast, 2>(coefficients), x);
      r = v::fnmadd(tag, x, coefficient<Broadcast, 3>(coefficients), r);
    }
    v::store(tag, out + i, r);
  }
}

int main(int argc, char** argv) {
  const auto lanes = static_cast<std::size_t>(v::size(tag));
  const auto iterations =
      argc > 1 ? static_cast<std::size_t>(std::strtoull(argv[1], nullptr, 10))
               : 20000;
  const std::array<float, 4> coefficients{0.1875f, -0.23f, 0.77f, 0.11f};
  std::puts("lanes,input_elements,coefficients,round,fill_ns_per_element,bcst_ns_per_element");
  for (std::size_t blocks : {std::size_t{1}, std::size_t{64}, std::size_t{1024}}) {
    std::vector<float> input(lanes * blocks), baseline(input.size()), output(input.size());
    for (std::size_t i = 0; i < input.size(); ++i)
      input[i] = static_cast<float>(i % 93) * 0.001f;
    for (bool four : {false, true}) {
      const auto fill = four ? apply<false, true> : apply<false, false>;
      const auto bcst = four ? apply<true, true> : apply<true, false>;
      fill(baseline.data(), input.data(), coefficients, input.size());
      bcst(output.data(), input.data(), coefficients, input.size());
      if (std::memcmp(baseline.data(), output.data(), output.size() * sizeof(float)))
        return 1;
      const auto repeats = std::max<std::size_t>(100, iterations / blocks);
      auto measure = [&](auto function) {
        const auto start = std::chrono::steady_clock::now();
        for (std::size_t i = 0; i < repeats; ++i) {
          function(output.data(), input.data(), coefficients, input.size());
          asm volatile("" : : "g"(output.data()) : "memory");
        }
        return std::chrono::duration<double, std::nano>(
                   std::chrono::steady_clock::now() - start).count() /
               static_cast<double>(repeats * input.size());
      };
      for (int round = 0; round < 9; ++round) {
        const double first = round % 2 == 0 ? measure(fill) : measure(bcst);
        const double second = round % 2 == 0 ? measure(bcst) : measure(fill);
        std::printf("%zu,%zu,%d,%d,%.8f,%.8f\n", lanes, input.size(),
                    four ? 4 : 1, round, round % 2 == 0 ? first : second,
                    round % 2 == 0 ? second : first);
      }
    }
  }
}
