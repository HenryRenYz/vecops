// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT

#include <benchmark/benchmark.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <type_traits>
#include <vector>

#include "vecops/vec/Random.h"
#include "vecops/vec/Vec.h"

namespace {
namespace vv = vecops::vec;

enum class Mode { Threefry, Philox, Uniform, Box, Inverse, PhiloxBox, PhiloxInverse };

std::uint64_t input_word(std::uint64_t n) {
  n = (n ^ (n >> 30)) * 0xbf58476d1ce4e5b9ULL;
  n = (n ^ (n >> 27)) * 0x94d049bb133111ebULL;
  return n ^ (n >> 31);
}

template <Mode M, typename U, vv::Accuracy A>
void bench_random(benchmark::State& state) {
  using T = std::conditional_t<sizeof(U) == 4, float, double>;
  using Output = std::conditional_t<M == Mode::Threefry || M == Mode::Philox, U, T>;
  const vv::ScalableTag<U> from{};
  const vv::ScalableTag<T> to{};
  const auto lanes = vv::size(from);
  const auto count = lanes * state.range(0);
  std::vector<U> input(static_cast<std::size_t>(count * 4));
  std::vector<Output> output(static_cast<std::size_t>(count * 4));
  for (vecops::nint_t i = 0; i < count * 4; ++i)
    input[i] = U(input_word(std::uint64_t(i) + 0x9e3779b97f4a7c15ULL));
  const auto k0 = vv::fill(from, U(0x243f6a88));
  const auto k1 = vv::fill(from, U(0x85a308d3));
  const auto k2 = vv::fill(from, U(0x13198a2e));
  const auto k3 = vv::fill(from, U(0x03707344));

  for (auto _ : state) {
    if constexpr (M == Mode::Uniform || M == Mode::Inverse) {
      for (vecops::nint_t i = 0; i < 4 * count; i += lanes) {
        const auto bits = vv::load(from, input.data() + i);
        if constexpr (M == Mode::Uniform)
          vv::store(to, output.data() + i, vv::uniform_open(to, from, bits));
        else
          vv::store(to, output.data() + i,
              vv::gaussian_inverse_cdf(to, from, bits, vv::opt::math::accuracy<A>));
      }
    } else {
      for (vecops::nint_t i = 0; i < count; i += lanes) {
        auto a = vv::load(from, input.data() + i);
        auto b = vv::load(from, input.data() + i + count);
        auto c = vv::load(from, input.data() + i + 2 * count);
        auto d = vv::load(from, input.data() + i + 3 * count);
        if constexpr (M == Mode::Threefry)
          vv::threefry4(from, a, b, c, d, k0, k1, k2, k3);
        else if constexpr (M == Mode::Philox || M == Mode::PhiloxBox ||
                           M == Mode::PhiloxInverse)
          vv::philox4(from, a, b, c, d, k0, k1);

        if constexpr (M == Mode::Threefry || M == Mode::Philox) {
          vv::store(from, output.data() + i, a);
          vv::store(from, output.data() + i + count, b);
          vv::store(from, output.data() + i + 2 * count, c);
          vv::store(from, output.data() + i + 3 * count, d);
        } else if constexpr (M == Mode::Box || M == Mode::PhiloxBox) {
          vv::Vec<decltype(to)> x, y;
          vv::box_muller(to, from, a, b, x, y, vv::opt::math::accuracy<A>);
          vv::store(to, output.data() + i, x);
          vv::store(to, output.data() + i + count, y);
          vv::box_muller(to, from, c, d, x, y, vv::opt::math::accuracy<A>);
          vv::store(to, output.data() + i + 2 * count, x);
          vv::store(to, output.data() + i + 3 * count, y);
        } else {
          const auto transform = [&](auto bits) VECOPS_INLINE_LAMBDA {
            return vv::gaussian_inverse_cdf(to, from, bits, vv::opt::math::accuracy<A>);
          };
          vv::store(to, output.data() + i, transform(a));
          vv::store(to, output.data() + i + count, transform(b));
          vv::store(to, output.data() + i + 2 * count, transform(c));
          vv::store(to, output.data() + i + 3 * count, transform(d));
        }
      }
    }
    benchmark::ClobberMemory();
  }
  benchmark::DoNotOptimize(output.data());
  state.SetItemsProcessed(state.iterations() * count * 4);
}

void bench_aes(benchmark::State& state) {
  const vv::ScalableTag<vecops::uint8_t> tag{};
  const auto word_bytes = vv::size(tag);
  const auto count = word_bytes * state.range(0);
  std::vector<vecops::uint8_t> counters(count), output(count), keys(11 * word_bytes);
  for (std::size_t i = 0; i < counters.size(); ++i) counters[i] = input_word(i);
  for (std::size_t i = 0; i < keys.size(); ++i) keys[i] = input_word(i + 1);
  const auto key_at = [&](std::size_t round) VECOPS_INLINE_LAMBDA {
    return vv::load(tag, keys.data() + round * word_bytes);
  };
  for (auto _ : state) {
    for (vecops::nint_t i = 0; i < count; i += word_bytes) {
      const auto value = vv::load(tag, counters.data() + i);
      vv::store(tag, output.data() + i, vv::aes_counter(tag, value, key_at));
    }
    benchmark::ClobberMemory();
  }
  benchmark::DoNotOptimize(output.data());
  state.SetItemsProcessed(state.iterations() * count / 16);
}

template <Mode M, vv::Accuracy A = vv::Accuracy::Strict>
void register_widths(const std::string& name) {
  benchmark::RegisterBenchmark((name + "/u32").c_str(),
      &bench_random<M, std::uint32_t, A>)->Arg(1)->Arg(16)->Arg(256);
  benchmark::RegisterBenchmark((name + "/u64").c_str(),
      &bench_random<M, std::uint64_t, A>)->Arg(1)->Arg(16)->Arg(256);
}

} // namespace

int main(int argc, char** argv) {
  register_widths<Mode::Threefry>("Threefry4");
  register_widths<Mode::Philox>("Philox4");
  register_widths<Mode::Uniform>("UniformOpen");
  register_widths<Mode::Box>("BoxMuller");
  register_widths<Mode::Inverse>("InverseCdf");
  register_widths<Mode::Box, vv::Accuracy::Fast>("BoxMullerFast");
  register_widths<Mode::Inverse, vv::Accuracy::Fast>("InverseCdfFast");
  register_widths<Mode::Box, vv::Accuracy::Estimate>("BoxMullerEstimate");
  register_widths<Mode::Inverse, vv::Accuracy::Estimate>("InverseCdfEstimate");
  register_widths<Mode::PhiloxBox>("PhiloxBoxMuller");
  register_widths<Mode::PhiloxInverse>("PhiloxInverseCdf");
  benchmark::RegisterBenchmark("AES128", &bench_aes)->Arg(1)->Arg(16)->Arg(256);
  benchmark::Initialize(&argc, argv);
  if (benchmark::ReportUnrecognizedArguments(argc, argv)) return 1;
  benchmark::RunSpecifiedBenchmarks();
  benchmark::Shutdown();
}
