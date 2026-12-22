// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#include "vecops/graph/Liveness.h"
#include "vecops/graph/Relocation.h"
#include "vecops/graph/Shape.h"
#include "vecops/graph/ShapeProgram.h"
#include <array>
#include "vecops/memory/ContiguousPlacement.h"
#include "vecops/memory/ScratchPlacement.h"
#include <chrono>
#include <iostream>
#include <stdexcept>

using namespace vecops::memory::model;
using namespace vecops::graph;

static void check(bool condition) {
  if (!condition)
    throw std::runtime_error("preparation mismatch");
}

static void check_shape_program() {
  using Op = ShapeProgram::Op;
  using Sizes = std::vector<ShapeProgram::Size>;
  constexpr AxisGuard axis{0, 0, 32, 8, 0, 0};
  ShapeProgram program({axis, axis}, {
      {Op::input, 0}, {Op::input, 1}, {Op::constant, 3}, {Op::subtract, 0, 2},
      {Op::floor_divide, 3, 2}, {Op::modulo, 3, 2}, {Op::ceil_divide, 3, 2},
      {Op::multiply, 1, 0}, {Op::add, 7, 2}, {Op::less, 0, 1}, {Op::select, 9, 8, 2}});
  check(program.dependencies(4) == Sizes{0});
  check(program.dependencies(10) == Sizes{0, 1});
  for (int a = 0; a <= 32; a += 8) {
    for (int b = 0; b <= 32; b += 8) {
      const auto v = program.evaluate(Sizes{a, b});
      check(3 * v[4] + v[5] == a - 3 && v[5] >= 0 && v[5] < 3);
      check(v[6] == v[4] + (v[5] != 0));
      check(v[10] == (a < b ? a * b + 3 : 3));
    }
  }
  auto invalid = [](auto op) {
    try { op(); } catch (const std::invalid_argument&) { return; }
    check(false);
  };
  invalid([&] { program.evaluate(Sizes{1, 0}); });
  invalid([&] { program.evaluate(Sizes{0, 40}); });
  invalid([&] { program.evaluate(Sizes{8}); });
  invalid([&] { program.dependencies(-1); });
  invalid([] { ShapeProgram({}, {{Op::input, 0}}); });
  invalid([] { ShapeProgram({}, {{Op::constant, 1}, {Op::multiply, 0, 1}}); });
  invalid([] { ShapeProgram({}, {{Op::constant, 0}, {Op::modulo, 0, 0}}); });
  auto block = ShapeProgram::block(2, {{Op::input, 0}, {Op::input, 1}, {Op::constant, 1},
      {Op::bit_or, 0, 2}, {Op::shift_right, 3, 1}, {Op::shift_left, 2, 1}});
  check(block.evaluate(Sizes{-4, 2}) == Sizes{-4, 2, 1, -3, -1, 4});
  invalid([&] { block.evaluate(Sizes{1, -1}); });
  auto conditional = ShapeProgram::block(1, {{Op::input, 0}, {Op::constant, 0},
      {Op::require_equal, 0, 1}, {Op::constant, 62}, {Op::shift_left, 0, 3}});
  invalid([&] { conditional.evaluate(Sizes{3}); }); // guard precedes possible overflow
  check(conditional.evaluate(Sizes{0}).back() == 0);
  ShapeProgram big({axis}, {{Op::input, 0}, {Op::constant, 1LL << 60}, {Op::multiply, 0, 1}});
  try { big.evaluate(Sizes{8}); } catch (const std::overflow_error&) { return; }
  check(false);
}

static void check_shapes() {
  constexpr AxisGuard aligned{0, -2, 37, 8, 0, 0};
  static_assert(aligned.accepts(0, 0) && aligned.accepts(32, 32));
  static_assert(!aligned.accepts(32, 24) && !aligned.accepts(40, 40));
  static_assert(!aligned.accepts(9, 9) && !aligned.accepts(-1, -1));
  static_assert(!AxisGuard{0, 0, 37, 3, 0, 0}.valid());
  using Triple = std::array<std::int64_t, 3>;
  for (std::int64_t n : {0, 1, 2, 8, 32}) {
    const Triple sizes{3, n, 5}, strides{5 * std::max<std::int64_t>(n, 1), 5, 1};
    const auto order = dense_order(sizes, strides);
    check(order == AxisOrder{0, 1, 2} && dense_layout(sizes, strides, order));
    check(!dense_layout(sizes, Triple{strides[0], 53, 1}, order));
    const Triple transposed{5, 3, n}, permuted{1, strides[0], 5};
    check(dense_layout(transposed, permuted, dense_order(transposed, permuted)));
    check(!dense_layout(transposed, permuted, order));
  }
  const auto limit = std::numeric_limits<std::int64_t>::max();
  check(!dense_layout(Triple{1, 2, limit}, Triple{1, limit, 1}, AxisOrder{0, 1, 2}));
}

static void check_relocation(std::uint64_t page) {
  using U = std::uint64_t;
  using T = ScratchPlacement::Traffic;
  // Compare the sparse sweep against exhaustive placement on the same page
  // envelopes, including overlapping and unaligned logical uses.
  for (U pages = 1; pages < 28; ++pages) {
    std::vector<T> traffic;
    std::vector<U> cost(pages);
    for (U i = 0; i < pages; ++i) {
      const U begin = i * 19 % pages;
      const U count = (pages - begin + 1) / 2;
      const U weight = i * 7 % 11;
      traffic.emplace_back(begin * page + 1, count * page - 2, count * page * weight);
      for (U j = begin; j < begin + count; ++j) cost[j] += weight;
    }
    for (U n = 1; n <= pages; ++n) {
      const auto offset = ScratchPlacement::cold_window(pages * page, n * page, page, traffic);
      check(offset % page == 0 && offset <= (pages - n) * page);
      auto sum = [&](U index) {
        U value = 0;
        for (U j = index; j < index + n; ++j) value += cost[j];
        return value;
      };
      for (U index = 0; index + n <= pages; ++index) check(sum(offset / page) <= sum(index));
    }
  }
  bool rejected = false;
  try {
    ScratchPlacement::cold_window(page, page, page, {{page - 1, 2, 1}});
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  check(rejected);
}

int main() {
  check_shapes();
  check_shape_program();
  Relocations slots;
  slots.add(3, {718, {1, 2}});
  slots.add(1, {-19, {}});
  check(slots.take(1).value == -19);
  const auto plan = slots.take(3);
  check(plan.value == 718 && plan.predecessors.size() == 2);
  slots.finish();
  try {
    slots.take(1);
    check(false);
  } catch (const std::invalid_argument&) {}
  const Index allocations[]{0, 3, 0};
  const Value values[]{{0,0,0,0,0}, {0,2,0,0,0}, {1,3,7,0,0}, {2,0,0,1,0}};
  const Access reads[]{{4,1}, {4,2}};
  const Access writes[]{{2,1}, {3,2}};
  const Scan scans[]{{1,8}, {3,6}};
  const auto live = analyze_liveness(9, allocations, values, reads, writes, scans);
  check(live.values[1] == Interval{2,8,0} && live.storage[0] == Interval{0,8,0});
  check(live.storage[1] == Interval{3,7,0} && live.storage[2] == Interval{0,9,1});
  bool rejected = false;
  try {
    const Access bad[]{{3,4}};
    analyze_liveness(9, allocations, values, bad, {}, {});
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  check(rejected);
  using Clock = std::chrono::steady_clock;
  for (std::uint64_t q : {1024, 16384, 65536}) {
    check_relocation(q);
    ResourceGraph graph;
    Scope scope;
    for (int i = 0; i < 64; ++i) {
      auto id = std::to_string(i);
      graph.capacity_groups.push_back({id, 1ULL<<36});
      graph.pools.push_back({id, 1ULL<<36, "host", q, {q}, {}, {}, id});
      scope.allocatable_pools.push_back(id);
    }
    ResourceModel model(graph);
    auto view = model.view(scope).value();
    PlacementPlan plan{"host", q*2, {{"7",3}}, {}, 1};
    auto geometry = ContiguousPlacement::prepare(model, view, plan).value();
    std::vector<std::uint64_t> sizes;
    for (unsigned i = 1; i <= 8192; ++i)
      sizes.push_back(i * 113);
    auto start = Clock::now();
    auto actual = geometry.resolve_all(sizes);
    auto split = Clock::now();
    for (Index i = 0; i < sizes.size(); ++i) {
      auto expected = model.resolve_placement(view, plan, sizes[i]).value();
      const auto& p = actual[i];
      check(p.key == expected.key && p.page_bytes == q && p.segments.size() == 1 &&
            p.segments.front().size_bytes == expected.segments.front().size_bytes &&
            p.segments.front().pool == "7" && p.segments.front().offset_bytes == 0);
    }
    auto end = Clock::now();
    plan.weights.emplace("8", 1);
    check(!ContiguousPlacement::prepare(model, view, plan));
    std::cout << "q=" << q << " count=" << sizes.size() << " batch_us="
              << std::chrono::duration_cast<std::chrono::microseconds>(split-start).count()
              << " reference_check_us=" << std::chrono::duration_cast<std::chrono::microseconds>(end-split).count()
              << '\n';
  }
}
