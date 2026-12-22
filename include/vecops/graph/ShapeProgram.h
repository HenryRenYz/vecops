// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once

#include "vecops/graph/Shape.h"
#include <span>
#include <stdexcept>
#include <utility>

namespace vecops::graph {

/// Side-effect free integer SSA. Each instruction references earlier registers.
/// Input ordinals describe logical sizes, independent of the tensor framework.
class ShapeProgram {
public:
  using Size = std::int64_t;
  enum class Op : Size {
    input, constant, add, subtract, multiply, floor_divide, modulo, ceil_divide,
    minimum, maximum, equal, less, less_equal, bit_and, select, bit_or, shift_left, shift_right, require_equal
  };
  struct Instruction {
    Op op;
    Size a{}, b{}, c{};
  };

  // Block arguments are signed intermediates, not new logical tensor axes.
  // Entry points carrying axes always pass through the domain checks below.
  static ShapeProgram block(std::size_t arity, std::vector<Instruction> code) {
    ShapeProgram result(std::vector<AxisGuard>(arity, AxisGuard{0, 0, 0, 1, 0, 0}), std::move(code));
    result.intermediate_ = true;
    return result;
  }

  ShapeProgram(std::vector<AxisGuard> axes, std::vector<Instruction> code)
      : axes_(std::move(axes)), code_(std::move(code)) {
    for (const auto& axis : axes_) {
      if (!axis.valid() || std::max<Size>(0, axis.minimum) > axis.maximum - axis.maximum % axis.alignment)
        throw std::invalid_argument("empty or invalid shape domain");
    }
    for (auto& row : code_) {
      if (row.op == Op::input) {
        if (static_cast<std::size_t>(row.a) >= axes_.size()) throw std::invalid_argument("bad shape source");
        dependencies_.push_back({row.a});
      } else if (row.op == Op::constant) {
        dependencies_.emplace_back();
      } else {
        if (row.op < Op::add || row.op > Op::require_equal) throw std::invalid_argument("bad shape opcode");
        auto deps = dependencies(row.a);
        const auto merge = [&](Size index) {
          const auto& other = dependencies(index);
          deps.insert(deps.end(), other.begin(), other.end());
        };
        merge(row.b);
        if (row.op == Op::select) merge(row.c);
        std::sort(deps.begin(), deps.end());
        deps.erase(std::unique(deps.begin(), deps.end()), deps.end());
        if (deps.empty()) {
          auto constant = [&](Size reg) { return code_[reg].a; };
          row = {Op::constant, apply(row, constant)};
        }
        dependencies_.push_back(std::move(deps));
      }
    }
  }

  const std::vector<Size>& dependencies(Size reg) const {
    if (static_cast<std::size_t>(reg) >= dependencies_.size())
      throw std::invalid_argument("bad shape register");
    return dependencies_[reg];
  }

  std::vector<Size> evaluate(std::span<const Size> sizes) const {
    if (sizes.size() != axes_.size()) throw std::invalid_argument("shape input arity");
    for (std::size_t i = 0; i < sizes.size(); ++i)
      if (!intermediate_ && !axes_[i].accepts(sizes[i], sizes[i])) throw std::invalid_argument("axis outside shape domain");
    std::vector<Size> values;
    values.reserve(code_.size());
    for (const auto& row : code_) {
      if (row.op == Op::input) values.push_back(sizes[row.a]);
      else if (row.op == Op::constant) values.push_back(row.a);
      else values.push_back(apply(row, [&](Size i) { return values[i]; }));
    }
    return values;
  }

private:
  static Size narrow(__int128 x) {
    if (x < std::numeric_limits<Size>::min() || x > std::numeric_limits<Size>::max())
      throw std::overflow_error("shape arithmetic overflow");
    return static_cast<Size>(x);
  }

  template<class Lookup>
  static Size apply(const Instruction& row, Lookup value) {
    const Size x = value(row.a), y = value(row.b);
    switch (row.op) {
      case Op::add: return narrow(static_cast<__int128>(x) + y);
      case Op::subtract: return narrow(static_cast<__int128>(x) - y);
      case Op::multiply: return narrow(static_cast<__int128>(x) * y);
      case Op::floor_divide:
      case Op::ceil_divide:
      case Op::modulo:
        if (y <= 0) throw std::invalid_argument("shape divisor must be positive");
        if (row.op == Op::floor_divide) return x / y - (x % y < 0);
        if (row.op == Op::ceil_divide) return x / y + (x % y > 0);
        return x % y < 0 ? x % y + y : x % y;
      case Op::minimum: return std::min(x, y);
      case Op::maximum: return std::max(x, y);
      case Op::equal: return x == y;
      case Op::less: return x < y;
      case Op::less_equal: return x <= y;
      case Op::bit_and: return x & y;
      case Op::select: return x ? y : value(row.c);
      case Op::bit_or: return x | y;
      case Op::shift_left:
        if (y < 0) throw std::invalid_argument("negative shift count");
        if (!x) return 0;
        if (y >= 64) throw std::overflow_error("shape arithmetic overflow");
        return narrow(static_cast<__int128>(x) * (static_cast<__int128>(1) << y));
      case Op::shift_right:
        if (y < 0) throw std::invalid_argument("negative shift count");
        return x >> std::min<Size>(y, 63);
      case Op::require_equal:
        if (x != y) throw std::invalid_argument("changed shape predicate");
        return x;
      default: throw std::invalid_argument("bad shape opcode");
    }
  }

  bool intermediate_ = false;
  std::vector<AxisGuard> axes_;
  std::vector<Instruction> code_;
  std::vector<std::vector<Size>> dependencies_;
};

} // namespace vecops::graph
