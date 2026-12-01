// SPDX-FileCopyrightText: 2026 HenryRenYz and contributors
// SPDX-License-Identifier: MIT
#pragma once
#include "backends/dissemination.hpp"
#include "backends/hierarchical.hpp"
#include "backends/row.hpp"
#include "backends/tree.hpp"
#include "execution.hpp"

namespace vecops::runtime::detail::barrier {
namespace detail {
inline bool empty_wait(void*, Epoch, const WaitControl&) noexcept { return true; }

class EmptyProgram final : public Program {
public:
    BoundProgram bind(SignalMapping mapping, std::span<const std::size_t> indexes) const override {
        return bind_program<empty_wait>(indexes, [](auto) { return std::byte{}; }, mapping.signal_bytes);
    }
};

struct Builtin {
    Algorithm id;
    std::string_view name;
    std::unique_ptr<const Program> (*compile)(TeamView, SignalLayout&, Options);
};

inline constexpr Builtin builtins[] = {
    {Algorithm::dissemination, "dissemination", backends::dissemination::compile},
    {Algorithm::tree, "tree", backends::tree::compile},
    {Algorithm::hierarchical, "hierarchical", backends::hierarchical::compile},
    {Algorithm::row, "row", backends::row::compile},
};

inline void validate_options(const Options& opt) {
    detail::expect(opt.radix == 2 || opt.radix == 4, "barrier radix must be 2 or 4");
    detail::expect(opt.tile > 0, "invalid barrier tile size");
    detail::expect(std::has_single_bit(opt.signal_stride_units), "signal stride units must be a power of two");
    detail::expect((opt.route == Route::exchange || opt.route == Route::nested) &&
                   opt.flat_layout >= FlatLayout::pointers && opt.flat_layout <= FlatLayout::offsets,
                   "invalid barrier routing policy");
    detail::expect(opt.algorithm == Algorithm::automatic ||
                   std::ranges::any_of(builtins, [&](const auto& item) { return item.id == opt.algorithm; }),
                   "unknown built-in barrier algorithm");
}

inline Selection compile_builtin(TeamView team, SignalLayout& layout, Options opt, const Tuning& tuning) {
    if (opt.algorithm == Algorithm::automatic && tuning) {
        std::vector<GroupShape> shape;
        shape.reserve(team.groups.size());
        for (const auto& group : team.groups)
            shape.push_back({group.domain, group.path, group.lanes.size()});
        opt = tuning(shape);
        validate_options(opt);
    }
    if (opt.algorithm == Algorithm::automatic)
        opt.algorithm = team.groups.size() > 1 ? Algorithm::hierarchical : Algorithm::dissemination;
    const auto& builtin = *std::ranges::find(builtins, opt.algorithm, &Builtin::id);
    layout.set_stride_units(opt.signal_stride_units);
    if (team.members.size() == 1) return {builtin.id, builtin.name, std::make_unique<EmptyProgram>()};
    return {builtin.id, builtin.name, builtin.compile(team, layout, opt)};
}
} // namespace detail

inline std::shared_ptr<const Plan> Planner::prepare(std::span<const WorkerId> ids, Options opt) {
    detail::validate_options(opt);
    return prepare_impl(ids, opt, [&](TeamView team, SignalLayout& layout) {
        return detail::compile_builtin(team, layout, opt, tuning_);
    });
}

template<Kernel... Extra>
using BindingWith = BasicBinding<ReplayKernels<
    backends::dissemination::wait,
    backends::dissemination::wait_offsets,
    backends::hierarchical::wait,
    backends::tree::wait,
    backends::row::wait,
    backends::dissemination::wait_binary,
    detail::empty_wait,
    Extra...>>;
using Binding = BindingWith<>;
} // namespace vecops::runtime::detail::barrier
