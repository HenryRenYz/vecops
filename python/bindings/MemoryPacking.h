// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace vecops::python::detail {

using PackingRange = std::pair<std::uint64_t, std::uint64_t>;

inline std::optional<std::uint64_t> packing_first_fit(std::span<const PackingRange> ranges,
    std::uint64_t floor, std::uint64_t size, std::uint64_t alignment) {
  using Wide = unsigned __int128;
  // Zero represents alignment >= 2**64. Only offset zero can fit this alignment.
  const Wide quantum = alignment ? Wide{alignment} : Wide{1} << 64;
  const auto mask = quantum - 1;
  const bool power_of_two = (quantum & mask) == 0;
  auto align = [=](Wide value) {
    return power_of_two ? (value + mask) & ~mask : (value + mask) / quantum * quantum;
  };
  Wide offset = align(floor);
  for (const auto& [low, high] : ranges) {
    if (offset + size <= low)
      break;
    if (high > offset)
      offset = align(high);
  }
  if (offset > std::numeric_limits<std::uint64_t>::max())
    return std::nullopt;
  return static_cast<std::uint64_t>(offset);
}

// Sorted union of address intervals. Use the same representation for all
// ranges in a slab and for the subset that survives every call.
class PackingRanges {
public:
  void add(std::uint64_t low, std::uint64_t high) {
    auto first = std::lower_bound(ranges_.begin(), ranges_.end(), PackingRange{low, 0});
    if (first != ranges_.begin() && (first - 1)->second >= low)
      --first;
    auto last = first;
    while (last != ranges_.end() && last->first <= high) {
      low = std::min(low, last->first);
      high = std::max(high, last->second);
      ++last;
    }
    if (first == last) {
      ranges_.insert(first, {low, high});
    } else {
      *first = {low, high};
      ranges_.erase(first + 1, last);
    }
  }

  std::optional<std::uint64_t> first_fit(std::uint64_t floor, std::uint64_t size,
                                         std::uint64_t alignment) const {
    return packing_first_fit(ranges_, floor, size, alignment);
  }

  std::span<const PackingRange> ranges() const { return ranges_; }

private:
  std::vector<PackingRange> ranges_;
};

// A time-ordered treap. Integer indices keep tree nodes contiguous and valid
// across vector growth. Each slab owns its temporary overlap workspace.
class PackingIntervals {
  using U = std::uint64_t;
  using Index = std::size_t;
  using Range = PackingRange;
  using Exclusion = std::array<U, 4>;

  struct Node {
    U begin{}, end{}, low{}, high{}, priority{}, maximum_end{}, maximum_high{};
    Index left{}, right{};
  };

public:
  void add(const std::vector<Range>& times, U low, U high) {
    for (const auto& [begin, end] : times) {
      U priority = ++order_ + 0x9e3779b97f4a7c15ULL;
      priority = (priority ^ (priority >> 30)) * 0xbf58476d1ce4e5b9ULL;
      priority = (priority ^ (priority >> 27)) * 0x94d049bb133111ebULL;
      nodes_.push_back({begin, end, low, high, priority ^ (priority >> 31), end, high});
      root_ = insert(root_, nodes_.size() - 1);
    }
  }

  std::optional<U> first_fit(const std::vector<Range>& times,
                            std::span<const Range> permanent, U floor, U size,
                            U alignment) {
    occupied_.clear();
    for (const auto& range : permanent)
      if (range.second > floor)
        occupied_.push_back(range);
    for (const auto& [begin, end] : times)
      collect(root_, begin, end, floor);
    std::sort(occupied_.begin(), occupied_.end());
    return packing_first_fit(occupied_, floor, size, alignment);
  }

  PackingIntervals copy_excluding(std::vector<Exclusion> excluded) const {
    PackingIntervals result;
    result.order_ = order_;
    if (excluded.empty()) {
      result.nodes_ = nodes_;
      result.root_ = root_;
    } else {
      std::sort(excluded.begin(), excluded.end());
      result.nodes_.reserve(nodes_.size());
      result.root_ = copy_into(result, root_, excluded);
    }
    return result;
  }

private:
  void update(Index root) {
    auto& node = nodes_[root];
    node.maximum_end = std::max({node.end, nodes_[node.left].maximum_end,
                                 nodes_[node.right].maximum_end});
    node.maximum_high = std::max({node.high, nodes_[node.left].maximum_high,
                                  nodes_[node.right].maximum_high});
  }

  Index insert(Index root, Index added) {
    if (!root)
      return added;
    auto& node = nodes_[root];
    // All inserted nodes have a greater order than existing equal begins.
    if (nodes_[added].begin < node.begin) {
      const auto child = node.left = insert(node.left, added);
      if (nodes_[child].priority < node.priority) {
        node.left = nodes_[child].right;
        nodes_[child].right = root;
        update(root);
        root = child;
      }
    } else {
      const auto child = node.right = insert(node.right, added);
      if (nodes_[child].priority < node.priority) {
        node.right = nodes_[child].left;
        nodes_[child].left = root;
        update(root);
        root = child;
      }
    }
    update(root);
    return root;
  }

  void collect(Index root, U begin, U end, U floor) {
    const auto& node = nodes_[root];
    if (!root || node.maximum_end <= begin || node.maximum_high <= floor)
      return;
    collect(node.left, begin, end, floor);
    if (node.begin < end) {
      if (node.end > begin && node.high > floor)
        occupied_.emplace_back(node.low, node.high);
      collect(node.right, begin, end, floor);
    }
  }

  Index join(Index left, Index right) {
    if (!left || !right)
      return left ? left : right;
    if (nodes_[left].priority < nodes_[right].priority) {
      nodes_[left].right = join(nodes_[left].right, right);
      update(left);
      return left;
    }
    nodes_[right].left = join(left, nodes_[right].left);
    update(right);
    return right;
  }

  Index copy_into(PackingIntervals& result, Index root,
                  const std::vector<Exclusion>& excluded) const {
    if (!root)
      return 0;
    auto node = nodes_[root];
    node.left = copy_into(result, node.left, excluded);
    node.right = copy_into(result, node.right, excluded);
    if (std::binary_search(excluded.begin(), excluded.end(),
                           Exclusion{node.begin, node.end, node.low, node.high}))
      return result.join(node.left, node.right);
    result.nodes_.push_back(node);
    auto index = result.nodes_.size() - 1;
    result.update(index);
    return index;
  }

  std::vector<Node> nodes_{Node{}};
  std::vector<Range> occupied_;
  Index root_{};
  U order_{};
};

inline void bind_memory_packing(pybind11::module_& module) {
  namespace py = pybind11;
  py::class_<PackingRanges>(module, "_PackingRanges", py::module_local())
      .def(py::init<>())
      .def("add", &PackingRanges::add)
      .def("first_fit", &PackingRanges::first_fit);
  py::class_<PackingIntervals>(module, "_PackingIntervals", py::module_local())
      .def(py::init<>())
      .def("add", &PackingIntervals::add)
      .def("first_fit", [](PackingIntervals& index, const std::vector<PackingRange>& times,
            const std::vector<PackingRange>& permanent, std::uint64_t floor, std::uint64_t size,
            std::uint64_t alignment) { return index.first_fit(times, permanent, floor, size, alignment); })
      .def("first_fit_ranges", [](PackingIntervals& index, const std::vector<PackingRange>& times,
            const PackingRanges& permanent, std::uint64_t floor, std::uint64_t size,
            std::uint64_t alignment) { return index.first_fit(times, permanent.ranges(), floor, size, alignment); })
      .def("copy_excluding", &PackingIntervals::copy_excluding);
}

} // namespace vecops::python::detail
