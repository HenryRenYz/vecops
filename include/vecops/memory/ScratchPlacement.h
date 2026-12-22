// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once

#include "vecops/memory/Model.h"
#include <algorithm>
#include <map>
#include <vector>
#include <stdexcept>
#include <tuple>

namespace vecops::memory::model {

/** Repair a stopped private slab without relocating any virtual address.
 *
 * The caller proves that the destination is legal for every overlapping
 * consumer. The model validates the resulting recipe again at admission.
 * A new root is always a whole, singly mapped private allocation.
 */
class ScratchPlacement {
  using Size = std::uint64_t;
public:
  // Byte offset, extent and estimated traffic across all uses of that range.
  using Traffic = std::tuple<Size, Size, Size>;

  static MemoryRecipe relocate(MemoryRecipe plan, const std::string& slot_id,
                               const std::vector<ResolvedPlacement>& targets, Size bytes,
                               const std::vector<Traffic>& traffic) {
    const auto fail = [] { throw std::invalid_argument("ineligible private scratch relocation"); };
    auto& slots = plan.addresses.slots;
    auto it = std::find_if(slots.begin(), slots.end(), [&](const auto& s) { return s.id == slot_id; });
    if (plan.layout_id || !plan.sharing_contracts.empty() || it == slots.end() ||
        it->offset_bytes || it->sharing_contract || it->placement.segments.size() != 1 ||
        !it->placement.page_bytes || !bytes || bytes > it->size_bytes)
      fail();
    const auto page = it->placement.page_bytes;
    Size remaining = bytes;
    for (const auto& target : targets) {
      if (target.address_space != it->placement.address_space || target.page_bytes != page ||
          target.segments.size() != 1 || target.segments.front().offset_bytes)
        fail();
      const auto length = target.segments.front().size_bytes;
      if (!length || length > remaining || length % page) fail();
      remaining -= length;
    }
    if (remaining) fail();
    const auto& region = it->region;
    if (std::count_if(slots.begin(), slots.end(), [&](const auto& s) { return s.region == region; }) != 1)
      fail();
    auto& maps = plan.mappings;
    const auto in_region = [&](const auto& m) { return m.region == region; };
    if (std::count_if(maps.begin(), maps.end(), in_region) != 1) fail();
    auto mapping = *std::find_if(maps.begin(), maps.end(), in_region);
    const auto matching = [&](const auto& root) { return root.id == mapping.backing; };
    auto original = std::find_if(plan.backings.begin(), plan.backings.end(), matching);
    if (original == plan.backings.end() || original->bytes != it->size_bytes ||
        mapping.size_bytes != original->bytes || mapping.virtual_offset_bytes || mapping.backing_offset_bytes ||
        original->owner != plan.participant || !original->export_to.empty() ||
        original->mode != BackingMode::private_movable || original->page_bytes != page ||
        std::count_if(maps.begin(), maps.end(), [&](const auto& m) { return m.backing == mapping.backing; }) != 1)
      fail();
    const auto root = *original;
    const auto start = cold_window(root.bytes, bytes, root.page_bytes, traffic);
    plan.backings.erase(original);
    maps.erase(std::remove_if(maps.begin(), maps.end(), in_region), maps.end());
    auto& placement = it->placement;
    placement.segments.clear();
    placement.key += "/move/" + std::to_string(start);
    for (const auto& target : targets)
      placement.key += "/" + std::to_string(target.key.size()) + ":" + target.key +
                       "/" + std::to_string(target.segments.front().size_bytes);
    auto append = [&](Size offset, Size count, const std::string& pool) {
      if (!count) return;
      auto part = root;
      part.id += "/part/" + std::to_string(offset);
      part.bytes = count;
      part.pool = pool;
      plan.backings.push_back(part);
      mapping.virtual_offset_bytes = offset;
      mapping.backing = part.id;
      mapping.size_bytes = count;
      maps.push_back(mapping);
      placement.segments.push_back({offset, count, pool});
    };
    append(0, start, root.pool);
    auto offset = start;
    for (const auto& target : targets) {
      const auto& segment = target.segments.front();
      append(offset, segment.size_bytes, segment.pool);
      offset += segment.size_bytes;
    }
    append(start + bytes, root.bytes - start - bytes, root.pool);
    return plan;
  }

  // The integral of traffic over a sliding window is piecewise linear.
  // Sweep interval endpoints instead of enumerating physical pages.
  static Size cold_window(Size total, Size bytes, Size page, const std::vector<Traffic>& traffic) {
    if (!page || total % page || bytes % page || !bytes || bytes > total)
      throw std::invalid_argument("invalid placement quantum or extent");
    std::map<Size, long double> changes;
    changes[0] = changes[total - bytes] = 0;
    for (const auto& [offset, length, volume] : traffic) {
      if (!length || offset > total || length > total - offset)
        throw std::invalid_argument("scratch traffic exceeds slab");
      const Size begin = offset / page * page;
      const Size end = ((offset + length - 1) / page + 1) * page;
      const auto density = static_cast<long double>(volume) / (end - begin);
      changes[begin > bytes ? begin - bytes : 0] += density;
      changes[end > bytes ? end - bytes : 0] -= density;
      changes[begin] -= density;
      changes[end] += density;
    }
    Size best = 0, previous = 0;
    long double score = 0, minimum = 0, slope = 0;
    for (const auto& [point, delta] : changes) {
      if (point > total - bytes) break;
      score += slope * (point - previous);
      if (score <= minimum) {
        best = point;
        minimum = score;
      }
      slope += delta;
      previous = point;
    }
    return best;
  }
};
} // namespace vecops::memory::model
