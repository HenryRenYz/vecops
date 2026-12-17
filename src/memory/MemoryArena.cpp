// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#include "details/RuntimeInternal.h"
#include <cmath>
#include "vecops/memory/Placement.h"

namespace vecops::memory::model::details {
namespace {
using FreeRanges = std::map<U, U>;
struct Chunk {
  std::shared_ptr<SharedBacking> root;
  std::shared_ptr<ChargeSlot> charge;
  std::string pool, group;
  U resident;
  U accounted;
  FreeRanges free;
  std::unique_ptr<VirtualReservation> reservation;
  std::unique_ptr<MappedRange> mapping;
};
// Eager chunks keep one stable mapping. Suballocation uses an aligned offset,
// without an mmap/munmap pair on every tensor allocation.
struct ChunkMapping final : MappedRange {
  std::shared_ptr<Chunk> chunk;
  std::shared_ptr<void> lifetime;
  U offset = 0, version = 0;
  Result<void*> data() const override {
    return protect([&]() -> void* { return static_cast<unsigned char*>(take(chunk->mapping->data())) + offset; });
  }
  U generation() const override {
    return version;
  }
};
U aligned_free_bytes(U offset, U bytes, U q) {
  const U prefix = (q - offset % q) % q;
  return prefix >= bytes ? 0 : (bytes - prefix) / q * q;
}
struct ArenaState;
struct Ticket {
  std::weak_ptr<ArenaState> arena;
  std::shared_ptr<Chunk> chunk;
  FreeRanges::node_type refund;
  U bytes;
  CapacityState state;
  ~Ticket();
  void activate();
};
struct ArenaState : std::enable_shared_from_this<ArenaState> {
  std::shared_ptr<Core> core;
  std::weak_ptr<HostEventService> events;
  ResourceView view;
  ArenaOptions options;
  std::string id;
  std::vector<std::string> pools;
  std::vector<std::shared_ptr<Chunk>> chunks;
  U q = 0, limit = 0, committed = 0;
  std::unique_ptr<ArenaBudget> budget;
  ~ArenaState() {
    std::lock_guard lock(core->admission);
    for (const auto& c : chunks)
      for (const auto& [off, n] : c->free) {
        (void)off;
        core->pool_idle[c->pool] -= n;
      }
  }
  // All mutable arena state is serialized by core->admission. This also makes
  // chunk state changes atomic with runtime admission and capacity queries.
  U idle() const {
    U n = 0;
    for (const auto& c : chunks)
      for (const auto& [o, b] : c->free) {
        (void)o;
        n = add(n, b);
      }
    return n;
  }
  U reclaim(U bytes, const std::string& pool = {}, bool allow_partial = true) {
    U released = 0;
    for (auto it = chunks.begin(); released < bytes && it != chunks.end();) {
      const auto& chunk = *it;
      if (!pool.empty() && chunk->pool != pool) {
        ++it;
        continue;
      }
      U free_bytes = 0;
      for (const auto& [offset, size] : chunk->free) {
        (void)offset;
        free_bytes += size;
      }
      if (free_bytes == chunk->resident) {
        released += chunk->resident;
        committed -= chunk->accounted;
        core->pool_idle[chunk->pool] -= free_bytes;
        it = chunks.erase(it);
      } else {
        ++it;
      }
    }
    if (!allow_partial)
      return released;
    for (const auto& chunk : chunks) {
      if (released >= bytes)
        break;
      if (!pool.empty() && chunk->pool != pool)
        continue;
      for (auto it = chunk->free.begin(); released < bytes && it != chunk->free.end();) {
        const U start = it->first;
        U count = aligned_free_bytes(start, it->second, q);
        if (count > bytes - released)
          count = page_charge(bytes - released, q);
        if (!count) {
          ++it;
          continue;
        }
        const U first = start + (q - start % q) % q;
        const U stop = first + count, limit = start + it->second;
        auto& record = core->records.at(chunk->charge->identity);
        std::vector<PlacedSegment> placement;
        placement.reserve(record.placement.size() + 1);
        for (const auto& segment : record.placement) {
          const U offset = segment.offset_bytes, end = offset + segment.size_bytes;
          if (stop <= offset || first >= end) {
            placement.push_back(segment);
          } else {
            if (offset < first)
              placement.push_back({offset, first - offset, segment.pool});
            if (stop < end)
              placement.push_back({stop, end - stop, segment.pool});
          }
        }
        FreeRanges tail;
        if (stop < limit)
          tail.emplace(stop, limit - stop);
        take(discard_idle_file_mapping(*chunk->mapping, first, count));

        // The hole is inaccessible from this point. If the durable authority
        // rejects the refund, the old physical charge stays conservative.
        chunk->free.merge(tail);
        if (start != first) {
          it->second = first - start;
          ++it;
        } else {
          it = chunk->free.erase(it);
        }
        chunk->resident -= count;
        core->pool_idle[chunk->pool] -= count;
        released += count;
        if (chunk->charge->shared_charge)
          take(chunk->charge->shared_charge->refund_idle(count));
        take(chunk->charge->charge->refund_idle(count));
        committed -= count;
        chunk->accounted -= count;
        record.committed_bytes -= count;
        record.placement = std::move(placement);
      }
    }
    return released;
  }
  U trim(U retain, bool allow_partial = true) {
    const U available = idle();
    return available > retain ? reclaim(available - retain, {}, allow_partial) : 0;
  }
  void put(const std::shared_ptr<Chunk>& c, FreeRanges::node_type interval, CapacityState from) {
    std::lock_guard lock(core->admission);
    U off = interval.key(), bytes = interval.mapped();
    take(c->charge->charge->transition(from, CapacityState::idle_available, bytes));
    core->pool_idle[c->pool] = add(core->pool_idle[c->pool], bytes);
    auto next = c->free.lower_bound(off);
    if (next != c->free.begin()) {
      auto prev = std::prev(next);
      if (add(prev->first, prev->second) == off) {
        off = prev->first;
        bytes = add(bytes, prev->second);
        c->free.erase(prev);
      }
    }
    if (next != c->free.end() && add(off, bytes) == next->first) {
      bytes = add(bytes, next->second);
      c->free.erase(next);
    }
    interval.key() = off;
    interval.mapped() = bytes;
    c->free.insert(std::move(interval));
    if (!budget)
      trim(options.retain_idle_bytes, false);
  }
  void add_chunk(const BackingRequest& request, RootGrant& grant, PoolQuota& quota) {
    require(request.bytes <= limit - committed, "arena hard limit exhausted");
    const auto& pool = find(core->model.graph().pools, request.pool);
    auto chunk = std::make_shared<Chunk>();
    chunk->pool = request.pool;
    chunk->group = pool.capacity_group;
    chunk->resident = chunk->accounted = request.bytes;
    chunk->free.emplace(0, request.bytes);
    chunk->root = core->materialize(request, grant, quota, CapacityState::idle_available, &chunk->charge);
    chunk->reservation = take(core->pages.reserve(request.bytes, q));
    chunk->mapping = take(core->pages.map(*chunk->reservation, chunk->root, {0, 0, request.bytes}));
    chunks.push_back(chunk);
    committed += request.bytes;
    core->pool_idle[request.pool] = add(core->pool_idle[request.pool], request.bytes);
  }
  void grow(const std::string& pool, U bytes) {
    BackingRequest request{core->id("arena-chunk"), core->options.participant, pool, bytes, q, options.backing, {}};
    const auto& physical = find(core->model.graph().pools, pool);
    auto quota = core->reserve_pools({request});
    auto grant = core->reserve_capacity({{physical.capacity_group, bytes}},
                                        std::nullopt, 0, options.grow_by_bytes != 0);
    add_chunk(request, *grant, *quota);
  }
  std::optional<CachedBacking> claim(const BackingRequest& r, CapacityState state, U subalignment = 0) {
    const U alignment = subalignment ? subalignment : q;
    if (r.page_bytes != q || r.mode != options.backing || !has(pools, r.pool) || !r.bytes || r.bytes % alignment)
      return {};
    for (auto& c : chunks) {
      if (c->pool != r.pool)
        continue;
      for (auto it = c->free.begin(); it != c->free.end(); ++it) {
        const U first = it->first, limit = add(first, it->second);
        const U prefix = (alignment - first % alignment) % alignment;
        if (prefix > it->second || r.bytes > it->second - prefix)
          continue;
        const U off = first + prefix, stop = off + r.bytes;
        auto ticket = std::make_shared<Ticket>();
        ticket->arena = shared_from_this();
        ticket->chunk = c;
        FreeRanges refund;
        refund.emplace(off, r.bytes);
        ticket->refund = refund.extract(refund.begin());
        ticket->bytes = 0;
        ticket->state = state;
        std::shared_ptr<SharedBacking> backing;
        auto info = c->root->info();
        if (subalignment) {
          info.id = r.id;
          info.requested_bytes = info.mapped_bytes = r.bytes;
          info.segments = {{0, r.bytes, r.pool}};
          info.shareable = info.remappable = false;
        } else {
          backing = take(core->pages.slice(c->root, off, r.bytes, r.id, ticket));
          info = backing->info();
        }
        // Construct the returned view and the split nodes before committing.
        CachedBacking result{std::move(backing), std::move(info), [ticket] { ticket->activate(); },
          [ticket, c, off](U version) -> std::unique_ptr<MappedRange> {
            auto view = std::make_unique<ChunkMapping>();
            view->chunk = c;
            view->lifetime = ticket;
            view->offset = off;
            view->version = version;
            return view;
          }};
        auto after = c->free.end();
        if (stop != limit)
          after = c->free.emplace(stop, limit - stop).first;
        try {
          take(c->charge->charge->transition(CapacityState::idle_available, state, r.bytes));
        } catch (...) {
          if (after != c->free.end())
            c->free.erase(after);
          throw;
        }
        if (prefix)
          it->second = prefix;
        else
          c->free.erase(it);
        core->pool_idle[r.pool] -= r.bytes;
        ticket->bytes = r.bytes;
        return result;
      }
    }
    return {};
  }

};
Ticket::~Ticket() {
  if (!bytes)
    return;
  if (auto a = arena.lock()) {
    try {
      a->put(chunk, std::move(refund), state);
    } catch (...) {
      std::terminate();
    }
  }
}
void Ticket::activate() {
  if (auto a = arena.lock()) {
    std::lock_guard lock(a->core->admission);
    if (state == CapacityState::idle_reserved) {
      take(chunk->charge->charge->transition(state, CapacityState::live, bytes));
      state = CapacityState::live;
    }
  } else {
    if (state == CapacityState::idle_reserved) {
      take(chunk->charge->charge->transition(state, CapacityState::live, bytes));
      state = CapacityState::live;
    }
  }
}
U resolve(const std::variant<U, double>& value, U base) {
  if (auto n = std::get_if<U>(&value))
    return *n;
  const double f = std::get<double>(value);
  require(std::isfinite(f) && f >= 0 && f <= 1, "invalid capacity fraction");
  if (f == 1)
    return base;
  const long double n = static_cast<long double>(base) * f;
  require(n <= std::numeric_limits<U>::max(), "capacity fraction overflow");
  return static_cast<U>(n);
}
class Arena final
  : public MemoryArena
  , public ArenaCache {
  std::shared_ptr<ArenaState> s_;
  std::shared_ptr<HostEventService> events_;

  struct SplitPart {
    BackingRequest request;
    U used_bytes;
    std::optional<CachedBacking> cached;
  };
  struct SplitReservation {
    std::vector<SplitPart> parts;
    std::unique_ptr<PoolQuota> quota;
    std::unique_ptr<RootGrant> grant;
  };

  U cached_split_shortfall(U remaining, const std::vector<std::string>& pools) const {
    for (const auto& chunk : s_->chunks) {
      if (!has(pools, chunk->pool))
        continue;
      for (const auto& [offset, bytes] : chunk->free) {
        const U available = aligned_free_bytes(offset, bytes, s_->q);
        if (available >= remaining)
          return 0;
        remaining -= available;
      }
    }
    return remaining;
  }

  void redeem_budget(U bytes, bool split, const std::vector<std::string>& pools) {
    auto* budget = s_->budget.get();
    if (!budget || !budget->grant || !s_->options.allow_growth)
      return;
    const auto available = [&](const std::string& pool) {
      const auto it = budget->quota->remaining.find(pool);
      return it == budget->quota->remaining.end() ? U{} : it->second;
    };
    const auto redeem = [&](const std::string& pool, U wanted) {
      const auto possible = std::min(available(pool), s_->limit - s_->committed);
      const auto chunk = std::min(possible, page_charge(std::max(wanted, s_->options.grow_by_bytes), s_->q));
      if (!chunk)
        return U{};
      BackingRequest request{s_->core->id("arena-budget"), s_->core->options.participant, pool, chunk,
                             s_->q, s_->options.backing, {}};
      s_->add_chunk(request, *budget->grant, *budget->quota);
      budget->redeemed += chunk;
      return chunk;
    };
    if (split) {
      auto missing = cached_split_shortfall(bytes, pools);
      if (!missing || missing > s_->limit - s_->committed)
        return;
      // Admission has already charged these pages. Materialize even a
      // partial grant so split growth only requests the residual demand.
      // A contiguous allocation below still needs a single sufficient bank.
      for (const auto& pool : pools) {
        missing -= std::min(missing, redeem(pool, missing));
        if (!missing)
          break;
      }
    } else if (bytes <= s_->limit - s_->committed) {
      for (const auto& pool : pools)
        if (available(pool) >= bytes) {
          redeem(pool, bytes);
          break;
        }
    }
  }

  void claim_split_cached(const std::string& pool, U& remaining, std::vector<SplitPart>& parts,
                          CapacityState state) {
    while (remaining) {
      const U size = std::min(remaining, largest(pool));
      if (!size)
        break;
      BackingRequest request{s_->core->id("arena-range"), s_->core->options.participant,
                             pool, size, s_->q, s_->options.backing, {}};
      auto cached = s_->claim(request, state);
      require(cached.has_value(), "cached range disappeared during split reservation");
      parts.push_back({std::move(request), size, std::move(cached)});
      remaining -= size;
    }
  }

  SplitReservation plan_split(U bytes, const std::vector<std::string>& pools, bool batch_growth,
                              BudgetSnapshot* budget, std::map<std::string, U>& needed) {
    std::vector<SplitPart> parts;
    std::vector<BackingRequest> fresh_requests;
    U remaining = bytes;
    U growth = s_->options.allow_growth ? s_->limit - s_->committed : 0;
    const auto candidates = !budget ? std::span(pools).first(1) : std::span(pools);
    for (const auto& pool : candidates) {
      const U idle = s_->core->pool_idle[pool];
      claim_split_cached(pool, remaining, parts, CapacityState::live);
      if (!remaining)
        break;
      if (!growth)
        continue;

      const auto& physical = find(s_->view.graph.pools, pool);
      auto& charged = needed[physical.capacity_group];
      U available = growth;
      if (budget) {
        const auto allowance = std::find_if(budget->pools.begin(), budget->pools.end(),
                                            [&](const auto& item) { return item.pool == pool; });
        const auto group = std::find_if(budget->groups.begin(), budget->groups.end(), [&](const auto& item) {
          return item.capacity_group == physical.capacity_group;
        });
        available = allowance->allocatable_bytes > idle ? allowance->allocatable_bytes - idle : 0;
        const U fresh = take(budget_available(*group)) - group->idle_available_bytes;
        available = std::min(available, fresh > charged ? fresh - charged : 0);
        for (const auto& cut : budget->constraints)
          if (has(cut.capacity_groups, group->capacity_group))
            available = std::min(available, cut.remaining_bytes);
      }
      const U usable = std::min(growth, available) / s_->q * s_->q;
      const U size = std::min(remaining, usable);
      if (!size)
        continue;

      U backing_bytes = size;
      if (batch_growth && parts.empty() && size == remaining && s_->options.grow_by_bytes > size)
        backing_bytes = std::min(usable, page_charge(s_->options.grow_by_bytes, s_->q));
      BackingRequest request{s_->core->id("arena-range"), s_->core->options.participant,
                             pool, backing_bytes, s_->q, s_->options.backing, {}};
      fresh_requests.push_back(request);
      parts.push_back({std::move(request), size, {}});
      charged += backing_bytes;
      growth -= backing_bytes;
      if (budget)
        for (auto& cut : budget->constraints)
          if (has(cut.capacity_groups, physical.capacity_group))
            cut.remaining_bytes -= backing_bytes;
      remaining -= size;
      if (!remaining)
        break;
    }
    if (remaining)
      throw Failure{Error{"capacity_exhausted", "ordered allocation does not fit arena pools: requested=" +
                          std::to_string(bytes) + ", unplaced=" + std::to_string(remaining)}};
    std::erase_if(needed, [](const auto& entry) { return entry.second == 0; });
    if (fresh_requests.empty())
      return {std::move(parts), {}, {}};
    return {std::move(parts), s_->core->reserve_pools(fresh_requests), {}};
  }

  SplitReservation reserve_split(U bytes, const std::vector<std::string>& pools, bool batch_growth,
                                 bool preferred_only) {
    auto& core = *s_->core;
    if (core.authority && !preferred_only) {
      // The planner and the receipt share the same host admission, physical
      // sample and pending grants. Hold claimed ranges until commit or rollback.
      SplitReservation result;
      auto grant = core.reserve_planned([&](const auto& shared, const auto& free) {
        return protect([&] {
          auto budget = core.shared_snapshot(s_->view, shared, free);
          std::map<std::string, U> needed;
          result = plan_split(bytes, pools, false, &budget, needed);
          return needed;
        });
      });
      result.grant = std::move(grant);
      return result;
    }
    std::optional<BudgetSnapshot> budget;
    if (!preferred_only)
      budget = core.snapshot(s_->view);
    std::map<std::string, U> needed;
    auto result = plan_split(bytes, pools, batch_growth, budget ? &*budget : nullptr, needed);
    if (!needed.empty())
      result.grant = core.reserve_capacity(needed, std::nullopt, 0, s_->options.grow_by_bytes != 0);
    return result;
  }

  SplitReservation reserve_split_with_growth(U bytes, const std::vector<std::string>& pools) {
    if (s_->core->authority) {
      // Single-bank growth can normally consume existing shared credit.
      auto result = protect([&] { return reserve_split(bytes, pools, true, true); });
      if (result || !placement_capacity_rejected(std::get<Error>(result.state)))
        return take(std::move(result));
    }
    auto result = protect([&] { return reserve_split(bytes, pools, !s_->core->authority, false); });
    if (result || !placement_capacity_rejected(std::get<Error>(result.state)))
      return take(std::move(result));
    U released = 0;
    for (const auto& pool : pools) {
      if (released >= bytes)
        break;
      released += s_->core->reclaim_idle(pool, bytes - released);
    }
    // Without a shared authority the first attempt may include optional growth.
    if (!released && s_->core->authority)
      return take(std::move(result));
    return reserve_split(bytes, pools, false, false);
  }

  Allocation map_split(const AllocateRequest& request, U bytes, std::vector<SplitPart> parts) {
    if (parts.size() == 1)
      return from_cached(request, *parts.front().cached);
    auto storage = std::make_shared<AllocationStorage>();
    storage->reservation = take(s_->core->pages.reserve(bytes, s_->q, request.base_alignment_bytes));
    AllocationInfo info{};
    info.id = s_->core->id("arena-allocation");
    info.address_space = *find(s_->view.graph.pools, parts.front().request.pool).address_space;
    info.requested_bytes = request.bytes;
    info.mapped_bytes = bytes;
    info.page_bytes = s_->q;
    info.generation = s_->core->serial();
    info.mode = s_->options.backing;
    info.shareable = info.remappable = info.mode == BackingMode::shareable_remappable;
    U offset = 0;
    for (auto& part : parts) {
      const auto& backing = part.request;
      auto root = std::move(part.cached->backing);
      storage->split_backings.push_back(root);
      storage->split_mappings.push_back(take(s_->core->pages.map(
          *storage->reservation, root, {0, offset, part.used_bytes})));
      info.segments.push_back({offset, part.used_bytes, backing.pool});
      for (const auto q : root->info().actual_page_sizes_bytes)
        if (std::find(info.actual_page_sizes_bytes.begin(), info.actual_page_sizes_bytes.end(), q) ==
            info.actual_page_sizes_bytes.end())
          info.actual_page_sizes_bytes.push_back(q);
      offset += part.used_bytes;
    }
    return AllocationAccess::make(std::move(info), std::move(storage), events_, s_.get());
  }

  Allocation from_cached(const AllocateRequest& request, CachedBacking& chosen) {
    auto storage = std::make_shared<AllocationStorage>();
    storage->backing = std::move(chosen.backing);
    const auto generation = s_->core->serial();
    storage->mapping = chosen.mapping(generation);
    if (request.base_alignment_bytes > s_->q &&
        reinterpret_cast<std::uintptr_t>(take(storage->mapping->data())) % request.base_alignment_bytes) {
      require(bool(storage->backing),"strong base alignment requires independently mapped backing");
      storage->reservation=take(s_->core->pages.reserve(chosen.info.mapped_bytes,s_->q,request.base_alignment_bytes));
      storage->mapping=take(s_->core->pages.map(*storage->reservation,storage->backing,
                                               {0,0,chosen.info.mapped_bytes}));
    }
    auto info = std::move(chosen.info);
    info.requested_bytes = request.bytes;
    info.generation = generation;
    return AllocationAccess::make(std::move(info), std::move(storage), events_, s_.get());
  }

public:
  Arena(std::shared_ptr<ArenaState> s, std::shared_ptr<HostEventService> e)
    : s_(std::move(s))
    , events_(std::move(e)) {
  }

  Core* core() const override {
    return s_->core.get();
  }
  const std::string& id() const override {
    return s_->id;
  }
  const std::string& domain() const override {
    return s_->options.domain;
  }
  const std::vector<std::string>& allowed_pools() const override {
    return s_->pools;
  }
  U page_bytes() const override {
    return s_->q;
  }
  std::map<std::string, U> cached_intervals() const override {
    std::lock_guard lock(s_->core->admission);
    std::map<std::string, U> result;
    for (const auto& pool : s_->pools)
      result.emplace(pool, largest(pool));
    return result;
  }
  BudgetSnapshot snapshot() const override {
    std::lock_guard lock(s_->core->admission);
    auto b = s_->core->snapshot(s_->view);
    const auto constraint_id = "arena-limit/" + s_->id;
    std::set<std::string> groups;
    for (const auto& pool : s_->pools)
      groups.insert(find(s_->view.graph.pools, pool).capacity_group);
    b.constraints.push_back({constraint_id, {groups.begin(), groups.end()}, s_->limit - s_->committed});
    for (auto& p : b.pools) {
      U own = 0;
      for (const auto& block : blocks())
        if (block.pool == p.pool)
          own = add(own, block.bytes);
      const U other = s_->core->pool_idle[p.pool] - own;
      p.allocatable_bytes = p.allocatable_bytes > other ? p.allocatable_bytes - other : 0;
      if (has(s_->pools, p.pool)) {
        p.allocatable_bytes = std::min(p.allocatable_bytes, add(own, s_->limit - s_->committed));
        p.shared_constraints.push_back(constraint_id);
      } else
        p.allocatable_bytes = 0;
      p.largest_cached_block_bytes = largest(p.pool);
    }
    for (auto& g : b.groups) {
      g.largest_cached_block_bytes = 0;
      for (const auto& p : b.pools)
        if (p.capacity_group == g.capacity_group)
          g.largest_cached_block_bytes = std::max(g.largest_cached_block_bytes, p.largest_cached_block_bytes);
    }
    return b;
  }
  std::map<std::string, U> idle_by_group() const override {
    std::lock_guard lock(s_->core->admission);
    std::map<std::string, U> n;
    for (const auto& c : s_->chunks)
      for (const auto& [off, b] : c->free) {
        (void)off;
        n[c->group] = add(n[c->group], b);
      }
    return n;
  }
  std::vector<CachedBlock> blocks() const override {
    std::lock_guard lock(s_->core->admission);
    std::vector<CachedBlock> result;
    for (const auto& c : s_->chunks)
      for (const auto& [off, n] : c->free) {
        const U available = aligned_free_bytes(off, n, s_->q);
        if (available)
          result.push_back({c->pool, available, s_->q, s_->options.backing});
      }
    return result;
  }
  U reclaim(const std::string& pool, U bytes) override {
    std::lock_guard lock(s_->core->admission);
    return s_->reclaim(bytes, pool);
  }
  U largest(const std::string& pool) const override {
    std::lock_guard lock(s_->core->admission);
    U n = 0;
    for (const auto& c : s_->chunks)
      if (c->pool == pool)
        for (const auto& [off, b] : c->free)
          n = std::max(n, aligned_free_bytes(off, b, s_->q));
    return n;
  }
  std::optional<CachedBacking> claim(const BackingRequest& r) override {
    std::lock_guard lock(s_->core->admission);
    return s_->claim(r, CapacityState::idle_reserved);
  }
  Result<std::vector<std::string>> allocation_pools(const AllocateRequest& request) const override {
    return protect([&] {
      auto pools=take(order_placement_pools(s_->pools,request.allowed_pools,request.preferred_pool,
                                           s_->options.allow_domain_fallback && request.allow_domain_fallback));
      std::stable_sort(pools.begin(),pools.end(),[&](const auto& a,const auto& b) {return tier(a)<tier(b);});
      return pools;
    });
  }

private:
  unsigned tier(const std::string& pool) const {
    const auto found=s_->view.allocation_tiers.find(pool);
    return found==s_->view.allocation_tiers.end()?0:found->second;
  }
  std::optional<Allocation> try_reuse(const AllocateRequest& request, U bytes,
                                     const std::vector<std::string>& pools) {
    const U alignment = request.suballocation_alignment_bytes;
    BackingRequest cached{s_->core->id("arena-slice"), s_->core->options.participant,
                          {}, bytes, s_->q, s_->options.backing, {}};
    for (const auto& pool : pools) {
      cached.pool = pool;
      if (auto chosen = s_->claim(cached, CapacityState::live, alignment))
        return from_cached(request, *chosen);
    }

    // Redeeming a live budget materializes already charged capacity. It does
    // not sample the host or acquire new shared capacity.
    const bool can_redeem = s_->budget && s_->budget->grant;
    if (can_redeem)
      redeem_budget(page_charge(bytes, s_->q), request.allow_split, pools);
    if (!request.allow_split) {
      if (!can_redeem)
        return {};
      for (const auto& pool : pools) {
        cached.pool = pool;
        if (auto chosen = s_->claim(cached, CapacityState::live, alignment))
          return from_cached(request, *chosen);
      }
      return {};
    }
    if (cached_split_shortfall(bytes, pools))
      return {};
    std::vector<SplitPart> parts;
    U remaining = bytes;
    for (const auto& pool : pools) {
      claim_split_cached(pool, remaining, parts, CapacityState::live);
      if (!remaining)
        break;
    }
    require(!remaining, "cached ranges disappeared during split reservation");
    return map_split(request, bytes, std::move(parts));
  }

  Allocation grow_and_allocate(const AllocateRequest& request, U bytes,
                               const std::vector<std::string>& pools) {
    if (!s_->options.allow_growth)
      throw Failure{Error{"capacity_exhausted", "arena growth is disabled"}};
    if (request.allow_split) {
      auto reservation = reserve_split_with_growth(bytes, pools);
      for (auto& part : reservation.parts) {
        if (part.cached)
          continue;
        s_->add_chunk(part.request, *reservation.grant, *reservation.quota);
        auto allocation = part.request;
        allocation.bytes = part.used_bytes;
        part.cached = s_->claim(allocation, CapacityState::live);
        require(part.cached.has_value(), "new arena range unavailable");
      }
      return map_split(request, bytes, std::move(reservation.parts));
    }

    const U minimum_growth = page_charge(bytes, s_->q);
    if (minimum_growth > s_->limit - s_->committed)
      s_->reclaim(minimum_growth - (s_->limit - s_->committed));
    if (minimum_growth > s_->limit - s_->committed)
      throw Failure{Error{"capacity_exhausted", "arena hard limit exhausted"}};
    const U growth = std::min(page_charge(std::max(minimum_growth, s_->options.grow_by_bytes), s_->q),
                              (s_->limit - s_->committed) / s_->q * s_->q);
    std::optional<Error> last;
    for (const auto& pool : pools) {
      auto grown = protect([&] { s_->grow(pool, growth); });
      if (!grown && placement_capacity_rejected(*grown.error) && growth != minimum_growth)
        grown = protect([&] { s_->grow(pool, minimum_growth); });
      if (!grown) {
        if (!placement_capacity_rejected(*grown.error))
          throw Failure{*grown.error};
        last = *grown.error;
        continue;
      }
      BackingRequest cached{s_->core->id("arena-slice"), s_->core->options.participant,
                            pool, bytes, s_->q, s_->options.backing, {}};
      auto chosen = s_->claim(cached, CapacityState::live, request.suballocation_alignment_bytes);
      require(chosen.has_value(), "new arena chunk unavailable");
      return from_cached(request, *chosen);
    }
    throw Failure{last.value_or(Error{"capacity_exhausted", "no arena block can satisfy allocation"})};
  }
  BackingMode backing_mode() const override { return s_->options.backing; }
  MemoryRecipe reserve_budget(U bytes, const std::vector<std::string>& pools, Lease& lease) override {
    MemoryRecipe recipe{};
    recipe.participant = s_->core->options.participant;
    recipe.layout_generation = 1;
    if (!bytes)
      return recipe;
    // Pin reusable ranges before sampling fresh capacity so the snapshot
    // excludes exactly the bytes already held by this lease.
    U remaining = page_charge(bytes, s_->q);
    std::vector<SplitPart> cached;
    for (const auto& pool : pools)
      claim_split_cached(pool, remaining, cached, CapacityState::idle_reserved);
    for (auto& part : cached) {
      lease.cache_owners.emplace(part.request.id, id());
      lease.cached.emplace(part.request.id, std::move(*part.cached));
      recipe.backings.push_back(std::move(part.request));
    }
    if (remaining) {
      auto reservation = reserve_split(remaining, pools, false, false);
      lease.grant = std::move(reservation.grant);
      lease.quota = std::move(reservation.quota);
      for (auto& part : reservation.parts) {
        require(!part.cached, "cached range appeared during budget admission");
        recipe.backings.push_back(std::move(part.request));
      }
    }
    return recipe;
  }

  bool budget_active() const override { return bool(s_->budget); }
  void activate_budget(std::unique_ptr<ArenaBudget> budget) override { s_->budget = std::move(budget); }
public:
  Result<Allocation> allocate(const AllocateRequest& request) override {
    return protect([&] {
      std::unique_lock lock(s_->core->admission);
      require(request.bytes>0,"zero allocation");
      require(!request.base_alignment_bytes || power2(request.base_alignment_bytes),"invalid arena base alignment");
      const auto alignment=request.suballocation_alignment_bytes;
      require(!alignment || request.base_alignment_bytes<=s_->q,"suballocation cannot change its base alignment");
      require(!alignment || (power2(alignment) && alignment <= s_->q && !request.allow_split),
              "invalid private suballocation alignment or split policy");
      auto candidates = take(allocation_pools(request));
      const U bytes = page_charge(request.bytes, alignment ? alignment : s_->q);
      bool retired_polled = false;
      std::optional<Error> rejected;
      for (auto end = candidates.cbegin(); end != candidates.cend();) {
        const auto level = tier(*end);
        const auto budget_tier = s_->budget ? s_->budget->allocation_tier : std::nullopt;
        if (budget_tier && level > *budget_tier)
          break;
        do { ++end; } while (end != candidates.cend() && tier(*end) == level);
        const std::vector<std::string> eligible(candidates.cbegin(), end);
        if (auto allocation = try_reuse(request, bytes, eligible))
          return std::move(*allocation);
        if (budget_tier && end != candidates.cend() && tier(*end) <= *budget_tier)
          continue; // Spend already-admitted credit before sampling for growth.
        if (!retired_polled) {
          // Owner destructors from retired mappings may take admission locks.
          lock.unlock();
          LinuxPageStore::poll_retired_publications();
          lock.lock();
          // A phase may have changed the active budget while unlocked.
          // Rebuild eligibility before touching cached ranges.
          retired_polled = true;
          end = candidates.cbegin();
          continue;
        }
        // In a demand window a failed local growth can recur at every ATen
        // call. Try already charged home backing first for comparable sizes.
        // Never skip growth for a borrow pool, extend a reservation, or
        // suppress a retry if no cached range actually fits.
        auto* demand = s_->budget && !budget_tier ? s_->budget.get() : nullptr;
        if (demand && end != candidates.cend()) {
          auto pressure = demand->pressure.find(eligible);
          if (pressure != demand->pressure.end() && bytes >= pressure->second) {
            auto home = eligible;
            for (auto it = end; it != candidates.cend() && !has(s_->view.borrow_pools, *it); ++it)
              home.push_back(*it);
            if (home.size() > eligible.size())
              if (auto allocation = try_reuse(request, bytes, home))
                return std::move(*allocation);
          }
        }
        auto result = protect([&] { return grow_and_allocate(request, bytes, eligible); });
        if (result) {
          if (demand)
            demand->pressure.erase(eligible);
          return take(std::move(result));
        }
        if (!placement_capacity_rejected(std::get<Error>(result.state)))
          return take(std::move(result));
        if (demand && end != candidates.cend()) {
          auto it = demand->pressure.try_emplace(eligible, bytes).first;
          it->second = std::min(it->second, bytes);
        }
        rejected = std::get<Error>(std::move(result.state));
      }
      throw Failure{rejected.value_or(Error{"capacity_exhausted", "no eligible arena pool"})};
    });
  }

  Result<U> finish_budget() override {
    std::lock_guard lock(s_->core->admission);
    auto budget = std::move(s_->budget);
    if (!budget)
      return {U{}};
    const U redeemed = budget->redeemed;
    budget.reset();
    s_->trim(s_->options.retain_idle_bytes, false);
    return {redeemed};
  }
  Result<void> record_use(Allocation& a, CompletionToken token) override {
    return protect([&] {
      require(AllocationAccess::arena(a) == s_.get(), "allocation belongs to another arena");
      AllocationAccess::record(a, std::move(token));
    });
  }
  Result<void> release(Allocation&& a, CompletionToken token) override {
    return protect([&] {
      require(AllocationAccess::arena(a) == s_.get(), "allocation belongs to another arena");
      AllocationAccess::record(a, std::move(token));
      auto owned = std::move(a);
    });
  }
  Result<U> trim(U retain) override {
    return protect([&] {
      std::lock_guard lock(s_->core->admission);
      return s_->trim(retain);
    });
  }
};
} // namespace
std::shared_ptr<MemoryArena> make_arena(std::shared_ptr<Core> core, std::shared_ptr<HostEventService> events,
                                        const ResourceView& input, const ArenaOptions& o) {
  auto s = std::make_shared<ArenaState>();
  s->core = std::move(core);
  s->events = events;
  s->view = s->core->authorize(input);
  s->options = o;
  s->id = s->core->id("arena");
  std::vector<std::string> members;
  if (o.domain.empty()) {
    members = o.allowed_pools;
    require(!members.empty(), "arena without a domain requires explicit pools");
    require(std::set<std::string>(members.begin(), members.end()).size()==members.size(),
            "duplicate allowed arena pool");
  } else if (auto i = std::find_if(s->view.graph.pools.begin(), s->view.graph.pools.end(),
                            [&](const auto& p) { return p.id == o.domain; });
      i != s->view.graph.pools.end())
    members.push_back(i->id);
  else
    members = find(s->view.graph.domains, o.domain).members;
  for (const auto& pool : members)
    if (has(s->view.allocatable_pools, pool) && (o.allowed_pools.empty() || has(o.allowed_pools, pool)))
      s->pools.push_back(pool);
  for (const auto& pool : o.allowed_pools)
    require(has(s->pools, pool), "arena allowed pool outside allocation grant/domain");
  require(!s->pools.empty(), "arena has no allocatable pools");
  U capacity = 0;
  std::set<std::string> groups;
  std::optional<std::string> as;
  for (const auto& pool : s->pools) {
    const auto& p = find(s->view.graph.pools, pool);
    require(p.address_space.has_value(), "unknown pool address space");
    if (as)
      require(as == p.address_space, "arena pools have different address spaces");
    else
      as = p.address_space;
    s->q = std::max(s->q, quantum(p));
    if (groups.insert(p.capacity_group).second) {
      const auto& g = find(s->view.graph.capacity_groups, p.capacity_group);
      require(g.capacity_bytes.has_value(), "unknown capacity");
      capacity = add(capacity, *g.capacity_bytes);
    }
  }
  require(o.backing != BackingMode::private_movable, "private_movable does not support arena slices");
  if (o.page_bytes) {
    require(power2(o.page_bytes) && o.page_bytes >= s->q, "arena page quantum below pool quantum");
    s->q = o.page_bytes;
  }
  s->limit = resolve(o.hard_limit.bytes_or_capacity_fraction, capacity);
  require(s->limit <= capacity, "arena limit exceeds unique capacity");
  s->limit = s->limit / s->q * s->q;
  U initial = resolve(o.initial.bytes_or_limit_fraction, s->limit);
  require(initial <= s->limit, "preallocation exceeds hard limit");
  if (initial)
    initial = page_charge(initial, s->q);
  require(initial <= s->limit, "rounded preallocation exceeds hard limit");
  std::lock_guard lock(s->core->admission);
  // Preallocation is transactional: a failed construction drops every chunk.
  for (const auto& pool : s->pools) {
    if (!initial)
      break;
    auto snap = s->core->snapshot(s->view);
    auto p = std::find_if(snap.pools.begin(), snap.pools.end(), [&](const auto& p) { return p.pool == pool; });
    U n = std::min(initial, p->allocatable_bytes) / s->q * s->q;
    if (!n)
      continue;
    s->grow(pool, n);
    initial -= n;
  }
  require(!initial, "preallocation cannot be satisfied");
  return std::make_shared<Arena>(std::move(s), std::move(events));
}
} // namespace vecops::memory::model::details
