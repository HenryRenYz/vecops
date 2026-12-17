// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once
#include "vecops/memory/LinuxRuntime.h"
#include "LinuxCgroupBudget.h"
#include "vecops/memory/HostEvents.h"
#include "vecops/memory/ResourceModel.h"
#include "vecops/memory/details/CapacityLedger.h"
#include "vecops/memory/details/SharedCapacityAuthority.h"
#include <algorithm>
#include <atomic>
#include <functional>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <set>

namespace vecops::memory::model::details {
using U = std::uint64_t;
struct Failure : std::runtime_error {
  Error error;
  explicit Failure(Error e) : std::runtime_error(e.code + ": " + e.message), error(std::move(e)) {}
};
inline void require(bool yes, const char* message) {
  if (!yes)
    throw Failure{Error{"invalid_argument", message}};
}
inline U add(U a, U b) {
  require(b <= std::numeric_limits<U>::max() - a, "byte range overflow");
  return a + b;
}
inline bool power2(U q) {
  return q && !(q & (q - 1));
}
template <class T>
T take(Result<T> r) {
  if (!r)
    throw Failure{std::get<Error>(r.state)};
  return std::move(r).value();
}
inline void take(Result<void> r) {
  if (!r)
    throw Failure{*r.error};
}
template <class F>
auto protect(F&& fn) -> Result<decltype(fn())> {
  using T = decltype(fn());
  try {
    if constexpr (std::is_void_v<T>) {
      fn();
      return {};
    } else
      return {fn()};
  } catch (const Failure& e) {
    return {e.error};
  } catch (const std::invalid_argument& e) {
    return {Error{"invalid_argument", e.what()}};
  } catch (const std::overflow_error& e) {
    return {Error{"overflow", e.what()}};
  } catch (const std::system_error& e) {
    return {Error{"os_error", e.what()}};
  } catch (const std::bad_alloc&) {
    return {Error{"out_of_memory", "memory allocation failed"}};
  }
}
template <class T>
bool has(const std::vector<T>& v, const T& x) {
  return std::find(v.begin(), v.end(), x) != v.end();
}
template <class T>
const T& find(const std::vector<T>& v, const std::string& id) {
  auto i = std::find_if(v.begin(), v.end(), [&](const auto& x) { return x.id == id; });
  require(i != v.end(), "unknown object");
  return *i;
}
inline U quantum(const MemoryPool& p) {
  U q = p.granularity_bytes.value_or(1);
  for (auto n : p.page_sizes_bytes)
    q = std::max(q, n);
  require(power2(q), "invalid pool page quantum");
  return q;
}
inline bool stopped(const EventStatus& s) {
  return s.state != EventState::pending && s.accesses_stopped;
}
inline void wait_stopped(EventService& events, const CompletionToken& token) {
  for (;;) {
    if (stopped(take(events.wait(token))))
      return;
    std::this_thread::yield();
  }
}
// The arena proves the interval has no allocation ticket before detaching its
// mapping and discarding the backing. Kernel support lives in LinuxPageStore.
Result<void> discard_idle_file_mapping(MappedRange&, U offset, U bytes);
void quarantine_transfer(std::shared_ptr<HostEventService>, CompletionToken,
                           std::shared_ptr<LinuxTransferOperation>);
struct ChargeSlot {
  std::shared_ptr<void> lifetime;
  std::shared_ptr<CapacityCharge> charge;
  std::shared_ptr<SharedCapacityCharge> shared_charge;
  std::string identity;
};
struct RootGrant {
  std::unique_ptr<CapacityGrant> local;
  std::map<std::string, std::shared_ptr<SharedCapacityBatch>> batches;
  U physical_page = 0;
};
struct PoolQuota;
void configure_numa_allocation(LinuxDiscovery&,const LinuxRuntimeOptions&);
struct Core : std::enable_shared_from_this<Core> {
  ResourceModel model;
  LinuxPageStore pages;
  std::vector<LinuxPoolBinding> pool_bindings;
  const Scope scope;
  // Immutable, trusted projection; public view values never alias this graph.
  std::shared_ptr<const ResourceView> canonical_view;
  LinuxRuntimeOptions options;
  std::vector<BackendDescriptor> descriptors;
  std::shared_ptr<CapacityLedger> ledger;
  std::shared_ptr<SharedCapacityAuthority> authority;
  LinuxCgroupBudget cgroup;
  std::map<std::pair<std::string, U>, std::shared_ptr<SharedCapacityBatch>> capacity_batches;
  mutable std::pair<U, U> budget_signature{0, 0};
  mutable U budget_epoch = 0;
  mutable U snapshot_shared_epoch = 0;
  mutable std::recursive_mutex admission;
  std::atomic<U> next{1};
  std::map<std::string, U> pool_pending;
  std::map<std::string, U> pool_idle;
  std::vector<std::weak_ptr<MemoryArena>> arena_caches;
  std::map<std::string, std::weak_ptr<SharedBacking>> observed;
  std::map<std::string, PhysicalAllocationRecord> records;
  Core(LinuxDiscovery, LinuxRuntimeOptions);
  U serial() {
    const auto n = next.fetch_add(1);
    require(n && n != std::numeric_limits<U>::max(), "runtime generation exhausted");
    return n;
  }
  std::string id(const std::string& prefix) {
    return options.participant + "/" + prefix + "/" + std::to_string(serial());
  }
  ResourceView authorize(const ResourceView&) const;
  std::shared_ptr<const ResourceView> authorize_shared(const ResourceView&) const;
  std::shared_ptr<SharedBacking> materialize(const BackingRequest&, RootGrant&, PoolQuota&, CapacityState,
                                             std::shared_ptr<ChargeSlot>* charge = nullptr,
                                             std::shared_ptr<void> lifetime = {});
  U reclaim_idle(const std::string& pool, U bytes);
  std::unique_ptr<PoolQuota> reserve_pools(const std::vector<BackingRequest>&);
  struct ExactPlan {
    std::optional<U> shared_epoch;
  };
  std::unique_ptr<RootGrant> reserve_capacity(const std::map<std::string, U>&,
                                              std::optional<ExactPlan> plan = std::nullopt,
                                              U physical_page = 0, bool allow_credit_growth = true,
                                              SharedPhysicalShortfall* shortfall = nullptr);
  std::unique_ptr<RootGrant> reserve_capacity_once(const std::map<std::string, U>&,
                                                   std::optional<ExactPlan> plan, U physical_page,
                                                   bool allow_credit_growth, SharedPhysicalShortfall* shortfall);
  bool has_physical_capacity() const;
  std::map<std::string, U> physical_free(bool require_bindings = false, U physical_page = 0) const;
  std::map<std::string, U> physical_free(bool require_bindings, U physical_page,
                                        std::string_view group_filter) const;
  U available_after_headroom(const std::string& group, U free) const;
  std::map<std::string, U> committed_by_pool() const;
  void project_pool_budgets(const ResourceView&, BudgetSnapshot&) const;
  U capacity_hint(const ResourceView&, std::span<const std::string>) const;
  BudgetSnapshot snapshot(const ResourceView&) const;
  BudgetSnapshot shared_snapshot(const ResourceView&, const SharedCapacitySnapshot&,
                                 const SharedCapacityAuthority::Amounts&) const;
  std::unique_ptr<RootGrant> reserve_planned(const SharedCapacityAuthority::Placement&,
                                             std::optional<U> epoch = {}, SharedPhysicalShortfall* = nullptr);
};
struct PoolQuota {
  std::shared_ptr<Core> core;
  std::map<std::string, U> remaining;
  ~PoolQuota();
  void consume(const BackingRequest&);
};
struct ArenaBudget {
  std::unique_ptr<RootGrant> grant;
  std::unique_ptr<PoolQuota> quota;
  U redeemed = 0;
  // An empty recipe scopes reuse without changing the arena's allocation tiers.
  std::optional<unsigned> allocation_tier;
  // Smallest failed growth in this exact home-tier prefix during this window.
  std::map<std::vector<std::string>, U> pressure;
};
struct AllocationStorage {
  std::shared_ptr<SharedBacking> backing;
  std::unique_ptr<VirtualReservation> reservation;
  std::unique_ptr<MappedRange> mapping;
  std::vector<std::shared_ptr<SharedBacking>> split_backings;
  std::vector<std::unique_ptr<MappedRange>> split_mappings; // destroyed before the reservation
};
struct AllocationAccess {
  static Allocation make(AllocationInfo, std::shared_ptr<AllocationStorage>, std::shared_ptr<HostEventService>,
                         const void* arena = nullptr);
  static const void* arena(const Allocation&);
  static std::shared_ptr<AllocationStorage> storage(const Allocation&);
  static void record(Allocation&, CompletionToken);
};
struct CachedBacking {
  std::shared_ptr<SharedBacking> backing;
  AllocationInfo info;
  std::function<void()> activate;
  std::function<std::unique_ptr<MappedRange>(U)> mapping;
};
struct Lease final : PlanLease {
  std::shared_ptr<Core> issuer;
  std::string canonical;
  bool consumed = false;
  std::unique_ptr<RootGrant> grant;
  std::unique_ptr<PoolQuota> quota;
  std::map<std::string, CachedBacking> cached;
  std::map<std::string, std::string> cache_owners;
};
struct CachedBlock {
  std::string pool;
  U bytes, page_bytes;
  BackingMode mode;
};
class ArenaCache {
public:
  virtual ~ArenaCache() = default;
  virtual Core* core() const = 0;
  virtual std::map<std::string, U> idle_by_group() const = 0;
  virtual U largest(const std::string& pool) const = 0;
  virtual U reclaim(const std::string& pool, U bytes) = 0;
  virtual std::vector<CachedBlock> blocks() const = 0;
  virtual std::optional<CachedBacking> claim(const BackingRequest&) = 0;
  virtual MemoryRecipe reserve_budget(U, const std::vector<std::string>&, Lease&) = 0;
  virtual bool budget_active() const = 0;
  virtual void activate_budget(std::unique_ptr<ArenaBudget>) = 0;
};
std::shared_ptr<MemoryArena> make_arena(std::shared_ptr<Core>, std::shared_ptr<HostEventService>, const ResourceView&,
                                        const ArenaOptions&);
} // namespace vecops::memory::model::details
