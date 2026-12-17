// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#include "details/RuntimeInternal.h"
#include "details/LinuxFreeCapacity.h"
#include <unistd.h>
#include "vecops/memory/Placement.h"

namespace vecops::memory::model::details {
namespace {
void add_cgroup_constraint(BudgetSnapshot& result, std::optional<U> cgroup_remaining) {
  if (cgroup_remaining) {
    BudgetConstraint constraint{"linux.memory-cgroup", {}, *cgroup_remaining};
    for (const auto& group : result.groups) constraint.capacity_groups.push_back(group.capacity_group);
    result.constraints.push_back(std::move(constraint));
  }
}

std::vector<PoolBudget> budgets(const LinuxDiscovery& d, const LinuxRuntimeOptions& o) {
  std::vector<PoolBudget> result;
  for (const auto& g : d.graph.capacity_groups) {
    require(g.capacity_bytes.has_value(), "runtime requires discovered capacity");
    U free = *g.capacity_bytes;
    for (const auto& p : d.graph.pools)
      if (p.capacity_group == g.id) {
        auto it = d.pool_available_bytes.find(p.id);
        require(it != d.pool_available_bytes.end(), "missing discovered free capacity");
        free = std::min(free, it->second);
      }
    U limit = *g.capacity_bytes;
    if (auto it = o.group_hard_limits.find(g.id); it != o.group_hard_limits.end()) {
      require(it->second <= limit, "group hard limit exceeds physical capacity");
      limit = it->second;
    }
    if (const auto it = o.group_min_free_bytes.find(g.id); it != o.group_min_free_bytes.end()) {
      require(it->second <= *g.capacity_bytes, "group free headroom exceeds physical capacity");
      free = free > it->second ? free - it->second : 0;
    }
    PoolBudget b{};
    b.capacity_group = g.id;
    b.hard_limit_bytes = limit;
    b.system_available_bytes = free;
    result.push_back(b);
  }
  for (const auto& [id, n] : o.group_hard_limits) {
    (void)n;
    find(d.graph.capacity_groups, id);
  }
  for (const auto& [id, n] : o.group_min_free_bytes) {
    (void)n;
    find(d.graph.capacity_groups, id);
  }
  return result;
}
} // namespace
Core::Core(LinuxDiscovery d, LinuxRuntimeOptions o)
  : model(d.graph)
  , pages(d.pool_bindings)
  , pool_bindings(std::move(d.pool_bindings))
  , scope(d.scope)
  , options(std::move(o))
  , descriptors(std::move(d.descriptors))
  , ledger(std::make_shared<CapacityLedger>(budgets(d, options), options.shared_limits)) {
  if (options.participant.empty())
    options.participant = "process/" + std::to_string(::getpid());
  canonical_view = std::make_shared<const ResourceView>(take(model.view(scope, 1)));
  if (options.capacity_directory) {
    std::vector<SharedCapacityGroup> groups;
    for (const auto& b : ledger->snapshot().groups)
      groups.push_back({b.capacity_group, *find(model.graph().capacity_groups, b.capacity_group).capacity_bytes,
                        b.hard_limit_bytes,
                        options.group_min_free_bytes.contains(b.capacity_group)
                            ? options.group_min_free_bytes.at(b.capacity_group) : 0});
    authority = take(SharedCapacityAuthority::open(*options.capacity_directory, std::move(groups),
                                                   options.shared_limits, options.participant));
  }
  for (const auto& [queue, agent] : options.cpu_queues) {
    require(!queue.empty() && has(scope.executable_agents, agent), "queue executor not executable");
    const auto& a = find(model.graph().agents, agent);
    require(has(a.capabilities, std::string("host_load_store")), "host queue executor lacks host capability");
  }
  for (const auto& id : options.cpu_copy_methods)
    find(model.graph().methods, id);
  std::set<std::pair<std::string, std::string>> device_methods;
  for (const auto& [queue, binding] : options.transfer_queues) {
    require(!queue.empty() && !options.cpu_queues.contains(queue) && binding.executor,
            "invalid/duplicate device queue");
    require(has(scope.executable_agents, binding.agent) && has(scope.executable_agents, binding.controller),
            "device queue executor/controller not executable");
    require(has(find(model.graph().agents, binding.agent).capabilities, std::string("dma")),
            "device queue executor lacks DMA capability");
    require(has(find(model.graph().agents, binding.controller).capabilities, std::string("host_load_store")),
            "device queue controller lacks host capability");
    require(!binding.methods.empty(), "device queue has no methods");
    for (const auto& method : binding.methods) {
      require(!has(options.cpu_copy_methods, method) && device_methods.emplace(binding.agent, method).second,
              "ambiguous device method binding");
      const auto& m = find(model.graph().methods, method);
      require(std::any_of(m.routes.begin(), m.routes.end(), [&](const auto& r) {
                return r.agent == binding.agent && r.controller == binding.controller;
              }), "device method has no matching agent/controller route");
    }
  }
  require(options.transfer_wait_ms > 0, "invalid device completion window");
}
ResourceView Core::authorize(const ResourceView& v) const {
  return *authorize_shared(v);
}
std::shared_ptr<const ResourceView> Core::authorize_shared(const ResourceView& v) const {
  require(v.epoch == 1, "stale runtime resource view");
  for (const auto& a : v.executable_agents)
    require(has(scope.executable_agents, a), "view grants an unavailable agent");
  for (const auto& p : v.allocatable_pools)
    require(has(scope.allocatable_pools, p), "view grants unavailable allocation memory");
  for (const auto& p : v.accessible_pools)
    require(has(scope.accessible_pools, p), "view grants unavailable accessible memory");
  for (const auto& [agent, n] : v.execution_slots) {
    auto it = scope.execution_slots.find(agent);
    require(it != scope.execution_slots.end() && n <= it->second, "view overgrants executor slots");
  }
  // Compare grants only. Caller-provided graph values are never authoritative.
  // The launch scope and model are immutable for this runtime epoch.
  if (v.executable_agents == canonical_view->executable_agents &&
      v.allocatable_pools == canonical_view->allocatable_pools &&
      v.accessible_pools == canonical_view->accessible_pools &&
      v.execution_slots == canonical_view->execution_slots)
    return canonical_view;
  Scope narrowed{v.executable_agents, v.allocatable_pools, v.accessible_pools, v.execution_slots, {}};
  for (const auto& pool : narrowed.allocatable_pools)
    if (auto it = scope.allocation_tiers.find(pool); it != scope.allocation_tiers.end())
      narrowed.allocation_tiers.emplace(*it);
  for (const auto& pool : scope.borrow_pools)
    if (has(narrowed.allocatable_pools, pool))
      narrowed.borrow_pools.push_back(pool);
  return std::make_shared<const ResourceView>(take(model.view(narrowed, 1)));
}
U Core::reclaim_idle(const std::string& pool, U bytes) {
  std::lock_guard lock(admission);
  if (!bytes || !pool_idle[pool])
    return 0;
  U reclaimed = 0;
  for (auto it = arena_caches.begin(); reclaimed < bytes && it != arena_caches.end();) {
    if (auto cache = it->lock()) {
      reclaimed = add(reclaimed, dynamic_cast<ArenaCache&>(*cache).reclaim(pool, bytes - reclaimed));
      ++it;
    } else {
      it = arena_caches.erase(it);
    }
  }
  return reclaimed;
}
std::map<std::string, U> Core::committed_by_pool() const {
  std::map<std::string, U> committed;
  for (const auto& [identity, weak] : observed)
    if (auto b = weak.lock()) {
      for (const auto& s : records.at(identity).placement)
        committed[s.pool] = add(committed[s.pool], s.size_bytes);
    }
  return committed;
}
std::unique_ptr<PoolQuota> Core::reserve_pools(const std::vector<BackingRequest>& requests) {
  std::lock_guard lock(admission);
  std::map<std::string, U> asked;
  for (const auto& r : requests)
    if (r.owner == options.participant)
      asked[r.pool] = add(asked[r.pool], r.bytes);
  auto committed = committed_by_pool();
  for (const auto& [pool, n] : asked) {
    const auto& p = find(model.graph().pools, pool);
    require(p.capacity_bytes.has_value(), "unknown pool capacity");
    U used = add(committed[pool], pool_pending[pool]);
    if (used > *p.capacity_bytes || n > *p.capacity_bytes - used) {
      const U total = add(used, n);
      used -= reclaim_idle(pool, total - *p.capacity_bytes);
      if (used > *p.capacity_bytes || n > *p.capacity_bytes - used)
        throw Failure{Error{"capacity_exhausted", "pool capacity exhausted"}};
    }
  }
  auto q = std::make_unique<PoolQuota>();
  q->core = shared_from_this();
  q->remaining = asked;
  for (const auto& [pool, n] : asked)
    pool_pending[pool] += n;
  return q;
}
PoolQuota::~PoolQuota() {
  if (!core)
    return;
  std::lock_guard lock(core->admission);
  for (const auto& [pool, n] : remaining)
    core->pool_pending[pool] -= n;
}
void PoolQuota::consume(const BackingRequest& r) {
  auto it = remaining.find(r.pool);
  require(it != remaining.end() && it->second >= r.bytes, "backing exceeds pool grant");
  core->pool_pending[r.pool] -= r.bytes;
  it->second -= r.bytes;
}
std::shared_ptr<SharedBacking> Core::materialize(const BackingRequest& request, RootGrant& grant, PoolQuota& quota,
                                                 CapacityState initial, std::shared_ptr<ChargeSlot>* charge,
                                                 std::shared_ptr<void> lifetime) {
  std::lock_guard lock(admission);
  for (auto it = observed.begin(); it != observed.end();)
    if (it->second.expired()) {
      records.erase(it->first);
      it = observed.erase(it);
    } else
      ++it;
  require(request.owner == options.participant, "cannot materialize another participant's backing");
  const auto& p = find(model.graph().pools, request.pool);
  if (grant.batches.empty() && !grant.physical_page && options.group_min_free_bytes.contains(p.capacity_group) &&
      request.bytes > available_after_headroom(p.capacity_group,
          physical_free(false, 0, p.capacity_group).at(p.capacity_group)))
    throw Failure{Error{"capacity_exhausted", "physical free capacity exceeded"}};
  auto owner = std::make_shared<ChargeSlot>();
  owner->lifetime = std::move(lifetime);
  if (auto batch = grant.batches.find(p.capacity_group); batch != grant.batches.end())
    owner->shared_charge = take(batch->second->claim(request.bytes));
  auto b = take(pages.allocate(request, owner, grant.physical_page ? std::optional<U>(grant.physical_page) : std::nullopt,
                               owner->shared_charge ? owner->shared_charge->witness_fd() : -1));
  if (owner->shared_charge) {
    owner->shared_charge->materialized();
    const auto& batch = grant.batches.at(p.capacity_group);
    const auto retained = capacity_batches.find({p.capacity_group, grant.physical_page});
    if (retained != capacity_batches.end() && retained->second == batch && !batch->available())
      capacity_batches.erase(retained);
  }
  owner->charge = take(grant.local->commit(p.capacity_group, request.bytes, initial));
  auto location = take(b->physical_location());
  auto identity = std::move(location.identity);
  // Different charged roots may occupy disjoint ranges of one private inode.
  // Keep the inode identity for alias analysis and use its offset for accounting.
  if (request.mode == BackingMode::private_memory)
    identity += "@" + std::to_string(location.offset_bytes) +
                "#" + std::to_string(b->info().generation);
  observed[identity] = b;
  records[identity] = {identity, options.participant, p.capacity_group, request.bytes, b->info().segments, true};
  quota.consume(request);
  owner->identity = identity;
  if (charge)
    *charge = std::move(owner);
  return b;
}
bool Core::has_physical_capacity() const {
  return std::any_of(pool_bindings.begin(), pool_bindings.end(),
                     [](const auto& binding) { return !binding.numa_nodes.empty(); });
}
std::map<std::string, U> Core::physical_free(bool require_bindings, U physical_page) const {
  return physical_free(require_bindings, physical_page, {});
}
std::map<std::string, U> Core::physical_free(bool require_bindings, U physical_page,
                                           std::string_view group_filter) const {
  // Synthetic discovery fixtures deliberately have no OS binding. Their free
  // sample comes from the local ledger; certified live pools always query Linux.
  std::map<std::string, U> free;
  if (!has_physical_capacity() && !require_bindings) {
    for (const auto& group : ledger->snapshot().groups) {
      if (!group_filter.empty() && group.capacity_group != group_filter)
        continue;
      const U net = add(group.system_available_bytes, group.unbacked_reserved_bytes);
      const auto floor = options.group_min_free_bytes.find(group.capacity_group);
      free[group.capacity_group] = floor == options.group_min_free_bytes.end() ? net : add(net, floor->second);
    }
    return free;
  }
  std::set<unsigned> nodes;
  for (const auto& binding : pool_bindings) {
    if (!group_filter.empty() && find(model.graph().pools, binding.pool).capacity_group != group_filter)
      continue;
    nodes.insert(binding.numa_nodes.begin(), binding.numa_nodes.end());
  }
  std::map<unsigned, U> physical;
  if (physical_page) {
    for (auto node : nodes)
      physical.emplace(node, LinuxPageStore::huge_page_free(node, physical_page));
  } else {
    physical = take(probe_linux_free_capacity(nodes));
  }
  for (const auto& group : model.graph().capacity_groups) {
    if (!group_filter.empty() && group.id != group_filter)
      continue;
    require(group.capacity_bytes.has_value(), "unknown physical capacity");
    U available = *group.capacity_bytes;
    for (const auto& pool : model.graph().pools)
      if (pool.capacity_group == group.id) {
        auto binding = std::find_if(pool_bindings.begin(), pool_bindings.end(),
                                    [&](const auto& b) { return b.pool == pool.id; });
        require(binding != pool_bindings.end() && !binding->numa_nodes.empty(),
                "pool has no certified Linux free-capacity source");
        U pool_free = 0;
        std::set<unsigned> seen;
        for (auto node : binding->numa_nodes) {
          require(seen.insert(node).second, "duplicate pool NUMA binding");
          pool_free = add(pool_free, physical.at(node));
        }
        available = std::min(available, pool_free);
      }
    free.emplace(group.id, available);
  }
  return free;
}
U Core::available_after_headroom(const std::string& group, U free) const {
  const auto floor = options.group_min_free_bytes.find(group);
  return floor == options.group_min_free_bytes.end() ? free : (free > floor->second ? free - floor->second : 0);
}
std::unique_ptr<RootGrant> Core::reserve_capacity(const std::map<std::string, U>& bytes,
                                                 std::optional<ExactPlan> plan, U physical_page, bool allow_credit_growth,
                                                 SharedPhysicalShortfall* shortfall) {
  std::lock_guard lock(admission);
  auto result = protect([&] { return reserve_capacity_once(bytes, plan, physical_page, allow_credit_growth, shortfall); });
  if (result)
    return std::move(result).value();
  const auto& error = std::get<Error>(result.state);
  if (!placement_capacity_rejected(error))
    throw Failure{error};

  if (physical_page)
    throw Failure{error}; // Cached ordinary pages cannot satisfy a HugeTLB request.
  U reclaimed = 0;
  for (const auto& pool : model.graph().pools)
    if (auto demand = bytes.find(pool.capacity_group); demand != bytes.end())
      reclaimed = add(reclaimed, reclaim_idle(pool.id, demand->second));
  if (!reclaimed)
    throw Failure{error};
  if (plan && plan->shared_epoch)
    throw Failure{Error{"invalid_argument", "stale budget snapshot"}};
  return reserve_capacity_once(bytes, plan, physical_page, allow_credit_growth, shortfall);
}
std::unique_ptr<RootGrant> Core::reserve_capacity_once(const std::map<std::string, U>& bytes,
                                                      std::optional<ExactPlan> plan, U physical_page,
                                                      bool allow_credit_growth, SharedPhysicalShortfall* shortfall) {
  std::lock_guard lock(admission);
  if (shortfall)
    *shortfall = {};
  const bool batched = authority && !plan && (bytes.size() == 1 || physical_page ||
      std::ranges::all_of(bytes, [&](const auto& entry) {
        const auto credit = capacity_batches.find({entry.first, physical_page});
        return credit != capacity_batches.end() && credit->second &&
               credit->second->available() >= entry.second;
      }));
  if (authority && !batched) {
    return reserve_planned([&](const auto&, const auto&) -> Result<SharedCapacityAuthority::Amounts> {
      return {bytes};
    }, plan ? plan->shared_epoch : std::nullopt, shortfall);
  }
  auto grant = std::make_unique<RootGrant>();
  grant->physical_page = physical_page;
  if (batched) {
    grant->local = take(ledger->reserve_authorized(bytes));
    for (const auto& [group, needed] : bytes) {
      auto& batch = capacity_batches[{group, physical_page}];
      if (!batch || batch->available() < needed) {
        batch.reset(); // Return credit that was never assigned to a root.
        const U capacity = *find(model.graph().capacity_groups, group).capacity_bytes;
        const U preferred = physical_page || !allow_credit_growth ? needed :
          std::max(needed, std::min<U>(capacity / 32, 256ULL << 20));
        batch = take(authority->reserve_batch(group, needed, preferred, [&] {
          // Admission already holds the host-wide transaction lock. A batch
          // uses one capacity group, including each physical pool in it.
          return protect([&] { return physical_free(false, physical_page, group); });
        }, physical_page, shortfall));
      }
      grant->batches.emplace(group, batch);
    }
    return grant;
  }
  std::map<std::string, U> free;
  if (has_physical_capacity()) {
    free = physical_free(false, physical_page);
  }
  if (physical_page) {
    for (const auto& [group, demand] : bytes)
      if (demand > free.at(group))
        throw Failure{Error{"capacity_exhausted", "physical HugeTLB capacity exceeded"}};
  }
  if (!physical_page && cgroup.observed()) {
    U pending = 0, demand = 0;
    for (const auto& group : ledger->snapshot().groups)
      pending = add(pending, group.unbacked_reserved_bytes);
    if (auto remaining = cgroup.remaining({{static_cast<U>(::getpid()), pending}})) {
      for (const auto& [group, amount] : bytes) demand = add(demand, amount);
      if (demand > *remaining) throw Failure{Error{"capacity_exhausted", "Linux cgroup memory hard limit exhausted"}};
    }
  }
  if (physical_page) {
    grant->local = take(ledger->reserve_authorized(bytes));
  } else if (free.empty()) {
    grant->local = take(ledger->reserve_current(bytes));
  } else {
    for (auto& [group, available] : free)
      available = available_after_headroom(group, available);
    grant->local = take(ledger->reserve_current(bytes, free));
  }
  return grant;
}
std::unique_ptr<RootGrant> Core::reserve_planned(const SharedCapacityAuthority::Placement& place,
                                                 std::optional<U> epoch, SharedPhysicalShortfall* shortfall) {
  std::lock_guard lock(admission);
  auto grant = std::make_unique<RootGrant>();
  std::vector<SharedCapacityBatch*> releasable;
  for (const auto& [key, batch] : capacity_batches)
    if (key.second == 0 && batch && batch->available())
      releasable.push_back(batch.get());
  auto exact = authority->reserve_planned_batches([&](const auto& shared, const auto& free) {
    return protect([&] {
      auto demand = take(place(shared, free));
      if (!demand.empty())
        grant->local = take(ledger->reserve_authorized(demand));
      return demand;
    });
  }, epoch, [&] {
    return protect([&] { return physical_free(); });
  }, releasable, shortfall);
  // A closed batch may still own live backing. Remove its cached handle
  // after the authority exits its transaction to avoid a nested refund.
  std::erase_if(capacity_batches, [](const auto& item) {
    return item.first.second == 0 && (!item.second || !item.second->available());
  });
  grant->batches = take(std::move(exact));
  return grant;
}

BudgetSnapshot Core::snapshot(const ResourceView& input) const {
  std::lock_guard lock(admission);
  const auto v = authorize(input);
  if (authority) {
    const auto shared = take(authority->snapshot());
    return shared_snapshot(v, shared, physical_free());
  }
  auto result = ledger->snapshot();
  std::optional<U> cgroup_remaining;
  if (has_physical_capacity()) {
    const auto free = physical_free();
    for (auto& group : result.groups) {
      const U sample = available_after_headroom(group.capacity_group, free.at(group.capacity_group));
      group.system_available_bytes = sample > group.unbacked_reserved_bytes ? sample - group.unbacked_reserved_bytes : 0;
    }
  }
  if (cgroup.observed()) {
    U pending = 0;
    for (const auto& group : result.groups) pending = add(pending, group.unbacked_reserved_bytes);
    cgroup_remaining = cgroup.remaining({{static_cast<U>(::getpid()), pending}});
  }
  add_cgroup_constraint(result, cgroup_remaining);
  project_pool_budgets(v, result);
  return result;
}
BudgetSnapshot Core::shared_snapshot(const ResourceView& v, const SharedCapacitySnapshot& shared,
                                    const SharedCapacityAuthority::Amounts& free) const {
  auto result = ledger->snapshot();
  const auto cgroup_remaining = shared.cgroup_remaining_bytes;
  std::map<std::string, U> reusable_credit;
  for (auto& group : result.groups) {
    const auto& global = find(shared.groups, group.capacity_group);
    const U sample = available_after_headroom(group.capacity_group, free.at(group.capacity_group));
    auto pending_page = global.pending_pages.find(0);
    const U ordinary_pending = pending_page == global.pending_pages.end() ? 0 : pending_page->second;
    const auto batch = capacity_batches.find({group.capacity_group, 0});
    const U own = batch == capacity_batches.end() || !batch->second ? 0 :
      std::min(ordinary_pending, batch->second->available());
    if (own)
      reusable_credit.emplace(group.capacity_group, own);
    group.shared_remaining_bytes = add(global.hard_remaining_bytes, own);
    const U other_pending = ordinary_pending - own;
    group.system_available_bytes = sample > other_pending ? sample - other_pending : 0;
  }
  for (auto& c : result.constraints) {
    U remaining = find(shared.constraints, c.id).remaining_bytes;
    for (const auto& group : c.capacity_groups)
      if (auto credit = reusable_credit.find(group); credit != reusable_credit.end())
        remaining = add(remaining, credit->second);
    c.remaining_bytes = std::min(c.remaining_bytes, remaining);
  }
  const auto signature = std::pair{result.epoch, shared.epoch};
  if (signature != budget_signature) {
    require(budget_epoch != std::numeric_limits<U>::max(), "budget epoch exhausted");
    ++budget_epoch;
    budget_signature = signature;
  }
  result.epoch = budget_epoch;
  snapshot_shared_epoch = shared.epoch;
  add_cgroup_constraint(result, cgroup_remaining);
  project_pool_budgets(v, result);
  return result;
}
U Core::capacity_hint(const ResourceView& input, std::span<const std::string> pools) const {
  std::lock_guard lock(admission);
  const auto v = authorize_shared(input);
  auto budget = ledger->snapshot();
  project_pool_budgets(*v, budget);
  std::map<std::string,U> groups;
  for (const auto& pool : budget.pools)
    if (std::ranges::find(pools,pool.pool)!=pools.end())
      groups[pool.capacity_group]=std::max(groups[pool.capacity_group],pool.allocatable_bytes);
  U total=0;
  for (const auto& [group,bytes] : groups) total=add(total,bytes);
  return total;
}
void Core::project_pool_budgets(const ResourceView& v, BudgetSnapshot& result) const {
  const auto committed = committed_by_pool();
  std::set<std::string> visible;
  for (const auto& p : v.graph.pools)
    visible.insert(p.capacity_group);
  result.groups.erase(std::remove_if(result.groups.begin(), result.groups.end(),
                                     [&](const auto& b) { return !visible.contains(b.capacity_group); }),
                      result.groups.end());
  for (const auto& p : v.graph.pools) {
    const auto& g = *std::find_if(result.groups.begin(), result.groups.end(),
                                  [&](const auto& b) { return b.capacity_group == p.capacity_group; });
    U available = has(v.allocatable_pools, p.id) ? take(budget_available(g)) : 0;
    const auto used_backing = committed.find(p.id);
    const U backed = used_backing == committed.end() ? 0 : used_backing->second;
    const auto pending = pool_pending.contains(p.id) ? pool_pending.at(p.id) : 0;
    const auto idle = pool_idle.contains(p.id) ? pool_idle.at(p.id) : 0;
    if (p.capacity_bytes) {
      const U used = add(backed, pending);
      const U remaining = used >= *p.capacity_bytes ? 0 : *p.capacity_bytes - used;
      available = std::min(available, add(remaining, idle));
    }
    PoolAvailability a{p.id, p.capacity_group, available, g.largest_cached_block_bytes, {}};
    for (const auto& c : result.constraints)
      if (has(c.capacity_groups, p.capacity_group)) {
        a.shared_constraints.push_back(c.id);
        a.allocatable_bytes = std::min(a.allocatable_bytes, add(g.idle_available_bytes, c.remaining_bytes));
      }
    result.pools.push_back(std::move(a));
  }
}
} // namespace vecops::memory::model::details
