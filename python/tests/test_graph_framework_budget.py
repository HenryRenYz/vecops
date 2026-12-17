# SPDX-FileCopyrightText: 2026 HenryRenYz and af3-torchneo contributors
# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Capacity admission and window rollback in the prepared graph runtime."""

import pytest

from graph_test_utils import memory_value as value
from vecops.memory import Runtime, native

MiB = 1 << 20
POOLS = ('bank-a', 'bank-b', 'bank-c')


def make_runtime(*, tiers=None, borrow=()):
  agent = 'test-executor'
  graph = value('ResourceGraph',
      agents=[value('Agent', id=agent, capabilities=['host_load_store'], address_space='host')],
      pools=[value('MemoryPool', id=pool, capacity_bytes=4*MiB, address_space='host',
                   page_sizes_bytes=[4096], granularity_bytes=4096, capacity_group=pool) for pool in POOLS],
      capacity_groups=[value('CapacityGroup', id=pool, capacity_bytes=4*MiB) for pool in POOLS],
      access=[value('AccessConnection', id=pool, rule='direct', agent=agent, pool=pool,
                    access=[native.AccessMode.read, native.AccessMode.write],
                    mapping=native.MappingMode.direct) for pool in POOLS])
  scope = value('Scope', executable_agents=[agent], allocatable_pools=POOLS, accessible_pools=POOLS,
                execution_slots={agent: 1}, allocation_tiers=tiers or {}, borrow_pools=borrow)
  discovery = value('LinuxDiscovery', graph=graph, scope=scope,
                    pool_bindings=[value('LinuxPoolBinding', pool=pool, numa_nodes=[]) for pool in POOLS],
                    pool_available_bytes=dict.fromkeys(POOLS, 4*MiB))
  return Runtime(native.make_linux_runtime(discovery, value('LinuxRuntimeOptions', participant='budget')))


@pytest.fixture
def setup():
  return make_runtime()


def pending(runtime):
  return {group.capacity_group: group.unbacked_reserved_bytes for group in runtime.snapshot().groups}


def assert_refunded(runtime):
  assert all(group.unbacked_reserved_bytes == group.committed_bytes == 0
             for group in runtime.snapshot().groups)


def test_runtime_contract_does_not_consult_live_capacity(setup, monkeypatch):
  limits = sorted((g.capacity_group, g.hard_limit_bytes) for g in setup.snapshot().groups)
  monkeypatch.setattr(setup, 'snapshot', lambda *_: pytest.fail('contract sampled live capacity'))
  assert setup.contract()['limits'] == limits


def test_framework_receipt_keeps_hidden_cpp_storage_alive_until_owner_releases():
  import copy
  import gc
  import pickle

  import torch
  from vecops.graph.metadata_regions import _FrameworkStorageReceipt
  from vecops.graph.torch import metadata_mode

  with metadata_mode():
    tensor = torch.empty(17)
    receipt = _FrameworkStorageReceipt(tensor.untyped_storage(), tensor, lambda _: None)
    # ScriptList owns an IValue/Tensor outside the observer's Python alias table.
    native_alias = torch._C.ScriptList([tensor.detach()])
    del tensor
    gc.collect()
    assert all(witness.expired() for witness in receipt.aliases)
    assert not receipt.expired()
    assert copy.copy(receipt) is copy.deepcopy(receipt) is receipt
    with pytest.raises(TypeError, match='cannot be serialized'):
      pickle.dumps(receipt)
    del native_alias
    gc.collect()
    assert receipt.expired()


@pytest.mark.parametrize('automatic', (True, False))
def test_managed_storage_uses_the_allocation_grant_without_expanding_mbind(monkeypatch, automatic):
  from types import SimpleNamespace
  from vecops.memory import placement, torch as torch_storage

  first, second, excluded = POOLS
  runtime = make_runtime(tiers={first: 0, second: 1, excluded: 2})
  view = runtime.view()
  view.allocatable_pools = [first, second]
  monkeypatch.setattr(runtime, 'view', lambda: view)
  monkeypatch.setattr(runtime, 'describe_bindings', lambda: [
      SimpleNamespace(backend='linux_numa', object=pool, labels={'os_numa': str(node)})
      for node, pool in enumerate(POOLS)])
  monkeypatch.setattr(placement, '_linux_allocation_policy', lambda: (2, (0,), (0, 1)))
  installed = []
  monkeypatch.setattr(torch_storage, 'install_cpu_allocator',
                      lambda runtime, **kwargs: installed.append(kwargs))

  with placement.framework_budget_scope(runtime, first, automatic=automatic):
    assert placement.framework_budget_pools(runtime, first) == (first,)
    torch_storage.install_framework_cpu_allocator(runtime)
  assert installed == [dict(preferred_pool=first,
                            allowed_pools=(first, second) if automatic else (first,))]


def test_current_window_reuses_capacity_vacated_by_peer_with_live_output(setup):
  from vecops import memory
  from vecops.graph.prepared import _PhasedFrameworkArenaBudget

  runtime = setup
  native = runtime.native
  view = native.view(native.current_scope())
  pool = POOLS[1]
  first_arena = runtime.create_arena(pool, grow_by_bytes=0, retain_idle_bytes=0, remappable=False)
  second_arena = runtime.create_arena(pool, grow_by_bytes=0, retain_idle_bytes=0, remappable=False)
  first_history, second_history = [], []
  first = _PhasedFrameworkArenaBudget(native, view, first_arena, (pool,),
      [dict(phase='shared', new_allocation_bytes=3 * MiB)], first_history)
  second = _PhasedFrameworkArenaBudget(native, view, second_arena, (pool,),
      [dict(phase='shared', new_allocation_bytes=MiB),
       dict(phase='tail', new_allocation_bytes=3 * MiB)], second_history)

  first.start()
  second.start()
  first.advance('shared')
  second.advance('shared')
  assert pending(runtime)[pool] == 4 * MiB
  carried = memory.Pool(first_arena).allocate(MiB, preferred_pool=pool)
  first.advance(None)
  second.advance(None)
  assert pending(runtime)[pool] == 0
  assert sum(g.committed_bytes for g in runtime.snapshot().groups) == MiB
  second.advance('tail')
  assert pending(runtime)[pool] == 3 * MiB
  second.finish()
  assert first_history[0]['redeemed_bytes'] == MiB
  assert second_history[-1]['redeemed_bytes'] == 0
  del carried
  assert_refunded(runtime)


def test_whole_admission_refunds_before_switching_to_windows(setup):
  from vecops.graph.prepared import _admit_framework_budget
  from vecops.planner import reserve_budget_latest

  native = setup.native
  view = native.view(native.current_scope())
  pool = POOLS[1]
  votes = []

  def reserve():
    return reserve_budget_latest(native, view, MiB, (pool,))

  def consensus(ready):
    votes.append((ready, pending(setup)[pool]))
    return len(votes) > 1

  assert _admit_framework_budget(reserve, fallback_available=True, consensus=consensus) is None
  assert votes == [(True, MiB), (True, 0)]
  assert_refunded(setup)


def test_whole_admission_only_recovers_from_capacity_rejection():
  from vecops.graph.prepared import _admit_framework_budget

  def reserve(error):
    raise error

  error = MemoryError('no headroom')
  assert _admit_framework_budget(lambda: reserve(error),
      fallback_available=True, consensus=None) is None
  with pytest.raises(MemoryError, match='no headroom'):
    _admit_framework_budget(lambda: reserve(error), fallback_available=False, consensus=None)
  with pytest.raises(RuntimeError, match='permission denied'):
    _admit_framework_budget(lambda: reserve(RuntimeError('permission denied')),
        fallback_available=True, consensus=None)


def test_whole_budget_can_use_windows_on_a_later_invocation(setup):
  from vecops.graph.prepared import _FrameworkArenaBudget
  from vecops.planner import reserve_budget_latest

  native = setup.native
  view = native.view(native.current_scope())
  pool = POOLS[1]
  arena = setup.create_arena(pool, grow_by_bytes=0, retain_idle_bytes=0, remappable=False)
  lease, recipe = reserve_budget_latest(native, view, 3 * MiB, (pool,), arena=arena)
  whole = _FrameworkArenaBudget(native, view, arena, (pool,), 3 * MiB, recipe, lease)
  del lease
  assert whole.activate() == (True, arena)
  assert arena.finish_budget() == 0
  competitor, _ = reserve_budget_latest(native, view, 2 * MiB, (pool,))
  assert whole.activate() == (False, None)
  assert pending(setup)[pool] == 2 * MiB
  del competitor
  assert whole.activate() == (True, arena)
  arena.finish_budget()
  assert_refunded(setup)


def test_windows_refund_whole_budget_before_using_borrow_authorization():
  from vecops import memory
  from vecops.graph.prepared import (
      _PhasedFrameworkArenaBudget, _admit_framework_budget, _reserve_framework_budget,
  )

  local, outside, _ = POOLS
  runtime = make_runtime(tiers={local: 0, outside: 1, POOLS[2]: 1}, borrow=(outside, POOLS[2]))
  native, view = runtime.native, runtime.view()
  pools = (local, outside)
  arena = runtime.create_arena('', allowed_pools=pools, grow_by_bytes=0,
                               retain_idle_bytes=0, remappable=False)
  prior = runtime.create_arena(local, grow_by_bytes=0, retain_idle_bytes=0, remappable=False)
  held = memory.Pool(prior).allocate(2 * MiB, allowed_pools=(local,))
  assert _admit_framework_budget(
      lambda: _reserve_framework_budget(native, view, arena, pools, 3 * MiB, local_only=True),
      fallback_available=True, consensus=None) is None
  assert pending(runtime)[outside] == 0
  del held

  history = []
  windows = _PhasedFrameworkArenaBudget(native, view, arena, pools,
      [dict(phase='compute', new_allocation_bytes=3 * MiB)], history)
  windows.start()
  windows.advance('compute')
  allocation = memory.Pool(arena).allocate(3 * MiB, allowed_pools=pools, allow_split=True)
  assert {s.pool for s in allocation.info.segments} == {local}
  assert history[0]['reserved_by_pool'] == {local: 3 * MiB}
  assert pending(runtime)[outside] == 0
  del allocation
  windows.finish()
  assert_refunded(runtime)


def test_window_activation_failure_refunds_pending_capacity(setup):
  from vecops.graph.prepared import _PhasedFrameworkArenaBudget

  native = setup.native
  view = native.view(native.current_scope())
  pool = POOLS[1]
  arena = setup.create_arena(pool, grow_by_bytes=0, retain_idle_bytes=0, remappable=False)
  other = make_runtime().native

  class ForeignActivation:
    activate_arena_budget = other.activate_arena_budget

    def __getattr__(self, name):
      return getattr(native, name)

  budget = _PhasedFrameworkArenaBudget(
      ForeignActivation(), view, arena, (pool,),
      [dict(phase='first', new_allocation_bytes=MiB)], [])
  budget.start()
  with pytest.raises(RuntimeError, match='foreign arena') as failure:
    budget.advance('first')
  assert failure.traceback
  assert_refunded(setup)


def test_shared_checkpoint_refunds_speculative_credit_before_on_demand_admission(setup):
  from vecops.graph.prepared import _PhasedFrameworkArenaBudget

  native = setup.native
  view = native.view(native.current_scope())
  pool = POOLS[1]
  arena = setup.create_arena(pool, grow_by_bytes=0, retain_idle_bytes=0, remappable=False)
  observed = []

  def consensus(stage, ready):
    assert ready
    observed.append(pending(setup)[pool])
    return stage[1] != 'admission' or pending(setup)[pool] == 0

  history = []
  budget = _PhasedFrameworkArenaBudget(native, view, arena, (pool,),
      [dict(phase='common', new_allocation_bytes=MiB),
       dict(phase='local-tail', new_allocation_bytes=MiB)], history,
      checkpoints=('common',), consensus=consensus)
  budget.start()
  budget.advance('common')
  assert MiB in observed and observed[-1] == 0
  assert history[-1]['admission'] == 'on demand'
  assert_refunded(setup)
  observed.clear()
  budget.advance('local-tail')
  assert not observed
  assert history[-1]['admission'] == 'on demand'
  from vecops import memory
  allocation = memory.Pool(arena).allocate(MiB, allowed_pools=(pool,))
  assert {segment.pool for segment in allocation.info.segments} == {pool}
  del allocation
  assert arena.cached_intervals()[pool] == MiB
  assert pending(setup)[pool] == 0
  budget.finish()
  assert_refunded(setup)


def test_framework_funds_same_socket_peer_before_borrow():
  from vecops.graph.prepared import _reserve_framework_budget
  home, peer, remote = POOLS
  runtime = make_runtime(tiers={home: 0, peer: 1, remote: 2}, borrow=(remote,))
  pools = (remote, peer, home)
  arena = runtime.create_arena('', allowed_pools=pools, grow_by_bytes=0,
                               retain_idle_bytes=0, remappable=False)
  native, view = runtime.native, runtime.view()
  lease, recipe = _reserve_framework_budget(native, view, arena, pools, 6 * MiB, local_only=True)
  assert {b.pool: b.bytes for b in recipe.backings} == {home: 4 * MiB, peer: 2 * MiB}
  assert not pending(runtime)[remote]
  del lease
  with pytest.raises(MemoryError):
    _reserve_framework_budget(native, view, arena, pools, 9 * MiB, local_only=True)
  assert_refunded(runtime)


@pytest.mark.parametrize('local_failure', [True, False])
def test_window_failure_refunds_every_peer_before_advancing(setup, local_failure):
  from vecops.graph.prepared import _PhasedFrameworkArenaBudget

  native = setup.native
  view = native.view(native.current_scope())
  pool = POOLS[1]
  arena = setup.create_arena(pool, grow_by_bytes=0, retain_idle_bytes=0, remappable=False)
  votes = []
  def consensus(stage, ready):
    votes.append(ready)
    return ready and stage[1] != 'exit'

  budget = _PhasedFrameworkArenaBudget(native, view, arena, (pool,),
      [dict(phase='shared', new_allocation_bytes=MiB)], [],
      checkpoints=('shared',), consensus=consensus)
  budget.start()
  budget.advance('shared')
  if local_failure:
    budget.leave('shared', False)
  else:
    with pytest.raises(RuntimeError, match='peer failed.*shared'):
      budget.leave('shared', True)
  assert votes[-1] is (not local_failure)
  assert_refunded(setup)


def test_window_preflight_admits_concurrent_suffix_and_refunds_before_execution(setup):
  from vecops.graph.prepared import _PhasedFrameworkArenaBudget

  native = setup.native
  view = native.view(native.current_scope())
  pool = POOLS[1]
  arena = setup.create_arena(pool, grow_by_bytes=0, retain_idle_bytes=0, remappable=False)
  observed = []
  def consensus(stage, ready):
    observed.append(pending(setup)[pool])
    return ready

  def prepare(tail):
    return _PhasedFrameworkArenaBudget(native, view, arena, (pool,), [
        dict(phase='embed', new_allocation_bytes=3 * MiB),
        dict(phase='trunk', new_allocation_bytes=MiB),
        dict(phase='rank-specific-tail', new_allocation_bytes=tail)],
        [], checkpoints=('embed', 'trunk'), consensus=consensus)

  budget = prepare(4 * MiB)
  assert budget.preflight() == {None: 0, 'embed': 3 * MiB, 'trunk': 4 * MiB}
  assert observed == [0, 0, 3 * MiB, 0, 4 * MiB, 0]
  assert budget.history == []
  assert_refunded(setup)
  with pytest.raises(MemoryError, match='unplaced=') as failure:
    prepare(5 * MiB).preflight()
  assert any('trunk' in note for note in failure.value.__notes__)
  assert_refunded(setup)


def test_split_growth_combines_held_credit_and_free_capacity(setup):
  from vecops import memory
  from vecops.graph.prepared import _PhasedFrameworkArenaBudget

  pool = POOLS[0]
  arena = setup.create_arena(pool, grow_by_bytes=0, retain_idle_bytes=0, remappable=False)
  budget = _PhasedFrameworkArenaBudget(setup.native, setup.view(), arena, (pool,),
      [dict(phase='compute', new_allocation_bytes=3 * MiB)], [])
  budget.start()
  budget.advance('compute')
  assert pending(setup)[pool] == 3 * MiB
  try:
    allocation = memory.Pool(arena).allocate(4 * MiB, allowed_pools=(pool,), allow_split=True)
    assert pending(setup)[pool] == 0
    assert {s.pool for s in allocation.info.segments} == {pool}
    del allocation
  finally:
    budget.finish()
  assert_refunded(setup)


def test_cached_pages_fund_one_window_once(setup):
  from vecops import memory
  from vecops.graph.prepared import _reserve_framework_budget

  pool = POOLS[0]
  arena = setup.create_arena(pool, grow_by_bytes=0, retain_idle_bytes=4 * MiB, remappable=False)
  warm = memory.Pool(arena).allocate(2 * MiB, allowed_pools=(pool,))
  del warm
  lease, recipe = _reserve_framework_budget(setup.native, setup.view(), arena,
                                             (pool,), 4 * MiB)
  assert pending(setup)[pool] == 2 * MiB
  assert sum(item.bytes for item in recipe.backings) == 4 * MiB
  assert arena.trim(0) == 0  # The cached half is held through the vote.
  setup.native.activate_arena_budget(arena, recipe, lease)
  result = memory.Pool(arena).allocate(4 * MiB, allowed_pools=(pool,), allow_split=True)
  assert arena.finish_budget() == 2 * MiB
  del result
  arena.trim(0)
  assert_refunded(setup)


@pytest.mark.parametrize('activate', [False, True])
def test_budget_pins_multiple_cached_ranges_before_growing(setup, activate):
  from vecops import memory
  from vecops.planner import reserve_budget_latest

  home, peer = POOLS[:2]
  arena = setup.create_arena('', allowed_pools=(home, peer), grow_by_bytes=0,
                             retain_idle_bytes=4 * MiB, remappable=False)
  pool = memory.Pool(arena)
  blocks = [pool.allocate(MiB, allowed_pools=(peer,)) for _ in range(2)]
  del blocks
  lease, recipe = reserve_budget_latest(setup.native, setup.view(), 2 * MiB, (home, peer), arena=arena)
  assert sum(b.bytes for b in recipe.backings if b.pool == peer) == 2 * MiB
  assert not any(pending(setup).values())
  assert arena.trim(0) == 0
  if activate:
    setup.native.activate_arena_budget(arena, recipe, lease)
    reused = [pool.allocate(MiB, allowed_pools=(peer,)) for _ in range(2)]
    assert arena.finish_budget() == 0
    del reused
  del lease
  arena.trim(0)
  assert_refunded(setup)
