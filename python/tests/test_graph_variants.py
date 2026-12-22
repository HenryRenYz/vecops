# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Worker-local variant ownership and cohort failure agreement."""
import pytest

from vecops.graph import SessionVariants


class Session:
  memory_program = None

  def __init__(self):
    self.parked = self.closed = False
    self.failure = None

  def _reserve_resume_budget(self):
    return True

  def _set_parked(self, value, *, reclaim=False):
    released = reclaim and not getattr(self, 'reclaimed', False)
    if reclaim:
      self.reclaimed = True
    if self.failure:
      raise self.failure
    self.parked = value
    return released

  def close(self):
    self.closed = True


def _switcher():
  worker = SessionVariants(2)
  a = worker.active.program = Session()
  worker.active.contract = dict(inputs='a', generation=1)
  assert worker.select(lambda old: dict(old, inputs='b'), lambda _, row: [row, row],
                       immutable=True) == 'new'
  assert a.parked
  b = worker.active.program = Session()
  worker.active.contract = dict(inputs='b', generation=1)
  return worker, a, b


@pytest.mark.parametrize('fault', ['local', 'remote', 'guard', 'lost', 'error'])
def test_agree_on_restore_before_cohort_enters_replay(fault):
  worker, a, b = _switcher()
  if fault == 'local':
    a.failure = RuntimeError('capacity_exhausted: pool capacity exhausted')
  if fault == 'error':
    a.failure = RuntimeError('unexpected provider error')
  phases = []
  def exchange(phase, status):
    phases.append(phase)
    if fault == 'lost':
      return [status, 'empty']
    if phase == 'graph.resume' and fault == 'remote':
      return [status, 'capacity']
    return [status, status]
  def switch():
    return worker.select(lambda old: dict(inputs='a', generation=2 if fault == 'guard' else 1),
                         exchange, immutable=True)
  if fault == 'error':
    with pytest.raises(RuntimeError, match='unexpected provider error'):
      switch()
    assert a.closed and b.closed
  else:
    assert switch() == {'guard': 'generation', 'lost': 'peer'}.get(fault, 'readmission')
  if fault in ('local', 'remote'):
    assert a.closed and not b.closed
    assert worker.active.program is None and worker.entries[0].program is b
  assert phases == (['graph.select'] if fault in ('guard', 'lost') else ['graph.select', 'graph.park', 'graph.reserve', 'graph.resume'])
  worker.close()
  assert a.closed and b.closed


def test_batch_lowering_checks_every_location_with_one_publication():
  from types import SimpleNamespace
  from vecops.distributed._shared_lowering import _exchange_candidates
  import json

  records = [dict(kind='all_gather', site=i + 1) for i in range(27)]
  data = {}
  store = SimpleNamespace(set=data.__setitem__, get=data.__getitem__)
  planner = SimpleNamespace(shared_profile={}, shared_audit=True, shared_ordinal=0,
                            rank=0, size=2, store=store)
  data['vecops/shared-lowering/0/1'] = json.dumps(records)
  assert _exchange_candidates(planner, records) == [records, records]
  assert len(data) == 2 and planner.shared_ordinal == 27
  data['vecops/shared-lowering/27/1'] = json.dumps(records[:-1])
  with pytest.raises(ValueError, match='count'):
    _exchange_candidates(planner, records)
  data['vecops/shared-lowering/54/1'] = json.dumps(records[::-1])
  with pytest.raises(ValueError, match='order'):
    _exchange_candidates(planner, records)


@pytest.mark.parametrize('fault', ['observe', 'peer-stop', 'stop'])
def test_preparation_failure_is_agreed_before_any_peer_can_advance(fault):
  worker, a, b = _switcher()
  phases = []
  def choose(old):
    if fault == 'observe':
      raise ValueError('observation failed')
    return dict(old, inputs='a')
  def exchange(phase, status):
    phases.append(phase)
    return [status, 'error' if fault == 'peer-stop' and phase == 'graph.park' else status]
  if fault == 'stop':
    b.failure = RuntimeError('park failure')
  with pytest.raises((RuntimeError, ValueError), match='observation failed|park failure|peer failed'):
    worker.select(choose, exchange, immutable=True)
  assert a.closed and b.closed
  assert phases == (['graph.select'] if fault == 'observe' else ['graph.select', 'graph.park'])


@pytest.mark.parametrize('capacity', [True, False])
def test_idle_pages_retained_only_after_whole_invocation_admission(capacity):
  worker, a, b = _switcher()
  def reserve():
    if not capacity:
      raise MemoryError('insufficient headroom for the next forward')
    return True
  a._reserve_resume_budget = reserve
  assert worker.select(lambda old: dict(old, inputs='a'), lambda _, row: [row], immutable=True) is None
  assert getattr(b, 'reclaimed', False) == (not capacity)
  worker.close()


def test_metadata_does_not_materialize_initializer_only_keywords(monkeypatch):
  from types import SimpleNamespace
  from vecops import Region
  from vecops.graph import metadata_regions

  def body(x, bias=7, *, cache_values=None):
    return x + bias

  def project(name, owner, function, discover, args, options):
    assert args == (3, 7)
    assert options['invariant_args'] == (1,)
    return discover()

  monkeypatch.setattr(metadata_regions, 'current_regions', lambda: SimpleNamespace(call=project))
  call = Region('body', body, invariants=('bias',), native_pointwise=False)
  assert call(3) == call(x=3) == 10
  with pytest.raises(TypeError, match='positional'):
    call(3, cache_values=(4,))


def test_fixed_layout_precedes_flexible_budget_and_retry_keeps_idle_replica():
  from types import SimpleNamespace
  worker, a, b = _switcher()
  events = []
  worker.active.state = SimpleNamespace(park=lambda **kw: None, close=lambda: None,
                                       reclaim=lambda: events.append('replica-release'))

  def change(value, **options):
    assert not value
    events.append('fixed')
    if not getattr(b, 'reclaimed', False) or 'arena' in events:
      raise MemoryError('fixed pool exhausted')
  a._set_parked = change
  a._reserve_resume_budget = lambda: events.append('arena') or True
  assert worker.select(lambda old: dict(old, inputs='a'), lambda _, row: [row], immutable=True) is None
  assert events == ['fixed', 'fixed', 'arena']
  worker.close()


def test_single_lowering_survives_retirement_and_retains_newer_variants():
  from vecops.graph._variants import Variants, Variant
  worker = Variants(3)
  recent, old = Session(), Session()
  for program in (old, recent):
    worker.retain(Variant({}, program))
  events = []

  class Plan:
    def __init__(self):
      events.append('lower')

    def compile(self):
      events.append('admit')
      if not old.closed:
        raise MemoryError('needs one retirement')
      return 'ready'

  assert worker.admit(Plan) == 'ready'
  assert events == ['lower', 'admit', 'admit']
  assert old.closed and not recent.closed
  assert [entry.program for entry in worker.entries] == [recent]
  worker.close()


def test_no_retirement_for_invalid_plan_or_retry_without_progress():
  from vecops.graph._variants import Variants, Variant
  worker = Variants(2)
  held = Session()
  worker.retain(Variant({}, held))
  events = []

  class Plan:
    def compile(self):
      events.append('attempt')
      raise RuntimeError('invalid effect')

  with pytest.raises(RuntimeError, match='invalid effect'):
    worker.admit(Plan)
  assert not held.closed
  worker.close()

  class OOM:
    def compile(self):
      events.append('attempt')
      raise MemoryError('exhausted')

  with pytest.raises(MemoryError, match='exhausted'):
    worker.admit(OOM)
  assert events == ['attempt', 'attempt']


@pytest.mark.parametrize("retry", [True, False])
def test_refused_remote_reservation_never_maps_early(retry):
  from types import SimpleNamespace
  worker, a, b = _switcher()
  events = []
  a.memory_program = SimpleNamespace(_reserve_scratch=lambda: events.append("reserve"))
  a._set_parked = lambda parked: events.append("mapped")

  def exchange(phase, status):
    if phase == "graph.reserve" and not (retry and b.closed):
      return [status, "capacity"]
    if phase == "graph.retire":
      assert b.closed and not a.closed and "mapped" not in events
    return [status, status]

  result = worker.select(lambda old: dict(old, inputs="a"), exchange, immutable=True)
  assert events == ["reserve", "reserve"] + (["mapped"] if retry else [])
  assert result == (None if retry else "readmission")
  assert a.closed == (not retry)
  worker.close()


@pytest.mark.parametrize('remote_bytes,expected', [(0, 'readmission'), (15, 'readmission'), (16, None)])
def test_shared_capacity_shortfall_precedes_destructive_retirement(remote_bytes, expected):
  from types import SimpleNamespace
  worker, a, b = _switcher()
  calls = []
  def reserve(*, repair=False):
    calls.append('reserve')
    if not b.closed:
      raise RuntimeError('shared_capacity.physical_free: physical free sample minus pending reservations '
                         'is exhausted: group=local, requested_bytes=100, sampled_free_bytes=60, pending_bytes=8')
  a.memory_program = SimpleNamespace(_reserve_scratch=reserve)
  b.memory_program = SimpleNamespace(bound_capacity=lambda: {'local': 32, 'other': 8192},
                                     _park_scratch=lambda **kw: False)
  b.reclaimed = True

  def exchange(phase, status):
    if phase == 'graph.recovery':
      gap, roots = status
      assert gap == ('local', 48) and roots == {'local': 32, 'other': 8192}
      return [status, [None, {'local': remote_bytes}]]
    return [status, 'ready' if phase == 'graph.reserve' else status]

  assert worker.select(lambda old: dict(old, inputs='a'), exchange, immutable=True) == expected
  assert b.closed == (expected is None)
  assert a.closed == (expected is not None)
  assert calls == ['reserve'] * (3 if b.closed else 2)
  worker.close()


def test_capacity_estimate_excludes_unmapped_parts_and_counts_backings_once():
  from types import SimpleNamespace as Node
  from threading import RLock
  from vecops.planner.compiler import PreparedProgram
  pool = Node(id='p', capacity_group='group')
  root = Node(pool='p', bytes=123)
  recipe = Node(backings=[root], mappings=[Node(), Node()])
  program = Node(_lock=RLock(), binding=Node(parts=[None, object()], recipes=(recipe, recipe)),
                 view=Node(graph=Node(pools=[pool])), _parts=(recipe, recipe))
  assert PreparedProgram.bound_capacity(program) == {'group': 123}
  program.binding = None
  assert PreparedProgram.bound_capacity(program) == {}


def test_shape_ballot_precedes_cold_selection_and_transport():
  from vecops.graph import ShapeDomain, SessionVariants
  from vecops import Dim
  from types import SimpleNamespace
  domain = ShapeDomain({'x': {0: Dim('rows', alignment=8, min=8, max=64, buckets=(16, 32))}})
  batch = {'x': SimpleNamespace(shape=(24, 7))}
  assert domain.capacities(batch) == {'rows': 32}
  worker = SessionVariants(2)
  shape = lambda: domain.bind(batch)
  assert worker.select(None, lambda phase, v: [v, v], shape=shape) == 'empty'
  worker.check_extents({'rows': 24})
  with pytest.raises(ValueError, match='extents changed'):
    worker.check_extents({'rows': 32})
  with pytest.raises(ValueError, match='peer graph'):
    worker.select(None, lambda phase, v: [v, {'rows': 32}], shape=shape,
                  prepare_groups=lambda: pytest.fail('entered transport before shape agreement'))
  batch['x'].shape = (25, 7)
  votes = []
  with pytest.raises(ValueError, match='violates'):
    worker.select(None, lambda phase, v: votes.append(v) or [v], shape=shape)
  assert votes == ['error']


def test_repair_accounts_for_live_replica_before_scratch():
  from types import SimpleNamespace
  from vecops.graph._variants import Variant
  steps = []
  state = SimpleNamespace(reserve=lambda: steps.append('state'))
  memory = SimpleNamespace(_reserve_scratch=lambda *, repair: steps.append(('scratch', repair)))
  Variant(None, SimpleNamespace(memory_program=memory), state).reserve(repair=True)
  assert steps == ['state', ('scratch', True)]


def test_physical_shortfall_reclaims_only_matching_group():
  from types import SimpleNamespace
  worker, a, b = _switcher()
  dormant = {'a': 128, 'b': 256}
  def release(*, group):
    return bool(dormant.pop(group, 0))
  b.memory_program = SimpleNamespace(_park_scratch=release)
  def reserve():
    if 'a' in dormant:
      raise RuntimeError('shared_capacity.physical_free: physical free sample minus pending reservations '
                         'is exhausted: group=a, requested_bytes=100, sampled_free_bytes=60, pending_bytes=8')
  a.memory_program = SimpleNamespace(_reserve_scratch=reserve)
  assert worker.select(lambda old: dict(old, inputs='a'), lambda _, row: [row], immutable=True) is None
  assert dormant == {'b': 256} and not getattr(b, 'reclaimed', False)
  worker.close()


def test_domain_dispatch_separates_equal_abstract_input_contracts_and_votes_before_replay():
  worker = SessionVariants(2)
  a = worker.active.program = Session()
  worker.active.contract = dict(inputs='symbolic', generation=1)
  worker.active.extents = {'n': 8}
  phases = []
  def exchange(phase, vote):
    phases.append(phase)
    return [vote, vote]
  def select(n):
    return worker.select(lambda old: dict(old), exchange, immutable=True, shape=lambda: {'n': n},
                         prepare_groups=lambda: phases.append('groups'))
  assert select(16) == 'new'
  assert phases[:3] == ['graph.shape', 'groups', 'graph.select']
  worker.active.program = Session()
  worker.active.contract = dict(inputs='symbolic', generation=1)
  assert select(8) is None and worker.active.program is a
  with pytest.raises(ValueError, match='extents changed'):
    worker.bind_extents(lambda: {'n': 16}, exchange, replay=True)
  assert phases[-1] == 'graph.replay' and a.closed
