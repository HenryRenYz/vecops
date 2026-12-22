# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Union request ownership preserves uneven shapes, policies and private state."""
import json
from types import SimpleNamespace

import pytest
import vecops
from vecops import _C, _operator
from vecops._precompile import CompileRequest
from vecops import _prepare_exchange as exchange


def declaration(name='copy', policy='toolchain'):
  definition=vecops.KernelDef(name,[
      vecops.TensorDef('x',[vecops.Dynamic(1,0)],[1],dtype=vecops.float32),
      vecops.TensorDef('out',[vecops.Dynamic(1,0)],[1],dtype=vecops.float32,
                       access=vecops.TensorAccess.inout),
      vecops.ValueDef('alpha',vecops.float32)],values={'Compute':vecops.DType})
  return SimpleNamespace(source='/source.cpp',kernel_def=definition,
      _build_identity=policy,_source_identity='source-content',_recipe_id='test',
      compiler=SimpleNamespace(cache_dir='/cache',cache_mode=_C.ArtifactCacheMode.read_write,
                               environment={}))


def request(handle,n):
  operation=SimpleNamespace(_handle=handle)
  signature=(('tensor','float32',(n,),(1,),'TensorAccess.input',1,0),
             ('tensor','float32',(n,),(1,),'TensorAccess.inout',1,0),('scalar','float32'))
  call=_C.KernelCall([vecops.TensorMeta((n,),dtype='float32')._native(),
      vecops.TensorMeta((n,),dtype='float32',access=vecops.TensorAccess.inout)._native(),
      _C.Scalar.floating(2.5,_C.DType.float32)],{'Compute':_C.DType.float32})
  return CompileRequest(operation,call,(handle,signature,(('Compute',_C.DType.float32),)), 'copy','/source.cpp')


def payload(requests,rank,parallelism,build_grant=None, **options):
  result=[]
  options.setdefault("cache_domains", {"/cache": "shared"})
  def capture(_phase, value):
    result.append(json.loads(json.dumps(value)))
    raise InterruptedError('collected')
  with pytest.raises(InterruptedError,match='collected'):
    exchange.exchange_requests(requests,rank,capture,parallelism,build_grant=build_grant, **options)
  return result[0]


def test_union_moves_uneven_shapes_to_equivalent_local_operator(monkeypatch):
  monkeypatch.setattr(_operator,'_declarations',{10:declaration(),20:declaration()})
  a,b=request(10,8),request(20,3)
  gathered=[payload([a],0,36),payload([b],1,36)]
  first,owners,parallel,_,_=exchange.exchange_requests([a],0,lambda _phase, _:gathered,36,cache_domains={"/cache":"shared"})
  second,other_owners,other_parallel,_,_=exchange.exchange_requests([b],1,lambda _phase, _:gathered,36,cache_domains={"/cache":"shared"})
  assert owners==other_owners==(0,)
  assert not parallel and not other_parallel
  assert not second
  assert {tuple(x.call.arguments.values[0].sizes)for x in first}=={(8,),(3,)}
  assert all(x.operator is a.operator for x in first)
  assert all(x.call.arguments.values[1].writable for x in first)
  assert all(x.call.arguments.values[2].value==2.5 for x in first)
  assert all(x.call.values=={'Compute':_C.DType.float32}for x in first)
  # Process handles and tensor addresses never appear in the transport record.
  assert 'handle' not in json.dumps(gathered) and 'data_ptr' not in json.dumps(gathered)


@pytest.mark.parametrize('difference',['policy','parallelism','schema','private'])
def test_union_retains_incompatible_or_unknown_owner(monkeypatch,difference):
  first,second=declaration(),declaration()
  if difference=='policy':second._build_identity='another-toolchain'
  if difference=='schema':second.kernel_def=declaration('different').kernel_def
  registry={10:first,20:second}
  if difference=='private':registry.pop(20)
  monkeypatch.setattr(_operator,'_declarations',registry)
  a,b=request(10,8),request(20,8)
  threads=18 if difference=='parallelism'else 36
  gathered=[payload([a],0,36),payload([b],1,threads)]
  for rank,requests,nthreads in [(0,[a],36),(1,[b],threads)]:
    selected,owners,parallel,_,_=exchange.exchange_requests(requests,rank,lambda _phase, _:gathered,nthreads,cache_domains={"/cache":"shared"})
    assert owners==(0,1) and len(selected)==1
    assert not parallel
    assert selected[0].operator is requests[0].operator


def test_union_deduplicates_equal_shapes_across_all_ranks(monkeypatch):
  monkeypatch.setattr(_operator,'_declarations',{h:declaration()for h in range(1,5)})
  requests=[[request(h,8)]for h in range(1,5)]
  gathered=[payload(r,i,36)for i,r in enumerate(requests)]
  selected,owners,_,_,_=exchange.exchange_requests(requests[0],0,lambda _phase, _:gathered,36,cache_domains={"/cache":"shared"})
  assert owners==(0,)and len(selected)==1


@pytest.mark.parametrize('configured, expected', [
    (None, [2]), ('3-4', [3, 4]), ('2-7', None), ('3-4-5', None)])
def test_compiler_grant_validates_effective_precompile_cpus(monkeypatch, configured, expected):
  monkeypatch.setattr(exchange.sys, 'platform', 'linux')
  monkeypatch.setattr(exchange, '_cpu_namespace', lambda: 'test-host')
  monkeypatch.setattr(exchange.os, 'sched_getaffinity', lambda _pid: {2, 3, 4})
  monkeypatch.setenv('VECOPS_BUILD_CPU_LIST', configured or '2')
  result = exchange.compiler_grant(SimpleNamespace(concurrent=True, parallelism=4))
  assert result == (None if expected is None else {'host': 'test-host', 'cpus': expected, 'jobs': len(expected)})


@pytest.mark.parametrize('eligible', ['disjoint', 'overlap', 'compiler_override'])
def test_parallel_owners_require_disjoint_grants_and_keep_operator_shapes_together(monkeypatch, eligible):
  registry = {10:declaration('copy'), 11:declaration('negate'),
              20:declaration('copy'), 21:declaration('negate')}
  if eligible == 'compiler_override':
    registry[20].compiler.environment['VECOPS_BUILD_CPU_LIST'] = '1,2'
  monkeypatch.setattr(_operator, '_declarations', registry)
  requests = [[request(10,8), request(11,4)], [request(20,3), request(21,4)]]
  grants = [dict(host="host",cpus=[0,1],jobs=2), dict(host="host",cpus=[1,2] if eligible == 'overlap' else [2,3],jobs=2)]
  gathered = [payload(rows, rank, 36, grants[rank]) for rank, rows in enumerate(requests)]
  results = [exchange.exchange_requests(rows, rank, lambda *_: gathered, 36,
             cache_domains={"/cache": "shared"}, build_grant=grants[rank])
             for rank, rows in enumerate(requests)]
  first, second = results
  if eligible == 'overlap':
    assert not first[2] and not second[2]
    assert len(first[0]) == 3 and not second[0]
  elif eligible == 'compiler_override':
    assert first[2] and second[2]
    assert [x.operator._handle for x in second[0]] == [20]
    assert first[4] and second[4]
  else:
    assert first[2] and second[2]
    assert len(first[4]) == 1
    assert not first[0] and not second[0]


def test_compiler_cpus_overlap_only_within_one_host():
  ranks = [{'build_grant': dict(host=host, cpus=[0, 1], jobs=2)} for host in ('first', 'second')]
  assert exchange._parallel_build_sizes(ranks) == (2, 2)
  assert exchange._parallel_build_sizes([ranks[0], *ranks]) == (0, 0, 2)
  del ranks[1]['build_grant']['host']
  assert exchange._parallel_build_sizes(ranks) == (2, 0)


def test_visibility_by_directory_not_name(tmp_path):
  from concurrent.futures import ThreadPoolExecutor
  from threading import Barrier
  barrier = Barrier(3, timeout=10)
  (tmp_path/'real').mkdir()
  (tmp_path/'alias').symlink_to(tmp_path/'real')
  records = {}
  def probe(rank):
    def collect(phase, value):
      records[phase,rank] = value
      barrier.wait()
      return [records[phase,i] for i in range(3)]
    path = str(tmp_path / ('alias','real','private')[rank])
    return exchange.shared_cache_roots({path}, rank, collect).get(path)
  with ThreadPoolExecutor(max_workers=3) as pool:
    a,b,c = pool.map(probe, range(3))
  assert a == b and a[2] == (0,1) and c is None
  assert not list(tmp_path.rglob('.prepare-owner-*'))


@pytest.mark.parametrize('shared_sources', [False, True])
def test_native_ownership_independent_of_source_claims(monkeypatch, tmp_path, shared_sources):
  class Deferred:
    def __init__(self, name):
      self.kernel_def = declaration(name).kernel_def
      self.compiler = SimpleNamespace(cache_dir=tmp_path/'artifacts', cache_mode=_C.ArtifactCacheMode.read_write,
                                      environment={})
      self.lowering = SimpleNamespace(source_root=tmp_path/'sources', shareable=True,
                                      identify=lambda: None, declaration_key='same')

  monkeypatch.setattr(exchange, 'DeferredOperator', Deferred)
  declarations = {10: Deferred('copy'), 20: Deferred('copy')}
  monkeypatch.setattr(exchange, 'declaration_for', lambda operator: declarations[operator._handle])
  domains = {str(tmp_path/'artifacts'): ('shared', 0, 1)}
  if shared_sources:
    domains[str(tmp_path/'sources')] = ('shared-sources', 0, 1)
  keys = []
  for rank, handle in enumerate((10, 20)):
    captured = []

    def collect(_phase, payload):
      captured.extend(payload['operators'])
      raise InterruptedError('collected')

    with pytest.raises(InterruptedError):
      exchange.exchange_requests([request(handle, 8)], rank, collect, 36, cache_domains=domains)
    keys.extend(captured)
  assert keys[0] == keys[1]


@pytest.mark.parametrize('keys', [('z', 'a'), ('a', 'z')])
def test_equal_size_owners_follow_encounter_order_across_artifact_key_changes(keys):
  first, second = keys
  payload = dict(version=2, parallelism=36, operators=keys,
                 requests=[dict(operator=key, key=key) for key in keys])
  assert exchange._assign_owners([payload, payload], (2, 2)) == {
      (36, first): 0, (36, second): 1}


def test_shared_queue_can_use_a_rank_with_no_local_miss(monkeypatch, tmp_path):
  first, second = declaration(), declaration()
  first.compiler.cache_dir = second.compiler.cache_dir = str(tmp_path)
  monkeypatch.setattr(_operator, '_declarations', {10: first, 20: second})
  cold, hot = request(10, 8), request(20, 8)
  visibility = {str(tmp_path): ('shared-cache-v2', str(tmp_path), (0, 1))}
  grants = [dict(host='host', cpus=[cpu], jobs=1) for cpu in (0, 1)]
  options = dict(cache_domains=visibility)
  gathered = [
    payload(batch, rank, 36, grants[rank], available=available, **options)
    for rank, (batch, available) in enumerate([([cold], [cold]), ([], [hot])])
  ]
  results = [
    exchange.exchange_requests(batch, rank, lambda _phase, _: gathered, 36, build_grant=grants[rank],
                               available=available, **options)
    for rank, (batch, available) in enumerate([([cold], [cold]), ([], [hot])])
  ]
  assert all(not selected and parallel for selected, _, parallel, _, _ in results)
  assert results[0][3] == results[1][3] and results[0][3]
  candidates = [result[4][tmp_path] for result in results]
  assert candidates[0].keys() == candidates[1].keys()
  assert next(iter(candidates[0].values()))[0].operator is cold.operator
  assert next(iter(candidates[1].values()))[0].operator is hot.operator


def test_shared_queue_keeps_native_aliases_in_one_claim(monkeypatch, tmp_path):
  local = [declaration(), declaration()]
  for item in local:
    item.compiler.cache_dir = str(tmp_path)
  monkeypatch.setattr(_operator, '_declarations', dict(zip((10, 20), local)))
  visibility = {str(tmp_path): ('shared-cache-v2', str(tmp_path), (0, 1))}
  grants = [dict(host='host', cpus=[cpu], jobs=1) for cpu in (0, 1)]
  requests = [[request(10, 8)], [request(20, 16)]]
  options = dict(cache_domains=visibility)
  gathered = [payload(batch, rank, 1, grants[rank], **options) for rank, batch in enumerate(requests)]
  for rank, batch in enumerate(requests):
    _, _, _, _, queues = exchange.exchange_requests(batch, rank, lambda _phase, _: gathered, 1,
                                                     build_grant=grants[rank], **options)
    aliases, = queues[tmp_path].values()
    assert [tuple(r.call.arguments.values[0].sizes) for r in aliases] == [(8,), (16,)]


def test_shared_queue_claims_do_not_overlap(tmp_path):
  from concurrent.futures import ThreadPoolExecutor
  from vecops._prepare_queue import PreparationQueue

  queue = PreparationQueue(tmp_path, 'session', {})
  work = [str(index) for index in range(20)]
  with ThreadPoolExecutor(max_workers=5) as workers:
    def claim(_):
      return queue._claim('native', lambda done: [k for k in work if k not in done])[0]
    claims = list(workers.map(claim, range(5)))
  assert sorted(key for batch in claims for key in batch) == sorted(work)
  queue.cleanup()
  assert not queue.path.exists()


def test_shared_lowering_refills_a_ready_window_before_slow_peer(tmp_path):
  from concurrent.futures import ThreadPoolExecutor
  from threading import Event, Lock

  from vecops import BuildSession
  from vecops._prepare_queue import PreparationQueue

  queue = PreparationQueue(tmp_path / 'native', 'lowering-windows', {})
  source = tmp_path / 'generated'
  queue.lowering = {
      source / name: SimpleNamespace(
          operator=SimpleNamespace(lowering=SimpleNamespace(directory=source / name)), name=name)
      for name in ('slow', 'first-peer', 'second', 'second-peer', 'next', 'last')
  }
  refill, release, mutex = Event(), Event(), Lock()
  completed = []
  active = peak = 0

  def materialize(requests, parallelism, *, cache_only=False):
    nonlocal active, peak
    assert parallelism == (1 if cache_only else 4)
    if cache_only:
      return (), list(requests)
    names = [request.name for request in requests]
    with mutex:
      active += len(names)
      peak = max(peak, active)
    if 'slow' in names:
      assert release.wait(10)
    if 'next' in names:
      refill.set()
    with mutex:
      completed.extend(names)
      active -= len(names)
    return requests, ()

  def prepare():
    with BuildSession(parallelism=4):
      queue.lower(4, materialize)

  try:
    with ThreadPoolExecutor(max_workers=1) as executor:
      work = executor.submit(prepare)
      try:
        replenished = refill.wait(5)
      finally:
        release.set()
      work.result()
    assert replenished
    assert sorted(completed) == sorted(p.name for p in queue.lowering)
    assert peak <= 4
  finally:
    queue.cleanup()


def test_queue_checks_each_live_source_once_before_build(tmp_path, monkeypatch):
  from pathlib import Path

  from vecops import _prepare_queue

  compiler = SimpleNamespace(cc='gcc', cxx='g++', cmake='cmake', generator='Ninja', pch='auto',
      _kernel_target_options=lambda: (), environment={}, include_dirs=(),
      library_dirs=(), libraries=(), ldflags=())
  monkeypatch.setattr(_prepare_queue, 'declaration_for', lambda _: SimpleNamespace(compiler=compiler))
  ready = tmp_path / 'generated'
  ready.mkdir()
  (ready / 'sources.json').write_text('{}')
  seen = []
  original = Path.stat

  def stat(path, **options):
    if path.name == 'sources.json':
      seen.append(path)
    return original(path, **options)

  monkeypatch.setattr(Path, 'stat', stat)
  base = SimpleNamespace(operator=SimpleNamespace(
      lowering=SimpleNamespace(_cached=lambda: True)), source=None)
  queue = _prepare_queue.PreparationQueue(tmp_path, 'one-poll', {
      name: [base] for name in ('ready-first', 'ready-second', 'ready-third', 'peer-claimed')
  })
  for name in queue.requests:
    queue.dependencies[name] = tmp_path / 'peer-input' if name == 'peer-claimed' else ready
  (queue.path / 'native-peer-claimed').touch()
  built = []
  queue.build(4, lambda calls, *_args, **_kw: (calls, ()), built.extend)
  assert seen == [ready / 'sources.json']
  assert built == [base] * 3
  queue.cleanup()


@pytest.mark.parametrize('peer_joined', [False, True])
def test_failed_preparation_releases_claims_after_the_cohort_stops(tmp_path, monkeypatch, peer_joined):
  from types import SimpleNamespace

  from vecops import _build_session, _prepare_queue, _precompile, _schema_bridge

  logical = object()
  monkeypatch.setattr(_schema_bridge, '_load_pending_torch_bridges', lambda: ())
  monkeypatch.setattr(_precompile, '_load_cached_requests', lambda reqs, *_: reqs)
  monkeypatch.setattr(exchange, 'shared_cache_domains', lambda *_: {})
  monkeypatch.setattr(exchange, 'exchange_requests',
                      lambda *_args, **_kw: ((), (0,), True, 'failing-session', {tmp_path: {}}))
  path = tmp_path / '.prepare-queues' / 'failing-session'

  def fail(queues, **_options):
    queue, = queues
    assert queue.path == path
    marker = path / 'native-artifact'
    marker.touch()
    raise RuntimeError('native build failed')

  def vote(phase, payload):
    if phase == 'compile.build':
      assert (path / 'native-artifact').is_file()
      if not peer_joined:
        raise TimeoutError('cohort did not return')
    return [payload, {'error': None, 'native_misses': 0, 'bridge_misses': 0}]

  monkeypatch.setattr(_prepare_queue, 'drain_queues', fail)
  expected = RuntimeError if peer_joined else TimeoutError
  with _build_session.BuildSession(parallelism=1, concurrent=False) as session:
    monkeypatch.setattr(session, 'lowering_pool', lambda: SimpleNamespace(workers=1))
    with pytest.raises(expected):
      _precompile._prepare_distributed((logical,), 0, vote, 1, 1)
  assert path.exists() is not peer_joined


def test_native_queue_waits_for_full_batch_and_drains_tail():
  from vecops._prepare_queue import _NATIVE_BATCH_WAIT, _ready_batch

  groups = [['a', 'b', 'c'], ['x', 'y']]
  ready_since = {'a': 1., 'x': 1.}
  assert _ready_batch(groups, ready_since, 2, now=1.) == []
  ready_since['b'] = 1.
  assert _ready_batch(groups, ready_since, 2, now=1.) == ['a', 'b']
  assert _ready_batch([['c'], ['x', 'y']], ready_since, 2, now=1. + _NATIVE_BATCH_WAIT) == ['x']
  ready_since['c'] = 2.
  assert _ready_batch([['c']], ready_since, 2, now=2.) == ['c']
