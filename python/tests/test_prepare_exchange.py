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


def payload(requests,rank,parallelism,build_grant=None):
  result=[]
  def capture(value):
    result.append(json.loads(json.dumps(value)))
    raise InterruptedError('collected')
  with pytest.raises(InterruptedError,match='collected'):
    exchange.exchange_requests(requests,rank,capture,parallelism,build_grant=build_grant)
  return result[0]


def test_union_moves_uneven_shapes_to_equivalent_local_operator(monkeypatch):
  monkeypatch.setattr(_operator,'_declarations',{10:declaration(),20:declaration()})
  a,b=request(10,8),request(20,3)
  gathered=[payload([a],0,36),payload([b],1,36)]
  first,owners,parallel=exchange.exchange_requests([a],0,lambda _:gathered,36)
  second,other_owners,other_parallel=exchange.exchange_requests([b],1,lambda _:gathered,36)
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
    selected,owners,parallel=exchange.exchange_requests(requests,rank,lambda _:gathered,nthreads)
    assert owners==(0,1) and len(selected)==1
    assert not parallel
    assert selected[0].operator is requests[0].operator


def test_union_deduplicates_equal_shapes_across_all_ranks(monkeypatch):
  monkeypatch.setattr(_operator,'_declarations',{h:declaration()for h in range(1,5)})
  requests=[[request(h,8)]for h in range(1,5)]
  gathered=[payload(r,i,36)for i,r in enumerate(requests)]
  selected,owners,_=exchange.exchange_requests(requests[0],0,lambda _:gathered,36)
  assert owners==(0,)and len(selected)==1


@pytest.mark.parametrize('configured, expected', [
    (None, [2]), ('3-4', [3, 4]), ('2-7', None), ('3-4-5', None)])
def test_compiler_grant_validates_effective_precompile_cpus(monkeypatch, configured, expected):
  monkeypatch.setattr(exchange.sys, 'platform', 'linux')
  monkeypatch.setattr(exchange, '_cpu_namespace', lambda: 'test-host')
  monkeypatch.setattr(exchange.os, 'sched_getaffinity', lambda _pid: {2, 3, 4})
  monkeypatch.setenv('VECOPS_BUILD_CPU_LIST', '2')
  if configured is None:
    monkeypatch.delenv('VECOPS_PRECOMPILE_CPU_LIST', raising=False)
  else:
    monkeypatch.setenv('VECOPS_PRECOMPILE_CPU_LIST', configured)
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
  first, owners, parallel = exchange.exchange_requests(requests[0], 0, lambda _:gathered, 36)
  second, second_owners, second_parallel = exchange.exchange_requests(
      requests[1], 1, lambda _:gathered, 36)
  assert owners == second_owners and parallel == second_parallel
  assert [tuple(req.call.arguments.values[0].sizes) for req in first if req.operator._handle == 10] == [(8,), (3,)]
  if eligible == 'disjoint':
    assert parallel and owners == (0,1)
    assert len(first) == 2 and [req.operator._handle for req in second] == [21]
  else:
    assert not parallel and owners == (0,)
    assert len(first) == 3 and not second


def test_compiler_cpus_overlap_only_within_one_host():
  ranks = [{'build_grant': dict(host=host, cpus=[0, 1], jobs=2)} for host in ('first', 'second')]
  assert exchange._parallel_build_sizes(ranks) == (2, 2)
  assert exchange._parallel_build_sizes([ranks[0], ranks[0]]) == ()
  del ranks[1]['build_grant']['host']
  assert exchange._parallel_build_sizes(ranks) == ()


@pytest.mark.parametrize('visible', [True, False])
def test_cross_host_cache_identity_uses_live_witnesses(monkeypatch, tmp_path, visible):
  first, second = declaration(), declaration()
  first.compiler.cache_dir = second.compiler.cache_dir = tmp_path
  monkeypatch.setattr(_operator, '_declarations', {10: first, 20: second})
  peer_path = tmp_path / '.prepare-owner-peer'
  if visible:
    peer_path.write_text('peer-token')
  reports = []
  writers = []
  open_witness = exchange.tempfile.NamedTemporaryFile

  def track_witness(*args, **kwargs):
    writer = open_witness(*args, **kwargs)
    writers.append(writer)
    return writer

  monkeypatch.setattr(exchange.tempfile, 'NamedTemporaryFile', track_witness)

  def collect(local):
    reports.append(local)
    if len(reports) == 1:
      assert writers and all(writer.closed for writer in writers)
      return [local, {str(tmp_path): [peer_path.name, 'peer-token']}]
    return [local, {str(tmp_path): [0, 1]}]

  domains = exchange.shared_cache_domains([request(10, 8)], 0, collect)
  assert not (tmp_path / reports[0][str(tmp_path)][0]).exists()
  monkeypatch.setattr(exchange.platform, 'node', lambda: 'first-host')
  key_a = exchange.operator_key(request(10, 8).operator, cache_domain=domains.get(str(tmp_path)))
  monkeypatch.setattr(exchange.platform, 'node', lambda: 'second-host')
  key_b = exchange.operator_key(request(20, 8).operator, cache_domain=domains.get(str(tmp_path)))
  assert (key_a == key_b) is visible


@pytest.mark.parametrize('shared_sources', [False, True])
def test_dsl_ownership_requires_shared_generated_sources(monkeypatch, tmp_path, shared_sources):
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
    monkeypatch.setattr(exchange.platform, 'node', lambda rank=rank: f'host-{rank}')
    captured = []

    def collect(payload):
      captured.extend(payload['operators'])
      raise InterruptedError('collected')

    with pytest.raises(InterruptedError):
      exchange.exchange_requests([request(handle, 8)], rank, collect, 36, cache_domains=domains)
    keys.extend(captured)
  assert (keys[0] == keys[1]) is shared_sources


@pytest.mark.parametrize('keys', [('z', 'a'), ('a', 'z')])
def test_equal_size_owners_follow_encounter_order_across_artifact_key_changes(keys):
  first, second = keys
  payload = dict(version=1, parallelism=36, operators=keys,
                 requests=[dict(operator=key, key=key) for key in keys])
  assert exchange._assign_owners([payload, payload], (2, 2)) == {
      (36, first): 0, (36, second): 1}
