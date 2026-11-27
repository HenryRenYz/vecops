# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Union request ownership preserves uneven shapes, policies and private state."""
import json
from types import SimpleNamespace

import pytest
import vecops
from vecops import _C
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
  monkeypatch.setattr(exchange,'_declarations',{10:declaration(),20:declaration()})
  a,b=request(10,8),request(20,3)
  gathered=[payload([a],0,36),payload([b],1,36)]
  first,owners,complete,parallel=exchange.exchange_requests([a],0,lambda _:gathered,36)
  second,other_owners,other_complete,other_parallel=exchange.exchange_requests([b],1,lambda _:gathered,36)
  assert owners==other_owners==(0,)
  assert not parallel and not other_parallel
  assert complete and not other_complete and not second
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
  monkeypatch.setattr(exchange,'_declarations',registry)
  a,b=request(10,8),request(20,8)
  threads=18 if difference=='parallelism'else 36
  gathered=[payload([a],0,36),payload([b],1,threads)]
  for rank,requests,nthreads in [(0,[a],36),(1,[b],threads)]:
    selected,owners,complete,parallel=exchange.exchange_requests(requests,rank,lambda _:gathered,nthreads)
    assert owners==(0,1) and len(selected)==1 and complete
    assert not parallel
    assert selected[0].operator is requests[0].operator


def test_union_deduplicates_equal_shapes_across_all_ranks(monkeypatch):
  monkeypatch.setattr(exchange,'_declarations',{h:declaration()for h in range(1,5)})
  requests=[[request(h,8)]for h in range(1,5)]
  gathered=[payload(r,i,36)for i,r in enumerate(requests)]
  selected,owners,_,_=exchange.exchange_requests(requests[0],0,lambda _:gathered,36)
  assert owners==(0,)and len(selected)==1


@pytest.mark.parametrize('configured, expected', [
    (None, [2]), ('3-4', [3, 4]), ('2-7', None), ('3-4-5', None)])
def test_compiler_grant_validates_effective_precompile_cpus(monkeypatch, configured, expected):
  monkeypatch.setattr(exchange.sys, 'platform', 'linux')
  monkeypatch.setattr(exchange.os, 'sched_getaffinity', lambda _pid: {2, 3, 4})
  monkeypatch.setenv('VECOPS_BUILD_CPU_LIST', '2')
  if configured is None:
    monkeypatch.delenv('VECOPS_PRECOMPILE_CPU_LIST', raising=False)
  else:
    monkeypatch.setenv('VECOPS_PRECOMPILE_CPU_LIST', configured)
  result = exchange.compiler_grant(SimpleNamespace(concurrent=True, parallelism=4))
  assert result == (None if expected is None else {'cpus': expected, 'jobs': len(expected)})


@pytest.mark.parametrize('eligible', ['disjoint', 'overlap', 'compiler_override'])
def test_parallel_owners_require_disjoint_grants_and_keep_operator_shapes_together(monkeypatch, eligible):
  registry = {10:declaration('copy'), 11:declaration('negate'),
              20:declaration('copy'), 21:declaration('negate')}
  if eligible == 'compiler_override':
    registry[20].compiler.environment['VECOPS_BUILD_CPU_LIST'] = '1,2'
  monkeypatch.setattr(exchange, '_declarations', registry)
  requests = [[request(10,8), request(11,4)], [request(20,3), request(21,4)]]
  grants = [dict(cpus=[0,1],jobs=2), dict(cpus=[1,2] if eligible == 'overlap' else [2,3],jobs=2)]
  gathered = [payload(rows, rank, 36, grants[rank]) for rank, rows in enumerate(requests)]
  first, owners, complete, parallel = exchange.exchange_requests(requests[0], 0, lambda _:gathered, 36)
  second, second_owners, second_complete, second_parallel = exchange.exchange_requests(
      requests[1], 1, lambda _:gathered, 36)
  assert owners == second_owners and parallel == second_parallel
  assert not second_complete
  assert [tuple(req.call.arguments.values[0].sizes) for req in first if req.operator._handle == 10] == [(8,), (3,)]
  if eligible == 'disjoint':
    assert parallel and owners == (0,1) and not complete
    assert len(first) == 2 and [req.operator._handle for req in second] == [21]
  else:
    assert not parallel and owners == (0,) and complete
    assert len(first) == 3 and not second


@pytest.mark.parametrize('keys', [('z', 'a'), ('a', 'z')])
def test_equal_size_owners_follow_encounter_order_across_artifact_key_changes(keys):
  first, second = keys
  payload = dict(version=1, parallelism=36, stable_owner_order=True, operators=keys,
                 requests=[dict(operator=key, key=key) for key in keys])
  assert exchange._assign_owners([payload, payload], (2, 2)) == {
      (36, first): 0, (36, second): 1}


def test_parallel_owners_use_legacy_order_with_an_older_peer():
  payload = dict(version=1, parallelism=36, operators=['z', 'a'],
                 requests=[dict(operator=key, key=key) for key in ['z', 'a']])
  assert exchange._assign_owners([dict(payload, stable_owner_order=True), payload], (2, 2)) == {
      (36, 'a'): 0, (36, 'z'): 1}
