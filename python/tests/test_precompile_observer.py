# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Compile discovery can expose Torch metadata before a bridge exists."""
from types import SimpleNamespace

import pytest
import torch
import vecops
from vecops import _precompile, _schema_bridge
from vecops.graph.torch import tensor_metadata


def test_storage_free_observer_preserves_memory_graph_and_restores_on_failure(monkeypatch):
  definition=vecops.KernelDef('observer::run',[
      vecops.TensorDef('A',[4],[1],dtype=vecops.float32),
      vecops.TensorDef('C',[4],[1],dtype=vecops.float32,access=vecops.TensorAccess.output),
  ])._native()
  registration=SimpleNamespace(source=None,name='run')
  wrapper=_schema_bridge._public_wrapper('observer','run',definition,
      SimpleNamespace(_handle=123),None,registration,[False],[None])
  def compile_batch(requests,**kwargs):
    return _precompile.PrecompileResult(len(requests),len(requests),1,0.)
  monkeypatch.setattr(_precompile,'compile_batch',compile_batch)
  monkeypatch.setattr(_schema_bridge,'compile_pending_torch_bridges',lambda **kwargs:0)
  def model(x):
    out=torch.empty_like(x)
    return wrapper(x,out)
  x=torch.ones(4)
  baseline=vecops.precompile(model,x,capture_graph=True,graph_name='observer')
  seen=[]
  def observe(registration,arguments):
    seen.append((registration.name,tuple(tensor_metadata(x)for x in arguments)))
  result=vecops.precompile(model,x,capture_graph=True,graph_name='observer',
                          _torch_call_observer=observe)
  assert len(seen)==1 and seen[0][0]=='run'
  assert all(m.shape==(4,)for m in seen[0][1])
  assert result.graph.dumps()==baseline.graph.dumps()
  assert result.collected==result.prepared==1
  def reject(*args):raise RuntimeError('observer failed')
  with pytest.raises(RuntimeError,match='observer failed'):
    vecops.precompile(model,x,_torch_call_observer=reject)
  assert not vecops.is_precompiling()
  assert vecops.precompile(model,x).prepared==1


@pytest.mark.parametrize('all_hit',[True,False])
def test_discovery_hit_requires_all_rank_agreement(monkeypatch,all_hit):
  from contextlib import contextmanager
  from torch._subclasses.fake_tensor import is_fake
  observed=[]
  recording=False
  def model(x):
    assert recording
    observed.append(is_fake(x));return x+1
  class Cache:
    hit=False
    discarded=False
    saved=False
    def load(self,collector):self.hit=True;return None
    def discard(self,collector):self.hit=False;self.discarded=True
    def save(self,collector,graph):self.saved=True
    def stats(self):return dict(hit=self.hit)
  cache=Cache()
  def exchange(_phase, value):
    assert not recording
    assert not is_fake(torch.tensor(0))
    return [True,all_hit]if isinstance(value,bool)else[value,value]
  @contextmanager
  def discovery_scope():
    nonlocal recording
    assert cache.discarded
    recording=True
    try:
      yield
    finally:
      recording=False
  monkeypatch.setattr(_precompile,'compile_batch',lambda requests,**kwargs:
      _precompile.PrecompileResult(len(requests),len(requests),1,0.))
  monkeypatch.setattr(_schema_bridge,'_load_pending_torch_bridges',lambda **kwargs:())
  result=vecops.precompile(model,torch.ones(2),capture_graph=True,
      prepare_rank=0,
      prepare_exchange=exchange,_discovery_cache=cache,_discovery_scope=discovery_scope)
  if all_hit:
    assert cache.hit and not cache.discarded and not cache.saved
    assert observed==[] and result.graph is None
    return
  assert cache.discarded and cache.saved and not cache.hit
  assert observed==[True]and result.graph is not None


@pytest.mark.parametrize('peer', [(True, True), (True, False), (False, False)])
def test_native_manifest_requires_unanimous_restore_mode(monkeypatch, peer):
  published = {}
  traces = []
  registrations = {('manifest', 'example'): object()}

  class Cache:
    hit = True
    native_manifest = registrations, 3

    def load(self, collector):
      assert not collector.requests

    def discard(self, collector):
      self.hit = False
      self.native_manifest = None

    def save(self, collector, graph):
      assert not self.hit

    def stats(self):
      return {'hit': self.hit}

  def exchange(_phase, local):
    return [local, peer] if isinstance(local, tuple) else [local, local]

  def slow_prepare(requests, *_):
    assert not requests
    return _precompile.PrecompileResult(0, 0, 0, 0.)

  monkeypatch.setattr(_precompile, '_prepare_distributed', slow_prepare)
  monkeypatch.setattr(_schema_bridge, 'publish_manifest_registrations', published.update)
  monkeypatch.setattr(_schema_bridge, '_load_pending_torch_bridges', lambda: ())
  result = vecops.precompile(lambda x: traces.append(x), torch.ones(2),
      prepare_rank=0, prepare_exchange=exchange, _discovery_cache=Cache())
  if peer == (True, True):
    assert not traces
    assert published == registrations
    assert result.prepared == 3
    assert not result._artifact_requests
  else:
    assert len(traces) == 1
    assert not published
    assert result.prepared == 0


@pytest.mark.parametrize('local_missing, remote_missing', [
    (False, False), (True, True), (False, True)])
def test_distributed_preparation_exchanges_and_builds_only_misses(
    monkeypatch, local_missing, remote_missing):
  from vecops import _prepare_exchange

  hit, miss = object(), object()
  requests = (hit, miss)
  probes, exchanges, builds, witnesses = [], [], [], []

  def load(batch, parallelism):
    assert parallelism == 36
    probes.append(batch)
    return (miss,) if len(probes) == 1 and local_missing else ()

  def exchange_status(_phase, value):
    peer = value.copy()
    if 'native_misses' in peer:
      peer['native_misses'] = int(remote_missing)
    return [value, peer]

  def share_cache(batch, rank, exchange):
    witnesses.append(batch)
    return {'/shared-cache': ('domain',)}

  def exchange_misses(batch, rank, exchange, execution_parallelism, **kwargs):
    exchanges.append(batch)
    assert kwargs['build_grant'] is None
    assert kwargs['cache_domains'] == {'/shared-cache': ('domain',)}
    assert kwargs['available'] == requests
    return ((batch, (0,), False, None, {}) if local_missing else ((), (1,), False, None, {}))

  monkeypatch.setattr(_precompile, '_load_cached_requests', load)
  monkeypatch.setattr(_schema_bridge, '_load_pending_torch_bridges', lambda **kwargs: ())
  monkeypatch.setattr(_prepare_exchange, 'compiler_grant', lambda session: None)
  monkeypatch.setattr(_prepare_exchange, 'shared_cache_domains', share_cache)
  monkeypatch.setattr(_prepare_exchange, 'exchange_requests', exchange_misses)
  monkeypatch.setattr(_precompile, 'compile_batch', lambda batch, **kwargs: builds.append(batch))

  result = _precompile._prepare_distributed(requests, 0, exchange_status, 1, 36)
  assert result.prepared == len(requests)
  assert probes == [requests] + ([(miss,) if local_missing else ()] if remote_missing else [])
  assert exchanges == ([(miss,) if local_missing else ()] if remote_missing else [])
  assert builds == ([(miss,)] if local_missing else [])
  assert witnesses == ([requests] if remote_missing else [])

def test_distributed_cache_hit_resolves_deferred_operator_before_bridge_probe(monkeypatch):
  # Independent tasks may complete in either order. Keep real session
  # accounting and perturb only the order of the ready work.
  def reverse_ready(tasks):
    results = {name: action() for name, action in reversed(tasks)}
    return [results[name] for name, _ in tasks]

  request = object()
  resolved = False
  registered = False

  def restore(requests, parallelism):
    nonlocal resolved
    assert requests == (request,)
    assert parallelism == 6
    resolved = True
    return ()

  def load_bridge():
    nonlocal registered
    if resolved:
      registered = True
    return ()

  monkeypatch.setattr(_precompile, '_load_cached_requests', restore)
  monkeypatch.setattr(_schema_bridge, '_load_pending_torch_bridges', load_bridge)
  with vecops.BuildSession(parallelism=1) as session:
    monkeypatch.setattr(session, 'run_tasks', reverse_ready)
    result = _precompile._prepare_distributed((request,), 0, lambda _phase, status: [status], 1, 6)
  assert result.prepared == 1
  assert registered
