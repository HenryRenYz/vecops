# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Construction, observation, adapter and retirement boundaries."""
from concurrent.futures import ThreadPoolExecutor
import os
from threading import Barrier
from unittest.mock import patch

import pytest
import torch

from vecops import BuildSession, _compiler, _installation, _precompile, _thread_pool
from vecops.graph import GraphCapture
from vecops.graph.torch import (metadata_mode, mark_graph_outputs, record_torch, register_inputs,
                                register_module_state)


def test_paths_are_rechecked_only_at_publication(tmp_path, monkeypatch):
  target = tmp_path / 'headers'
  target.mkdir()
  other = tmp_path / 'other'
  other.mkdir()
  root = tmp_path / 'root'
  root.symlink_to(target)
  for name in _compiler._INCLUDE_PATH_ENV:
    monkeypatch.delenv(name, raising=False)
  monkeypatch.setenv('CPATH', os.pathsep.join((str(root), '', 'second')))
  monkeypatch.setenv('CXXFLAGS', '')
  resolve = _compiler._absolute_include_path
  with patch.object(_compiler, '_absolute_include_path', wraps=resolve) as observed:
    with BuildSession(concurrent=False) as session:
      for _ in range(64):
        _compiler.Compiler()
      assert observed.call_count == 3
      session.seal()
      assert observed.call_count == 6
  with pytest.raises(RuntimeError, match='build inputs changed'):
    with BuildSession(concurrent=False) as session:
      _compiler.Compiler()
      root.unlink()
      root.symlink_to(other)
      session.checkpoint()


def test_collector_belongs_to_one_recorder():
  barrier = Barrier(2)
  def observe():
    with _precompile.collect_compile_requests() as own:
      barrier.wait(timeout=10)
      assert _precompile.current_collector() is own
      return own
  with ThreadPoolExecutor(2) as pool:
    a, b = pool.submit(observe), pool.submit(observe)
    assert a.result() is not b.result()
  with BuildSession() as session, _precompile.collect_compile_requests():
    assert session.submit('probe', _precompile.current_collector).result() is None


def test_target_changes_within_build(monkeypatch):
  seen = []
  def target():
    return os.environ['VECOPS_TARGET_ARCH']
  monkeypatch.setattr(_installation, '_runtime_cache_identity', lambda: seen.append(target()) or target())
  with BuildSession(concurrent=False):
    for label in ('Native', 'Other', 'Native'):
      monkeypatch.setenv('VECOPS_TARGET_ARCH', label)
      assert _installation.runtime_cache_identity() == label
  assert seen == ['Native', 'Other']


def test_deployment_includes_wider_and_capped_widths(monkeypatch):
  monkeypatch.setenv('VECOPS_NUM_THREADS', '12')
  monkeypatch.setattr(torch, 'get_num_threads', lambda: 1)
  monkeypatch.setattr(_thread_pool, 'cpu_thread_pool_capacity', lambda: 8)
  assert _thread_pool.deployment_widths([17, 2]) == [1, 2, 8, 12, 17]
  for invalid in ([], [0], [True], [2**32]):
    with pytest.raises(ValueError):
      _thread_pool.deployment_widths(invalid)


@pytest.mark.parametrize('lazy', [False, True])
@pytest.mark.parametrize('usage', ['output', 'dispatch', 'overlap', 'real-overlap'])
def test_state_registration_separates_proxy_and_residency(lazy, usage):
  owner = torch.nn.Module()
  owner.register_parameter('weight', torch.nn.Parameter(torch.arange(16.)))
  owner.register_buffer('view', owner.weight.detach()[2:7])
  owner.register_buffer('unused', torch.ones(3))
  real_view = owner.weight.detach()[1:6]
  with torch.inference_mode(), metadata_mode() as mode, GraphCapture() as capture:
    if usage.endswith('overlap'):
      formal = mode.from_tensor(real_view if usage == 'real-overlap' else owner.weight.detach()[1:6])
      register_inputs(capture, formal)
    register_module_state(capture, owner, fake_mode=mode, lazy=lazy)
    assert mode.known_proxy(owner.view) is None
    if usage == 'output':
      mark_graph_outputs(capture, (owner.view,))
      assert capture.outputs == [capture.tensor_id(owner.view)]
    elif usage == 'dispatch':
      with record_torch(capture):
        result = owner.view.view(5)
    weight = capture.tensors[capture.tensor_id(owner.weight)]
    view = capture.tensors[capture.tensor_id(owner.view)]
    assert weight.read_only and weight.persistent and view.persistent
    assert weight.storage_id == view.storage_id
    if usage != 'output':
      alias = formal if usage.endswith('overlap') else result
      assert capture.tensors[capture.tensor_id(alias)].storage_id == weight.storage_id
    assert mode.known_proxy(owner.unused) is None
    assert (capture._object_entry(owner.unused) is None) == lazy


def test_graph_provider_is_selected_after_eager_registration(monkeypatch):
  """A Torch registration must not split a later native execution team."""
  from vecops import _schema_bridge as bridge
  from types import SimpleNamespace
  operator = SimpleNamespace(_handle=77)
  registration = SimpleNamespace(materialized=True, execution_pool=100, operator=operator,
                                 _replay_contract=((), ()))
  monkeypatch.setitem(bridge._registrations, ('test', 'scoped_pool'), registration)
  function = SimpleNamespace(_schema=SimpleNamespace(name='test::scoped_pool'))
  pools = []
  plans = SimpleNamespace(describe=lambda _h, _v, _s, pool: pools.append(pool))
  monkeypatch.setenv("VECOPS_THREAD_POOL", "native")
  native_pool = bridge._thread_pool_pointer(torch).value
  for provider in ('torch', 'native', 'torch'):
    monkeypatch.setenv('VECOPS_THREAD_POOL', provider)
    bridge.prepare_replay_plan(function, (), None, describe_only=True, graph_executables=plans)
  assert pools == [100, native_pool, 100]
  assert registration.execution_pool == 100


def test_lifted_temporaries_do_not_extend_the_lifetime_of_real_storage_keys():
  from vecops.graph.torch import _storage_identity, register_tensor
  # A real factory input may be released before the fake result. If its
  # storage key remains live via that result the next factory can alias it.
  owner = torch.nn.Module()
  owner.register_buffer('unused', torch.ones(1))
  source = torch.arange(12)
  with torch.inference_mode(), metadata_mode() as mode, GraphCapture() as capture:
    register_module_state(capture, owner, fake_mode=mode)
    key = _storage_identity(source)
    original = register_tensor(capture, source, external=True)
    proxy = mode.from_tensor(source)
    assert _storage_identity(proxy) not in capture._storage_keys
    del source
    assert capture._storage_live_objects[capture.tensors[original].storage_id] == 0
    assert key not in capture._state_storage_keys
    with record_torch(capture):
      values = [torch.tensor([[i, i]] * n).view(n, 2) for i, n in enumerate([4, 37, 1, 16])]
    ids = {capture.tensors[capture.tensor_id(v)].storage_id for v in values}
    assert len(ids) == len(values)
  capture.finish()


@pytest.mark.parametrize('layers', [1, 8, 64, 256])
@torch.inference_mode()
def test_structured_state_rows_only_record_one_body(layers):
  from vecops.graph import scan, ScanRows
  from vecops.graph._metadata import bind_metadata

  class Model(torch.nn.Module):
    def __init__(self):
      super().__init__()
      self.weights = torch.nn.ParameterList([
          torch.nn.Parameter(torch.full((2,), float(i + 1)), requires_grad=False)
          for i in range(layers)])
      self.observed = 0

    def forward(self, initial):
      def step(carry, row):
        self.observed += 1
        return carry + row
      return scan(step, initial, ScanRows(tuple(self.weights)))

  owner, value = Model(), torch.ones(2)
  capture = GraphCapture("layer-rows")
  with metadata_mode() as mode:
    capture.capture_torch_metadata(owner, mode.from_tensor(value))
  assert owner.observed == 1
  bind_metadata(capture, (value,))
  replay = capture.compile_torch()
  try:
    torch.testing.assert_close(replay(value), value + layers * (layers + 1) // 2)
    assert owner.observed == 1
  finally:
    replay.close()
