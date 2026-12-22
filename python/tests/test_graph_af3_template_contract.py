# SPDX-FileCopyrightText: 2026 HenryRenYz and af3-torchneo contributors
# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""Prepared-template coverage adapted from AF3-TorchNeo tests."""

import pytest
import torch

from vecops.graph import GraphCapture
from vecops.graph.torch import metadata_mode


def test_eager_workspace_records_cold_schema_and_rebinds_each_scalar(monkeypatch):
  from types import SimpleNamespace as Record
  from vecops import _schema_bridge
  from vecops.graph.metadata_regions import MetadataRegions

  regions = MetadataRegions()
  registration = Record(library='test', name='workspace', torch_op=[None])
  with metadata_mode():
    value = torch.empty(3, 2).transpose(0, 1)
    for scale in (2, 3, 2):
      regions.observe_native(registration, (value, scale))
  operation = Record(_schema='test::workspace')
  registration.torch_op[0] = operation
  continuation = regions.for_state_rebind()
  requests = []

  def describe(op, arguments, metadata, *, describe_only, for_eager):
    assert describe_only and for_eager and op is operation
    layout, scale = arguments
    assert not isinstance(layout, torch.Tensor)
    requirements = metadata(layout)
    assert (requirements.shape, requirements.strides) == ((2, 3), (1, 2))
    requests.append(scale)
    return Record(),

  monkeypatch.setattr(_schema_bridge, 'prepare_replay_plan', describe)
  for capture in (regions, continuation):
    with metadata_mode():
      workspace, _ = capture.prepare(None)
    plans = workspace.describe()
    assert len(plans) == 2
    assert [plan.model_calls for plan in plans] == [2, 1]
  assert requests == [2, 3, 2, 3]


def test_serialized_eager_template_rebinds_state_and_input_views_in_new_process(tmp_path):
  import json
  import subprocess
  import sys

  import numpy as np
  from vecops.graph._template import export_capture

  value = torch.arange(8.)
  overlapping = torch.from_numpy(value.numpy()[2:6])
  assert np.shares_memory(overlapping.numpy(), value.numpy())

  class Affine(torch.nn.Module):
    def forward(self, x):
      return x + self.bias, self.window

  model = Affine()
  model.register_buffer('bias', torch.arange(8.))
  model.window = overlapping
  capture = GraphCapture('input-view')
  with torch.inference_mode():
    capture.capture_torch(model, value)
    del model.window
    payload = export_capture(capture, model, (value,))
  path = tmp_path / 'graph.json'
  path.write_text(json.dumps(payload))
  subprocess.run([sys.executable, '-c', '''\
import json
from pathlib import Path
import sys
import torch
from vecops.graph import GraphCapture
from vecops.graph._template import restore_capture

model = torch.nn.Module()
model.register_buffer('bias', torch.full((8,), 9.))
packet = json.loads(Path(sys.argv[1]).read_text())
current = torch.arange(8.) + 5
with torch.inference_mode():
    restored = restore_capture(GraphCapture('rebound'), packet, model, (current,))
    program = restored.compile_torch(borrow_readonly_state=True)
    result, view = program(current)
    torch.testing.assert_close(result, current + 9, rtol=0, atol=0)
    torch.testing.assert_close(view, current[2:6], rtol=0, atol=0)
    assert view.data_ptr() == current[2:].data_ptr()
    try:
        restore_capture(GraphCapture('wrong-layout'), packet, model, (current.view(2, 4),))
    except ValueError as error:
        assert 'metadata' in str(error)
    else:
        raise AssertionError('template accepted a changed tensor layout')
''', str(path)], check=True, timeout=120)


def test_serialized_eager_template_rejects_changed_input_alias_group():
  from vecops.graph._template import export_capture, restore_capture

  value = torch.arange(8.)
  left, right = value, value.view_as(value)
  capture = GraphCapture('input-alias-group')
  owner = torch.nn.Module()
  with torch.inference_mode():
    capture.capture_torch(torch.add, left, right)
    payload = export_capture(capture, owner, (left, right))
    with pytest.raises(ValueError, match='alias contract'):
      restore_capture(GraphCapture('split-storage'), payload, owner,
                      (left.clone(), right.clone()))


def test_verified_pointwise_recipe_reuses_selection_and_checks_execution_policy(monkeypatch):
  import json
  from vecops.graph import _pointwise_plan, template_cache
  from vecops.graph._template import export_capture, restore_capture

  class Affine(torch.nn.Module):
    def __init__(self, bias):
      super().__init__()
      self.register_buffer('bias', torch.full((32,), bias))

    def forward(self, x):
      return (x + self.bias).square()

  inputs = (torch.arange(32.),)
  owner = Affine(2.)
  options = dict(native_pointwise=True, borrow_outputs=True, borrow_readonly_state=True)
  with torch.inference_mode():
    capture = GraphCapture('cold-pointwise')
    capture.capture_torch(owner, *inputs)
    capture.compile_torch(**options)
    payload = export_capture(capture, owner, inputs)
    payload['program_digest'] = template_cache.program_digest(
        capture._torch_replay_tape, capture._torch_execution_graph)
    payload['pointwise_recipe'] = capture._pointwise_recipe
    payload = json.loads(json.dumps(payload))

    rebound, current = Affine(7.), (inputs[0] * 3,)
    for verified in (False, True):
      restored = restore_capture(GraphCapture('warm-pointwise'), payload, rebound, current)
      if verified:
        restored._program_digest = payload['program_digest']
        restored._stage_key = 'verified-parent'
      with monkeypatch.context() as guard:
        def unexpected_selection(*_args, **_kwargs):
          pytest.fail('restoring a matching recipe selected operators again')

        def unexpected_contract(*_args, **_kwargs):
          pytest.fail('a verified parent must supply the tape identity')

        guard.setattr(_pointwise_plan, 'select_kernel', unexpected_selection)
        if verified:
          guard.setattr(template_cache, 'program_digest', unexpected_contract)
        program = restored.compile_torch(**options)
      assert restored._pointwise_recipe_hit
      torch.testing.assert_close(program(*current), rebound(*current), rtol=0, atol=0)

    mismatch = restore_capture(GraphCapture('changed-policy'), payload, rebound, current)
    mismatch._program_digest = payload['program_digest']
    mismatch._stage_key = 'verified-parent'
    mismatch.compile_torch(**dict(options, borrow_outputs=False))
    assert not mismatch._pointwise_recipe_hit


def test_replay_communication_placement_uses_rebound_alias(monkeypatch):
  from types import SimpleNamespace as Row
  from vecops.graph import _replay

  observed = []
  collective = Row(placement_paths=('0:1',), configure_tensor_placements=observed.append)
  plan = object.__new__(_replay.TorchGraphPlan)
  before, after = _replay._Ref('original'), _replay._Ref('replacement')
  plan._compiled = False
  plan.capture = Row(_torch_replay_tape=Row(instructions=[Row(arguments=((None, before),))]))
  plan.execution = Row(tensors={after.id: Row(storage_id='current-backing')})
  plan.native_rewrites = {}
  plan.prepared_cache = {0: (collective,)}
  plan.shared_sites = ()
  plan.replacements = {before.id: after}
  prepared = Row(runtime=object(), view=Row(allocatable_pools=()), program=Row(call_bindings={}),
                 describe_planned_placement=None, allocation_round=0)
  monkeypatch.setattr(_replay, '_communication_placement',
                      lambda tensor, *_args: {'id': tensor.id})
  assert plan.configure_communication_placements(prepared) == {'current-backing'}
  assert observed == [{'0:1': {'id': 'replacement'}}]


@pytest.mark.parametrize('mistake', [None, 'site', 'count'])
def test_route_compilation_batches_automatic_sites_and_checks_order(mistake):
  import json
  from types import SimpleNamespace
  from vecops.distributed._routing import RoutePlanner

  class Store:
    writes = reads = 0
    def set(self, key, payload):
      self.writes += 1
      self.rows = json.loads(payload)
    def get(self, key):
      self.reads += 1
      rows = [row[:] for row in self.rows]
      if key.endswith('/1'):
        if mistake == 'site':
          rows[-1][1] += 1
        elif mistake == 'count':
          rows.pop()
        else:
          rows[-1][-1] = 1 << 21
      return json.dumps(rows).encode()

  planner = RoutePlanner.__new__(RoutePlanner)
  planner.store, planner.ordinal, planner.rank, planner.size = Store(), 0, 0, 2
  planner.records, planner.policy = [], {}
  planner.compiler = SimpleNamespace(topology=SimpleNamespace(partitions=[0, 1]))
  leases = [SimpleNamespace(logical_site=i, input_bytes=64, kind='borrowed-consumer',
                            native=SimpleNamespace(route_modes=[])) for i in range(64)]
  if mistake:
    with pytest.raises(ValueError, match='differs'):
      planner.configure_batch(leases)
  else:
    planner.configure_batch(leases)
    assert leases[-1].routing['quality'] == 'incomplete'
    assert leases[0].routing['quality'] == 'reference'
  assert planner.store.writes == 1 and planner.store.reads == 2
