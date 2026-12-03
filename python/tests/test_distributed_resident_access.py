# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Borrowed resident plans preserve the consumer's output access contract."""
from types import SimpleNamespace
import pytest
import torch
from vecops import _schema_bridge
from vecops.distributed import _resident


@pytest.fixture(autouse=True)
def isolate_action_registry(monkeypatch):
  monkeypatch.setattr(_schema_bridge, '_replay_action_pairs', {})


@pytest.mark.parametrize('kind,routes', [('all_gather', True), ('all_to_all', False)])
def test_resident_routing_uses_live_plan_kind(monkeypatch, kind, routes):
  from vecops import distributed
  from vecops.distributed import _routing, _template

  class Group:
    pass

  group, transport, planner = Group(), object(), object()
  providers = {}
  monkeypatch.setattr(_schema_bridge, 'register_replay_plan_provider', providers.__setitem__)
  monkeypatch.setattr(_template, '_plans', {})
  monkeypatch.setattr(distributed, 'backend', lambda selected: transport if selected is group else None)
  monkeypatch.setattr(_routing, 'for_backend', lambda selected: planner if selected is transport else None)
  monkeypatch.setattr(_template, 'group_contract', lambda _: pytest.fail('serialized group attestation rebuilt'))
  operation = 'vecops_comm::run'
  _template.remember(operation, 27, group, kind=kind, options={})
  module = SimpleNamespace(resident_plan=lambda *_args: SimpleNamespace(abi_address=31),
                           reduction_workers=lambda *_args: (0, False))
  _resident.install(module)
  metadata = SimpleNamespace(shape=(2, 3), strides=(3, 1), dtype='torch.bfloat16', device='cpu')

  lease, flags, _, _ = providers[operation](
      SimpleNamespace(_schema=SimpleNamespace(name=operation)),
      (27, [object()], [object()]), lambda _: metadata, describe_only=True)
  assert flags == [2, 1]
  assert lease.kind == kind
  assert lease.route_planner is (planner if routes else None)


@pytest.mark.parametrize('access',[2,3])
def test_borrowed_output_preserves_declared_access(monkeypatch,access):
  providers={}
  monkeypatch.setattr(_schema_bridge,'register_replay_plan_provider',lambda name,fn:providers.update({name:fn}))
  lib=torch.library.Library('vecops_test_resident_access_'+str(access),'DEF')
  lib.define('consumer(Tensor addresses, Tensor(a!) output) -> ()')
  addresses=torch.empty(2,dtype=torch.int64)
  nested=SimpleNamespace(abi_address=10)
  monkeypatch.setattr(_schema_bridge,'prepare_replay_plan',lambda *args,**kwargs:(nested,[1,access],[0,0],[]))
  module=SimpleNamespace(resident_consumer_info=lambda identity:(lib.ns+'::consumer',addresses,[]),
                         resident_plan=lambda *args:SimpleNamespace(abi_address=11))
  _resident.install(module)
  metadata=SimpleNamespace(shape=(2,3),strides=(3,1),dtype='torch.bfloat16',device='cpu')
  lease,flags,_,_=providers['vecops_comm::consume'](
      SimpleNamespace(_schema=SimpleNamespace(name='vecops_comm::consume')),
      (17,object(),object()),lambda ref:metadata)
  assert flags==[access,1]
  assert lease.consumer[0] is nested
