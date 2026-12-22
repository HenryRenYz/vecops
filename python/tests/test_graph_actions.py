# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Resident effects dispatch native control and data onto their declared actors."""
import ctypes
from pathlib import Path
from types import SimpleNamespace

import pytest


def test_graph_action_batch_agrees_order_and_keeps_per_action_fallback(monkeypatch):
  import torch.distributed as dist
  import vecops.distributed as vd
  from vecops.graph._preparation import ActionCandidate, GraphPreparation

  preparation = object.__new__(GraphPreparation)
  preparation.group, preparation.members = object(), frozenset((0, 1))
  votes, broadcasts = [], []

  def agree(stage, ready):
    votes.append(stage)
    return ready

  def broadcast(value, *, src, group):
    assert group is preparation.group
    broadcasts.append(src)
    return value if src == 0 else [False, True, True]

  monkeypatch.setattr(preparation, 'agree', agree)
  monkeypatch.setattr(dist, 'get_rank', lambda _: 0)
  monkeypatch.setattr(vd, 'broadcast_metadata', broadcast)
  candidates = tuple(ActionCandidate(preparation.group, ('publication', index), ready, None, None)
                     for index, ready in enumerate((True, False, True)))
  assert preparation.agree_actions(candidates) == (False, False, True)
  assert broadcasts == [0, 1]
  assert votes[1] == ('action-batch-contract', tuple(value.signature for value in candidates))


@pytest.fixture(scope='module')
def native_fixture():
  import torch
  from torch.utils.cpp_extension import load
  source = Path(__file__).with_name('graph_action_fixture.cpp')
  include = source.parents[2] / 'include'
  library = load(name='vecops_test_action_fixture', sources=[str(source)],
                 extra_include_paths=[str(include)], extra_cflags=['-std=c++20', '-O1'],
                 is_python_module=False)
  torch.library.register_fake('vecops_test_action::submit',
                              lambda destination, source: destination.new_empty(1, dtype=torch.uint8))
  for name in ('wait', 'grid', 'gap'):
    torch.library.register_fake(f'vecops_test_action::{name}', lambda *args: None)
  fixture = ctypes.CDLL(library)
  fixture.action_fixture_plan.argtypes = [ctypes.c_int, ctypes.c_bool]
  fixture.action_fixture_plan.restype = ctypes.c_void_p
  fixture.action_fixture_optional_submit.argtypes = [ctypes.c_bool]
  fixture.action_fixture_optional_submit.restype = ctypes.c_void_p
  fixture.action_fixture_reset.argtypes = [ctypes.c_bool,ctypes.c_bool,ctypes.c_bool]
  fixture.action_fixture_reset.restype = None
  fixture.action_fixture_fail_poll.argtypes = []
  fixture.action_fixture_fail_poll.restype = None
  fixture.action_fixture_stat.argtypes = [ctypes.c_uint]
  fixture.action_fixture_stat.restype = ctypes.c_uint
  return fixture


def prepare(monkeypatch, fixture, invalid_pool=False, *, split=False, hazard=False, views=False,
            scratch_aux=False, return_capture=False, input_override=None,
            overlap=False, view_while_live=False, optional_grid=None, alias_receipts=None,
            unrelated_view=False, bound_alias=None, bitcast_alias=False, unknown_effect=False,
            boxed_view=None, fresh_target=False, factory_out=False, structured=False,
            row_operand=None):
  import torch
  from vecops import _schema_bridge
  from vecops import graph
  monkeypatch.setattr(_schema_bridge, '_replay_action_pairs', {})
  monkeypatch.setattr(_schema_bridge, '_replay_plan_providers', {})
  ops = torch.ops.vecops_test_action

  binding={'bank':0}
  def lease(role, paths, action=None):
    address = (fixture.action_fixture_optional_submit(optional_grid)
               if role==1 and optional_grid is not None else
               fixture.action_fixture_plan(80*binding['bank']+role,invalid_pool and role==1))
    result=SimpleNamespace(
        abi_address=address,
        argument_paths=paths, graph_action_name=action, buffer_requirements=(),
        graph_action_metadata=([{'test_copy_bytes':24}] if action=='test.await' else None),
        activate_buffers=lambda *_: None)
    if action and alias_receipts is not None:
      result.bind_graph_action_aliases=lambda relations: alias_receipts.append((action,relations))
    return result

  pair_rows={}
  grid_rows={}
  def pair(start, wait, describe, *, describe_only=False):
    assert describe_only and len(start) == 2 and len(wait) == 3
    assert describe(start[0]).shape == (6,)
    row=pair_rows.setdefault(start[0].id,len(pair_rows)) if overlap else 0
    return ((lease(5*row+1, ('0', '1'), 'test.submit'), [2, 1], [0, 0], []),
            (lease(5*row+3, ('1', '2'), 'test.await'), [2, 1], [0, 0], []))

  def grid(_fn, arguments, describe, *, describe_only=False):
    assert describe(arguments[0]).shape == (6,)
    role=arguments[2]
    positions=grid_rows.setdefault(role,{})
    row=positions.setdefault(arguments[0].id,len(positions)) if overlap else 0
    return lease(5*row+role, ('0', '1')), [2, 1], [0, 0], []

  _schema_bridge.register_replay_action_pair('vecops_test_action::submit', 'vecops_test_action::wait', pair)
  _schema_bridge.register_replay_plan_provider('vecops_test_action::grid', grid)

  if bound_alias is True:
    bound_alias = torch.zeros(8, dtype=torch.int32)

  def function(source, target, auxiliary, output):
    if views:
      source,target,auxiliary,output = (t[1:7] for t in (source,target,auxiliary,output))
    if bound_alias is not None:
      auxiliary = bound_alias[1:7]
    if bitcast_alias:
      auxiliary = auxiliary.view(torch.float32)
    if unrelated_view:
      output=output.view(2,3).view(6)
    if scratch_aux:
      auxiliary=torch.empty_like(auxiliary)
    if fresh_target:
      target=torch.empty_like(target).view(2,3).view(6)
    if boxed_view:
      reshaped = auxiliary.view(2,3).t()
      if boxed_view!='copy':
        reshaped = reshaped.contiguous()
      if boxed_view=='unknown-layout':
        reshaped = reshaped+1
    ops.grid(source,source,0)
    ticket=ops.submit(target,source)
    if factory_out:
      torch.empty(target.shape, out=target)
    if fresh_target:
      # A boxed ATen read may overlap the prepared transfer's lifetime.
      independent=auxiliary.clone()
    if boxed_view:
      if boxed_view=='reshape-as':
        reshaped = torch.ops.aten.reshape_as.default(reshaped,target)
      elif boxed_view=='view':
        reshaped = torch.ops.aten.view.default(reshaped,[6])
      else:
        reshaped = torch.ops.aten.reshape.default(reshaped,[6])
      if boxed_view=='consumer':
        ops.gap(reshaped)
      elif boxed_view=='native-consumer':
        ops.grid(output,reshaped,2)
    if unknown_effect:
      auxiliary = auxiliary + 1
    consuming=target.view_as(target) if view_while_live else target
    if split:
      ops.gap(target if hazard else auxiliary)
    else:
      ops.grid(auxiliary,target if hazard else auxiliary,2)
    ops.wait(ticket,target,source)
    ops.grid(output,consuming,4)
    if fresh_target:
      return output,target,independent
    return (output,reshaped) if boxed_view else output

  native_size = 8 if views else 6
  inputs = input_override if input_override is not None else tuple(
      torch.zeros(native_size,dtype=torch.int32) for _ in range(8 if overlap else 4))
  def overlap_function(*operands):
    row0,row1=operands[:4],operands[4:]
    tickets=[]
    for source,target,_,_ in (row0,row1):
      ops.grid(source,source,0)
      tickets.append(ops.submit(target,source))
    for ticket,(source,target,auxiliary,output) in zip(tickets,(row0,row1),strict=True):
      ops.gap(auxiliary)
      ops.wait(ticket,target,source)
      ops.grid(output,target,4)
    return row1[-1]
  capture = graph.GraphCapture('resident action fixture')
  if structured:
    from vecops.graph._metadata import bind_metadata, metadata_mode

    def run(source, target, auxiliary, initial):
      def step(carry, row=None):
        local_source = row if row_operand == 'source' else torch.empty_like(source)
        local_auxiliary = auxiliary if split else torch.empty_like(auxiliary)
        if row_operand == 'auxiliary':
          local_auxiliary = row
          local_source = source.new_empty((source.numel() + 1,))[1:]
        output = function(local_source, torch.empty_like(target),
                          local_auxiliary, torch.empty_like(initial))
        return carry + output
      if row_operand == 'source':
        return graph.scan(step, initial, graph.ScanRows((source, torch.empty_like(source))))
      if row_operand == 'auxiliary':
        return graph.scan(step, initial, graph.ScanRows((auxiliary, source)))
      return graph.scan(step, initial, length=3)

    with metadata_mode() as mode:
      capture.capture_torch_metadata(run, *(mode.from_tensor(value) for value in inputs))
    bind_metadata(capture, inputs)
  else:
    capture.capture_torch(overlap_function if overlap else function,*inputs)
  owners={f'vecops_test_action::{name}':getattr(ops,name) for name in ('submit','wait','grid','gap')}
  if return_capture:
    return capture,inputs,owners,binding
  return capture.compile_torch(native_operators=owners),inputs


def test_resident_actions_use_physical_caller_and_one_team(monkeypatch, native_fixture):
  graph, inputs = prepare(monkeypatch, native_fixture)
  try:
    native_fixture.action_fixture_reset(False,False,False)
    output = graph.run_tensors(inputs)
    assert output.tolist() == [7, 7, 7, 8, 8, 8]
    assert [native_fixture.action_fixture_stat(i) for i in range(5)] == [1, 3, 2, 2, 0]
    submitted, awaited = graph.native_graph_actions()
    assert submitted[:6] == (1, 'test.submit', 'submit', 1, False, [0])
    assert awaited[:6] == (3, 'test.await', 'await', 1, True, [0, 1])
    assert awaited[-1] == 2
    assert graph.allocator_policy['native_action_metadata'] == [
        {'ordinal':3,'action':'test.await','edges':[{'test_copy_bytes':24}]}]
  finally:
    graph.close()


def test_resident_action_lane_failure_cancels_waiters_and_retires(monkeypatch, native_fixture):
  graph, inputs = prepare(monkeypatch, native_fixture)
  try:
    native_fixture.action_fixture_reset(True,False,False)
    with pytest.raises(RuntimeError, match='fixture lane failed|resident graph action cancelled'):
      graph.run_tensors(inputs)
    assert native_fixture.action_fixture_stat(4) == 5
    native_fixture.action_fixture_reset(False,False,False)
    assert graph.run_tensors(inputs).tolist() == [7, 7, 7, 8, 8, 8]
  finally:
    graph.close()


def test_action_clears_previous_poll_error_before_silent_failure(monkeypatch, native_fixture):
  graph, inputs = prepare(monkeypatch, native_fixture)
  try:
    native_fixture.action_fixture_reset(False,False,False)
    native_fixture.action_fixture_fail_poll()
    with pytest.raises(RuntimeError, match='test.await failed:') as report:
      graph.run_tensors(inputs)
    assert 'pending iteration diagnostic' not in str(report.value)
    assert 'poll retained stale error fields' not in str(report.value)
    native_fixture.action_fixture_reset(False,False,False)
    assert graph.run_tensors(inputs).tolist() == [7, 7, 7, 8, 8, 8]
  finally:
    graph.close()


def test_uncertified_resident_caller_is_rejected_at_preparation(monkeypatch, native_fixture):
  with pytest.raises(RuntimeError, match='includes the physical replay caller'):
    prepare(monkeypatch, native_fixture, invalid_pool=True)


def test_actions_retain_token_across_boxed_operator_and_unwind(monkeypatch,native_fixture):
  graph,inputs=prepare(monkeypatch,native_fixture,split=True)
  try:
    native_fixture.action_fixture_reset(False,True,False)
    assert graph.run_tensors(inputs).tolist()==[7,7,7,8,8,8]
    assert native_fixture.action_fixture_stat(0)==2
    assert native_fixture.action_fixture_stat(5)==0
    native_fixture.action_fixture_reset(False,True,True)
    with pytest.raises(RuntimeError,match='fixture boxed effect failed'):
      graph.run_tensors(inputs)
    assert native_fixture.action_fixture_stat(4)==1
    assert native_fixture.action_fixture_stat(5)==0
  finally:
    native_fixture.action_fixture_reset(False,False,False)
    graph.close()


def test_native_effect_hazards_cover_dynamic_guarded_views(monkeypatch,native_fixture):
  graph,inputs=prepare(monkeypatch,native_fixture,views=True)
  try:
    native_fixture.action_fixture_reset(False,False,False)
    rebound=tuple(t.clone() for t in inputs)
    assert graph.run_tensors(rebound).tolist()==[7,7,7,8,8,8]
  finally:
    graph.close()


def test_action_proves_disjoint_fixed_view_during_async_transfer(monkeypatch, native_fixture):
  graph, inputs = prepare(monkeypatch, native_fixture, bound_alias=True)
  try:
    native_fixture.action_fixture_reset(False,False,False)
    assert graph.run_tensors(inputs).tolist() == [7,7,7,8,8,8]
  finally:
    graph.close()


def test_action_rejects_fixed_view_with_same_physical_backing(monkeypatch, native_fixture):
  import mmap
  import os
  import torch

  if not hasattr(os, 'memfd_create'):
    pytest.skip('Linux memfd physical identity test')
  fd = os.memfd_create('vecops-test-bound-view')
  try:
    os.ftruncate(fd, mmap.PAGESIZE)
    maps = [mmap.mmap(fd, mmap.PAGESIZE) for _ in range(2)]
  finally:
    os.close(fd)
  target = torch.frombuffer(maps[0], dtype=torch.int32, count=6, offset=4)
  bound = torch.frombuffer(maps[1], dtype=torch.int32, count=8)
  assert target.data_ptr() != bound[1:7].data_ptr()
  inputs = (torch.zeros_like(target), target, torch.zeros_like(target), torch.zeros_like(target))
  with pytest.raises(ValueError, match='before its await'):
    prepare(monkeypatch, native_fixture, input_override=inputs, bound_alias=bound)


@pytest.mark.parametrize('fresh_target', [False, True])
def test_action_rejects_unproven_intervening_native_operand(monkeypatch, native_fixture, fresh_target):
  with pytest.raises(ValueError, match='reason=unproved-physical-range'):
    prepare(monkeypatch, native_fixture, unknown_effect=True, fresh_target=fresh_target)


@pytest.mark.parametrize('bitcast',[False,True])
def test_warm_action_recipe_proves_dynamic_aliases_before_ir_binding(monkeypatch, native_fixture, bitcast):
  capture, inputs, owners, _ = prepare(monkeypatch, native_fixture, views=True, bitcast_alias=bitcast,
                                      return_capture=True)
  capture._torch_replay_tape.resource_output_prototypes = inputs[-1][1:7]
  capture._executor_recipe_enabled = True
  for hit in (False,True):
    graph = capture.compile_torch(native_operators=owners)
    try:
      assert capture._executor_recipe_hit is hit
      native_fixture.action_fixture_reset(False,False,False)
      assert graph.run_tensors(tuple(value.clone() for value in inputs)).tolist() == [7,7,7,8,8,8]
    finally:
      graph.close()


@pytest.mark.parametrize('split',[False,True])
def test_submitted_range_is_unavailable_before_await(monkeypatch,native_fixture,split):
  with pytest.raises(ValueError,match='before its await') as caught:
    prepare(monkeypatch,native_fixture,hazard=True,split=split)
  detail=str(caught.value)
  assert "graph='resident action fixture'" in detail
  assert ':vecops_test_action::submit' in detail and ':vecops_test_action::wait' in detail
  assert (':vecops_test_action::gap' if split else ':vecops_test_action::grid') in detail
  assert 'reason=logical-overlap' in detail and 'physical=' in detail


def test_planned_scratch_is_disjoint_from_external_action_operands(monkeypatch,native_fixture):
  graph,inputs=prepare(monkeypatch,native_fixture,scratch_aux=True)
  try:
    native_fixture.action_fixture_reset(False,False,False)
    assert graph.run_tensors(inputs).tolist()==[7,7,7,8,8,8]
    assert native_fixture.action_fixture_stat(1)==3
    assert graph.allocator_policy['static_factory_count']==1
  finally:
    graph.close()


def test_fresh_escaping_factory_view_with_disjoint_boxed_clone(monkeypatch,native_fixture):
  capture,inputs,owners,_=prepare(monkeypatch,native_fixture,split=True,fresh_target=True,
                                   return_capture=True)
  capture._torch_replay_tape.resource_output_prototypes=(inputs[-1], inputs[-2], inputs[-2].clone())
  capture._executor_recipe_enabled=True
  for hit in (False,True):
    graph=capture.compile_torch(native_operators=owners)
    try:
      assert capture._executor_recipe_hit is hit
      native_fixture.action_fixture_reset(False,True,False)
      inputs[2].fill_(17)
      first=graph.run_tensors(inputs)
      native_fixture.action_fixture_reset(False,True,False)
      inputs[2].fill_(21)
      second=graph.run_tensors(inputs)
      written=[7,7,7,8,8,8]
      assert first[1].tolist()==second[0].tolist()==second[1].tolist()==written
      assert first[1].data_ptr()!=second[1].data_ptr()
      assert first[2].tolist()==[17]*6 and second[2].tolist()==[21]*6
      assert [row[1] for row in graph.native_graph_actions()]==['test.submit','test.await']
    finally:
      graph.close()


def test_fresh_factory_view_overlap_still_rejected_before_await(monkeypatch,native_fixture):
  with pytest.raises(ValueError,match='reason=logical-overlap'):
    prepare(monkeypatch,native_fixture,split=True,fresh_target=True,hazard=True)


def test_out_factory_cannot_rebind_a_live_destination(monkeypatch,native_fixture):
  with pytest.raises(ValueError,match='aten::empty.out.*reason=logical-overlap'):
    prepare(monkeypatch,native_fixture,split=True,factory_out=True)


def test_action_rejects_unproved_storage_on_dynamic_rebind(monkeypatch,native_fixture):
  import torch
  graph,inputs=prepare(monkeypatch,native_fixture)
  try:
    native_fixture.action_fixture_reset(False,False,False)
    external=torch.frombuffer(bytearray(24),dtype=torch.int32)
    with pytest.raises(RuntimeError,match='lost its private CPU storage contract'):
      graph.run_tensors((inputs[0],external,*inputs[2:]))
    assert native_fixture.action_fixture_stat(0)==0
  finally:
    graph.close()


@pytest.mark.parametrize('structured,split', [(False,False), (True,False), (True,True)])
def test_warm_action_recipe_restores_guarded_effects_and_all_plan_addresses(
    monkeypatch,native_fixture,structured,split):
  import copy
  capture,inputs,owners,binding=prepare(monkeypatch,native_fixture,split=split,
                                       structured=structured,return_capture=True)
  capture._executor_recipe_enabled=True
  capture._torch_replay_tape.resource_output_prototypes=inputs[-1]
  irs=[]
  for expected_hit,bank in ((False,0),(True,1),(False,0)):
    binding['bank']=bank
    graph=capture.compile_torch(native_operators=owners)
    try:
      assert capture._executor_recipe_hit is expected_hit
      native_fixture.action_fixture_reset(False,split,False)
      output = [21,21,21,24,24,24] if structured else [7,7,7,8,8,8]
      assert graph.run_tensors(inputs).tolist()==output
      layout=graph.allocator_policy['structured_scans']
      assert (layout[0]['iterations'] if layout else 0)==(3 if structured else 0)
      packet=capture._executor_recipe
      assert packet['version'] == 5 and packet['effects']
      assert 'vecops_plan_address' not in packet['ir'] and 'vecops_plan_slot=' in packet['ir']
      irs.append(graph.ir)
    finally:
      graph.close()
    if expected_hit:
      packet=copy.deepcopy(packet)
      packet['effects'][0][1].clear()
      capture._executor_recipe=packet
  assert irs[0] == irs[1] == irs[2]


def test_certified_mapped_input_cannot_rebind_to_another_storage(monkeypatch,native_fixture):
  import torch
  from vecops import memory
  from vecops.planner.compiler import BufferRequirement,GraphMemoryCompiler
  prototype,inputs,_,_=prepare(monkeypatch,native_fixture,return_capture=True)
  source=next(ref for ref in prototype._torch_replay_tape.input_refs if ref is not None)
  storage=prototype._torch_execution_graph.tensors[source.id].storage_id
  runtime=memory.default_runtime().native
  view=runtime.view(runtime.current_scope())
  compiler=GraphMemoryCompiler(runtime,view,runtime.snapshot(view),native_module=memory.native)
  program=compiler.compile([BufferRequirement(storage,24)])
  prepared=program.prepare(runtime,view).materialize()
  mapped=(prepared.tensor(storage,(6,),torch.int32),*inputs[1:])
  capture,_,owners,_=prepare(monkeypatch,native_fixture,return_capture=True,input_override=mapped)
  graph=capture.compile_torch(runtime=runtime,view=view,memory_program=prepared,native_operators=owners)
  try:
    native_fixture.action_fixture_reset(False,False,False)
    assert graph.run_tensors(mapped).tolist()==[7,7,7,8,8,8]
    native_fixture.action_fixture_reset(False,False,False)
    with pytest.raises(RuntimeError,match='lost its certified mapped-storage binding'):
      graph.run_tensors((mapped[0].clone(),*mapped[1:]))
    assert native_fixture.action_fixture_stat(0)==0
  finally:
    graph.close()
    prepared.close()


def test_metadata_only_view_of_live_destination_can_be_bound_before_await(monkeypatch,native_fixture):
  graph,inputs=prepare(monkeypatch,native_fixture,split=True,view_while_live=True)
  try:
    native_fixture.action_fixture_reset(False,True,False)
    assert graph.run_tensors(inputs).tolist()==[7,7,7,8,8,8]
    assert native_fixture.action_fixture_stat(0)==2
  finally:
    graph.close()


@pytest.mark.parametrize('kind',['reshape','reshape-as','view'])
def test_boxed_metadata_alias_between_submit_and_await_replays_cold_and_warm(
    monkeypatch, native_fixture, kind):
  import torch
  capture,inputs,owners,_=prepare(monkeypatch,native_fixture,boxed_view=kind,split=True,return_capture=True)
  capture._torch_replay_tape.resource_output_prototypes=(inputs[-1],inputs[-2])
  capture._executor_recipe_enabled=True
  for hit in (False,True):
    graph=capture.compile_torch(native_operators=owners)
    try:
      assert capture._executor_recipe_hit is hit
      native_fixture.action_fixture_reset(False,True,False)
      output,alias=graph.run_tensors((inputs[0],inputs[1],torch.arange(6,dtype=torch.int32),inputs[3]))
      assert output.tolist()==[7,7,7,8,8,8]
      assert alias.tolist()==[0,3,1,4,2,5]
    finally:
      graph.close()


@pytest.mark.parametrize('kind,effect',[
    ('copy','aten::reshape'),
    ('unknown-layout','aten::reshape'),
    ('consumer','vecops_test_action::gap'),
    ('native-consumer','vecops_test_action::grid'),
])
def test_boxed_unproved_payload_between_submit_and_await_is_rejected(
    monkeypatch,native_fixture,kind,effect):
  import torch

  inputs = None
  if kind == 'copy':
    # Private Torch allocations carry a replay-checked disjointness proof.
    # Exercise the external-operand case where the backend has no receipt.
    from vecops.memory import _physical
    monkeypatch.setattr(_physical, 'describe_host_ranges', lambda _, __, ranges:
                        tuple(None for _ in ranges))
    inputs = tuple(torch.frombuffer(bytearray(6 * 4), dtype=torch.int32) if index == 2
                   else torch.zeros(6, dtype=torch.int32) for index in range(4))
  with pytest.raises(ValueError,match='before its await') as error:
    prepare(monkeypatch,native_fixture,boxed_view=kind,input_override=inputs)
  assert f':{effect}, reason=unproved-physical-range' in str(error.value)


def test_boxed_reshape_copy_can_read_a_proven_disjoint_private_input(monkeypatch, native_fixture):
  import torch

  graph, inputs = prepare(monkeypatch, native_fixture, boxed_view='copy', split=True)
  try:
    native_fixture.action_fixture_reset(False, True, False)
    output, copied = graph.run_tensors((*inputs[:2], torch.arange(6, dtype=torch.int32), inputs[3]))
    assert output.tolist() == [7, 7, 7, 8, 8, 8]
    assert copied.tolist() == [0, 3, 1, 4, 2, 5]
  finally:
    graph.close()


def test_overlapping_cross_island_tokens_retire_and_cancel_by_actual_entry_order(monkeypatch,native_fixture):
  graph,inputs=prepare(monkeypatch,native_fixture,overlap=True)
  try:
    native_fixture.action_fixture_reset(False,True,True)
    with pytest.raises(RuntimeError,match='fixture boxed effect failed'):
      graph.run_tensors(inputs)
    assert native_fixture.action_fixture_stat(4)==2
    assert native_fixture.action_fixture_stat(7)==0x0201
    native_fixture.action_fixture_reset(False,True,False)
    assert graph.run_tensors(inputs).tolist()==[7,7,7,8,8,8]
    assert inputs[3].tolist()==[7,7,7,8,8,8]
    assert native_fixture.action_fixture_stat(0)==3
    assert native_fixture.action_fixture_stat(4)==0
  finally:
    graph.close()


def test_structured_scan_reuses_cross_island_actions(monkeypatch, native_fixture):
  graph, inputs = prepare(monkeypatch, native_fixture, split=True, structured=True)
  try:
    assert graph.ir.count('prim::Loop') == 1
    for _ in range(2):
      native_fixture.action_fixture_reset(False, True, False)
      assert graph.run_tensors(inputs).tolist() == [21, 21, 21, 24, 24, 24]
      assert native_fixture.action_fixture_stat(0) == 6
      assert native_fixture.action_fixture_stat(5) == 0
  finally:
    graph.close()


def test_structured_scan_rejects_actions_that_need_distinct_physical_sources(monkeypatch, native_fixture):
  with pytest.raises(ValueError, match='resident action operand changes its physical binding'):
    prepare(monkeypatch, native_fixture, split=True, structured=True, row_operand='source')


def test_action_view_can_overlap_an_effect_reading_each_scan_row(monkeypatch, native_fixture):
  capture, inputs, owners, _ = prepare(
      monkeypatch, native_fixture, split=True, structured=True, row_operand='auxiliary',
      return_capture=True)
  capture._executor_recipe_enabled = True
  capture._torch_replay_tape.resource_output_prototypes = inputs[-1]
  for hit in (False, True):
    replay = capture.compile_torch(native_operators=owners)
    try:
      assert capture._executor_recipe_hit is hit
      native_fixture.action_fixture_reset(False, True, False)
      assert replay.run_tensors(inputs).tolist() == [14, 14, 14, 16, 16, 16]
      assert [row[1] for row in replay.native_graph_actions()] == ['test.submit', 'test.await']
    finally:
      replay.close()


@pytest.mark.parametrize('offer', [False,True])
def test_optional_action_grid_preserves_an_existing_team_join(monkeypatch,native_fixture,offer):
  graph,inputs=prepare(monkeypatch,native_fixture,optional_grid=offer)
  try:
    native_fixture.action_fixture_reset(False,False,False)
    assert graph.run_tensors(inputs).tolist()==[7,7,7,8,8,8]
    assert native_fixture.action_fixture_stat(1)==3
    first,_=graph.native_graph_actions()
    assert first[4] is True
    assert first[-1]==int(offer)
    assert native_fixture.action_fixture_stat(0)==1
  finally:
    graph.close()


@pytest.mark.parametrize('offset,relation',[(0,'exact'),(12,'overlap'),(64,'disjoint')])
@pytest.mark.parametrize('unrelated_view',[False,True])
def test_action_operand_aliases_use_real_double_mapped_backing(
    monkeypatch,native_fixture,offset,relation,unrelated_view):
  import mmap
  import os
  import torch
  from vecops import memory
  if not hasattr(os,'memfd_create'):
    pytest.skip('Linux memfd physical identity test')
  fd=os.memfd_create('vecops-test-operand-alias',os.MFD_CLOEXEC)
  try:
    os.ftruncate(fd,mmap.PAGESIZE)
    maps=(mmap.mmap(fd,mmap.PAGESIZE),mmap.mmap(fd,mmap.PAGESIZE))
  finally:
    os.close(fd)
  source=torch.frombuffer(maps[0],dtype=torch.int32,count=6)
  target=torch.frombuffer(maps[1],dtype=torch.int32,count=6,offset=offset)
  assert source.data_ptr()!=target.data_ptr()
  assert source.untyped_storage()._cdata!=target.untyped_storage()._cdata
  operands=(source,target,torch.zeros(6,dtype=torch.int32),torch.zeros(6,dtype=torch.int32))
  receipts=[]
  capture,_,owners,_=prepare(monkeypatch,native_fixture,input_override=operands,
                             alias_receipts=receipts,return_capture=True,unrelated_view=unrelated_view)
  capture._torch_replay_tape.resource_output_prototypes=operands[-1]
  capture._executor_recipe_enabled=True
  runtime=memory.current_runtime() or memory.default_runtime()
  for hit in (False,True):
    graph=capture.compile_torch(native_operators=owners,runtime=runtime,view=runtime.view())
    try:
      assert capture._executor_recipe_hit is hit
      assert receipts==[('test.submit',((0,1,relation),)),
                        ('test.await',((0,1,relation),))]
    finally:
      graph.close()
      receipts.clear()

def test_padded_strided_blocks_require_disjoint_payloads_and_complete_physical_ranges():
  from vecops.graph._physical import disjoint_strided_runs
  from vecops.graph.ir import TensorMetadata

  metadata = TensorMetadata((17, 3, 37), (888, 74, 2), 'torch.bfloat16', 'cpu', element_size=2)
  size = (16 * 888 + 2 * 74 + 36 * 2 + 1) * 2

  def envelope(offset, extent=size):
    return (('backing', offset, offset + extent),)

  assert disjoint_strided_runs(envelope(0), metadata, envelope(444), metadata)
  assert disjoint_strided_runs(envelope(1332), metadata, envelope(0), metadata)
  assert not disjoint_strided_runs(envelope(0), metadata, envelope(296), metadata)
  assert not disjoint_strided_runs(envelope(0), metadata, envelope(444, size - 2), metadata)
  assert not disjoint_strided_runs(None, metadata, envelope(444), metadata)


def test_indexed_action_conflicts_match_pairwise_alias_rules():
  import random
  from vecops.graph._physical import action_range_conflicts
  from vecops.memory._physical import ranges_overlap

  rng = random.Random(38943)
  for _ in range(16):
    effects = {}
    for ordinal in range(19):
      operands = []
      for operand in range(rng.randint(0, 4)):
        low = rng.randrange(13)
        logical = (rng.randrange(5), low, low + rng.randint(1, 6))
        backing = None
        if rng.random() > 0.2:
          low = rng.randrange(13)
          backing = ((rng.randrange(7), low, low + rng.randint(1, 6)),)
          if rng.random() > 0.7:
            backing += ((rng.randrange(7), low + 13, low + 20),)
        operands.append((operand, logical, backing, rng.randint(1, 3)))
      effects[ordinal] = operands
    actions = set(rng.sample(tuple(effects), 7))

    def overlaps(left, right):
      return any((a_access | b_access) & 2 and (
          ranges_overlap((a_logical,), (b_logical,)) or a_physical is None or b_physical is None
          or ranges_overlap(a_physical, b_physical))
          for _, a_logical, a_physical, a_access in left
          for _, b_logical, b_physical, b_access in right)

    expected = {action: {other for other in effects
                         if other != action and overlaps(effects[action], effects[other])}
                for action in actions}
    assert action_range_conflicts(effects, actions) == expected


@pytest.mark.parametrize('change', ['scalar', 'view'])
def test_executor_packet_cannot_cross_embedded_arguments(change):
  import torch
  from vecops.graph import GraphCapture

  packet = None
  for version in (0, 0, 1):
    x = torch.arange(18.).reshape(3, 6)
    offset = version if change == 'view' else 0
    value = 2 + (version if change == 'scalar' else 0)

    def body(data):
      return data[:, offset:offset + 3] + value

    with torch.inference_mode():
      capture = GraphCapture('guard')
      capture.capture_torch(body, x)
      capture._torch_replay_tape.resource_output_prototypes = body(x)
      capture._executor_recipe_enabled = True
      capture._executor_recipe = packet
      graph = capture.compile_torch()
      try:
        assert capture._executor_recipe_hit == (packet is not None and not version)
        torch.testing.assert_close(graph.run_tensors((x,)), body(x))
        packet = capture._executor_recipe
        assert packet is not None
      finally:
        graph.close()
