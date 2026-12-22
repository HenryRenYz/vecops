# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-FileCopyrightText: 2026 HenryRenYz and af3-torchneo contributors
# SPDX-License-Identifier: MIT
"""Executable construction must not evaluate real inputs or mutate RNG/state."""
import torch
import pytest
from torch._subclasses.fake_tensor import is_fake

from vecops.graph import GraphCapture
from vecops.graph._metadata import bind_metadata, metadata_mode


def test_metadata_mutation_and_rng_are_deferred_until_replay():
  x = torch.arange(6.).reshape(2,3)
  original = x.clone()
  rng = torch.random.get_rng_state().clone()
  def fn(a):
    a.add_(2)
    return a + torch.randn_like(a)
  capture = GraphCapture('metadata-mutating-random')
  with metadata_mode() as mode:
    result = capture.capture_torch_metadata(fn, mode.from_tensor(x))
    assert is_fake(result)
  assert torch.equal(x, original)
  assert torch.equal(torch.random.get_rng_state(), rng)
  bind_metadata(capture,(x,))
  executable = capture.compile_torch()
  assert torch.equal(x, original)
  assert torch.equal(torch.random.get_rng_state(), rng)
  expected_input = original.clone()
  expected = fn(expected_input)
  torch.random.set_rng_state(rng)
  torch.testing.assert_close(executable(x), expected,rtol=0,atol=0)
  torch.testing.assert_close(x,expected_input,rtol=0,atol=0)


def test_metadata_initializer_outputs_bind_steady_without_execution():
  x = torch.arange(6.).reshape(2,3)
  cold = GraphCapture('metadata-init')
  steady = GraphCapture('metadata-steady')
  with metadata_mode() as mode:
    fake = mode.from_tensor(x)
    fake_values = cold.capture_torch_metadata(lambda a: (a*3).transpose(0,1), fake)
    steady.capture_torch_metadata(lambda a,v:a+v.transpose(0,1), fake, fake_values)
  with torch.device('meta'):
    bind_metadata(cold,(x,))
  initial = cold.compile_torch(native_pointwise=True,borrow_outputs=True)
  values = initial.metadata_outputs
  with torch.device('meta'):
    bind_metadata(steady,(x,values))
  executable = steady.compile_torch(native_pointwise=True,borrow_outputs=True)
  assert values.device.type == 'cpu'
  actual_values = initial(x)
  assert actual_values.stride()==values.stride()
  assert actual_values.untyped_storage().nbytes()==values.untyped_storage().nbytes()
  torch.testing.assert_close(executable(x,actual_values),x*4,rtol=0,atol=0)


def test_cpu_metadata_prototypes_preserve_alias_offsets_under_meta_default():
  from vecops.graph._metadata import prototypes
  source = torch.arange(24.).reshape(4,6)
  with metadata_mode() as mode:
    fake = mode.from_tensor(source)
    aliases = (fake, fake[1:,::2])
  with torch.device('meta'):
    whole, sliced = prototypes(aliases)
  assert whole.device.type == sliced.device.type == 'cpu'
  assert whole.untyped_storage()._cdata == sliced.untyped_storage()._cdata
  assert sliced.storage_offset() == 6 and sliced.stride() == (6,2)
  whole.fill_(7)
  assert torch.equal(sliced,whole[1:,::2])


def test_metadata_rejects_data_dependent_branch():
  with metadata_mode() as mode:
    with pytest.raises((ValueError, RuntimeError),match='escape|data-dependent'):
      GraphCapture().capture_torch_metadata(lambda a:a+int(a.sum()),mode.from_tensor(torch.ones(2)))


def test_metadata_rejects_changed_input_alias_contract():
  source=torch.arange(8.)
  capture=GraphCapture('metadata-alias')
  with metadata_mode() as mode:
    capture.capture_torch_metadata(lambda a,b:a+b,mode.from_tensor(source[:4]),mode.from_tensor(source[4:]))
  with pytest.raises(ValueError,match='alias contract'):
    bind_metadata(capture,(torch.ones(4),torch.ones(4)))


def test_metadata_storage_guard_rejects_an_unrecorded_view_of_a_produced_tensor():
  from vecops.graph._replay import _Tape
  from vecops.graph.torch import record_torch, register_tensor

  capture = GraphCapture('metadata-unrecorded-alias')
  with metadata_mode(), torch.inference_mode(), capture:
    x = torch.empty(8)
    register_tensor(capture, x)
    tape = capture._torch_replay_tape = _Tape(capture, (x,), {}, metadata_only=True)
    with record_torch(capture):
      produced = x + 1
    hidden = produced[1:]
    del produced
    independent = torch.empty_like(hidden)
    register_tensor(capture, independent)
    tape.encode(independent)
    register_tensor(capture, hidden)
    with pytest.raises(ValueError, match='unrecorded storage alias'):
      tape.encode(hidden)


# Adapted from AF3-TorchNeo tests/test_memory_phase_contract.py.
def test_workspace_uses_all_phases_and_unscoped_calls_keep_full_lifetime(monkeypatch):
  from types import SimpleNamespace as Record
  from vecops import _schema_bridge
  from vecops.graph.metadata_regions import NativeWorkspaceRequests, memory_phase

  operation = Record(_schema='test::workspace')
  value = torch.ones(3)
  workspace = NativeWorkspaceRequests()
  with workspace:
    with memory_phase('before'):
      workspace.record(operation, (value, 1))
      workspace.record(operation, (value, 2))
    with memory_phase('after'):
      workspace.record(operation, (value, 1))
    workspace.record(operation, (value, 2))
  monkeypatch.setattr(_schema_bridge, 'prepare_replay_plan', lambda *_a, **_kw: (Record(),))
  scoped, unscoped = workspace.describe()
  assert workspace.phase_order == ('before', 'after')
  assert (scoped.model_calls, scoped.model_phases) == (2, ('before', 'after'))
  assert (unscoped.model_calls, unscoped.model_phases) == (2, ())


def test_metadata_disables_real_cpu_fallback():
  calls=[]
  library=torch.library.Library('vecops_metadata_no_fallback','DEF')
  library.define('run(Tensor a) -> Tensor')
  def cpu(a):
    calls.append(1)
    return a+1
  library.impl('run',cpu,'CPU')
  with metadata_mode() as mode:
    with pytest.raises(RuntimeError,match='unsupported|no_fallback'):
      torch.ops.vecops_metadata_no_fallback.run(mode.from_tensor(torch.ones(2)))
  assert calls==[]
  import vecops
  with pytest.raises(RuntimeError,match='unsupported|no_fallback'):
    vecops.precompile(lambda x:torch.ops.vecops_metadata_no_fallback.run(x),torch.ones(2))
  assert calls==[]


def test_metadata_template_restores_current_state_without_capture_or_execution():
  import json
  from vecops.graph._template import export_capture,restore_metadata_capture
  class Owner(torch.nn.Module):
    def __init__(self,value):
      super().__init__();self.register_buffer('weight',torch.full((2,3),value))
    def forward(self,x):return (x+self.weight).transpose(0,1)
  owner=Owner(2.)
  x=torch.ones(2,3)
  with torch.inference_mode():
    cold=GraphCapture('metadata-template')
    with metadata_mode() as mode:cold.capture_torch_metadata(owner,mode.from_tensor(x))
    bind_metadata(cold,(x,))
    payload=export_capture(cold,owner,(x,))
    assert payload['graph']['template_rows']==2
    payload=json.loads(json.dumps(payload))
    other=Owner(7.);current=torch.full_like(x,4.)
    before=current.clone();rng=torch.random.get_rng_state().clone()
    with metadata_mode() as mode:
      inputs = (mode.from_tensor(current),)
      for graph in (cold._torch_execution_graph.to_dict(), dict(payload['graph'], template_rows=True)):
        with pytest.raises(ValueError, match='unsupported replay graph template format'):
          restore_metadata_capture(GraphCapture('old-graph-template'), dict(payload, graph=graph), other, inputs)
      for version in (None, False, payload['version']-1):
        with pytest.raises(ValueError, match='unsupported metadata template version'):
          restore_metadata_capture(GraphCapture('old-version-template'), dict(payload, version=version), other, inputs)
    restored=GraphCapture('metadata-template-restored')
    with metadata_mode() as mode:
      result=restore_metadata_capture(restored,payload,other,(mode.from_tensor(current),))
      assert is_fake(result)and result.shape==(3,2)
    assert restored._torch_execution_graph.to_dict()==cold._torch_execution_graph.to_dict()
    bind_metadata(restored,(current,))
    executable=restored.compile_torch(borrow_readonly_state=True,native_pointwise=False)
    assert torch.equal(current,before)and torch.equal(rng,torch.random.get_rng_state())
    torch.testing.assert_close(executable(current),other(current),rtol=0,atol=0)


def test_metadata_template_rejects_unregistered_application_operator():
  from vecops.graph._template import TemplateUnsupported, export_capture

  owner = torch.nn.Identity()
  library = torch.library.Library('alphafold3_native', 'FRAGMENT')
  library.define('template_unknown_owner(Tensor input) -> Tensor')
  library.impl('template_unknown_owner', torch.empty_like, 'Meta')
  x = torch.empty(4)
  capture = GraphCapture('unknown-owner')
  with torch.inference_mode(), metadata_mode() as mode:
    capture.capture_torch_metadata(torch.ops.alphafold3_native.template_unknown_owner.default,
                                   mode.from_tensor(x), state_owner=owner)
  capture.bind_torch_metadata((x,))
  with pytest.raises(TemplateUnsupported, match='implementation/owner is not tracked'):
    export_capture(capture, owner, (x,))


def test_metadata_batch_shares_inventory_and_rechecks_tensor_geometry():
  from vecops.graph._template import _metadata_restorer, export_capture

  class Owner(torch.nn.Module):
    def __init__(self):
      super().__init__()
      self.register_buffer('weight', torch.ones(2, 3))
      self.enumerations = 0

    def named_buffers(self, *args, **kwargs):
      self.enumerations += 1
      return super().named_buffers(*args, **kwargs)

    def forward(self, x):
      return x + self.weight

  x, recorded, live = torch.ones(2, 3), Owner(), Owner()
  cold = GraphCapture('batch-source')
  with metadata_mode() as mode:
    cold.capture_torch_metadata(recorded, mode.from_tensor(x))
  bind_metadata(cold, (x,))
  payload = export_capture(cold, recorded, (x,))
  restore = _metadata_restorer(live)
  with metadata_mode() as mode:
    for i in range(2):
      capture = GraphCapture(f'batch-{i}')
      assert restore(capture, payload, (mode.from_tensor(x),)).shape == x.shape
      assert capture._torch_execution_graph.to_dict() == cold._torch_execution_graph.to_dict()
  assert live.enumerations == 1

  live.weight.resize_(3, 2)
  with metadata_mode() as mode, pytest.raises(ValueError, match='binding geometry'):
    restore(GraphCapture('changed-geometry'), payload, (mode.from_tensor(x),))
  assert live.enumerations == 1


def test_output_layout_restores_exact_capacity_padded_slots_and_borrowed_aliases():
  import json
  from vecops.graph._template import _restore_output_layout, export_output_layout
  from vecops.graph.torch import tensor_binding_metadata

  owner = torch.nn.Module()
  owner.register_buffer('owned', torch.empty(24))
  fresh = torch.empty_strided((2, 3), (1, 2))
  alias = fresh.as_strided((2,), (1,), 1)
  padded = torch.empty(12)[:2]
  borrowed = owner.owned[3:5]
  expected = (fresh, alias, fresh, padded, borrowed, 5)
  packet = json.loads(json.dumps(export_output_layout(expected, owner, ())))
  with torch.inference_mode(), metadata_mode() as mode:
    values = _restore_output_layout(packet, {'buffer:owned': owner.owned}, mode)
    for actual, original in zip(values[:-1], expected[:-1], strict=True):
      assert is_fake(actual) and tensor_binding_metadata(actual) == tensor_binding_metadata(original)
    assert values[0] is values[2]
    assert values[0].untyped_storage()._cdata == values[1].untyped_storage()._cdata
    assert values[3].untyped_storage()._cdata != values[0].untyped_storage()._cdata
    assert values[4].untyped_storage()._cdata == mode.from_tensor(owner.owned).untyped_storage()._cdata
    assert values[-1] == 5


def test_compact_instruction_symbols_are_resolved_once_per_table(monkeypatch):
  from vecops.graph import _template
  from vecops.graph._replay import _Ref

  calls = []
  device = torch.device

  def resolve(name):
    calls.append(name)
    return device(name)

  monkeypatch.setattr(torch, 'device', resolve)
  raw = {'version': 1, 'schemas': [['aten::example', '', 'schema']], 'rows': [
      [0, 'first', [1, 'input', [4, 'cpu'], [5, 'strided'], [6, 'input']], [2, 'input'], 'high'],
      [0, 'second', [1, 'input', [4, 'cpu'], [5, 'strided']], [2, 'input'], 'high'],
  ]}
  first, second = list(_template._instruction_rows(raw))
  assert first[4] == (_Ref('input'), device('cpu'), torch.strided, 'input')
  assert second[4] == first[4][:-1]
  assert first[4][0] is second[5][0]
  assert first[5] is not second[5]
  assert calls == ['cpu']
  list(_template._instruction_rows(raw))
  assert calls == ['cpu', 'cpu']


def test_program_digest_ignores_tensor_table_order():
  from dataclasses import replace
  from vecops.graph.template_cache import program_digest
  capture=GraphCapture('pointwise-table-order')
  capture.capture_torch(lambda x:(x+1)*2,torch.ones(3))
  graph=capture._torch_execution_graph
  permuted=replace(graph,tensors=dict(reversed(tuple(graph.tensors.items()))))
  tape=capture._torch_replay_tape
  assert program_digest(tape, graph) == program_digest(tape, permuted)


def test_pointwise_selection_reuses_factory_without_reusing_tensor_refs(monkeypatch):
  from vecops.graph import _pointwise, _pointwise_plan
  from vecops.graph._replay import _Ref
  from vecops.graph.ir import TensorMetadata
  created=[]
  def factory(*spec):
    created.append(spec)
    return object()
  monkeypatch.setattr(_pointwise,'kernel',factory)
  schema=torch.ops.aten.add.Tensor._schema
  metadata=lambda ref: TensorMetadata((4,),(1,),'torch.float32','cpu')
  kernels={}
  r0,r1=(_Ref('a'),_Ref('b'),_Ref('c')),(_Ref('d'),_Ref('e'),_Ref('f'))
  first=_pointwise_plan.select_kernel(schema,r0[:2],r0[2],metadata,1,'',kernels=kernels)
  second=_pointwise_plan.select_kernel(schema,r1[:2],r1[2],metadata,1,'',kernels=kernels)
  assert first[0] is second[0] and len(created)==1
  assert first[1:4]==r0 and second[1:4]==r1


@pytest.mark.parametrize('overlapping',[False,True])
def test_metadata_template_guards_physical_state_overlap(overlapping):
  from vecops.graph._template import export_capture,restore_metadata_capture
  class Owner(torch.nn.Module):
    def __init__(self,overlap):
      super().__init__()
      raw=bytearray(48)
      self.register_buffer('a',torch.frombuffer(raw,dtype=torch.float32,count=8))
      self.register_buffer('b',torch.frombuffer(raw if overlap else bytearray(48),
                                              dtype=torch.float32,count=8,offset=16))
    def forward(self,x):return x+self.a+self.b
  source=Owner(overlapping);x=torch.ones(8)
  capture=GraphCapture('state-overlap')
  with metadata_mode() as mode:capture.capture_torch_metadata(source,mode.from_tensor(x))
  bind_metadata(capture,(x,))
  payload=export_capture(capture,source,(x,))
  with metadata_mode() as mode:
    restore_metadata_capture(GraphCapture('same-overlap'),payload,Owner(overlapping),(mode.from_tensor(x),))
    with pytest.raises(ValueError,match='physical alias'):
      restore_metadata_capture(GraphCapture('changed-overlap'),payload,Owner(not overlapping),(mode.from_tensor(x),))
def test_logical_donation_reapplies_views_and_traffic_to_fresh_spans():
  from dataclasses import replace
  from vecops.graph._donation import plan_reuse,restore_reuse
  from vecops.graph._replay import _Ref
  from vecops.planner.compiler import _restore_graph_requirements, requirements_from_graph

  def arithmetic(x):
    result = x + x
    result = result + x
    return result * x

  capture=GraphCapture('logical-plan')
  capture.capture_torch(arithmetic,torch.ones((2,3)))
  tape=capture._torch_replay_tape
  execution=capture._torch_execution_graph
  selected={i:(None, *instruction.arguments[:2],instruction.result,1)
      for i,instruction in enumerate(tape.instructions)
      if isinstance(instruction.result,_Ref) and instruction.function._schema.name in {'aten::add','aten::mul'}}
  protected={ref.id for ref in tape.input_refs if isinstance(ref,_Ref)}
  decisions=[]
  expected=dict(selected)
  fresh_spans={ref:(lo+1024,hi+1024) for ref,(lo,hi) in tape.tensor_spans.items()}
  cold=plan_reuse(execution,tape.instructions,expected,{},protected,fresh_spans,
      decisions=decisions)
  assert decisions
  actual=dict(selected)
  cached=restore_reuse(decisions,execution,tape.instructions,actual,protected,fresh_spans,{},())
  assert cached[0].to_dict()==cold[0].to_dict()
  assert cached[1:]==cold[1:]
  assert actual==expected
  reqs=requirements_from_graph(cold[0])
  rows=[[req.id,req.read_bytes,req.write_bytes] for req in reqs]
  facts = [[*row, req.external_role, req.read_only, req.retained]
           for row, req in zip(rows, reqs, strict=True)]
  assert _restore_graph_requirements(cached[0], facts) == reqs
  assert _restore_graph_requirements(cached[0], facts[1:]) is None
  assert _restore_graph_requirements(cached[0], facts, owned_outputs=True) == (
      requirements_from_graph(cold[0], owned_outputs=True))
  invalid = [list(row) for row in facts]
  invalid[0][1] = -1
  assert _restore_graph_requirements(cached[0], invalid) is None


def test_compact_operands_keep_literals_and_share_immutable_references():
  from vecops.graph._replay import _Ref
  from vecops.graph._template import _instruction_rows,encode,pack_instruction_rows
  ref=_Ref('t0')
  args=(ref,ref,'t0',{'strides':[1,2]},torch.device('cpu'),torch.float32)
  original=['e0','aten::example','default','schema',encode(args),encode(ref),'highest']
  packet=pack_instruction_rows([original])
  decoded=list(_instruction_rows(packet))[0]
  assert decoded == ('e0', 'aten::example', 'default', 'schema', args, ref, 'highest')
  assert decoded[4][0] is decoded[4][1] is decoded[5]
  assert decoded[4][2]=='t0'
  packet['rows'][0][0]=-1
  with pytest.raises(ValueError,match='schema index|table index'):
    list(_instruction_rows(packet))
  with pytest.raises(ValueError, match='unsupported replay instruction rows'):
    list(_instruction_rows([original]))
  packet['rows'][0][0] = 0
  packet['rows'][0][2] = [6, 42]
  with pytest.raises(ValueError, match='operand tag'):
    list(_instruction_rows(packet))
  class CustomRows(list):
    pass
  packet['rows'] = CustomRows(packet['rows'])
  with pytest.raises(ValueError, match='plain sequence|compact replay row'):
    list(_instruction_rows(packet))
def test_repeated_region_rebinds_writes_and_checks_aliases():
  from vecops.graph import GraphCapture
  from vecops.graph._metadata import MetadataRegionProjection, metadata_mode
  from vecops.graph._metadata_repeat import MetadataInvocation, MetadataRepeatUnsupported
  from vecops.graph.torch import record_torch, register_inputs

  owner = torch.nn.Module()
  parent = GraphCapture('region-repeat')
  with torch.inference_mode(), metadata_mode(), parent:
    x, y, current, increment = (torch.empty((3, 4)) for _ in range(4))
    register_inputs(parent, (x, y, current, increment))
    projection = MetadataRegionProjection(parent, owner, (x, y))
    with record_torch(parent):
      x.add_(y)
      output = x[:, :2]
      recording = MetadataInvocation.from_projection(projection.finish(output))
      current.zero_()
      versions = dict(parent._storage_versions)
      events = len(parent.events)
      with pytest.raises(MetadataRepeatUnsupported, match='geometry|alias'):
        recording.instantiate(parent, recording.projected_arguments((current, current)))
      assert len(parent.events) == events
      assert parent._storage_versions == versions
      result = recording.instantiate(parent, recording.projected_arguments((current, increment)))
      assert result.shape == (3, 2) and result.stride() == (4, 1)
      storage = parent.tensors[parent.tensor_id(current)].storage_id
      assert parent.tensors[parent.tensor_id(result)].storage_id == storage
      assert parent._storage_versions[storage] == versions[storage] + 1
  parent.finish()


def test_metadata_projection_detaches_events_and_renumbers_the_timeline():
  from vecops.graph._metadata import MetadataRegionProjection
  from vecops.graph.torch import record_torch, register_inputs

  parent = GraphCapture('parent')
  with torch.inference_mode(), metadata_mode(), parent:
    x = torch.ones(2, 3)
    register_inputs(parent, x)
    with record_torch(parent):
      value = x + 1
    projection = MetadataRegionProjection(parent, torch.nn.Module(), (value,))
    with record_torch(parent):
      output = value.transpose(0, 1)
    original = parent.events[-1]
    original.attributes["detail"] = {"entries": ["original"]}
    projected = projection.finish(output)._torch_execution_graph.events[-1]

  assert projected.id == original.id and projected.index == 1 < original.index
  assert projected.uses == original.uses and projected.outputs == original.outputs
  projected.attributes["detail"]["entries"].append("edit")
  from dataclasses import FrozenInstanceError, replace
  assert projected.uses[0] is original.uses[0]
  with pytest.raises(FrozenInstanceError):
    projected.uses[0].argument = "edit"
  projected.uses[0] = replace(projected.uses[0], argument="edit")
  projected.outputs.clear()
  assert original.attributes["detail"] == {"entries": ["original"]}
  assert original.uses[0].argument != "edit"
  assert original.outputs


def test_repeated_layer_rebases_expired_alias_ancestry():
  from vecops.graph import GraphCapture
  from vecops.graph._metadata import MetadataRegionProjection, metadata_mode
  from vecops.graph._metadata_repeat import MetadataInvocation, MetadataRepeatUnsupported
  from vecops.graph.torch import record_torch, register_inputs

  owner = torch.nn.Module()
  parent = GraphCapture('layer-alias-ancestry')
  with torch.inference_mode(), metadata_mode(), parent:
    x = torch.empty((2, 3))
    register_inputs(parent, (x,))
    projection = MetadataRegionProjection(parent, owner, (x,))
    with record_torch(parent):
      base = torch.empty(6)
      carry = base.reshape_as(x)
      base_id = parent.tensor_id(base)
      carry_id = parent.tensor_id(carry)
      del base
      assert parent.tensors[carry_id].alias_of == base_id
      assert base_id not in {key for _, key in parent._objects.values()}

      tape = parent._torch_replay_tape
      boundary = len(parent.events), len(tape.instructions), len(parent.loops), parent.scope
      carry.add_(1)
      result = carry[:, 1:]
      recording = MetadataInvocation.from_interval(parent, *boundary, result)
      assert recording.external.keys() == {carry_id}
      assert recording.entering_aliases == {base_id}

      too_large = torch.empty((4, 3))[:2]
      before = len(parent.events)
      with pytest.raises(MetadataRepeatUnsupported, match='storage alias contract'):
        recording.instantiate(parent, {carry_id: too_large})
      assert len(parent.events) == before

      current = torch.empty((3, 2)).view_as(carry)
      storage_id = parent.tensors[parent.tensor_id(current)].storage_id
      version = parent._storage_versions[storage_id]
      rebound = recording.instantiate(parent, {carry_id: current})
      rebound_info = parent.tensors[parent.tensor_id(rebound)]
      ancestor = parent.tensors[rebound_info.alias_of]
      assert rebound.shape == result.shape and rebound.stride() == result.stride()
      assert rebound.storage_offset() == result.storage_offset()
      assert rebound_info.storage_id == ancestor.storage_id == storage_id
      assert ancestor.metadata == parent.tensors[base_id].metadata
      assert ancestor.producer_event == parent.storages[storage_id].allocation_event
      assert parent._storage_versions[storage_id] == version + 1
      projection.finish(rebound)
  parent.finish()


@pytest.mark.parametrize('absolute', [False, True])
def test_repeated_layer_relocates_packed_readonly_state(absolute):
  from vecops.graph import GraphCapture
  from vecops.graph._metadata import MetadataRegionProjection, metadata_mode
  from vecops.graph._metadata_repeat import MetadataInvocation, MetadataRepeatUnsupported
  from vecops.graph.torch import record_torch, register_inputs, register_tensor

  owner = torch.nn.Module()
  parent = GraphCapture('layer-weight-offset')
  with torch.inference_mode(), metadata_mode(), parent:
    packed = torch.empty((2, 2, 3))
    first, second = packed[0], packed[1]
    register_inputs(parent, (first, second))
    first_id = register_tensor(parent, first, kind='parameter', read_only=True)
    second_id = register_tensor(parent, second, kind='parameter', read_only=True)
    projection = MetadataRegionProjection(parent, owner, (first, second))
    with record_torch(parent):
      tape = parent._torch_replay_tape
      boundary = len(parent.events), len(tape.instructions), len(parent.loops), parent.scope
      original = first.as_strided((3, 2), (2, 1), 0) if absolute else first.reshape(3, 2)
      recording = MetadataInvocation.from_interval(parent, *boundary, original)
      before = len(parent.events)
      with pytest.raises(MetadataRepeatUnsupported, match='tensor geometry'):
        recording.instantiate(parent, {first_id: second})
      assert len(parent.events) == before
      if absolute:
        with pytest.raises(MetadataRepeatUnsupported, match='non-relative layer state view'):
          recording.instantiate(parent, {first_id: second}, relocatable_state={first_id})
        assert len(parent.events) == before
        projection.finish(original)
      else:
        replayed = recording.instantiate(parent, {first_id: second}, relocatable_state={first_id})
        replayed_id = parent.tensor_id(replayed)
        info = parent.tensors[replayed_id]
        assert replayed.storage_offset() == info.metadata.storage_offset == second.storage_offset()
        assert info.storage_id == parent.tensors[second_id].storage_id
        assert tape.tensor_spans[replayed_id] == tape.tensor_spans[second_id]
        projection.finish(replayed)
  parent.finish()


@pytest.mark.parametrize('writes_row', [False, True])
def test_repeated_layer_relocates_selected_scan_rows_only_when_read(writes_row):
  from vecops.graph import GraphCapture
  from vecops.graph._metadata import MetadataRegionProjection, metadata_mode
  from vecops.graph._metadata_repeat import MetadataInvocation, MetadataRepeatUnsupported
  from vecops.graph.torch import record_torch, register_inputs

  owner = torch.nn.Module()
  parent = GraphCapture('layer-input-offset')
  with torch.inference_mode(), metadata_mode(), parent:
    packed = torch.empty((2, 2, 3))
    first, second = packed[0], packed[1]
    register_inputs(parent, (first, second))
    first_id = parent.tensor_id(first)
    projection = MetadataRegionProjection(parent, owner, (first, second))
    with record_torch(parent):
      tape = parent._torch_replay_tape
      boundary = len(parent.events), len(tape.instructions), len(parent.loops), parent.scope
      result = first.select(0, 1)
      if writes_row:
        result.fill_(1)
      recording = MetadataInvocation.from_interval(parent, *boundary, result)
      if writes_row:
        with pytest.raises(MetadataRepeatUnsupported, match='writes relocated layer state'):
          recording.instantiate(parent, {first_id: second}, relocatable_inputs={first_id})
      else:
        result = recording.instantiate(parent, {first_id: second}, relocatable_inputs={first_id})
        assert result.storage_offset() == second.storage_offset() + 3
      projection.finish(result)
  parent.finish()


def test_structural_donation_recomputes_traffic_and_rejects_changed_alias_view():
  from dataclasses import replace
  from vecops.graph._dataflow import ownership_key
  from vecops.graph._donation import plan_reuse, restore_reuse
  from vecops.planner.compiler import requirements_from_graph

  def capture(length):
    graph = GraphCapture('shared-ownership')
    graph.capture_torch(lambda x: ((x + x) + x) * x, torch.ones(length, 4))
    tape = graph._torch_replay_tape
    ir = graph._torch_execution_graph
    protected = {x.id for x in tape.input_refs}
    ops = {i: (None, *op.arguments[:2], op.result, 1)
           for i, op in enumerate(tape.instructions)}
    key = ownership_key(ir, tape.instructions, ops, {}, protected, {}, {}, (), None)
    return key, ir, tape, ops, protected

  first, ir, tape, ops, protected = capture(8)
  decisions = []
  initial = plan_reuse(ir, tape.instructions, ops, {}, protected,
                       dict(tape.tensor_spans), decisions=decisions)
  assert decisions
  total = sum(r.read_bytes for r in requirements_from_graph(initial[0]))
  for length in (16, 24):
    second, ir, tape, ops, protected = capture(length)
    assert first == second
    previous = restore_reuse(decisions, ir, tape.instructions, dict(ops), protected, tape.tensor_spans, {}, ())
    fresh = plan_reuse(ir, tape.instructions, dict(ops), {}, protected, dict(tape.tensor_spans))
    assert previous[0].to_dict() == fresh[0].to_dict()
    assert previous[1:] == fresh[1:]
    assert sum(r.read_bytes for r in requirements_from_graph(previous[0])) == total * (length // 8)
    output = ir.tensors[decisions[0][2]]
    output.metadata = replace(output.metadata, strides=(1, length))
    with pytest.raises(ValueError, match='view changed'):
      restore_reuse(decisions, ir, tape.instructions, dict(ops), protected, tape.tensor_spans, {}, ())
    output.escapes = True
    assert first != ownership_key(ir, tape.instructions, ops, {}, protected, {}, {}, (), None)


def test_slot_index_distinguishes_bypass_from_miss(tmp_path):
  from types import SimpleNamespace
  from vecops.graph._dataflow import slots
  from vecops.graph.template_cache import TemplateStore
  tape = SimpleNamespace(instructions=[SimpleNamespace(arguments=['a', 'state'], result=['b'])],
                         tensors={'a': None, 'b': None, 'state': None}, output_leaves=['b'])
  store = TemplateStore(tmp_path)
  for source, expected in ((None, None), (store, False), (store, True), (None, None)):
    order, hit = slots(tape, ['a'], (), iter, source)
    assert order == ['state'] and hit is expected


@pytest.mark.parametrize('fail', [False, True])
def test_replay_owns_new_memory_before_materialization(fail):
  from contextlib import ExitStack
  from types import SimpleNamespace
  from vecops.graph._resources import bind_replay_memory

  events = []

  class Request:
    def prepare(self, native, view):
      events.append('prepare')
      return self

    def close(self):
      events.append('close')

    def materialize(self):
      events.append('materialize')
      if fail:
        raise RuntimeError('materialization failed')

  plan = SimpleNamespace(_agree_mixed_producers=lambda standalone: events.append(standalone))
  request = Request()

  def attempt():
    with ExitStack() as rollback:
      result = bind_replay_memory(plan, None, rollback, runtime=object(), view=object(),
                                  memory_program=request, memory_call=None)
      assert result[2] is request and result[4] is True
      assert 'close' not in events

  if fail:
    with pytest.raises(RuntimeError, match='materialization failed'):
      attempt()
  else:
    attempt()
  assert events == [False, 'prepare', 'materialize', 'close']
