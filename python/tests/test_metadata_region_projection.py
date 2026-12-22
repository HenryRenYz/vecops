# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""A regional executable is a view of the first semantic trace, not a rerun."""
import copy
from contextlib import nullcontext

import pytest
import torch
from graph_test_utils import graph_resource_runtime as resource_runtime  # noqa: F401 - shared pytest fixture
from vecops.graph import GraphCapture
from vecops.graph._metadata import MetadataRegionProjection, bind_metadata, bind_projected_sources, metadata_mode
from vecops.graph.torch import record_torch, register_inputs, register_module_state


@pytest.mark.parametrize('inference', [False, True])
def test_projected_binding_preserves_source_inference_mode_and_storage_aliases(inference):
  class Owner(torch.nn.Module):
    def forward(self,x):return x*self.weight+1
  owner=Owner()
  with torch.inference_mode() if inference else nullcontext():
    base=torch.arange(64,dtype=torch.float32,requires_grad=not inference)
    owner.register_buffer('weight',base[3:27:2])
  x=torch.arange(12,dtype=torch.float32)
  parent=GraphCapture('inference-source-rebinding')
  with torch.inference_mode(),metadata_mode()as mode:
    fake=mode.from_tensor(x)
    with parent:
      register_inputs(parent,(fake,));register_module_state(parent,owner,fake_mode=mode)
      with record_torch(parent):
        projection=MetadataRegionProjection(parent,owner,(fake,))
        capture=projection.finish(owner(fake))
    parent.finish()
  # Relocation changes the storage, preserving a noncontiguous source and a
  # nonzero storage offset. Bind outside inference mode, as AF3 preparation does.
  with torch.inference_mode() if inference else nullcontext():
    replacement=torch.arange(64,dtype=torch.float32,requires_grad=not inference)*2
    owner.weight=replacement[3:27:2]
  assert not torch.is_inference_mode_enabled()
  bind_projected_sources(capture,(x,))
  tape=capture._torch_replay_tape
  assert tape._region_source_bindings
  for key in tape._region_source_bindings:
    alias=tape.tensors[key]
    assert torch._C._is_alias_of(alias,owner.weight)
    assert alias.shape==owner.weight.shape and alias.stride()==(2,)
    assert alias.storage_offset()==3
    assert torch.is_inference(alias)==inference
    assert alias.requires_grad==(not inference)
  bind_metadata(capture,(x,))
  assert not torch.is_inference_mode_enabled()


def test_projection_rebinds_relocated_state_without_a_second_forward():
  class Owner(torch.nn.Module):
    def __init__(self):
      super().__init__(); self.weight=torch.nn.Parameter(torch.arange(4,dtype=torch.float32)+2)
      self.calls=0
    def forward(self,x):
      self.calls+=1
      return x*self.weight+1
  owner=Owner(); x=torch.arange(4,dtype=torch.float32)+1
  parent=GraphCapture('whole')
  with torch.inference_mode(), metadata_mode() as mode:
    fake=mode.from_tensor(x)
    with parent:
      register_inputs(parent,(fake,)); register_module_state(parent,owner,fake_mode=mode)
      with record_torch(parent):
        projection=MetadataRegionProjection(parent,owner,(fake,),name='first-pass')
        result=owner(fake)
        capture=projection.finish(result)
        # Later events may extend/mutate parent liveness, never the snapshot.
        snapshot=copy.deepcopy(capture._torch_execution_graph.to_dict())
        discarded=result.sin()
    whole=parent.finish()
  assert owner.calls==1
  assert snapshot==capture._torch_execution_graph.to_dict()
  assert len(capture._torch_replay_tape.instructions)==2
  assert len(whole.events)>len(capture._torch_execution_graph.events)
  arena=torch.empty(20);arena[7:11].copy_(torch.tensor([10.,20.,30.,40.]))
  owner.weight=torch.nn.Parameter(arena[7:11])
  with torch.inference_mode():
    bind_projected_sources(capture,(x,))
    bind_metadata(capture,(x,))
    executable=capture.compile_torch(borrow_readonly_state=True)
    actual=executable(x)
  torch.testing.assert_close(actual,torch.tensor([11.,41.,91.,161.]),rtol=0,atol=0)
  assert owner.calls==1


def test_projection_rejects_overlapping_capture_and_changed_state():
  owner=torch.nn.Linear(4,4,bias=False);x=torch.ones(1,4)
  parent=GraphCapture('whole')
  with torch.inference_mode(),metadata_mode()as mode:
    fake=mode.from_tensor(x)
    with parent:
      register_inputs(parent,(fake,));register_module_state(parent,owner,fake_mode=mode)
      with record_torch(parent):
        p=MetadataRegionProjection(parent,owner,(fake,))
        with pytest.raises(ValueError,match='overlap'):
          MetadataRegionProjection(parent,owner,(fake,))
        result=owner(fake);capture=p.finish(result)
    parent.finish()
  owner.weight=torch.nn.Parameter(torch.ones(4,5))
  with pytest.raises(ValueError,match='geometry changed'):
    bind_projected_sources(capture,(x,))


@pytest.mark.parametrize('repeat', [False, True])
def test_projected_partition_reindexes_deferred_collective_recipe(repeat):
  from types import SimpleNamespace

  from vecops.graph._metadata_repeat import MetadataInvocation

  owner = torch.nn.Identity()
  parent = GraphCapture('deferred-collective-partition')
  with torch.inference_mode(), metadata_mode():
    x = torch.empty(4)
    with parent:
      register_inputs(parent, (x,))
      projection = MetadataRegionProjection(parent, owner, (x,))
      with record_torch(parent):
        _unused = x + 1
        tape = projection.tape
        boundary = len(parent.events), len(tape.instructions), len(parent.loops), parent.scope
        output = torch.empty_like(x)
        schema = torch._C.parse_schema('vecops_comm::consume(int handle, Tensor(a!) output, Tensor source) -> ()')
        function = SimpleNamespace(_schema=schema)
        event = parent.record_operator(schema.name,
            inputs=[(output, 'read_write', 'output'), (x, 'read', 'source')], outputs=[])
        ordinal = len(tape.instructions)
        tape.record(function, (None, output, x), {}, None, event)
        recipe = {'operation': schema.name, 'operator_name': 'test::consumer', 'specs': []}
        tape._collective_relocations = {str(ordinal): recipe}
        ordinals = [ordinal]
        if repeat:
          recording = MetadataInvocation.from_interval(parent, *boundary, output)
          output = recording.instantiate(parent, {})
          ordinals.append(len(tape.instructions) - 1)
        kept = {item.event_id for item in tape.instructions[1:]}
        del parent._torch_replay_tape
        partition = projection._project_events(kept, (x,), output, ':body')
    parent.finish()
  projected = partition._torch_replay_tape
  assert tape._collective_relocations == {str(index): recipe for index in ordinals}
  assert all(projected.instructions[index - 1].arguments[0] is None for index in ordinals)
  assert projected._collective_relocations == {str(index - 1): recipe for index in ordinals}


def test_projection_keeps_sampled_loop_timeline_dense_after_factory_filtering():
  from vecops.planner.core import storage_traffic
  owner=torch.nn.Identity();x=torch.arange(4,dtype=torch.float32)
  parent=GraphCapture('whole-with-sampled-loop')
  with torch.inference_mode(),metadata_mode()as mode:
    fake=mode.from_tensor(x)
    with parent:
      register_inputs(parent,(fake,))
      with record_torch(parent):
        ignored=fake+3 # The region also starts at a nonzero parent index.
        projection=MetadataRegionProjection(parent,owner,(fake,))
        loop=parent.declare_loop('sampled-layers',4)
        result=fake
        for index in (0,1):
          with loop.iteration(index,inputs=(result,))as state:
            temporary=torch.empty_like(result)
            temporary.copy_(result+1)
            result=temporary*2
            state['outputs']=(result,)
        loop.close()
        parent_indexes=[event.index for event in parent.events]
        capture=projection.finish(result)
    whole=parent.finish()
  regional=capture._torch_execution_graph
  assert [event.index for event in regional.events]==list(range(1,len(regional.events)+1))
  assert len(whole.events)>len(regional.events)
  assert len(regional.loops)==1 and regional.loops[0].observed_iterations==[0,1]
  assert storage_traffic(regional)
  # Filtering/reindexing the regional view must never change its parent.
  assert [event.index for event in whole.events]==parent_indexes
  with torch.inference_mode():
    bind_projected_sources(capture,(x,))
    bind_metadata(capture,(x,))
    executable=capture.compile_torch(native_pointwise=True,borrow_outputs=True,native_donation=True)
    torch.testing.assert_close(executable(x),x*4+6,rtol=0,atol=0)


def test_projection_preserves_region_owned_routed_output_storage(resource_runtime):
  from torch.utils._python_dispatch import TorchDispatchMode
  class Router(TorchDispatchMode):
    def __torch_dispatch__(self,function,types,args=(),kwargs=None):
      if function is torch.ops.aten.neg.default:
        return torch.empty_like(args[0])
      return function(*args,**(kwargs or {}))
  owner=torch.nn.Identity();x=torch.arange(4,dtype=torch.float32)
  parent=GraphCapture('routed-output-ownership')
  with torch.inference_mode(),metadata_mode()as mode:
    fake=mode.from_tensor(x)
    with parent:
      register_inputs(parent,(fake,))
      with record_torch(parent),Router():
        projection=MetadataRegionProjection(parent,owner,(fake,))
        with record_torch(parent):
          result=-fake
          capture=projection.finish(result)
    whole=parent.finish()
  regional=capture._torch_execution_graph
  output=regional.tensors[regional.outputs[0]]
  storage=regional.storages[output.storage_id]
  assert not storage.external
  assert storage.allocation_event==output.producer_event
  assert storage.allocation_event in {event.id for event in regional.events}
  # The router's private factory is represented by the semantic outer ATen op.
  # Both views must preserve its fresh storage and the same producer relation.
  assert [event.name for event in whole.events] == ['aten.neg.default']
  original=whole.storages[output.storage_id]
  assert not original.external and original.allocation_event==storage.allocation_event
  assert output.id in whole.events[0].outputs
  assert whole.tensors[output.id].producer_event==original.allocation_event
  view=resource_runtime.view(resource_runtime.current_scope())
  def committed():
    return sum(group.committed_bytes for group in resource_runtime.snapshot(view).groups)
  assert committed()==0
  with torch.inference_mode():
    bind_projected_sources(capture,(x,));bind_metadata(capture,(x,))
    executable=capture.compile_torch(runtime=resource_runtime,native_pointwise=True,
        borrow_outputs=True,native_donation=True)
    assert committed()==4096
    result=executable(x)
    assert not torch._C._is_alias_of(result,x)
    torch.testing.assert_close(result,-x,rtol=0,atol=0)


def test_projection_records_unpublished_native_source_schema(monkeypatch):
  from types import SimpleNamespace

  import vecops
  from vecops import _precompile, _schema_bridge
  from vecops.graph import current_capture
  from vecops.graph._metadata import resolve_projected_functions
  from vecops.graph._replay import _reject_tensor_data_escapes
  definition=vecops.KernelDef('source',[
      vecops.TensorDef('A',[4],[1],dtype=vecops.float32),
      vecops.TensorDef('C',[4],[1],dtype=vecops.float32,access=vecops.TensorAccess.output),
  ])._native()
  registration=SimpleNamespace(library='projection_pending',name='source',source=None,
      kernel_def=definition,spec_order=None)
  wrapper=_schema_bridge._public_wrapper('projection_pending','source',definition,
      SimpleNamespace(_handle=123),None,registration,[False],[None])
  monkeypatch.setattr(_precompile,'compile_batch',lambda requests,**kwargs:
      _precompile.PrecompileResult(len(requests),len(requests),1,0.))
  monkeypatch.setattr(_schema_bridge,'compile_pending_torch_bridges',lambda **kwargs:0)
  owner=torch.nn.Identity();observed={}
  def model(x):
    parent=current_capture()
    p=MetadataRegionProjection(parent,owner,(x,));observed['projection']=p
    with record_torch(parent):
      with _reject_tensor_data_escapes():
        result=wrapper(x,torch.empty_like(x))
      observed['capture']=p.finish(result)
    return result
  def observe(reg,args):observed['projection'].record_native(reg,args)
  whole=vecops.precompile(model,torch.ones(4),capture_graph=True,
                          _torch_call_observer=observe,_graph_state_owner=owner)
  tape=observed['capture']._torch_replay_tape
  assert [x.function._schema.name for x in tape.instructions]==['aten::empty_like','projection_pending::source']
  assert tape.instructions[-1].result is None
  assert whole.prepared==1
  library=torch.library.Library('projection_pending','DEF')
  library.define(str(tape.instructions[-1].function._schema).split('::',1)[1])
  resolve_projected_functions(observed['capture'])
  assert tape.instructions[-1].function is torch.ops.projection_pending.source.default


def test_projection_records_router_outer_operator_once(monkeypatch):
  from types import SimpleNamespace

  import vecops
  from torch.utils._python_dispatch import TorchDispatchMode
  from vecops import _precompile, _schema_bridge
  from vecops.graph import current_capture
  definition=vecops.KernelDef('route',[
      vecops.TensorDef('A',[4],[1],dtype=vecops.float32),
      vecops.TensorDef('C',[4],[1],dtype=vecops.float32,access=vecops.TensorAccess.output),
  ])._native()
  reg=SimpleNamespace(library='projection_route',name='route',source=None,
      kernel_def=definition,spec_order=None)
  wrapper=_schema_bridge._public_wrapper('projection_route','route',definition,
      SimpleNamespace(_handle=124),None,reg,[False],[None])
  monkeypatch.setattr(_precompile,'compile_batch',lambda requests,**kwargs:
      _precompile.PrecompileResult(len(requests),len(requests),1,0.))
  monkeypatch.setattr(_schema_bridge,'compile_pending_torch_bridges',lambda **kwargs:0)
  class Router(TorchDispatchMode):
    def __torch_dispatch__(self,operation,types,args=(),kwargs=None):
      if operation is torch.ops.aten.neg.default:
        return wrapper(args[0],torch.empty_like(args[0]))
      return operation(*args,**(kwargs or {}))
  owner=torch.nn.Identity();seen={}
  def model(x):
    parent=current_capture()
    with Router():
      p=MetadataRegionProjection(parent,owner,(x,));seen['projection']=p
      with record_torch(parent):
        result=-x;seen['capture']=p.finish(result)
    return result
  def observe(reg,args):seen['projection'].record_native(reg,args)
  value=torch.arange(4,dtype=torch.float32)+1
  result=vecops.precompile(model,value,capture_graph=True,_graph_state_owner=owner,
                           _torch_call_observer=observe)
  capture=seen['capture']
  assert result.prepared==1 # the routed native request is still compiled
  assert [x.function._schema.name for x in capture._torch_replay_tape.instructions]==['aten::neg']
  with torch.inference_mode():
    bind_metadata(capture,(value,))
    executable=capture.compile_torch()
    torch.testing.assert_close(executable(value),-value,rtol=0,atol=0)


@pytest.mark.parametrize('samples', [1, 2, 3])
def test_discovery_charges_live_views_without_pinning_prior_samples(samples):
  import weakref
  from vecops.graph.metadata_regions import MetadataRegions

  class Owner(torch.nn.Module):
    def initialize(self, x, alias):
      return ()

    def forward(self, x, alias, *, cache_values):
      return x.sin() + alias

  owner = Owner()
  capture = GraphCapture('sample-lifetime')
  regions = MetadataRegions()
  previous = None
  with torch.inference_mode(), metadata_mode(), regions.scope():
    with capture, record_torch(capture):
      for sample in range(samples):
        pair = torch.empty(16, 8)
        view = pair[1::2].T
        if previous:
          assert previous() is None
        previous = weakref.ref(view)
        result = regions.call(
            'sample', owner, owner.forward, None, (view, pair[1::2].T),
            dict(initializer='initialize', native_pointwise=False, repeat_metadata=True))
        assert tuple(result.shape) == (8, 8)
        del pair, view, result
      regions.finish_discovery()
    capture.finish()
    assert previous() is None
    receipts = regions.workspaces.framework.export()
    roots = [row for row in receipts['records'] if row['bytes'] == 16 * 8 * 4]
    assert len(roots) == samples
    assert all(a['end'] <= b['begin'] for a, b in zip(roots, roots[1:]))

  class Consumer:
    def _adopt_metadata_region(self, region):
      for projection in region.projections:
        inputs = projection._torch_replay_tape.input_leaves
        x, alias = inputs[:2]
        assert x is not alias
        assert x.untyped_storage() is alias.untyped_storage()
        for tensor in (x, alias):
          assert tensor.storage_offset() == 8
          assert tensor.stride() == (1, 16)
          assert tuple(tensor.shape) == (8, 8)
          assert tensor.untyped_storage().nbytes() == 512
      adopted.append(region.name)

  adopted = []
  with torch.inference_mode(), metadata_mode():
    regions.prepare(Consumer())
  assert adopted == ['sample']


def test_supplemental_capture_registers_only_used_alias_groups():
  module = torch.nn.Module()
  base = torch.nn.Parameter(torch.arange(16.))
  module.register_parameter('base', base)
  module.register_buffer('view', base.detach()[2:7])
  module.register_buffer('unused', torch.ones(2))
  with metadata_mode() as mode:
    proxy = mode.state_proxy(base)
    assert mode.state_proxy(base) is proxy
    capture = GraphCapture('supplement')
    with capture:
      register_module_state(capture, module, fake_mode=mode, lazy=True)
      assert not capture.tensors
      with record_torch(capture):
        mode.state_proxy(module.view).clone()
    assert capture.tensor_id(base) == capture.tensor_id(proxy)
    assert capture.tensors[capture.tensor_id(base)].storage_id == capture.tensors[capture.tensor_id(module.view)].storage_id
    with pytest.raises(KeyError):
      capture.tensor_id(module.unused)
    capture.finish()
  with metadata_mode() as other:
    assert other.state_proxy(base) is not proxy
