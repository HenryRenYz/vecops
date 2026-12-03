# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Executable GraphCapture must never replay a Python model/operator loop."""
import gc
import weakref

import pytest

torch = pytest.importorskip('torch')
from vecops import graph, planner


def _compile(function, *args, **kwargs):
  capture = graph.GraphCapture('native-replay-test')
  expected = capture.capture_torch(function, *args, **kwargs)
  return capture, capture.compile_torch(), expected


def test_executor_polls_between_boxed_cpu_kernels():
  import ctypes
  from vecops.graph._replay import _load_executor

  tensor = torch.ones(4, dtype=torch.float32)
  observed = []
  payload = (ctypes.c_float * tensor.numel()).from_address(tensor.data_ptr())
  callback = ctypes.CFUNCTYPE(None, ctypes.c_void_p)

  @callback
  def poll(context):
    state = (ctypes.c_float * tensor.numel()).from_address(context)
    observed.append(tuple(state))

  executor = _load_executor()("""
graph(%input : Tensor):
  %one : int = prim::Constant[value=1]()
  %two : int = prim::Constant[value=2]()
  %sum : Tensor = aten::add_(%input, %one, %one)
  %product : Tensor = aten::mul_(%sum, %two)
  %output : (Tensor) = prim::TupleConstruct(%product)
  return (%output)
""", [tensor], ctypes.addressof(payload), ctypes.cast(poll, ctypes.c_void_p).value, 0, 0, [])
  output, = executor.run([tensor])
  assert observed == [(2.0,) * 4, (4.0,) * 4]
  assert torch.equal(output, torch.full_like(tensor, 4))


def test_executor_reads_hit_without_lock_and_rechecks_after_lock(tmp_path, monkeypatch):
  from contextlib import contextmanager
  from pathlib import Path
  from types import SimpleNamespace
  from vecops import _cache_lock
  from vecops.graph import _replay

  monkeypatch.setenv('VECOPS_GRAPH_REPLAY_CACHE', str(tmp_path))
  monkeypatch.setenv('VECOPS_GRAPH_REPLAY_CXX', '/mock/compiler')
  monkeypatch.setattr(_replay.shutil, 'which', lambda _: '/mock/compiler')
  monkeypatch.setattr(_replay.subprocess, 'check_output', lambda *_, **__: 'compiler version')
  monkeypatch.setattr(_replay.subprocess, 'run', lambda *_, **__: pytest.fail('peer already built the executor'))
  monkeypatch.setattr(_replay, '_executor_class', None)
  monkeypatch.setattr(_replay, '_executor_namespace', None)
  executor = object()
  monkeypatch.setattr(torch, 'classes', type('Classes', (), {
      '__getattr__': lambda self, name: SimpleNamespace(Executor=executor)})())
  loaded = []
  monkeypatch.setattr(torch.ops, 'load_library', lambda path: loaded.append(Path(path).read_bytes()))

  @contextmanager
  def peer_publish(lock):
    assert lock.name == 'build.lock'
    (lock.parent / 'executor.so').write_bytes(b'complete executor')
    yield

  monkeypatch.setattr(_cache_lock, 'file_lock', peer_publish)
  assert _replay._load_executor() is executor
  monkeypatch.setattr(_replay, '_executor_class', None)
  monkeypatch.setattr(_cache_lock, 'file_lock', lambda *_: pytest.fail('published executor needs no lock'))
  assert _replay._load_executor() is executor
  assert loaded == [b'complete executor', b'complete executor']


@pytest.mark.parametrize('protocol', ['exchange', 'publication'])
def test_prepare_rejects_an_unretired_communication_lease(protocol, monkeypatch):
  from types import SimpleNamespace
  from vecops.distributed import _graph_contracts
  from vecops.graph._replay import _Instruction, _Ref
  from vecops.graph.ir import Event, ExecutionGraph, StorageValue, TensorMetadata, TensorValue

  capture = graph.GraphCapture('unretired-lease')
  execution = ExecutionGraph(capture.name, [], {}, {})
  for index, name in enumerate(('ticket', 'source', 'output')):
    execution.storages[name] = StorageValue(name, 24, external=True)
    metadata = TensorMetadata((2,), (1,), 'torch.float32', 'cpu',
                              element_size=4, storage_offset=2*index, logical_bytes=8)
    execution.tensors[name] = TensorValue(name, metadata, name)
  execution.events.append(Event('begin', 0, 'operator', protocol))

  def operation():
    raise AssertionError('metadata preparation cannot execute a collective')

  result = None
  if protocol == 'publication':
    monkeypatch.setattr(_graph_contracts, '_tensor_transfers', {})
    _graph_contracts.register_tensor_transfer('vecops_comm::start_publication',
        'vecops_comm::wait_publication', match_binding=True)
    operation._schema = torch._C.parse_schema(
        'vecops_comm::start_publication(Tensor[] outputs, Tensor[] inputs, int binding) -> Tensor')
    arguments = ((_Ref('output'),), (_Ref('source'),), 13)
    result = _Ref('ticket')
    error = 'asynchronous transfer must be waited before graph exit'
  else:
    operation._schema = torch._C.parse_schema('vecops_comm::exchange(Tensor slot) -> ()')
    arguments = (13, 0, 0, (_Ref('source'), _Ref('output')))
    error = 'page exchange lease must be retired'
  capture._torch_execution_graph = execution
  capture._torch_replay_tape = SimpleNamespace(
      instructions=[_Instruction('begin', operation, arguments, result, 'highest')],
      input_refs=[], output_leaves=[])
  with pytest.raises(ValueError, match=error):
    capture.prepare_torch()


def test_native_interpreter_mixed_aten_views_copies_and_static_guards():
  value = torch.arange(24.).reshape(4, 6).t()
  def model(x, factor=2):
    y = x.to(torch.bfloat16).contiguous().to(torch.float32)
    y.mul_(factor)
    return {'full':y, 'view':y[:, 1:3], 'static':'ok'}
  capture, replay, expected = _compile(model, value, factor=2)
  actual = replay(value + 1, factor=2)
  reference = model(value + 1, factor=2)
  torch.testing.assert_close(actual['full'], reference['full'], rtol=0, atol=0)
  assert actual['full'].untyped_storage()._cdata == actual['view'].untyped_storage()._cdata
  assert replay.graph is capture._torch_execution_graph
  assert not any(x in replay.ir for x in ('PythonOp', 'CallFunction', 'CallMethod'))
  with pytest.raises((RuntimeError, ValueError), match='metadata|structure'):
    replay(torch.zeros(4, 6), factor=2)
  with pytest.raises(ValueError, match='non-Tensor'):
    replay(value, factor=3)
  with pytest.raises(RuntimeError, match='metadata'):
    replay(value.to(torch.float64), factor=2)
  torch.testing.assert_close(expected['view'], expected['full'][:, 1:3])


def test_dynamic_input_view_is_emitted_only_if_referenced():
  def model(x):
    x.view(6)  # Unused view of an input. No runtime view is needed.
    return x.transpose(0, 1), x + 1

  value = torch.arange(6., dtype=torch.float32).reshape(2, 3)
  _, replay, _ = _compile(model, value)
  rebound = value.clone()
  actual_view, actual_sum = replay(rebound)
  expected_view, expected_sum = model(rebound)
  torch.testing.assert_close(actual_view, expected_view, rtol=0, atol=0)
  torch.testing.assert_close(actual_sum, expected_sum, rtol=0, atol=0)
  assert actual_view.untyped_storage()._cdata == rebound.untyped_storage()._cdata
  assert replay.ir.count('::static_view(') == 1


def test_default_cpu_rng_is_preserved_by_capture_and_advanced_by_replay():
  torch.manual_seed(1923)
  value = torch.ones(17)
  before = torch.get_rng_state().clone()
  capture, replay, expected = _compile(lambda x:x + torch.randn_like(x), value)
  assert torch.equal(before, torch.get_rng_state())
  first = replay(value); second = replay(value)
  torch.testing.assert_close(first, expected, rtol=0, atol=0)
  assert not torch.equal(first, second)
  torch.manual_seed(1923)
  torch.testing.assert_close(replay(value), expected, rtol=0, atol=0)


def test_failed_capture_restores_context_rng_and_rejects_explicit_generator():
  def fail(x):
    torch.randn_like(x)
    return x.nonzero()
  capture = graph.GraphCapture('failure');before = torch.get_rng_state().clone()
  with pytest.raises(ValueError, match='unsupported'):
    capture.capture_torch(fail, torch.ones(4))
  assert graph.current_capture() is None
  assert torch.equal(before, torch.get_rng_state())
  with pytest.raises(RuntimeError, match='successfully'):
    capture.compile_torch()
  generator = torch.Generator().manual_seed(13);state=generator.get_state().clone()
  with pytest.raises(ValueError, match='Generator'):
    graph.GraphCapture('generator').capture_torch(
        lambda x:torch.randn(x.shape, generator=generator), torch.ones(4))
  assert torch.equal(state, generator.get_state())


def test_alias_guards_cover_storage_identity_and_distinct_frombuffer_overlap():
  def model(x, y):
    x.add_(1)
    return y + 2
  backing = torch.arange(12.)
  _, replay, _ = _compile(model, backing[:8], backing[4:])
  new = torch.arange(12.)
  torch.testing.assert_close(replay(new[:8], new[4:]), new[4:] + 2)
  with pytest.raises(RuntimeError, match='metadata|alias'):
    replay(torch.ones(8), torch.ones(8))
  # Two separately created StorageImpls can share/overlap a Python buffer.
  raw = bytearray(64)
  a = torch.frombuffer(raw, dtype=torch.float32, count=8, offset=0)
  b = torch.frombuffer(raw, dtype=torch.float32, count=8, offset=16)
  _, overlap, _ = _compile(model, a, b)
  other = bytearray(64)
  aa = torch.frombuffer(other, dtype=torch.float32, count=8, offset=0)
  bb = torch.frombuffer(other, dtype=torch.float32, count=8, offset=16)
  overlap(aa, bb)
  with pytest.raises(RuntimeError, match='alias'):
    overlap(torch.ones(8), torch.ones(8))
  _, independent, _ = _compile(model, torch.ones(8), torch.ones(8))
  with pytest.raises(RuntimeError, match='alias'):
    independent(aa, bb)


def test_python_dispatch_modes_subclasses_and_python_custom_ops_are_rejected():
  from torch.utils._python_dispatch import TorchDispatchMode
  class Mode(TorchDispatchMode):
    def __torch_dispatch__(self, function, types, args=(), kwargs=None):
      return function(*args, **(kwargs or {}))
  _, replay, _ = _compile(lambda x:x + 1, torch.ones(4))
  with Mode(), pytest.raises(RuntimeError, match='TorchDispatchMode'):
    replay(torch.ones(4))
  class Subclass(torch.Tensor):
    pass
  with pytest.raises(TypeError, match='subclasses'):
    replay(torch.ones(4).as_subclass(Subclass))
  library = torch.library.Library('vecops_replay_python_test', 'DEF')
  library.define('python_cpu(Tensor x) -> Tensor')
  library.impl('python_cpu', lambda x:x + 1, 'CPU')
  capture = graph.GraphCapture('python-custom')
  capture.capture_torch(torch.ops.vecops_replay_python_test.python_cpu.default, torch.ones(4))
  with pytest.raises(ValueError, match='proven C\+\+ CPU'):
    capture.compile_torch(native_operators={'vecops_replay_python_test::python_cpu':library})


def test_weights_are_live_storage_bindings_not_folded_tensor_constants():
  class Model(torch.nn.Module):
    def __init__(self):
      super().__init__();self.weight=torch.nn.Parameter(torch.ones(4))
    def forward(self, x):
      return x + self.weight * 2
  model = Model();_, replay, _ = _compile(model, torch.ones(4))
  model.forward = lambda *args:(_ for _ in ()).throw(AssertionError('Python model called'))
  with torch.no_grad():model.weight.add_(3)
  torch.testing.assert_close(replay(torch.ones(4)), torch.full((4,), 9.))
  del model;gc.collect()
  torch.testing.assert_close(replay(torch.ones(4)), torch.full((4,), 9.))


def test_compile_releases_intermediates_and_exceptions_release_replay_lock():
  references=[]
  def model(x, index):
    middle = x + 2;references.append(weakref.ref(middle))
    return middle[index]
  capture, replay, _ = _compile(model, torch.ones(8), torch.tensor([0, 1]))
  gc.collect();assert references[0]() is None
  with pytest.raises((RuntimeError, IndexError)):
    replay(torch.ones(8), torch.tensor([90, 91]))
  torch.testing.assert_close(replay(torch.ones(8), torch.tensor([0, 1])), torch.full((2,), 3.))
  again = capture.compile_torch()
  torch.testing.assert_close(again(torch.ones(8), torch.tensor([0, 1])), torch.full((2,), 3.))


def test_native_vecops_out_side_effects_and_bridge_owner_survive(tmp_path, monkeypatch):
  import vecops
  import vecops.language as T
  from dsl_test_utils import make_compiler
  torch.set_num_threads(2)
  compiler = make_compiler(target='Native', jobs=2,
      cache_dir=tmp_path/'kernel', build_dir=tmp_path/'build')
  @T.jit(out_idx=-1, compiler=compiler)
  def factory():
    @T.template
    def kernel(A:T.Tensor((8,), dtype='float32'), C:T.Tensor((8,), dtype='float32')):
      for i in T.grid(8, parallel='require'):
        T.store(C[i], T.load(A[i]) * 3)
    return kernel
  kernel=factory()
  kernel(torch.ones(8)) # Materialize actual C++ Torch registration before capture.
  def model(x, output):
    kernel(x, output)
    return x + 1 # Native out side effect must remain despite unused op return.
  output=torch.empty(8);capture, replay, _=_compile(model, torch.ones(8), output)
  def forbidden(*args, **kwargs):raise AssertionError('Python bridge called during replay')
  monkeypatch.setattr(kernel._core, 'torch', forbidden)
  data=torch.arange(8.);out=torch.empty(8)
  replay(data, out)
  torch.testing.assert_close(out, data * 3)
  assert 'vecops_language::' in replay.ir
  del kernel, compiler;gc.collect()
  replay(data + 1, out)
  torch.testing.assert_close(out, (data + 1) * 3)
  schema=next(i.function._schema for i in capture._torch_replay_tape.instructions
              if i.function._schema.name.startswith('vecops_language::'))
  namespace, opname=schema.name.split('::', 1)
  calls=[]
  def python_replacement(*args):
    calls.append(True)
    raise AssertionError('dispatcher replacement entered Python')
  replacement=torch.library.Library(namespace, 'IMPL')
  try:
    replacement.impl(opname, python_replacement, 'CPU')
    try:
      replay(data, out)
    except RuntimeError as error:
      assert 'invalidated' in str(error)
    else:
      torch.testing.assert_close(out, data * 3)
    assert not calls
  finally:
    replacement._destroy()


@pytest.mark.parametrize('shape', [(), (0,), (2, 0, 3), (2, 3, 4, 5)])
def test_scalar_empty_and_memory_format_shapes(shape):
  value = torch.ones(shape)
  if len(shape) == 4:
    value = value.contiguous(memory_format=torch.channels_last)
  _, replay, expected = _compile(lambda x:x.clone(memory_format=torch.preserve_format) + 2, value)
  torch.testing.assert_close(replay(value), expected, rtol=0, atol=0)


def test_overlap_component_also_guards_relative_displacements():
  raw=bytearray(96)
  def t(offset):return torch.frombuffer(raw, dtype=torch.float32, count=8, offset=offset)
  _, replay, _ = _compile(lambda a,b,c:a + b + c, t(0), t(16), t(40))
  # Still one connected overlap component, but its pairwise geometry changed.
  with pytest.raises(RuntimeError, match='byte-overlap'):
    replay(t(0), t(16), t(24))


def _resource_runtime():
  from vecops.memory import native as m
  def obj(name,**fields):
    value=getattr(m,name)()
    for key,item in fields.items():setattr(value,key,item)
    return value
  resources=obj('ResourceGraph',agents=[obj('Agent',id='executor',capabilities=['host_load_store'],address_space='host')],
      pools=[obj('MemoryPool',id='uma',capacity_bytes=1<<20,address_space='host',granularity_bytes=4096,
                 page_sizes_bytes=[4096],capacity_group='capacity')],
      capacity_groups=[obj('CapacityGroup',id='capacity',capacity_bytes=1<<20)],
      access=[obj('AccessConnection',id='access',rule='custom',agent='executor',pool='uma',
                  access=[m.AccessMode.read,m.AccessMode.write],mapping=m.MappingMode.direct)])
  resources.domains=[obj('AllocationDomain',id='eager',rule='arbitrary',members=['uma'])]
  discovery=obj('LinuxDiscovery',graph=resources,
      scope=obj('Scope',executable_agents=['executor'],allocatable_pools=['uma'],accessible_pools=['uma'],execution_slots={'executor':1}),
      pool_bindings=[obj('LinuxPoolBinding',pool='uma',numa_nodes=[])],pool_available_bytes={'uma':1<<20})
  return m.make_linux_runtime(discovery,obj('LinuxRuntimeOptions',participant='test'))


def _committed(runtime):
  view=runtime.view(runtime.current_scope())
  return sum(group.committed_bytes for group in runtime.snapshot(view).groups)


def _factory_plan(execution,runtime):
  from vecops.memory import native
  view=runtime.view(runtime.current_scope())
  requirements=[req for req in planner.requirements_from_graph(execution) if req.allocated]
  return planner.GraphMemoryCompiler(runtime,view,runtime.snapshot(view),native_module=native).compile(requirements)


def _factory_model(value):
  temporary=torch.empty_like(value)
  temporary.copy_(value + 1)
  return temporary * 3


def test_same_capture_plan_reuses_private_factory_arena_and_preserves_output_values():
  value=torch.arange(8.);capture=graph.GraphCapture('planned')
  capture.capture_torch(_factory_model, value)
  runtime=_resource_runtime();plan=_factory_plan(capture._torch_execution_graph,runtime)
  replay=capture.compile_torch(memory_program=plan,runtime=runtime)
  assert replay.planned_factory_count == 1
  assert replay.allocator_policy['functional_aten']=='native ATen allocator'
  result=replay(value);saved=result.clone()
  torch.testing.assert_close(replay(value + 4), (value + 5) * 3)
  torch.testing.assert_close(result, saved)
  assert _committed(runtime)>0


def test_resource_factory_owner_survives_explicit_program_close():
  value=torch.arange(8.)
  runtime=_resource_runtime()
  capture=graph.GraphCapture('resource-factory-owner')
  expected=capture.capture_torch(_factory_model,value)
  plan=_factory_plan(capture._torch_execution_graph,runtime)
  view=runtime.view(runtime.current_scope())
  prepared=plan.prepare(runtime,view).materialize()
  replay=capture.compile_torch(memory_program=prepared,runtime=runtime)
  prepared.close()
  assert _committed(runtime)>0
  torch.testing.assert_close(replay(value),expected)
  other=graph.GraphCapture('resource-other-owner')
  other.capture_torch(_factory_model,value)
  other_replay=other.compile_torch(runtime=runtime)
  torch.testing.assert_close(other_replay(value+2),(value+3)*3)
  torch.testing.assert_close(replay(value),expected)




def test_bound_output_is_explicitly_borrowed_and_can_be_cloned():
  buffer=torch.empty(8)
  _, replay, _=_compile(lambda x:buffer.copy_(x + 1), torch.ones(8))
  first=replay(torch.ones(8));saved=first.clone()
  second=replay(torch.ones(8) * 4)
  assert first.data_ptr()==second.data_ptr()
  torch.testing.assert_close(first, torch.full((8,), 5.))
  torch.testing.assert_close(saved, torch.full((8,), 2.))


def test_real_tensor_factory_detach_and_constant_binding_can_recompile():
  capture, replay, expected=_compile(lambda x:x + torch.tensor([1., 2., 3.]), torch.ones(3))
  torch.testing.assert_close(replay(torch.ones(3)), expected)
  again=capture.compile_torch()
  torch.testing.assert_close(again(torch.ones(3)), expected)
  with pytest.raises(ValueError, match='unsupported'):
    graph.GraphCapture('resize').capture_torch(lambda x:x.resize_(9), torch.ones(3))


def test_empty_storage_inside_overlap_component_does_not_split_component():
  raw=bytearray(96)
  a=torch.frombuffer(raw, dtype=torch.uint8, count=80, offset=0)
  b=torch.frombuffer(raw, dtype=torch.uint8, count=16, offset=60)
  storage=torch._C._construct_storage_from_data_pointer(a.data_ptr()+50, torch.device('cpu'), 0)
  empty=torch.empty(0, dtype=torch.uint8).set_(storage)
  _, replay, _=_compile(lambda x,e,y:x.sum() + y.sum() + e.sum(), a, empty, b)
  other=bytearray(96)
  aa=torch.frombuffer(other, dtype=torch.uint8, count=80, offset=0)
  bb=torch.frombuffer(other, dtype=torch.uint8, count=16, offset=60)
  ee_storage=torch._C._construct_storage_from_data_pointer(aa.data_ptr()+50, torch.device('cpu'), 0)
  ee=torch.empty(0, dtype=torch.uint8).set_(ee_storage)
  replay(aa, ee, bb)
  with pytest.raises(RuntimeError, match='byte-overlap'):
    replay(aa, ee, torch.ones(16, dtype=torch.uint8))


def test_planned_factory_view_chain_rejects_absolute_storage_offset():
  def model(value):
    temporary=torch.empty_like(value)
    temporary.copy_(value)
    alias=temporary.view(-1)
    return torch.as_strided(alias, value.shape, value.stride(), 0) + 1
  capture=graph.GraphCapture('planned-offset')
  capture.capture_torch(model, torch.ones(8))
  runtime=_resource_runtime();plan=_factory_plan(capture._torch_execution_graph,runtime)
  with pytest.raises(ValueError, match='storage-offset'):
    capture.compile_torch(memory_program=plan,runtime=runtime)


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_wrapped_python_float_preserves_scalar_tensor_promotion(dtype):
  value=torch.tensor(2., dtype=dtype)
  _, replay, expected=_compile(lambda x:(x / 16.0 * 0.25)[None] * torch.ones(8, dtype=dtype), value)
  actual=replay(value)
  assert actual.dtype==expected.dtype
  torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_each_native_node_preserves_eager_matmul_precision_and_restores_caller():
  old=torch.get_float32_matmul_precision()
  try:
    torch.set_float32_matmul_precision('medium')
    x=torch.randn(37,256);weight=torch.randn(256,384)
    def model(x):
      try:
        torch.set_float32_matmul_precision('highest')
        exact=torch.einsum('mk,kn->mn',x,weight)
      finally:torch.set_float32_matmul_precision('medium')
      return exact,torch.einsum('mk,kn->mn',x,weight)
    capture,replay,expected=_compile(model,x)
    torch.set_float32_matmul_precision('high')
    result=replay(x)
    assert torch.get_float32_matmul_precision()=='high'
    for a,b in zip(result,expected):assert torch.equal(a,b)
    assert 'vecops_matmul_precision="highest"' in replay.ir
    with torch.autocast('cpu',dtype=torch.bfloat16):
      with pytest.raises(RuntimeError,match='autocast'):replay(x)
    # An internal autocast context is normalized by Torch before this recorder:
    # explicit cast operators and the BF16 matrix product enter the tape.
    inner,inner_replay,inner_expected=_compile(lambda x:_autocast_mm(x,weight),x)
    assert torch.equal(inner_replay(x),inner_expected)
  finally:torch.set_float32_matmul_precision(old)


def _autocast_mm(x,weight):
  with torch.autocast('cpu',dtype=torch.bfloat16):return x @ weight


def test_matmul_policy_restores_caller_after_native_exception():
  old=torch.get_float32_matmul_precision()
  try:
    torch.set_float32_matmul_precision('medium')
    table=torch.arange(8.)
    def model(index):
      try:
        torch.set_float32_matmul_precision('highest')
        return table[index]
      finally:torch.set_float32_matmul_precision('medium')
    _,replay,_=_compile(model,torch.tensor([1,2]))
    torch.set_float32_matmul_precision('high')
    with pytest.raises(RuntimeError,match='index'):
      replay(torch.tensor([99,2]))
    assert torch.get_float32_matmul_precision()=='high'
    assert torch.equal(replay(torch.tensor([1,2])),torch.tensor([1.,2.]))
  finally:torch.set_float32_matmul_precision(old)


def test_factory_default_dtype_is_frozen_per_observed_tensor_result():
  old=torch.get_default_dtype()
  try:
    torch.set_default_dtype(torch.float32)
    def model(x):
      try:
        torch.set_default_dtype(torch.float64)
        return torch.ones(7)+x,torch.empty(3).fill_(4),torch.randn(5),torch.ones_like(x)
      finally:torch.set_default_dtype(torch.float32)
    torch.manual_seed(77)
    capture,replay,expected=_compile(model,torch.ones(7))
    torch.set_default_dtype(torch.float16)
    actual=replay(torch.ones(7,dtype=torch.float32))
    for a,b in zip(actual,expected):assert torch.equal(a,b) and a.dtype==b.dtype
    assert torch.get_default_dtype()==torch.float16
  finally:torch.set_default_dtype(old)


def test_produced_capture_temporaries_are_released_before_compile():
  references=[]
  def model(x):
    y=x+1;references.append(weakref.ref(y))
    for i in range(200):y=y+1
    return y*2
  value=torch.ones(7)
  capture=graph.GraphCapture('weak-temporary-capture')
  expected=capture.capture_torch(model,value)
  gc.collect()
  assert references[0]() is None
  assert len(capture._torch_replay_tape.tensors)==1
  replay=capture.compile_torch()
  assert torch.equal(replay(value),expected)


@pytest.mark.parametrize('drop_original',[False,True])
def test_unrecorded_alias_of_produced_storage_is_rejected(drop_original):
  def model(x):
    value=x+1
    with torch._C._DisableTorchDispatch():hidden=value.detach()
    if drop_original:del value
    return hidden*2
  with pytest.raises(ValueError,match='unrecorded storage alias'):
    graph.GraphCapture('hidden-data-alias').capture_torch(model,torch.ones(8))
  assert graph.current_capture() is None


def test_hidden_python_dispatcher_tls_is_rejected_even_at_cpp_entry():
  _,replay,_=_compile(lambda x:x+1,torch.ones(8))
  with torch._C._EnablePythonDispatcher():
    with pytest.raises(RuntimeError,match='dispatch'):
      replay(torch.ones(8))
    with pytest.raises(RuntimeError,match='dispatch'):
      replay._executor.run([torch.ones(8)])
    with pytest.raises(RuntimeError,match='dispatch'):
      graph.GraphCapture('hidden-tls').capture_torch(lambda x:x+1,torch.ones(8))


def test_cpp_entry_rejects_wrapper_keys_before_virtual_metadata_or_python():
  _,replay,_=_compile(lambda x:x+1,torch.ones(8))
  class Wrapper(torch.Tensor):
    @staticmethod
    def __new__(cls):
      return torch.Tensor._make_wrapper_subclass(cls,(8,),strides=(1,),dtype=torch.float32,device='cpu')
    @classmethod
    def __torch_dispatch__(cls,*args,**kwargs):
      raise AssertionError('C++ rejection must not enter Python subclass dispatch')
  wrapper=Wrapper()
  with pytest.raises(RuntimeError,match='unsupported.*dispatch key'):
    replay._executor.run([wrapper])


def test_legacy_registration_module_owner_list_is_supported(monkeypatch):
  import vecops._schema_bridge as bridge
  owner=object()
  monkeypatch.setattr(bridge,'_loaded_bridge_modules',[owner])
  _,replay,expected=_compile(lambda x:x+1,torch.ones(8))
  assert owner in replay._owners
  assert torch.equal(replay(torch.ones(8)),expected)


def test_ordinary_data_property_is_dispatcher_visible_and_keeps_dynamic_alias():
  def model(x):
    value=x+1;hidden=value.data;del value
    return hidden*2
  capture,replay,expected=_compile(model,torch.ones(8))
  assert any(i.function._schema.name=='aten::detach' for i in capture._torch_replay_tape.instructions)
  assert torch.equal(replay(torch.ones(8)*7),torch.ones(8)*16)


@pytest.mark.parametrize('method',['numpy','tolist','item'])
def test_python_tensor_data_escapes_are_rejected_before_becoming_constants(method):
  def model(x):
    value=x.sum()
    if method=='numpy':return torch.from_numpy(value.numpy().copy())
    if method=='tolist':return value.tolist()
    return value.item()
  with pytest.raises(ValueError,match='unsupported.*data escape'):
    graph.GraphCapture('data-escape').capture_torch(model,torch.ones(8))
  assert graph.current_capture() is None


@pytest.mark.parametrize('profile', ['native', 'python', 'older-sdk', 'declined-native'])
def test_storage_identity_escape_rejects_nested_calls_and_restores_profile(monkeypatch, profile):
  import sys
  from vecops import _C
  from vecops.graph._replay import _reject_tensor_data_escapes

  if profile == 'native' and not hasattr(_C, '_install_graph_alias_check'):
    pytest.skip('native alias check requires the current SDK')
  if profile == 'older-sdk':
    monkeypatch.delattr(_C, '_install_graph_alias_check', raising=False)
  if profile == 'declined-native':
    monkeypatch.setattr(_C, '_install_graph_alias_check', lambda _state: None, raising=False)
  original = sys.getprofile()
  events = []

  def observe(_frame, event, _argument):
    events.append(event)

  previous = observe if profile == 'python' else None
  value = torch.ones(1)
  try:
    sys.setprofile(previous)
    with _reject_tensor_data_escapes():
      outer = sys.getprofile()
      with _reject_tensor_data_escapes():
        pass
      assert sys.getprofile() is outer
      if profile == 'native':
        assert type(outer) is tuple
      with pytest.raises(ValueError, match='storage identity observation'):
        torch._C._is_alias_of(value, value)
    assert sys.getprofile() is previous
    assert torch._C._is_alias_of(value, value)
  finally:
    sys.setprofile(original)
  if previous is not None:
    assert 'c_call' in events


def test_distinct_storage_pointer_alias_of_produced_tensor_is_rejected():
  import ctypes
  def model(x):
    value=x+1
    raw=(ctypes.c_float*8).from_address(value.data_ptr());raw._tensor_owner=value
    hidden=torch.frombuffer(raw,dtype=torch.float32)
    return hidden*2
  with pytest.raises(ValueError,match='tensor data escape.*data_ptr'):
    graph.GraphCapture('cross-storage-hidden-alias').capture_torch(model,torch.ones(8))


def test_capture_and_private_arena_do_not_need_cyclic_gc_to_release():
  was_enabled=gc.isenabled();gc.disable()
  try:
    value=torch.arange(8.)
    capture=graph.GraphCapture('no-capture-cycle')
    capture.capture_torch(_factory_model,value)
    reference=weakref.ref(capture)
    runtime=_resource_runtime();plan=_factory_plan(capture._torch_execution_graph,runtime)
    replay=capture.compile_torch(memory_program=plan,runtime=runtime)
    del capture
    assert reference() is None, 'mode classes, weak identity callbacks and tape must not retain capture'
    assert _committed(runtime)>0
    del replay
    assert _committed(runtime)==0, 'physical roots must release without gc.collect()'
  finally:
    if was_enabled:gc.enable()


def test_compile_error_releases_arena_even_while_traceback_is_retained_and_can_retry():
  def model(x):
    temporary=torch.empty_like(x);temporary.copy_(x)
    return temporary.view(-1).as_strided((4,),(1,),0)*2
  value=torch.ones(8)
  capture=graph.GraphCapture('compile-rollback')
  expected=capture.capture_torch(model,value)
  original={key:tensor.data_ptr()for key,tensor in capture._torch_replay_tape.storage_bindings.items()}
  runtime=_resource_runtime();plan=_factory_plan(capture._torch_execution_graph,runtime)
  was_enabled=gc.isenabled();gc.disable()
  try:
    with pytest.raises(ValueError,match='storage-offset') as failure:
      capture.compile_torch(memory_program=plan,runtime=runtime)
    assert failure.value.__traceback__ is not None
    assert _committed(runtime)==0
    assert {key:tensor.data_ptr()for key,tensor in capture._torch_replay_tape.storage_bindings.items()}==original
    # The retry adopts an explicitly relative offset, which is representable
    # after resource-program slab placement; the failed absolute form remains
    # unsupported even with automatic planning.
    for instruction in capture._torch_replay_tape.instructions:
      if instruction.function._schema.name=='aten::as_strided':
        instruction.arguments=(*instruction.arguments[:-1],None)
    replay=capture.compile_torch(runtime=runtime)
    assert torch.equal(replay(value),expected)
  finally:
    if was_enabled:gc.enable()


def test_tensor_build_without_named_tensor_property(monkeypatch):
  # Some Torch builds omit the Python named-tensor property entirely. Ordinary
  # dense tensors must still pass replay's boundary checks on those builds.
  def unavailable(self):
    raise AttributeError('named tensor support is unavailable')
  monkeypatch.setattr(torch.Tensor, 'names', property(unavailable))
  _, replay, _ = _compile(lambda x: x + 1, torch.arange(7.))
  torch.testing.assert_close(replay(torch.arange(7.) + 3), torch.arange(7.) + 4)
def test_executor_recipe_relocates_only_the_recorded_operands():
  from types import SimpleNamespace
  from vecops.graph import _executor_recipe

  text = """graph(%input : Tensor):
  %1 : int = prim::Constant[value=42]()
  %2 : int = prim::Constant[value=42]()
   = vecops_comm::run[vecops_plan_address=810](%1, %input)
   = vecops_language::example[other_vecops_plan_address=821, vecops_plan_address=820](%2, %input)
  return ()
"""
  def plans(first, second):
    return {ordinal:(SimpleNamespace(abi_address=address), [1], [0], [])
            for ordinal,address in ((7,first),(9,second))}

  source = plans(810,820)
  packet = _executor_recipe.export(text,'guard',source,[7,9],{'1':7},{7:42},0)
  assert packet['ir'].count('vecops_plan_address=0') == 2
  assert '%1 : int = prim::Constant[value=0]' in packet['ir']
  assert '%2 : int = prim::Constant[value=42]' in packet['ir']
  target = plans(910,920)
  restored, _ = _executor_recipe.restore(packet,'guard',target,{7:71},12)
  assert restored == text.replace('address=810','address=910').replace(
      'address=820','address=920').replace('%1 : int = prim::Constant[value=42]',
      '%1 : int = prim::Constant[value=71]')
  assert _executor_recipe.restore(packet,'other-guard',target,{7:71},12) is None
  assert _executor_recipe.restore(packet,'guard',target,{8:71},12) is None
  for invalid in (
      packet['ir'].replace('vecops_plan_address=0', 'vecops_plan_address=1', 1),
      packet['ir'].replace('vecops_plan_address=0', 'other_vecops_plan_address=0', 1),
      packet['ir'].replace('%2 : int', '%1 : int'),
      packet['ir'].replace('%1 : int', '%missing : int'),
  ):
    assert _executor_recipe.restore(dict(packet, ir=invalid), 'guard', target, {7:71}, 12) is None
  target[9][1].append(2)
  assert _executor_recipe.restore(packet,'guard',target,{7:71},12) is None
