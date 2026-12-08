# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Real capture/lowering consumes resource recipes and native workspace plans."""
import gc

import pytest
import torch

from vecops.graph import GraphCapture
from vecops.memory import native as m
from vecops.planner.compiler import BufferRequirement, GraphMemoryCompiler, ProgramCall, requirements_from_graph


def value(name, **fields):
  result = getattr(m, name)()
  for key, item in fields.items():
    setattr(result, key, item)
  return result


@pytest.fixture
def runtime(monkeypatch):
  monkeypatch.setenv('VECOPS_NUM_THREADS', '1')
  monkeypatch.setenv('VECOPS_THREAD_POOL', 'native')
  graph = value('ResourceGraph', agents=[value('Agent', id='executor', capabilities=['host_load_store'], address_space='host')],
    pools=[value('MemoryPool', id='opaque-bank', capacity_bytes=1<<20, address_space='host', granularity_bytes=4096,
                 page_sizes_bytes=[4096], capacity_group='capacity')],
    capacity_groups=[value('CapacityGroup', id='capacity', capacity_bytes=1<<20)],
    access=[value('AccessConnection', id='direct', rule='arbitrary', agent='executor', pool='opaque-bank',
                  access=[m.AccessMode.read,m.AccessMode.write], mapping=m.MappingMode.direct)])
  discovery = value('LinuxDiscovery', graph=graph,
    scope=value('Scope', executable_agents=['executor'], allocatable_pools=['opaque-bank'],
                accessible_pools=['opaque-bank'], execution_slots={'executor':1}),
    pool_bindings=[value('LinuxPoolBinding',pool='opaque-bank',numa_nodes=[])],
    pool_available_bytes={'opaque-bank':1<<20})
  return m.make_linux_runtime(discovery,value('LinuxRuntimeOptions',participant='test'))


def committed(runtime):
  gc.collect()
  view=runtime.view(runtime.current_scope())
  return sum(group.committed_bytes for group in runtime.snapshot(view).groups)


def test_runtime_contract_fingerprint_covers_limits_and_configuration(runtime, monkeypatch):
  from hashlib import sha256
  import json

  from vecops.memory import Runtime

  wrapper = Runtime(runtime)
  graph, _ = wrapper._resource_contract()
  limits = [('capacity', 8192)]
  monkeypatch.setattr(wrapper, '_resource_contract', lambda: (graph, list(limits)))

  def expected():
    data = json.dumps(wrapper.contract(), sort_keys=True, separators=(',', ':'), allow_nan=False)
    return sha256(data.encode()).hexdigest()

  first = wrapper.contract_fingerprint()
  assert first == expected()
  limits[0] = ('capacity', 4096)
  second = wrapper.contract_fingerprint()
  assert second == expected() and second != first

  # Match the Linux factories' fixed scope. A returned contract is detached.
  wrapper._fixed_scope_runtime = runtime
  wrapper.contract()['limits'].clear()
  assert wrapper.contract_fingerprint() == expected() == second
  wrapper._configuration['policy'] = 'changed-policy'
  assert wrapper.contract_fingerprint() == expected() != second


def test_layout_cache_restores_compact_and_legacy_bindings(runtime, monkeypatch):
  import json

  class Cache:
    identity = 'layout-round-trip'
    key = None
    payload = None

    def load(self, key):
      return self.payload if key == self.key else None

    def save(self, key, payload):
      self.key, self.payload = key, json.loads(json.dumps(payload))

  view = runtime.view(runtime.current_scope())
  compiler = GraphMemoryCompiler(runtime, view, runtime.snapshot(view), native_module=m)
  cache = Cache()
  programs = {'p': (BufferRequirement('temporary', 128), BufferRequirement('input', 64,
      boundary='external', external_role='input', ownership='borrowed'))}
  calls = (ProgramCall('first', 'p', repeat_count=2),)

  def compile_model():
    return compiler.compile_model(programs, calls, serialized=True, _layout_cache=cache)

  cold = compile_model()
  variant, = cache.payload['variants']
  assert variant['binding_rows_version'] == 2
  assert all(len(row) == 3 for row in variant['bindings'])
  for older in (False, True):
    if older:
      variant.pop('binding_rows_version')
      variant['bindings'] = [list(vars(b).values()) for b in cold.bindings.values()]
    warm = compile_model()
    assert compiler.query_counts['layout_cache_hits'] == 1
    assert warm.bindings == cold.bindings and warm.requirements == cold.requirements
    assert warm.dumps() == cold.dumps()

  # A missing or invalid offset row must use ordinary planning.
  variant['binding_rows_version'] = 2
  for rows in ([['first/temporary', cold.bindings['first/temporary'].slot, -64]], [[]]):
    variant['bindings'] = rows
    cache.payload = {'variants': [variant]}
    rebuilt = compile_model()
    assert compiler.query_counts['layout_cache_misses'] == 1
    assert rebuilt.bindings == cold.bindings

  from dataclasses import fields
  from hashlib import sha256
  fixed = (BufferRequirement('fixed', 128),)
  encoding = {}
  cache.budget_quantum_bytes = 64
  for stage in (0, 1):
    compiler._compile_with_layout_cache(fixed, cache, stage, request_encoding=encoding)
    identity = (compiler._LAYOUT_CACHE_VERSION, cache.identity, stage, compiler.participant,
                compiler.preferred_alignment_bytes, compiler._resource_signature(),
                [tuple(getattr(fixed[0], f.name) for f in fields(BufferRequirement))], 64)
    assert cache.key == sha256(json.dumps(identity, separators=(',', ':')).encode()).hexdigest()
    assert encoding['requirements'][0] is fixed

  pools = ['opaque-bank']
  mutable = (BufferRequirement('mutable', 128, allowed_pools=pools),)
  encoding = {}
  compiler._compile_with_layout_cache(mutable, cache, 0, request_encoding=encoding)
  first = cache.key
  pools.clear()
  compiler._compile_with_layout_cache(mutable, cache, 0, request_encoding=encoding)
  assert not encoding and cache.key != first

  fixed = (BufferRequirement('fixed', 128, consumers=('executor',),
                            lifetimes=((1, 3), (2, 4))),)
  caches = (Cache(), Cache())
  cold = [compiler._compile_with_layout_cache(fixed, cache, stage)
          for stage, cache in enumerate(caches)]
  normalizations = []
  bindings_checked = []
  normalize = compiler._normalize_requirements
  check = compiler._checked_layout_bindings

  def counted(requirements):
    normalizations.append(requirements)
    return normalize(requirements)

  def counted_bindings(*args):
    bindings_checked.append(args[0])
    return check(*args)

  monkeypatch.setattr(compiler, '_normalize_requirements', counted)
  monkeypatch.setattr(compiler, '_checked_layout_bindings', counted_bindings)
  encoding = {}
  for stage, cache in enumerate(caches):
    warm = compiler._compile_with_layout_cache(fixed, cache, stage, request_encoding=encoding)
    assert compiler.query_counts['layout_cache_hits'] == 1
    assert warm.requirements == cold[stage].requirements
    assert warm.bindings == cold[stage].bindings
    assert warm.requirements[0].lifetimes == ((1, 4),)
  assert normalizations == [fixed]
  assert len(encoding['parsed_recipes']) == 1
  assert len(bindings_checked) == 1
  assert warm.bindings is encoding['checked_bindings'][2]

  from types import SimpleNamespace
  variant, = caches[1].payload['variants']
  damaged = dict(variant, bindings=[['fixed', warm.bindings['fixed'].slot, -64]])
  assert compiler._restore_layout(damaged, fixed, request_encoding=encoding) is None
  assert len(bindings_checked) == 2
  monkeypatch.setattr(compiler, 'queries', SimpleNamespace(
      estimate=lambda *_: SimpleNamespace(feasible=False)))
  assert compiler._restore_layout(variant, fixed, request_encoding=encoding) is None
  assert len(bindings_checked) == 2


def test_shared_slot_owner_pins_each_logical_storage_after_close(runtime):
  view = runtime.view(runtime.current_scope())
  compiler = GraphMemoryCompiler(runtime, view, runtime.snapshot(view), native_module=m)
  layout = compiler.compile((BufferRequirement('a', 64), BufferRequirement('b', 64)))
  assert layout.bindings['a'].slot == layout.bindings['b'].slot
  prepared = layout.prepare(runtime, view)
  a = prepared.tensor('a', (16,), torch.float32).view(4, 4)
  b = prepared.tensor('b', (16,), torch.float32).narrow(0, 4, 4)
  assert a.untyped_storage()._cdata != b.untyped_storage()._cdata
  assert a.untyped_storage().nbytes() == b.untyped_storage().nbytes() == 64
  prepared.materialize()
  a.fill_(3)
  b.fill_(7)
  prepared.close()
  assert committed(runtime) > 0
  torch.testing.assert_close(a, torch.full((4, 4), 3.))
  del a
  assert committed(runtime) > 0
  torch.testing.assert_close(b, torch.full((4,), 7.))
  del b
  assert committed(runtime) == 0


def state_initializations(runtime, sizes, *, shared=False):
  view = runtime.view(runtime.current_scope())
  placement = value('PlacementPlan', address_space='host', stripe_bytes=4096, weights={'opaque-bank': 1})
  requirements = [BufferRequirement(name, size, placement=placement, boundary='external',
      external_role='state', ownership='borrowed', may_redirect=True, read_only=True, retained=True,
      backing=m.BackingMode.shareable_remappable if shared else None) for name, size in sizes]
  compiler = GraphMemoryCompiler(runtime, view, runtime.snapshot(view), native_module=m)
  return compiler.compile(requirements), view


def test_materialize_state_uses_one_dynamic_byte_operator_and_real_receipts(runtime):
  from torch.utils._python_dispatch import TorchDispatchMode
  from vecops import collect_compile_requests

  class AuditRuntime:
    def __getattr__(self, name):
      return getattr(runtime, name)

    def resolve_operands(self, view, binding, context):
      self.generations.append((binding.generation, context.stamp.binding_generation))
      return runtime.resolve_operands(view, binding, context)

    def describe_external_batch(self, view, ranges):
      self.external_batches.append(len(ranges))
      return runtime.describe_external_batch(view, ranges)

  class AuditCopies(TorchDispatchMode):
    def __torch_dispatch__(self, op, types, args=(), kwargs=None):
      name = op._schema.name
      assert name not in {'aten::copy_', 'aten::clone'}
      if name.startswith('vecops_graph_transfer::copy_'):
        grids.append((name, tuple(args[0].shape)))
      return op(*args, **(kwargs or {}))

  a = torch.arange(101, dtype=torch.uint8)
  b = torch.tensor([0x7fc0a005, -0x80000000, 1] * 997, dtype=torch.int32)
  expected = dict(a=a, b=b.view(torch.uint8))
  plan, view = state_initializations(runtime, [(key, tensor.numel()) for key, tensor in expected.items()])
  audited = AuditRuntime()
  audited.generations, audited.external_batches = [], []
  grids = []
  prepared = plan.prepare(audited, view)
  try:
    # The first state is a nonzero-offset alias. The initializer copies its
    # complete storage, so earlier aliases still see the original leading bytes.
    with collect_compile_requests() as collector, AuditCopies():
      prepared.materialize(external={'a': a[9:], 'b': b[3:].view(torch.float32)})
    assert not collector.requests
    assert audited.generations == [(prepared.binding.generation, prepared.binding.generation)]
    assert audited.external_batches == [2]
    assert len({name for name, _ in grids}) == 1
    assert sorted(shape for _, shape in grids) == [(1, 101), (1, b.numel()*b.element_size())]
    for name, tensor in expected.items():
      result = prepared.tensor(name, tensor.shape, torch.uint8)
      assert torch.equal(result, tensor)
      del result
  finally:
    prepared.close()
  assert committed(runtime) == 0


@pytest.fixture
def external_state_windows():
  import ctypes
  import mmap
  import os
  import subprocess
  import sys

  from contextlib import contextmanager, ExitStack

  libc = ctypes.CDLL(None, use_errno=True)
  libc.memfd_create.argtypes = (ctypes.c_char_p, ctypes.c_uint)
  libc.memfd_create.restype = ctypes.c_int
  libc.mmap.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long)
  libc.mmap.restype = ctypes.c_void_p
  libc.munmap.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
  libc.munmap.restype = ctypes.c_int
  page = os.sysconf('SC_PAGESIZE')
  failed = ctypes.c_void_p(-1).value
  map_fixed = 0x10  # Linux MAP_FIXED; only used inside the reservation below.

  @contextmanager
  def mapped(*, second_page):
    with ExitStack() as handles:
      files = []
      for i in range(1 + second_page):
        fd = libc.memfd_create(f'vecops-state-source-{i}'.encode(), 1)
        assert fd >= 0
        handles.callback(os.close, fd)
        files.append(fd)
      subprocess.run([sys.executable, '-c',
          'import os, sys\nsize = int(sys.argv[1])\n'
          'for i, fd in enumerate(sys.argv[2:]):\n'
          '    os.write(int(fd), bytes([17 + i]) * size)\n', str(page), *(str(fd) for fd in files)],
          pass_fds=tuple(files), check=True)
      address = libc.mmap(None, 2*page, 0, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS, -1, 0)
      assert address != failed
      try:
        for i, fd in enumerate(files):
          start = address + i*page
          assert libc.mmap(start, page, mmap.PROT_READ, mmap.MAP_SHARED | map_fixed, fd, 0) == start
        # The second page stays PROT_NONE in the hole case. Reserving it keeps
        # unrelated allocators from filling the gap before proof validation.
        yield torch.frombuffer((ctypes.c_uint8 * (2*page)).from_address(address), dtype=torch.uint8), page
      finally:
        assert libc.munmap(address, 2*page) == 0

  return mapped


def test_materialize_state_copies_shared_readonly_cross_backing_spans(runtime, external_state_windows):
  from vecops.memory._physical import describe_host_ranges, physical_ranges

  with external_state_windows(second_page=True) as (source, page):
    plan, view = state_initializations(runtime, [('state', 2*page)])
    descriptor, = describe_host_ranges(runtime, view, [(source.data_ptr(), source.numel(), source)])
    spans = physical_ranges(descriptor, 0, 2*page, required_access=m.AccessMode.read)
    assert len({identity for identity, _, _ in spans}) == 2
    prepared = plan.prepare(runtime, view)
    try:
      prepared.materialize(external={'state': source})
      result = prepared.tensor('state', (2, page), torch.uint8)
      assert torch.all(result[0] == 17) and torch.all(result[1] == 18)
      del result
    finally:
      prepared.close()
  assert committed(runtime) == 0


def test_materialize_state_rejects_inaccessible_source_before_copy(runtime, external_state_windows, monkeypatch):
  from vecops import _byte_transfer

  monkeypatch.setattr(_byte_transfer, 'prepare_byte_rows', lambda **unused: pytest.fail('invalid source reached JIT'))
  with external_state_windows(second_page=False) as (source, page):
    first = torch.arange(17, dtype=torch.uint8)
    plan, view = state_initializations(runtime, [('first', first.numel()), ('state', 2*page)])
    prepared = plan.prepare(runtime, view)
    with pytest.raises(ValueError, match='complete host mapping'):
      prepared.materialize(external={'first': first, 'state': source})
    assert prepared.binding is None and prepared.backings is None and prepared.external == {}
    assert committed(runtime) == 0
    prepared.close()


def test_materialize_state_rejects_distinct_va_alias_of_target_backing(runtime, monkeypatch):
  from dataclasses import replace
  from vecops import _byte_transfer

  plan, view = state_initializations(runtime, [('state', 4096)], shared=True)
  owner = replace(plan, initializations=()).prepare(runtime, view).materialize()
  source = owner.tensor('state', (4096,), torch.uint8)
  source.fill_(19)

  class SharedBackingFixture:
    def __getattr__(self, name):
      return getattr(runtime, name)

    def acquire_backing(self, *unused):
      return owner.backings

  prepared = plan.prepare(SharedBackingFixture(), view)
  target = prepared.tensor('state', (4096,), torch.uint8)
  assert target.data_ptr() != source.data_ptr()
  monkeypatch.setattr(_byte_transfer, 'prepare_byte_rows', lambda **unused: pytest.fail('physical alias reached JIT'))
  with pytest.raises(ValueError, match='source and destination physically overlap'):
    prepared.materialize(external={'state': source})
  assert prepared.binding is None and prepared.external == {} and torch.all(source == 19)
  prepared.close()
  del target, source
  owner.close()
  assert committed(runtime) == 0


def test_materialize_state_rejects_a_stale_binding_receipt(runtime, monkeypatch):
  from vecops import _byte_transfer

  class StaleSlotFixture:
    def __getattr__(self, name):
      return getattr(runtime, name)

    def resolve_operands(self, view, binding, context):
      environment = runtime.resolve_operands(view, binding, context)
      descriptors = environment.memories
      descriptors[0].generation += 1
      environment.memories = descriptors
      return environment

  source = torch.arange(17, dtype=torch.uint8)
  plan, view = state_initializations(runtime, [('state', source.numel())])
  prepared = plan.prepare(StaleSlotFixture(), view)
  monkeypatch.setattr(_byte_transfer, 'prepare_byte_rows', lambda **unused: pytest.fail('stale proof reached JIT'))
  with pytest.raises(ValueError, match='stale physical slot receipt'):
    prepared.materialize(external={'state': source})
  assert prepared.binding is None and prepared.external == {} and committed(runtime) == 0
  prepared.close()


def test_materialize_state_releases_capacity_and_can_retry_after_grid_error(runtime, monkeypatch):
  from vecops import _byte_transfer

  a = torch.arange(65, dtype=torch.uint8)
  b = torch.arange(129, dtype=torch.uint8)
  plan, view = state_initializations(runtime, [('a', a.numel()), ('b', b.numel())])
  prepared = plan.prepare(runtime, view)
  target = prepared.tensor('a', a.shape, torch.uint8)
  prepare_copy = _byte_transfer.prepare_byte_rows
  seen = []

  def prepare_injected_copy(**options):
    execute = prepare_copy(**options)

    def run(source, destination):
      if seen:
        raise RuntimeError('injected initialization grid failure')
      execute(source, destination)
      seen.append(source.numel())
    return run

  with monkeypatch.context() as patch:
    patch.setattr(_byte_transfer, 'prepare_byte_rows', prepare_injected_copy)
    with pytest.raises(RuntimeError, match='injected initialization grid failure'):
      prepared.materialize(external={'a': a, 'b': b})
  assert len(seen) == 1 and prepared.binding is None and prepared.backings is None
  assert prepared.external == {} and committed(runtime) == 0
  prepared.materialize(external={'a': a, 'b': b})
  assert torch.equal(target, a)
  assert torch.equal(prepared.tensor('b', b.shape, torch.uint8), b)
  prepared.close()
  assert committed(runtime) > 0
  del target
  assert committed(runtime) == 0


def test_imported_view_and_last_reader_limit_physical_reuse(runtime):
  from dataclasses import replace

  view = runtime.view(runtime.current_scope())
  compiler = GraphMemoryCompiler(runtime, view, runtime.snapshot(view), native_module=m)
  shared = BufferRequirement('shared', 4096, lifetimes=((1, 2),))
  imported = BufferRequirement('peer', 4096, lifetimes=((2, 3),))
  too_early = BufferRequirement('early', 4096, lifetimes=((3, 4),))
  after_reader = BufferRequirement('late', 4096, lifetimes=((4, 5),))
  plan = compiler.compile_model(
      {'program':(shared,imported,too_early,after_reader)},
      [ProgramCall('call','program')], serialized=True,
      resource_rewrites={
          ('call','shared'):replace(shared, lifetimes=((1, 4),), independent_mapping=True),
          ('call','peer'):None,
      })
  bindings = plan.call_bindings['call']
  assert bindings['peer'] not in plan.bindings
  def location(name):
    binding = plan.bindings[bindings[name]]
    return binding.slot,binding.view_offset_bytes
  assert location('shared') == location('late')
  assert location('shared') != location('early')
  prepared = plan.prepare(runtime,view)
  prepared.materialize()
  prepared.export_shared_range(bindings['shared'])
  prepared.close()
  assert committed(runtime) == 0


def test_real_native_workspace_describe_compile_activate_and_replay(runtime,tmp_path,monkeypatch):
  import vecops.language as T
  from dsl_test_utils import make_compiler
  compiler=make_compiler(target='Native',jobs=1,cache_dir=tmp_path/'kernel',build_dir=tmp_path/'build')
  source=tmp_path/'resource.cpp'
  source.write_text('''
// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#define VECOPS_RECORDABLE_KERNEL 1
#include "vecops/Kernel.h"
#include "vecops/execution/KernelPlan.h"
using namespace vecops;
void __kernel__(execution::KernelBuilder& b, auto x, auto y) {
  auto scratch=b.tensor<float>("scratch",tensor::make_shape(meta::cint<64>));
  auto other=b.tensor<float>("scratch",tensor::make_shape(meta::cint<32>));
  b.grid<1>("define",0,64,1,execution::kernel_bind(x,execution::overwrite(scratch)),
    [](auto,auto work,auto x,auto scratch) {scratch(work.begin())=x(work.begin())+1;});
  b.grid<1>("other",0,32,1,execution::kernel_bind(x,execution::overwrite(other)),
    [](auto,auto work,auto x,auto other) {other(work.begin())=x(work.begin())+2;});
  b.grid<1>("read",0,64,1,execution::kernel_bind(execution::read(scratch),execution::read(other),y),
    [](auto,auto work,auto scratch,auto other,auto y) {
      y(work.begin())=scratch(work.begin())*2+other(work.begin()%32);
    });
}
''')
  @T.jit(out_idx=[1],compiler=compiler)
  def factory():
    @T.template(source=str(source),recipe_id='resource-workspace-native-v1')
    def kernel(A:T.Tensor((64,),(1,),T.float32),C:T.Tensor((64,),(1,),T.float32)):
      pass
    return kernel
  kernel=factory()
  torch.set_num_threads(1)
  native_call=kernel.explicit_torch_function()
  def function(x,out):
    native_call(x,out)
    return out
  capture=GraphCapture('resource-native-workspace')
  capture.capture_torch(function,torch.ones(64),torch.empty(64))
  assert committed(runtime)==0
  from vecops.planner import compiler as planner_compiler
  describe_workspace = planner_compiler.native_workspace_requirements
  described_leases = []

  def count_workspace_description(lease, **kwargs):
    described_leases.append(lease.abi_address)
    return describe_workspace(lease, **kwargs)

  monkeypatch.setattr(planner_compiler, 'native_workspace_requirements', count_workspace_description)
  executable=capture.compile_torch(runtime=runtime)
  assert len(described_leases) == 1
  prepared=executable.native_memory_program
  assert prepared is not None
  assert any(requirement.id.startswith('kernel:') for requirement in prepared.program.requirements)
  assert committed(runtime)>0
  def forbidden(*args,**kwargs):
    raise AssertionError('Python kernel entered during native replay')
  monkeypatch.setattr(kernel._core,'torch',forbidden)
  x=torch.arange(64,dtype=torch.float32)
  out=torch.empty_like(x)
  executable(x,out)
  torch.testing.assert_close(out,(x+1)*2+(x[:32]+2).repeat(2),rtol=0,atol=0)
  executable(x+3,out)
  torch.testing.assert_close(out,(x+4)*2+(x[:32]+5).repeat(2),rtol=0,atol=0)
  assert not {'prim::PythonOp','prim::CallFunction'}.intersection(executable.ir)
  del prepared,executable
  assert committed(runtime)==0


def test_explicit_resource_program_binds_factory_output_before_native_replay(runtime):
  def function(x):
    out=torch.empty_like(x)
    out.copy_(x)
    return out
  with torch.inference_mode():
    capture=GraphCapture('resource-owned-output')
    capture.capture_torch(function,torch.ones(16))
    view=runtime.view(runtime.current_scope())
    requirements=requirements_from_graph(capture._torch_execution_graph,owned_outputs=True)
    # Borrowed inputs remain external; only the result gets a physical slot.
    engine=GraphMemoryCompiler(runtime,view,runtime.snapshot(view),native_module=m)
    program=engine.compile(requirements)
    prepared=program.prepare(runtime,view)
    borrowed={req.id:torch.ones(16) for req in requirements if not req.allocated}
    prepared.materialize(external=borrowed)
    executable=capture.compile_torch(runtime=runtime,memory_program=prepared,borrow_outputs=True)
    output=executable(torch.arange(16,dtype=torch.float32))
    torch.testing.assert_close(output,torch.arange(16,dtype=torch.float32),rtol=0,atol=0)
    assert executable.planned_factory_count>0
    prepared.close()
    del prepared,executable
    assert torch.equal(output,torch.arange(16,dtype=torch.float32))


def test_dsl_workspace_description_binds_nested_scratch_without_running_kernel(runtime, tmp_path):
  import vecops.language as T
  from dsl_test_utils import make_compiler
  from vecops import _schema_bridge
  from vecops.graph.torch import tensor_metadata
  from vecops.workspace_observer import drain, tracking

  @T.template
  def kernel(A: T.Tensor((128,), dtype=T.float32), Y: T.Tensor((128,), dtype=T.float32, access="output")):
    full = T.alloc((128,), dtype=T.float32)
    T.store(full, T.load(A) + 1)
    T.compiler_fence()
    for half in T.serial(2, unroll=1):
      local = T.alloc((64,), dtype=T.float32)
      T.store(local, T.load(full[half * 64 : (half + 1) * 64]) * 2)
      T.compiler_fence()
      T.store(Y[half * 64 : (half + 1) * 64], T.load(local))

  compiler = make_compiler(target="Native", jobs=1, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build")
  compiled = T.compile(kernel, compiler=compiler, out_idx=[1], pass_options={"private_store_forwarding": False})
  invoke = compiled.explicit_torch_function()
  x, y = torch.arange(128, dtype=torch.float32), torch.full((128,), -1.0)
  # The bridge exists before the observer is enabled.
  invoke(x, y)
  with tracking():
    drain()
    invoke(x, y)
    eager = drain()
  assert {record["bytes"] for record in eager} >= {256, 512}
  assert all(record["tier"] == 3 for record in eager)

  raw, specs = compiled.explicit_torch_binding()
  y.fill_(-1)
  lease, *_ = _schema_bridge.prepare_replay_plan(raw, (x, y, *specs), tensor_metadata, describe_only=True)
  assert sorted(item["bytes"] for item in lease.buffer_requirements) == [256, 512]
  assert torch.all(y == -1)

  def function(source, destination):
    temp = torch.empty_like(source)
    invoke(source, temp)
    invoke(temp, destination)
    return destination

  capture = GraphCapture("dsl-workspace-planning")
  capture.capture_torch(function, x, y)
  replay = capture.compile_torch(runtime=runtime)
  program = replay.native_memory_program.program
  requirements = [r for r in program.requirements if r.id.startswith("kernel:")]
  assert sorted(r.bytes for r in requirements) == [256, 256, 512, 512]
  for size in (256, 512):
    bindings = [program.bindings[r.id] for r in requirements if r.bytes == size]
    assert (bindings[0].slot, bindings[0].view_offset_bytes) == (bindings[1].slot, bindings[1].view_offset_bytes)
  for shift in (3, -5):
    out = torch.empty_like(y)
    replay(x + shift, out)
    torch.testing.assert_close(out, ((x + shift + 1) * 2 + 1) * 2, rtol=0, atol=0)


def test_model_program_call_maps_local_tensor_ids_and_reuses_serial_storage(runtime):
  def function(x):
    out=torch.empty_like(x)
    out.copy_(x)
    return out
  with torch.inference_mode():
    captures=[]
    for name in ('first','second'):
      capture=GraphCapture(name)
      capture.capture_torch(function,torch.ones(16))
      captures.append(capture)
    requirements={str(i):capture.memory_requirements(owned_outputs=True) for i,capture in enumerate(captures)}
    view=runtime.view(runtime.current_scope())
    compiler=GraphMemoryCompiler(runtime,view,runtime.snapshot(view),native_module=m)
    program=compiler.compile_model(
        requirements,[ProgramCall('a','0'),ProgramCall('b','1')],serialized=True)
    explicit=compiler.compile_model(requirements, [
        ProgramCall(call, region, bindings={req.id:f'{call}/{req.id}' for req in requirements[region]})
        for call,region in (('a','0'),('b','1'))], serialized=True)
    assert program.requirements==explicit.requirements
    assert program.call_bindings==explicit.call_bindings
    assert program.dumps()==explicit.dumps()
    prepared=program.prepare(runtime,view)
    external={req.id:torch.ones(16) for req in program.requirements if not req.allocated}
    prepared.materialize(external=external)
    executables=[capture.compile_torch(runtime=runtime,memory_program=prepared,memory_call=call)
                 for capture,call in zip(captures,('a','b'))]
    for index,executable in enumerate(executables):
      expected=torch.arange(16,dtype=torch.float32)+index
      torch.testing.assert_close(executable(expected),expected)
    assert sum(program.peak_bytes_by_capacity_group.values())==4096


def test_lowered_plan_separates_managed_factories_from_framework_demands(runtime):
  def function(x):
    temporary=torch.empty_like(x)
    temporary.copy_(x)
    return torch.softmax(temporary,dim=-1)
  with torch.inference_mode():
    capture=GraphCapture('resource-lowered-policy')
    capture.capture_torch(function,torch.ones(16))
    plan=capture.prepare_torch()
    assert committed(runtime)==0
    assert len(plan._tensor_requirements)==1
    assert plan.framework_requirements
    assert {req.id for req in plan.framework_requirements}.isdisjoint(
        req.id for req in plan.managed_requirements)
    view=runtime.view(runtime.current_scope())
    recipe=plan.framework_budget_recipe(view.graph.pools[0],participant=runtime.participant)
    assert recipe.backings and not recipe.mappings and not recipe.addresses.slots
    snapshot=runtime.snapshot(view)
    lease=runtime.reserve(view,recipe,snapshot.epoch)
    assert sum(group.unbacked_reserved_bytes for group in runtime.snapshot(view).groups)==4096
    assert committed(runtime)==0
    del lease
    assert sum(group.unbacked_reserved_bytes for group in runtime.snapshot(view).groups)==0
    executable=plan.compile(runtime=runtime)
    expected=torch.arange(16,dtype=torch.float32)
    torch.testing.assert_close(executable(expected),torch.softmax(expected,dim=-1))
    scratch, = executable.memory_program.program.requirements
    assert scratch.consumers == ('executor',)
    logical, = plan._tensor_requirements
    assert (scratch.read_bytes, scratch.write_bytes) == (logical.read_bytes, logical.write_bytes)
    assert executable.prepared_graph_plan is plan


def test_prepared_pointwise_donation_plan_matches_final_storage_requirements(runtime):
  def function(x):
    a=x+1
    b=a*2
    output=torch.empty_like(b)
    output.copy_(b)
    return output
  with torch.inference_mode():
    capture=GraphCapture('resource-donation-cold-plan')
    capture.capture_torch(function,torch.ones(16))
    original=capture._torch_execution_graph.to_dict()
    plan=capture.prepare_torch(native_pointwise=True,native_donation=True,borrow_outputs=True)
    assert committed(runtime)==0
    assert capture._torch_execution_graph.to_dict()==original
    managed={req.id for req in plan.managed_requirements}
    expected={plan.execution.tensors[key].storage_id for key in plan.scratch_ids}
    assert expected<=managed
    assert not {req.id for req in plan.framework_requirements}&managed
    view=runtime.view(runtime.current_scope())
    program=GraphMemoryCompiler(runtime,view,runtime.snapshot(view),native_module=m).compile(plan.managed_requirements)
    prepared=program.prepare(runtime,view).materialize()
    executable=plan.compile(runtime=runtime,memory_program=prepared)
    assert executable.graph is plan.execution
    for i in range(3):
      x=torch.arange(16,dtype=torch.float32)+i
      torch.testing.assert_close(executable(x),(x+1)*2,rtol=0,atol=0)
    assert set(prepared.program.bindings)==managed


def test_metadata_prepare_precedes_real_payload_or_virtual_binding(runtime, monkeypatch):
  from vecops.graph import _replay
  from vecops.graph._metadata import metadata_mode
  def function(x):
    output=torch.empty_like(x)
    output.copy_(x)
    return output
  with metadata_mode():
    fake=torch.empty(16)
    capture=GraphCapture('resource-va-prototype')
    capture.capture_torch_metadata(function,fake)
  with monkeypatch.context() as patches:
    def fail_executor_load():
      pytest.fail('metadata-only lowering loaded the executor')
    patches.setattr(_replay, '_load_executor', fail_executor_load)
    plan=capture.prepare_torch(borrow_outputs=True)
  assert committed(runtime)==0
  view=runtime.view(runtime.current_scope())
  compiler=GraphMemoryCompiler(runtime,view,runtime.snapshot(view),native_module=m)
  program=compiler.compile(plan.managed_requirements)
  prepared=program.prepare(runtime,view)
  input_program=compiler.compile([BufferRequirement('input-prototype',64)])
  input_va=input_program.prepare(runtime,view)
  prototype=input_va.tensor('input-prototype',(16,),torch.float32)
  assert committed(runtime)==0
  # Bind an already reserved VA prototype only after final offset planning.
  plan.bind_metadata((prototype,))
  prepared.materialize()
  executable=plan.compile(runtime=runtime,memory_program=prepared)
  x=torch.arange(16,dtype=torch.float32)
  torch.testing.assert_close(executable(x),x,rtol=0,atol=0)


def test_metadata_state_source_identities_survive_weak_conversion_cache_collection():
  import gc
  import torch
  from vecops.graph import GraphCapture
  from vecops.graph._metadata import metadata_mode
  class Model(torch.nn.Module):
    def __init__(self):
      super().__init__()
      for index in range(64):self.register_buffer(f'state{index}',torch.ones(index+1))
    def forward(self,x):return x+self.state0
  owner=Model();capture=GraphCapture('many-metadata-state-roots')
  with metadata_mode() as mode:
    capture.capture_torch_metadata(owner,mode.from_tensor(torch.ones(1)))
    gc.collect()
    assert len(capture._metadata_sources)==64
    for _name,real in owner.named_buffers():
      fake=mode.from_tensor(real)
      assert capture._metadata_sources[fake.untyped_storage()._cdata] is real


def test_produced_storage_identity_receipts_belong_to_graph_storage_not_live_token_table():
  import gc
  import torch
  from vecops.graph import GraphCapture
  from vecops.graph._metadata import metadata_mode
  def function(x):
    for index in range(64):result=torch.sin(x)*(index+1)
    return result
  with metadata_mode():
    capture=GraphCapture('historical-storage-receipts')
    capture.capture_torch_metadata(function,torch.empty(7))
  gc.collect()
  allocated={storage.id for storage in capture._torch_execution_graph.storages.values()
             if storage.allocation_event is not None}
  receipts=capture._torch_replay_tape.produced_storage_receipts
  assert set(receipts)==allocated
  assert len({id(receipt) for receipt in receipts.values()})==len(receipts)


def test_metadata_many_equal_shape_weights_bind_correct_values_not_recycled_tokens():
  import torch
  from vecops.graph import GraphCapture
  from vecops.graph._metadata import metadata_mode
  class Model(torch.nn.Module):
    def __init__(self):
      super().__init__()
      for index in range(64):self.register_buffer(f'state{index}',torch.tensor([float(index+1)]))
    def forward(self,x):return x+self.state0+self.state63
  owner=Model();example=torch.tensor([3.0]);capture=GraphCapture('equal-shape-metadata-state')
  with metadata_mode() as mode:capture.capture_torch_metadata(owner,mode.from_tensor(example))
  plan=capture.prepare_torch()
  plan.bind_metadata((example,))
  executable=plan.compile()
  torch.testing.assert_close(executable(example),torch.tensor([68.0]),rtol=0,atol=0)


def test_prepared_placement_query_is_relative_certified_and_detached(runtime):
  view=runtime.view(runtime.current_scope())
  requirements=(BufferRequirement('a',200,lifetimes=((0,1),)),
                BufferRequirement('b',300,lifetimes=((0,1),)),
                BufferRequirement('input',128,boundary='external',ownership='borrowed',external_role='input'))
  program=GraphMemoryCompiler(runtime,view,runtime.snapshot(view)).compile(requirements)
  prepared=program.prepare(runtime,view)
  with pytest.raises(RuntimeError,match='live materialized'):prepared.placement('b')
  prepared.materialize(external={'input':torch.empty(32)})
  endpoint=prepared.placement('b',byte_offset=13,size_bytes=101)
  assert endpoint.address_space=='host'
  assert [(s.offset_bytes,s.size_bytes,s.pool) for s in endpoint.segments]==[(0,101,'opaque-bank')]
  # Mutating a returned observation cannot alter the prepared recipe.
  segment=endpoint.segments[0];segment.pool='untrusted';endpoint.segments=[segment]
  assert prepared.placement('b').segments[0].pool=='opaque-bank'
  with pytest.raises(ValueError,match='borrowed external'):prepared.placement('input')
  with pytest.raises(ValueError,match='exact'):prepared.placement('b',byte_offset=True)
  with pytest.raises(ValueError,match='exceeds'):prepared.placement('b',byte_offset=200,size_bytes=101)
  prepared.close()
  with pytest.raises(RuntimeError,match='live materialized'):prepared.placement('b')


def test_planned_placement_is_available_without_capacity_or_physical_backing(runtime):
  view=runtime.view(runtime.current_scope())
  prepared=GraphMemoryCompiler(runtime,view,runtime.snapshot(view)).compile(
      [BufferRequirement('buffer',300)]).prepare(runtime,view)
  try:
    endpoint=prepared.planned_placement('buffer',byte_offset=17,size_bytes=101)
    assert [(s.offset_bytes,s.size_bytes,s.pool)for s in endpoint.segments]==[(0,101,'opaque-bank')]
    assert prepared.binding is None and prepared.backings is None and prepared._lease is None
    assert sum(g.committed_bytes+g.unbacked_reserved_bytes for g in runtime.snapshot(view).groups)==0
    with pytest.raises(RuntimeError,match='live materialized'):prepared.placement('buffer')
  finally:prepared.close()
  with pytest.raises(RuntimeError,match='live program'):prepared.planned_placement('buffer')


def test_model_transport_provision_deduplicates_without_short_circuit():
  from types import SimpleNamespace
  from vecops.graph import provision_communication_capacity
  calls=[]
  def lease(identity,grows):
    def provision(*, allow_growth):
      calls.append((identity, allow_growth))
      return grows
    return SimpleNamespace(capacity_provider_id=identity,provision_capacity=provision)
  a,b=lease('opaque-a',True),lease('opaque-b',False)
  plans=[SimpleNamespace(communication_providers=lambda:(a,b)),
         SimpleNamespace(communication_providers=lambda:(a,))]
  assert provision_communication_capacity(plans) is True
  assert calls==[('opaque-a',True),('opaque-b',True)]



def test_eager_transport_is_provisioned_without_any_captured_graph():
  from types import SimpleNamespace
  from vecops.graph import provision_communication_capacity
  calls=[]
  def provision(*, allow_growth):
    calls.append(('eager', allow_growth))
    return True
  provider=SimpleNamespace(capacity_provider_id='default-group',
      provision_capacity=provision)
  assert provision_communication_capacity([],providers=[provider]) is True
  assert calls==[('eager',True)]
