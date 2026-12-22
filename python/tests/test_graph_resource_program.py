# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-FileCopyrightText: 2026 HenryRenYz and af3-torchneo contributors
# SPDX-License-Identifier: MIT
"""Real capture/lowering consumes resource recipes and native workspace plans."""

import pytest
import torch
from graph_test_utils import committed_after_collection as committed
from graph_test_utils import graph_resource_runtime as runtime  # noqa: F401 - shared pytest fixture
from graph_test_utils import memory_value as value
from vecops.graph import GraphCapture
from vecops.memory import native as m
from vecops.planner.compiler import BufferRequirement, GraphMemoryCompiler, ProgramCall, requirements_from_graph


# Adapted from AF3-TorchNeo tests/test_memory_state_resources.py.
def test_resident_replica_prefix_spends_shared_capacity_once():
  from types import SimpleNamespace as Row
  from vecops.graph.resident_state import _replica_prefix_limit

  pools = {key: Row(capacity_group=group)
           for key, group in [('local-a', 'local'), ('local-b', 'local'), ('peer', 'remote')]}
  local = Row(capacity_group='local', available=90, idle_available_bytes=30)
  remote = Row(capacity_group='remote', available=200, idle_available_bytes=0)
  ledger = Row(
      pools=[Row(pool=key, allocatable_bytes=100) for key in pools],
      groups=[local, remote],
      constraints=[Row(capacity_groups=['local', 'remote'], remaining_bytes=100)])
  candidates = [(0, Row(placement=Row(weights={pool: 1}), bytes=size), ())
                for pool, size in [('local-a', 40), ('local-b', 40),
                                   ('peer', 50), ('peer', 1), ('local-a', 5)]]
  authority = Row(budget_available=lambda group: group.available)
  assert _replica_prefix_limit(candidates, ledger, pools, authority) == 3


def test_runtime_contract_fingerprint_covers_limits_and_configuration(runtime, monkeypatch):
  import json
  from hashlib import sha256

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


def test_layout_cache_restores_current_bindings(runtime, monkeypatch):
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
    prepared = compiler.prepare_model(programs, calls, serialized=True, layout_cache=cache)
    try:
      prepared.materialize(external={'first/input': object()})
      return prepared.program
    finally:
      prepared.close()

  cold = compile_model()
  variant, = cache.payload['variants']
  assert variant['binding_rows_version'] == 2
  assert all(len(row) == 3 for row in variant['bindings'])
  warm = compile_model()
  assert compiler.query_counts['layout_cache_hits'] == 1
  assert warm.bindings == cold.bindings and warm.requirements == cold.requirements
  assert warm.dumps() == cold.dumps()

  variant.pop('binding_rows_version')
  variant['bindings'] = [list(vars(b).values()) for b in cold.bindings.values()]
  rebuilt = compile_model()
  assert compiler.query_counts['layout_cache_misses'] == 1
  assert rebuilt.bindings == cold.bindings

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
  from vecops.planner._layout_trial import LayoutTrial
  def propose(requests, store, stage, **kw):
    trial = LayoutTrial(store)
    result = compiler._compile_with_layout_cache(requests, trial, stage, **kw)
    if trial.pending:
      trial.accept().publish()
    return result

  fixed = (BufferRequirement('fixed', 128),)
  encoding = {}
  cache.budget_quantum_bytes = 64
  for stage in (0, 1):
    propose(fixed, cache, stage, request_encoding=encoding)
    identity = (compiler._LAYOUT_CACHE_VERSION, cache.identity, compiler.participant,
                compiler.preferred_alignment_bytes, compiler._resource_signature(),
                [tuple(getattr(fixed[0], f.name) for f in fields(BufferRequirement))], 64)
    assert cache.key == sha256(json.dumps(identity, separators=(',', ':')).encode()).hexdigest()
    assert encoding['requirements'][0] is fixed

  pools = ['opaque-bank']
  mutable = (BufferRequirement('mutable', 128, allowed_pools=pools),)
  encoding = {}
  propose(mutable, cache, 0, request_encoding=encoding)
  first = cache.key
  pools.clear()
  propose(mutable, cache, 0, request_encoding=encoding)
  assert not encoding and cache.key != first

  fixed = (BufferRequirement('fixed', 128, consumers=('executor',),
                            lifetimes=((1, 3), (2, 4))),)
  caches = (Cache(), Cache())
  cold = [propose(fixed, cache, stage)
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
    warm = propose(fixed, cache, stage, request_encoding=encoding)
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
  from contextlib import ExitStack, contextmanager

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
  prepared.export_backing_range(bindings['shared'])
  prepared.close()
  assert committed(runtime) == 0


def test_real_native_workspace_describe_compile_activate_and_replay(runtime,tmp_path,monkeypatch, torch_threads):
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
  torch_threads(1)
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
    assert len(capture._metadata_sources) == 1
    for _, real in owner.named_buffers():
      assert capture.tensors[capture.tensor_id(real)].persistent
      if real is owner.state0:
        fake = mode.from_tensor(real)
        assert capture._metadata_sources[fake.untyped_storage()._cdata] is real
      else:
        assert mode.known_proxy(real) is None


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


@pytest.mark.parametrize("synchronous", [True, False])
def test_framework_repeat_budget_preserves_linked_and_retained_storage(synchronous):
  from vecops.planner.framework_budget import framework_call_requirements

  call = "replay:1"
  requirements = (
      BufferRequirement("a", 6, lifetimes=((1, 4),)),
      BufferRequirement("b", 7, lifetimes=((3, 5),)),
      BufferRequirement("c", 10, lifetimes=((5, 9),)),
      BufferRequirement("linked", 11, lifetimes=((2, 6),)),
      BufferRequirement("result", 12, lifetimes=((8, 10),),
                        boundary="external", external_role="output"),
      BufferRequirement("retained", 13, lifetimes=((1, 2),), retained=True),
  )
  bindings = {req.id: f"{call}/{req.id}" for req in requirements}
  bindings["linked"] = "storage:replay:0/input"
  rows = framework_call_requirements(requirements, bindings, call=call, begin=10,
                                     duration=10, repeats=3, asynchronous=set() if synchronous else {"a", "b", "c"})
  by_id = {req.id: req for req in rows}
  assert by_id[bindings["linked"]].lifetimes == ((12, 36),)
  assert by_id[bindings["result"]].retained
  assert by_id[bindings["retained"]].retained
  if synchronous:
    peak = by_id[f"{call}/framework-local-peak"]
    assert peak.bytes == 13
    assert peak.lifetimes == ((11, 39),)
    assert len(rows) == 4
  else:
    assert by_id[bindings["a"]].lifetimes == ((11, 34),)
    assert by_id[bindings["c"]].lifetimes == ((15, 39),)
    assert len(rows) == 6


def test_framework_windows_admit_only_allocations_born_in_the_window():
  from vecops.planner.framework_budget import phase_budget_bound

  phases = [
      dict(begin=0, end=2, phase=None),
      dict(begin=2, end=6, phase="trunk"),
      dict(begin=6, end=8, phase=None),
      dict(begin=8, end=12, phase="head"),
  ]
  captured = [
      dict(id="carried", bytes=30, lifetimes=((3, 4),), retained=True, phase="trunk"),
      dict(id="temporary", bytes=17, lifetimes=((5, 6),), retained=False, phase="head"),
  ]
  eager = dict(version=2, records=[
      dict(bytes=4, begin=1, end=11),
      dict(bytes=7, begin=3, end=9),
      dict(bytes=6, begin=7, end=9),
      dict(bytes=3, begin=8, end=11),
  ])
  bounds = phase_budget_bound(captured, eager, phases, observer_end=12,
                              partition_complete=True, captured_sequence_verified=True)
  assert [w["new_allocation_bytes"] for w in bounds["windows"]] == [4, 37, 6, 20]
  assert bounds["windows"][-1]["combined_upper_bytes"] == 67

  captured[0]["phase"] = None
  unproved = phase_budget_bound(captured, eager, phases, observer_end=12,
                                partition_complete=True, captured_sequence_verified=True)
  assert all(w["new_allocation_bytes"] is None for w in unproved["windows"])


@pytest.mark.parametrize('fragmented', [False, True])
def test_unbound_prototypes_retain_cpu_ownership_with_meta_factory_context(runtime, monkeypatch, fragmented):
  from types import SimpleNamespace

  from vecops.graph.prepared import _AddressPrototypes
  from vecops.graph.torch import tensor_metadata

  view = runtime.view(runtime.current_scope())
  prepared = SimpleNamespace(program=SimpleNamespace(bindings={}))
  pool = view.graph.pools[0]
  owner = torch.arange(30, dtype=torch.int16)
  tensor = owner[1:14:3]
  bytes_per_pool = committed(runtime)
  prototypes = _AddressPrototypes(runtime, view, pool, prepared, {})
  reserve = prototypes._reserve
  # Emulate fragmented process VA. Unbound roots still get unique addresses
  # and no backing capacity is committed.
  def reserve_each_page(size):
    if size > 4096:
      raise RuntimeError('os_error: reserve aligned address: Cannot allocate memory')
    return reserve(size)
  if fragmented:
    monkeypatch.setattr(prototypes, '_reserve', reserve_each_page)
  prototypes.reserve_unbound({'first': 57, 'second': 41}, {})
  with torch.device('meta'):
    alias = prototypes.tensor('input', tensor_metadata(tensor), owner.untyped_storage().nbytes(), tensor)
    empty = prototypes.tensor('empty', tensor_metadata(owner[:0]), 0)
    first = prototypes.tensor('first', tensor_metadata(torch.empty(12, device='cpu', dtype=torch.uint8)), 57)
    second = prototypes.tensor('second', tensor_metadata(torch.empty(12, device='cpu', dtype=torch.uint8)), 41)
  assert (first.device.type, second.device.type, alias.device.type, empty.device.type) == ('cpu',) * 4
  assert first.untyped_storage().nbytes() == 57 and second.untyped_storage().nbytes() == 41
  one, two = (value.untyped_storage().data_ptr() for value in (first, second))
  assert one + 57 <= two or two + 41 <= one
  assert empty.numel() == empty.untyped_storage().nbytes() == 0
  assert torch._C._is_alias_of(alias, owner)
  assert alias.storage_offset() == tensor.storage_offset() and alias.stride() == tensor.stride()
  torch.testing.assert_close(alias, tensor, atol=0, rtol=0)
  assert committed(runtime) == bytes_per_pool


def test_detached_graph_carry_copies_owned_roots_and_borrows_input_views():
  from vecops.graph.prepared import _clone

  backing = torch.arange(20, dtype=torch.float32)
  data, work = backing.split(10)
  view, empty = data[1::3], data[:0]
  result = _clone((view, work, empty), preserve=(data,))
  assert torch._C._is_alias_of(result[0], data) and torch._C._is_alias_of(result[2], data)
  assert not torch._C._is_alias_of(result[1], work)
  work.fill_(-1.)
  torch.testing.assert_close(result[1], torch.arange(10., 20.), atol=0, rtol=0)


def test_relocating_resident_graph_state_preserves_view_alias_identity():
  from types import SimpleNamespace

  from vecops.graph.prepared import _rebind_resident_views

  saved = torch.arange(20., dtype=torch.float32)
  moved = torch.arange(20., dtype=torch.float32) * 2
  view = saved[1::3].requires_grad_()
  state = {'value': saved}
  tape = SimpleNamespace(tensors={10: view})
  capture = SimpleNamespace(_torch_replay_tape=tape, _metadata_sources={22: view})
  _rebind_resident_views([dict(capture=capture)], state,
                        {saved.untyped_storage()._cdata: moved.untyped_storage()})
  alias = tape.tensors[10]
  assert alias is capture._metadata_sources[22]
  assert alias.requires_grad
  assert alias.storage_offset() == 1 and alias.stride() == (3,)
  assert torch._C._is_alias_of(alias, state['value'])
  torch.testing.assert_close(alias, moved[1::3], atol=0, rtol=0)


def test_private_scratch_switch_preserves_addresses_and_releases_credit(runtime):
  view = runtime.view(runtime.current_scope())
  compiler = GraphMemoryCompiler(runtime, view, runtime.snapshot(view), native_module=m)
  layout = compiler.compile((BufferRequirement('a', 65536, backing=m.BackingMode.private_movable),))
  prepared = layout.prepare(runtime, view, reclaim_scratch=True)
  a = prepared.tensor('a', (16,), torch.float32)
  prepared.materialize()
  address = a.data_ptr()
  for i in range(3):
    assert committed(runtime) > 0
    prepared._park_scratch()
    assert committed(runtime) == 0
    prepared._resume_scratch()
    assert a.data_ptr() == address
    a.fill_(i)
    assert a.sum().item() == 16 * i
  prepared.close()
  assert a.sum().item() == 32
  del a
  assert committed(runtime) == 0


def test_cohort_layout_publication_rejects_torn_shards(tmp_path):
  from vecops.graph.template_cache import TemplateStore
  from vecops.planner._layout_trial import CohortLayouts

  class Control:
    rank = 0
    def gather(self, stage, local):
      if stage == 'layout-members':
        return [local, ['peer', 'r1']]
      return [local, self.peer]
    def agree(self, stage, local):
      return local and self.ready

  store = TemplateStore(tmp_path, identity='model')
  store.budget_quantum_bytes = 32
  store.headroom_slack_bytes = 8
  control = Control()
  control.ready = True
  control.peer = ['remote', 'remote-one']
  def begin():
    return CohortLayouts.open(store, control, 'r0')
  cold = begin()
  cold.save('local', {'variants': [1]})
  assert begin().load('local') is None
  cold.commit()
  warm = begin()
  assert warm.load('local') == {'variants': [1]}
  assert warm.load('different') is None
  control.ready = False
  assert begin().load('local') is None
  control.ready = True
  control.peer = ['remote', 'remote-two']
  assert begin().load('local') is None
  control.peer = ['remote', 'remote-one']
  store._path(cold.pending[1]).unlink()
  assert begin().load('local') is None


def test_component_retry_propagates_constraints_and_disables_on_transport():
  from vecops.planner._layout_trial import _unaffected

  rows = [(True, False, ['first']), (False, False, ['first', 'joint']),
          (False, False, ['joint']), (False, False, ['private'])]
  assert [_unaffected(rows, rank) for rank in range(4)] == [False, False, False, True]
  rows[2] = False, True, ['joint']
  assert [_unaffected(rows, rank) for rank in range(4)] == [False, False, False, True]
  rows[3] = False, True, ['private']
  assert not any(_unaffected(rows, rank) for rank in range(4))


def test_cohort_layout_eight_members_agree_on_one_generation(tmp_path):
  from concurrent.futures import ThreadPoolExecutor
  from threading import Barrier
  from vecops.graph.template_cache import TemplateStore
  from vecops.planner._layout_trial import CohortLayouts

  size = 8
  barrier = Barrier(size, timeout=15)
  votes = [None] * size

  class Control:
    def __init__(self, rank):
      self.rank = rank
    def gather(self, stage, local):
      votes[self.rank] = (stage, local)
      barrier.wait()
      snapshot = votes.copy()
      barrier.wait()
      assert all(name == stage for name, _ in snapshot)
      return [value for _, value in snapshot]
    def agree(self, stage, local):
      return all(self.gather(stage, local))

  def participant(rank):
    control = Control(rank)
    store = TemplateStore(tmp_path / str(rank), identity='model')
    store.budget_quantum_bytes = 16384
    store.headroom_slack_bytes = 8192
    def begin():
      barrier.wait()
      return CohortLayouts.open(store, control, f'rank-{rank}')
    transaction = begin()
    key = f'plan-{rank}'
    assert transaction.load(key) is None
    transaction.save(key, {'variants': [rank]})
    transaction.commit()
    restored = begin()
    assert restored.load(key) == {'variants': [rank]}
    # One local solver changed its answer. Unmodified peers keep their shards.
    if rank == 5:
      restored.save(key, {'variants': [101]})
    restored.commit()
    current = begin()
    assert current.load(key) == {'variants': [101 if rank == 5 else rank]}
    # Simulate a crash halfway through replacing replicated indices.
    if rank == 3:
      store.save(current.index, restored.previous)
    assert begin().load(key) is None

  with ThreadPoolExecutor(max_workers=size) as pool:
    list(pool.map(participant, range(size)))


@pytest.mark.parametrize('strategy', ['single', 'fragmented', 'restricted'])
def test_repair_physical_shortfall_without_moving_views(strategy):
  import os
  pools = ('fast', 'slow', 'overflow') if strategy == 'fragmented' else ('fast', 'slow')
  page = os.sysconf('SC_PAGESIZE')
  capacity = page * 256
  graph = value('ResourceGraph',
      agents=[value('Agent', id='cpu', capabilities=['host_load_store'], address_space='host')],
      pools=[value('MemoryPool', id=p, capacity_bytes=capacity, address_space='host',
                   granularity_bytes=page, page_sizes_bytes=[page], capacity_group=p) for p in pools],
      capacity_groups=[value('CapacityGroup', id=p, capacity_bytes=capacity) for p in pools],
      access=[value('AccessConnection', id=p, rule='arbitrary', agent='cpu', pool=p,
                    access=[m.AccessMode.read, m.AccessMode.write], mapping=m.MappingMode.direct) for p in pools])
  discovery = value('LinuxDiscovery', graph=graph,
      scope=value('Scope', executable_agents=['cpu'], allocatable_pools=pools,
                  accessible_pools=pools, execution_slots={'cpu': 1}),
      pool_bindings=[value('LinuxPoolBinding', pool=p, numa_nodes=[]) for p in pools],
      pool_available_bytes=dict.fromkeys(pools, capacity))
  runtime = m.make_linux_runtime(discovery, value('LinuxRuntimeOptions', participant='test'))
  view = runtime.view(runtime.current_scope())
  def compile(*requirements):
    return GraphMemoryCompiler(runtime, view, runtime.snapshot(view), native_module=m).compile(requirements)
  allowed = ('fast',) if strategy == 'restricted' else ()
  plan = compile(BufferRequirement('x', page*8, backing=m.BackingMode.private_movable, allowed_pools=allowed))
  worker = plan.prepare(runtime, view, reclaim_scratch=True)
  worker.materialize()
  tensor = worker.tensor('x', (page*2,), torch.float32)
  address = tensor.data_ptr()
  pool = worker._parts[0].backings[0].pool
  worker._park_scratch(selective=True)
  worker._resume_scratch()
  assert worker.binding.reused_bytes == page*8
  worker._park_scratch()
  other = compile(BufferRequirement('pressure', capacity - page*5, allowed_pools=(pool,))).prepare(runtime, view)
  other.materialize()
  limits = []
  if strategy == 'fragmented':
    for p in pools:
      if p != pool:
        reserve = compile(BufferRequirement('fill', capacity - page*2, allowed_pools=(p,))).prepare(runtime, view)
        reserve.materialize()
        limits.append(reserve)
  with pytest.raises(RuntimeError):
    worker._reserve_scratch()
  if strategy == 'restricted':
    # Spare capacity exists but is outside the declared placement authority.
    with pytest.raises(RuntimeError):
      worker._reserve_scratch(repair=True)
    assert not worker.bound_capacity() and not worker.binding.pending
    other.close()
    worker._resume_scratch()
    assert tensor.data_ptr() == address and worker.bound_capacity() == {pool: page*8}
    worker.close()
    return
  worker._reserve_scratch(repair=True)
  worker._resume_scratch()
  assert worker.binding.relocated_bytes == page*3
  assert len(worker.bound_capacity()) == len(pools)
  for reserve in limits:
    reserve.close()
  assert tensor.data_ptr() == address
  tensor.fill_(23)
  assert tensor.sum() == 23 * tensor.numel()
  other.close()
  worker._park_scratch()
  worker._resume_scratch()
  assert worker.binding.relocated_bytes == 0
  tensor.fill_(11)
  assert tensor.sum() == 11 * tensor.numel()
  worker.close()


def test_dormant_grants_cannot_displace_a_larger_live_program(runtime):
  view = runtime.view(runtime.current_scope())
  first = GraphMemoryCompiler(runtime, view, runtime.snapshot(view), native_module=m)
  old = first.compile((BufferRequirement('old', 1 << 18, backing=m.BackingMode.private_movable),))
  idle = old.prepare(runtime, view, reclaim_scratch=True)
  idle.materialize()
  assert not idle._park_scratch(selective=True)
  def release(room):
    return idle._park_scratch(selective=room is not None, incoming=room)
  compiler = GraphMemoryCompiler(runtime, view, runtime.snapshot(view), native_module=m, release_idle=release)
  layout = compiler.prepare_model({'new': (BufferRequirement('larger', 1 << 20),)},
                                  (ProgramCall('run', 'new'),), serialized=True)
  try:
    layout.materialize()
    assert not idle.bound_capacity()
    assert committed(runtime) == 1 << 20
    assert compiler.query_counts['idle_replans'] == 1
  finally:
    layout.close()
    idle.close()


def test_separable_retry_refunds_only_transport_before_admission(runtime):
  view = runtime.view(runtime.current_scope())
  compiler = GraphMemoryCompiler(runtime, view, runtime.snapshot(view), native_module=m)
  layout = compiler.compile((
      BufferRequirement('private', 65536, backing=m.BackingMode.private_movable),
      BufferRequirement('exchange', 65536, backing=m.BackingMode.shareable_remappable)))

  def pending():
    return sum(g.unbacked_reserved_bytes for g in runtime.snapshot(view).groups)

  start = pending()
  for retry in (False, True):
    prepared = layout.prepare(runtime, view, reclaim_scratch=True)
    try:
      prepared.admit()
      after = pending()
      assert after > start
      private = prepared.addresses.private[0]
      token = id(prepared._lease[private])
      size = prepared._retain_private_grants()
      assert start < pending() == start + size < after
      if retry:
        prepared.admit()
        assert pending() == after and id(prepared._lease[private]) == token
        prepared.materialize()
        with pytest.raises(RuntimeError, match='separable'):
          prepared._retain_private_grants()
        assert pending() == start
    finally:
      prepared.close()
    assert pending() == start and committed(runtime) == 0
