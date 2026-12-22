# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Behavior of JIT call normalization, elaboration, and cache publication."""

from __future__ import annotations

import math
import struct
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor
from enum import IntEnum
from queue import Queue
from types import SimpleNamespace

import numpy as np
import pytest
import vecops.language as T
from dsl_test_utils import make_compiler


class Label(IntEnum):
  ONE = 1


class Observations(SimpleNamespace):
  __vecops_cache_token__ = "jit-test-observations-v1"


def test_binding_equivalence_preserves_variadic_order():
  @T.jit
  def factory(value=3, /, label="float32", *, flag=False, **options):
    return int(value), label, flag.value, tuple(options)

  first = factory(3, flag=False, label="float32", a=1, b=2)
  assert first == (3, "float32", False, ("a", "b"))
  assert factory(label="float32", a=1, flag=False, b=2) is first
  assert factory(3, "float32", b=2, a=1) == (3, "float32", False, ("b", "a"))


@pytest.mark.parametrize("first,second,kind", [
  (True, 1, lambda value: type(value.value)),
  (Label.ONE, 1, type),
  ("float32", T.float32, type),
  ("a", b"a", type),
])
def test_nested_values_keep_the_factory_visible_type(first, second, kind):
  @T.jit
  def factory(*arguments):
    return kind(arguments[0][1][0]), object()

  before = factory((None, (first,)))
  after = factory((None, (second,)))
  assert before[0] is not after[0]
  assert factory((None, (first,))) is before
  assert factory((None, (second,))) is after


def test_floating_key_uses_all_binary64_bits():
  @T.jit
  def factory(item):
    return struct.pack(">d", item[1]), object()

  for bits in (0, 1 << 63, 0x7ff8000000000001, 0x7ff8000000000002):
    encoded = bits.to_bytes(8, "big")
    first = factory((None, struct.unpack(">d", encoded)[0]))
    assert first[0] == encoded
    assert factory((None, struct.unpack(">d", encoded)[0])) is first
  assert factory.cache_info()["size"] == 4


def test_dtype_string_ingress_and_concrete_tensor_specs():
  @T.jit
  def factory(dtype: T.DType, tag: str, specs):
    return dtype, tag, specs

  spec = ((3, 5), (5, 1), T.float32)
  expected = factory("float32", "float32", (spec,))
  assert expected[:2] == (T.float32, "float32")
  assert expected[2][0][2] is T.float32
  for variant in (T.float32, T.float32.abi, np.float32, np.dtype(np.float32)):
    assert factory(variant, "float32", ((spec[0], spec[1], variant),)) is expected
  with pytest.raises(TypeError, match="unsupported dtype"):
    factory("invalid dtype", "float32", (spec,))


def test_torch_tensor_specs_use_the_jit_dtype_value():
  torch = pytest.importorskip("torch")

  @T.jit
  def factory(specs):
    return specs[0][2], object()

  tensor = torch.empty(3, 5, dtype=torch.float32)
  spec = tuple(tensor.shape), tensor.stride(), tensor.dtype
  result = factory((spec,))
  assert result[0] is T.float32
  assert factory(((spec[0], spec[1], T.float32),)) is result


@pytest.mark.parametrize("value", [[], {}, set(), bytearray()])
def test_mutable_specialization_values_are_rejected_even_in_tuples(value):
  @T.jit
  def factory(value):
    pytest.fail("mutable value reached the factory")

  with pytest.raises(TypeError, match="mutable argument type"):
    factory((value,))


def test_forwarded_integer_names_are_bound_without_changing_the_caller():
  @T.jit
  def inner(callee):
    return callee

  @T.jit
  def outer(caller):
    return caller, inner(caller)

  named = T.Const(7, "original")
  caller, callee = outer(named)
  assert (named.name, caller.name, callee.name) == ("original", "caller", "callee")
  assert (int(caller), int(callee)) == (7, 7)


def test_dynamic_observations_disappear_recursively_and_constraints_specialize():
  @T.jit
  def factory(geometry):
    shape, derived = geometry
    return shape.observed, derived.observed, int(shape.upper), object()

  def geometry(observed, upper):
    size = T.Dynamic(lower=T.Const(1, "minimum"), upper=T.Const(upper, "maximum"),
                     observed=observed, name="size")
    return size, size + 1

  first = factory(geometry(3, 17))
  assert first[:3] == (None, None, 17)
  assert factory(geometry(5, 17)) is first
  assert factory(geometry(5, 19))[:3] == (None, None, 19)


_HOST_SPECIALIZATION = [1]
_NESTED_SPECIALIZATION = 3


def test_factory_rejects_implicit_mutable_global():
  @T.jit
  def factory():
    return _HOST_SPECIALIZATION[0]

  with pytest.raises(TypeError, match="mutable global '_HOST_SPECIALIZATION'"):
    factory()


@pytest.mark.parametrize("value", [[3], {0: 3}])
def test_factory_rejects_implicit_mutable_nonlocal(value):
  @T.jit
  def factory():
    specialized = value[0]
    return lambda: specialized

  with pytest.raises(TypeError, match="mutable nonlocal 'value'"):
    factory()


def test_factory_identity_observes_global_loads_in_nested_code(monkeypatch):
  @T.jit
  def factory():
    def read_global():
      return _NESTED_SPECIALIZATION

    specialized = read_global()
    return lambda: specialized

  assert factory()() == 3
  monkeypatch.setitem(globals(), "_NESTED_SPECIALIZATION", 9)
  assert factory()() == 9


def test_jit_observes_an_indirect_helper_rebinding():
  latest = lambda: 3

  def helper():
    return latest()

  @T.jit
  def factory():
    return helper()

  assert factory() == 3
  latest = lambda: 17
  assert factory() == 17


def test_factory_rebind_uses_the_actual_current_defaults():
  @T.jit
  def factory(value=3, *, other=5):
    return int(value), int(other)

  assert factory() == (3, 5)
  factory.__wrapped__.__defaults__ = (11,)
  factory.__wrapped__.__kwdefaults__['other'] = 17
  assert factory() == (11, 17)
  assert factory(3, other=5) == (3, 5)


@pytest.mark.parametrize("use_default", [False, True])
def test_factory_identity_observes_rebinding_same_code_helper(use_default):
  def make_helper(value):
    if use_default:
      def from_default(bound=value):
        return bound
      return from_default

    def from_closure():
      return value
    return from_closure

  helper = make_helper(3)

  @T.jit
  def factory():
    specialized = helper()
    return lambda: specialized

  original = factory()
  changed = make_helper(9)
  assert helper.__code__ is changed.__code__
  helper = changed
  assert original() == 3
  assert factory()() == 9


def test_clear_allows_new_elaboration_and_discards_late_publication():
  observations = Observations(entered=threading.Event(), release=threading.Event(), calls=[])

  @T.jit
  def factory(value):
    token = object()
    observations.calls.append(token)
    if len(observations.calls) == 1:
      observations.entered.set()
      assert observations.release.wait(10)
    def forward():
      return token, int(value)

    return forward

  with ThreadPoolExecutor(max_workers=2) as pool:
    old = pool.submit(factory, 7)
    try:
      assert observations.entered.wait(10)
      factory.cache_clear()
      current = pool.submit(factory, 7).result(timeout=5)
      assert current() == (observations.calls[1], 7)
    finally:
      observations.release.set()
    assert old.result(timeout=5)() == (observations.calls[0], 7)
  assert factory.debug is current.debug
  assert factory(7) is current
  assert factory.cache_info() == {"size": 1, "in_flight": 0}


def test_recursive_cycle_releases_flight_but_distinct_keys_can_recurse():
  @T.jit
  def factory(value):
    if int(value) < 0:
      return factory(value)
    return 1 if int(value) == 0 else 1 + factory(int(value) - 1)

  with pytest.raises(RuntimeError, match="recursive T.jit elaboration cycle"):
    factory(-1)
  assert factory.cache_info() == {"size": 0, "in_flight": 0}
  assert factory(3) == 4


def test_two_threads_receiving_recursive_calls_do_not_deadlock():
  observations = Observations(barrier=threading.Barrier(2, timeout=5), reached=set())

  @T.jit
  def factory(value):
    value = int(value)
    if value not in observations.reached:
      observations.reached.add(value)
      observations.barrier.wait()
    return factory(1 - value)

  results = Queue()

  def launch(value):
    try:
      result = factory(value)
    except Exception as error:
      result = error
    results.put(result)

  for value in range(2):
    threading.Thread(target=launch, args=(value,), daemon=True).start()
  for _ in range(2):
    result = results.get(timeout=10)
    assert isinstance(result, RuntimeError)
    assert "recursive T.jit elaboration cycle" in str(result)
  assert factory.cache_info() == {"size": 0, "in_flight": 0}


def test_rebound_immutable_closure_uses_exact_float_identity():
  sign = 0.0

  @T.jit
  def factory():
    return math.copysign(1.0, sign)

  assert factory() == 1.0
  sign = -0.0
  assert factory() == -1.0


def test_warm_jit_binding_does_not_rehash_source_or_dependencies(monkeypatch):
  from vecops import _identity

  @T.jit
  def factory(value):
    return value, object()

  initial = factory(3)

  def unexpected(*args, **kwargs):
    pytest.fail("warm JIT dispatch recomputed an implementation identity")

  monkeypatch.setattr(_identity, 'callable_identity', unexpected)
  monkeypatch.setattr(_identity, 'implementation_identity', unexpected)
  assert factory(3) is initial


def test_build_sessions_share_only_their_own_bindings_and_release_them():
  from vecops import BuildSession

  class Result:
    pass

  @T.jit
  def factory():
    return Result()

  process_binding = factory()
  historical = []
  with ThreadPoolExecutor(max_workers=1) as other:
    for _ in range(4):
      with BuildSession(concurrent=False) as session:
        session_binding = factory()
        historical.append(weakref.ref(session_binding))
        assert session_binding is not process_binding
        assert other.submit(factory).result(timeout=5) is process_binding
        assert session.submit('jit-session-test', factory).result(timeout=5) is session_binding
      del session_binding
    del session
    assert factory() is process_binding
  assert all(binding() is None for binding in historical)
  assert factory.cache_info() == {'size': 1, 'in_flight': 0}


def test_explicit_warm_binding_bypasses_signature_normalization(monkeypatch):
  import importlib

  pytest.importorskip('torch')

  class ExplicitResult:
    def __init__(self, marker):
      self.marker = marker

    def explicit_torch_function(self):
      return lambda out: out.append(self.marker)

  @T.jit
  def factory(value):
    return ExplicitResult(value)

  observed = []
  T.invoke_torch(factory, (3,), (observed,))

  def unexpected(*args, **kwargs):
    pytest.fail('warm explicit binding entered signature normalization')

  monkeypatch.setattr(importlib.import_module('vecops.language.jit'), '_normalized_binding', unexpected)
  T.invoke_torch(factory, (3,), (observed,))
  assert observed == [3, 3]


def test_explicit_tensor_binding_separates_types_sessions_and_worker_vector_states(monkeypatch):
  torch = pytest.importorskip('torch')
  from vecops import BuildSession, _arm_vector_state

  original = _arm_vector_state.VectorState(64, 64)
  state = threading.local()
  monkeypatch.setattr(_arm_vector_state, 'get_vector_state', lambda: getattr(state, 'vectors', original))

  class ExplicitResult:
    def __init__(self, kind):
      self.kind = kind

    def explicit_torch_function(self):
      return lambda out: out.append(self)

  @T.jit
  def factory(spec):
    return ExplicitResult(type(spec[0][0].value))

  def call(dimension=1):
    out = []
    T.invoke_torch(factory, (((dimension,), (1,), torch.float32),), (out,))
    return out[0]

  def worker(vectors):
    state.vectors = vectors
    return call()

  default = call()
  assert default.kind is int and call() is default
  args = T.torch_tensor_specializations((torch.empty(1, dtype=torch.float32),))
  out = []
  T.invoke_torch(factory, args, (out,))
  assert out == [default]
  assert T.torch_tensor_specializations((torch.empty_strided((2, 3), (19, 2)), False)) == (
      ((2, 3), (19, 2), torch.float32), None)
  assert call(True).kind is bool and call(True) is not default
  with BuildSession(concurrent=False):
    assert call() is not default
  assert call() is default
  with ThreadPoolExecutor(max_workers=1) as executor:
    sve = _arm_vector_state.VectorState(16, 64)
    sme = _arm_vector_state.VectorState(64, 16)
    sve_binding = executor.submit(worker, sve).result(timeout=5)
    sme_binding = executor.submit(worker, sme).result(timeout=5)
    assert sve_binding is not default and sme_binding is not default and sme_binding is not sve_binding
    assert executor.submit(worker, sve).result(timeout=5) is sve_binding
    assert executor.submit(worker, original).result(timeout=5) is default
  factory.cache_clear()
  assert call() is not default


def test_inferred_torch_binding_rechecks_tensor_metadata_and_factory_dependencies(monkeypatch):
  from importlib import import_module
  from vecops import BuildSession, _arm_vector_state

  torch = pytest.importorskip('torch')
  from torch._subclasses.fake_tensor import FakeTensorMode

  # The synthetic factory below returns a Python callable. It never
  # materializes a Torch bridge, so install the real guard explicitly
  # instead of depending on a previous test to have loaded the adapter.
  from vecops import _schema_bridge
  from vecops._torch_bridge_build import bridge_artifact
  if _schema_bridge._adapter is None:
    library, table, _ = bridge_artifact(torch, build=True)
    monkeypatch.setattr(_schema_bridge, '_adapter', _schema_bridge._Adapter(library, table, torch))

  state = threading.local()
  worker_vectors = _arm_vector_state.VectorState(64, 64)
  monkeypatch.setattr(_arm_vector_state, 'get_vector_state', lambda: getattr(state, 'vectors', worker_vectors))
  marker = 3

  def helper():
    return marker

  class Bound:
    def __init__(self, metadata, choice, selected):
      self.metadata, self.choice, self.selected = metadata, choice, selected

    def explicit_torch_function(self):
      return lambda tensor: self

  @T.jit
  def factory(metadata, choice=False):
    return Bound(metadata, choice.value, helper())

  def call(tensor, *parameters):
    return T.invoke_torch(factory, parameters, (tensor,), tensor_specializations=True)

  def in_worker(vectors, tensor):
    state.vectors = vectors
    return call(tensor)

  jit = import_module('vecops.language.jit')
  describe = jit.torch_tensor_specializations
  misses = []

  def observed(arguments):
    misses.append(None)
    return describe(arguments)

  monkeypatch.setattr(jit, 'torch_tensor_specializations', observed)
  first, second = (torch.empty_strided((4, 5), (11, 1)) for _ in range(2))
  original = call(first)
  lifetime = weakref.ref(first)
  del first
  assert lifetime() is None
  assert call(second) is original and len(misses) == 1
  assert call(torch.empty((4, 5))) is not original
  assert call(torch.empty_strided((4, 6), (11, 1))) is not original
  assert call(torch.empty_strided((4, 5), (11, 1), dtype=torch.float64)) is not original
  assert call(second, False) is original
  assert call(second, 0) is not original
  assert call(second) is original

  special = [torch.empty_strided((4, 5), (11, 1), device='meta'),
             torch.empty_strided((4, 5), (11, 1), requires_grad=True),
             torch.sparse_coo_tensor(torch.empty((2, 0), dtype=torch.int64), torch.empty(0), (4, 5))]
  for tensor in special:
    count = len(misses)
    call(tensor)
    assert len(misses) == count + 1
  with FakeTensorMode() as mode:
    count = len(misses)
    call(mode.from_tensor(second))
    assert len(misses) == count + 1
  with torch.inference_mode():
    count = len(misses)
    call(torch.empty_strided((4, 5), (11, 1)))
    assert len(misses) == count + 1

  with BuildSession(concurrent=False):
    assert call(second) is not original
  assert call(second) is original
  with ThreadPoolExecutor(max_workers=1) as executor:
    sve, sme = _arm_vector_state.VectorState(16, 64), _arm_vector_state.VectorState(64, 16)
    sve_binding = executor.submit(in_worker, sve, second).result(timeout=5)
    sme_binding = executor.submit(in_worker, sme, second).result(timeout=5)
    assert sve_binding is not original and sme_binding is not original and sve_binding is not sme_binding
    assert executor.submit(in_worker, worker_vectors, second).result(timeout=5) is original

  factory.__wrapped__.__defaults__ = (True,)
  changed = call(second)
  assert changed is not original and changed.choice is True
  marker = 7
  updated = call(second)
  assert updated is not changed and updated.selected == 7
  helper.__code__ = helper.__code__.replace(co_name='updated_helper')
  refreshed = call(second)
  assert refreshed is not updated and refreshed.selected == 7
  factory.cache_clear()
  assert call(second) is not refreshed


@pytest.fixture(scope="module")
def compiler(tmp_path_factory):
  root = tmp_path_factory.mktemp("jit-contract")
  return make_compiler(target="Scalar", jobs=1, cache_dir=root / "cache", build_dir=root / "build")


def test_jit_compile_options_affect_returned_template(compiler):
  @T.passes.register_pass("jit-test-config")
  def diagnostic(ir, context):
    ir.diagnostics.append(context.options["jit_test_message"])
    return T.passes.PassResult(ir, changed=False)

  options = {"jit_test_message": "decoration-time value"}
  outputs = [-1]
  try:
    @T.jit(compiler=compiler, pipeline=("jit-test-config",), pass_options=options,
           debug=T.DebugOptions(trace="all"), out_idx=outputs)
    def factory(size):
      @T.template
      def kernel(data: T.Tensor((size,), dtype=T.int32), out: T.Tensor((size,), dtype=T.int32)):
        out[0] = T.load(data[0]) + 7

      return kernel

    options["jit_test_message"] = "changed value"
    outputs.clear()
    compiled = factory(1)
    np.testing.assert_array_equal(compiled(np.array([1], dtype=np.int32)), np.array([8], dtype=np.int32))
    assert "decoration-time value" in compiled.kernel_ir.diagnostics
    assert "changed value" not in compiled.kernel_ir.diagnostics
  finally:
    T.passes.unregister_pass("jit-test-config")


def test_explicit_binding_reselects_when_compiler_policy_changes(compiler, monkeypatch):
  pytest.importorskip('torch')

  @T.jit(compiler=compiler)
  def factory():
    @T.template
    def kernel(out: T.Tensor((1,), dtype=T.int32, access="output")):
      out[0] = 1

    return kernel

  def bind(kernel):
    return lambda observed: observed.append(kernel.get_cache_info()['key'])

  monkeypatch.setattr(T.CompiledKernel, 'explicit_torch_function', bind)
  observed = []
  T.invoke_torch(factory, (), (observed,))
  monkeypatch.setattr(compiler, 'cache_namespace', compiler.cache_namespace + '-changed-policy')
  T.invoke_torch(factory, (), (observed,))
  assert observed[0] != observed[1]


def _marker_factory(compiler):
  @T.jit(compiler=compiler)
  def factory(signed_zero, **options):
    marker = (1 if math.copysign(1, signed_zero) > 0 else 2) + (0 if tuple(options) == ("a", "b") else 4)

    @T.template
    def kernel(output: T.Tensor((1,), dtype=T.int32, access="output")):
      output[0] = marker

    return kernel

  return factory


def test_native_and_torch_graph_execution_preserve_specialization(compiler):
  torch = pytest.importorskip("torch")
  from torch._subclasses.fake_tensor import FakeTensorMode

  factory = _marker_factory(compiler)
  for zero, keywords, expected in ((0.0, {"a": True, "b": 1}, 1),
                                    (-0.0, {"a": True, "b": 1}, 2),
                                    (0.0, {"b": 1, "a": True}, 5)):
    result = factory(zero, **keywords)
    native_output = np.zeros(1, dtype=np.int32)
    result.operator.native(native_output)
    assert native_output.item() == expected

    torch_output = torch.zeros(1, dtype=torch.int32)
    result.explicit_torch_function()(torch_output)
    assert torch_output.item() == expected
    op, specs = result.explicit_torch_binding()
    with FakeTensorMode():
      fake_output = torch.zeros(1, dtype=torch.int32)
      op(fake_output, *specs)
    output = torch.zeros(1, dtype=torch.int32)

    def forward(out, op=op, specs=specs):
      op(out, *specs)
      return out

    assert torch.compile(forward, backend="eager", fullgraph=True)(output).item() == expected


def test_dynamo_rebinds_after_factory_generation_is_cleared(compiler):
  torch = pytest.importorskip("torch")
  state = Observations(marker=3)

  @T.jit(compiler=compiler)
  def factory():
    marker = state.marker

    @T.template
    def kernel(out: T.Tensor((1,), dtype=T.int32, access="output")):
      out[0] = marker

    return kernel

  def forward(out):
    T.invoke_torch(factory, (), (out,))
    return out

  output = torch.zeros(1, dtype=torch.int32)
  compiled = torch.compile(forward, backend="eager", fullgraph=True)
  for value in (3, 11):
    state.marker = value
    factory.cache_clear()
    assert forward(output).item() == value
    output.zero_()
    assert compiled(output).item() == value


@pytest.mark.parametrize('tensor_specializations', [False, True])
def test_dynamo_guards_different_live_session_and_capture_values(compiler, tensor_specializations):
  from vecops import BuildSession

  torch = pytest.importorskip("torch")
  marker = 3

  @T.jit(compiler=compiler)
  def factory(*metadata):
    selected = marker + 20 if BuildSession.current() is not None else marker

    @T.template
    def kernel(out: T.Tensor((1,), dtype=T.int32, access="output")):
      out[0] = selected

    return kernel

  def forward(out):
    T.invoke_torch(factory, (), (out,), tensor_specializations=tensor_specializations)
    return out

  output = torch.zeros(1, dtype=torch.int32)
  compiled = torch.compile(forward, backend="eager", fullgraph=True)
  assert forward(output).item() == 3
  if tensor_specializations:
    from torch.utils._python_dispatch import TorchDispatchMode

    class ObserveDispatch(TorchDispatchMode):
      def __torch_dispatch__(self, function, types, args=(), kwargs=None):
        dispatched.append(function._schema.name)
        return function(*args, **(kwargs or {}))

    dispatched = []
    with ObserveDispatch():
      forward(output)
    assert any(name.startswith('vecops_language::') for name in dispatched)
  assert compiled(output).item() == 3
  with BuildSession(concurrent=False), ThreadPoolExecutor(max_workers=1) as other:
    assert forward(output).item() == 23
    assert compiled(output).item() == 23
    assert other.submit(compiled, torch.zeros_like(output)).result(timeout=10).item() == 3
  assert compiled(output).item() == 3
  marker = 7
  assert forward(output).item() == 7
  assert compiled(output).item() == 7
