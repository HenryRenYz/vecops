# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Value cache scope, alias invalidation, and replay regressions."""

import pytest

from vecops import graph

torch = pytest.importorskip("torch")


def test_decorator_and_context_scopes_use_fresh_slots():
  @graph.cacheable
  def cached(x):
    return x.clone()

  @graph.cacheable(scope="forward")
  def outer_cached(x):
    return x.clone()

  @graph.cache_scope("forward")
  def forward(x):
    outer = cached(x)
    named = outer_cached(x)
    with graph.cache_scope():
      inner = cached(x)
      assert cached(x) is inner
      assert inner is not outer
      assert outer_cached(x) is named
    assert cached(x) is outer
    return outer

  x = torch.ones(1)
  assert forward(x) is not forward(x)
  assert cached(x) is not cached(x)
  with pytest.raises(RuntimeError, match="not active"):
    outer_cached(x)


def test_nested_producer_key_and_external_scope_reset():
  with torch.inference_mode():
    x = torch.ones(1)

    def call(scale):
      @graph.cacheable
      def cached():
        return x * scale

      return cached()

    with graph.cache_scope():
      first = call(2)
      assert call(2) is first
      second = call(3)
      assert call(3) is second
    x.fill_(4)
    with graph.cache_scope():
      torch.testing.assert_close(call(3), torch.tensor([12.0]))


def test_eager_version_and_explicit_key_detect_rebinding():
  @graph.cacheable(key="x")
  def cached(x, _opaque):
    return x.square()

  x = torch.ones(1)
  with graph.cache_scope():
    first = cached(x, object())
    assert first is cached(x, object())
    x.view(-1).add_(2)
    second = cached(x, object())
    assert second is not first
    version = x._version
    x.data = torch.zeros_like(x)
    assert x._version == version
    rebound = cached(x, object())
    torch.testing.assert_close(rebound, torch.zeros_like(x))
    assert cached(torch.zeros_like(x), object()) is not rebound
  torch.testing.assert_close(second, torch.tensor([9.0]))


def test_unsupported_dependency_calls_through_and_exception_discards_slots():
  @graph.cacheable
  def cached(x):
    return x[0].clone()

  x = [torch.ones(1)]
  with graph.cache_scope():
    assert cached(x) is not cached(x)

  @graph.cacheable(key=())
  def constant():
    return object()

  with pytest.raises(ZeroDivisionError), graph.cache_scope():
    before = constant()
    raise ZeroDivisionError
  with graph.cache_scope():
    assert constant() is not before


def test_trace_detects_inference_tensor_alias_writes_through_nested_loops():
  from vecops.graph.torch import record_torch, register_inputs

  capture = graph.GraphCapture("scoped-cache")
  with torch.inference_mode():
    x = torch.ones(2)

    @graph.cacheable
    def cached():
      return x.square()

    with capture, record_torch(capture):
      register_inputs(capture, (x,))
      with graph.cache_scope():
        outer = graph.declare_loop("outer", 3)
        for index in range(3):
          with outer.iteration(index):
            if index == 0:
              continue
            if index == 2:
              x.view(-1).add_(2)
            inner = graph.declare_loop("inner", 2)
            for offset in range(2):
              with inner.iteration(offset):
                cached()
            inner.close()
        outer.close()
      x.neg()
  execution = capture.finish()
  squares = [event for event in execution.events
             if event.kind == "operator"
             and event.attributes["schema"].split("(", 1)[0].split(".", 1)[0]
             in ("aten::pow", "aten::square")]
  assert len(squares) == 2
  last = execution.tensors[squares[-1].outputs[0]]
  assert last.lifetime_end == execution.events[-2].index
  assert not last.escapes


def test_transferred_binding_expires_when_a_capture_only_writes_the_dependency():
  @graph.cacheable(key="value")
  def cached(value):
    return value.square()

  bindings = graph.CacheBindings()
  with torch.inference_mode(), graph.cache_scope(bindings=bindings):
    value = torch.ones(3)
    first = cached(value)
    graph.GraphCapture("unchanged").capture_torch(lambda x: x.neg(), value)
    assert cached(value) is first

    graph.GraphCapture("write-through-view").capture_torch(
        lambda x: x.view(-1).add_(2), value)
    assert not tuple(bindings.values())
    torch.testing.assert_close(cached(value), torch.full_like(value, 9))


@pytest.mark.parametrize("metadata", [False, True])
@pytest.mark.parametrize("mutate", [False, True])
def test_native_replay_reuses_producer_until_recorded_write(metadata, mutate):
  @graph.cache_scope()
  def model(x):
    @graph.cacheable
    def cached():
      return x.square()

    before = cached() + cached()
    if mutate:
      x.view(-1).add_(2)
    return before + cached() + cached()

  with torch.inference_mode():
    x = torch.arange(3.0)
  capture = graph.GraphCapture("native-scoped-cache")
  if metadata:
    from vecops.graph._metadata import bind_metadata, metadata_mode

    with metadata_mode() as mode:
      capture.capture_torch_metadata(model, mode.from_tensor(x))
    bind_metadata(capture, (x,))
  else:
    capture.capture_torch(model, x)
  replay = capture.compile_torch()
  rebound = x + 7
  reference = model(rebound.clone())
  torch.testing.assert_close(replay(rebound), reference)
  rebound.add_(2)
  reference = model(rebound.clone())
  torch.testing.assert_close(replay(rebound), reference)
  assert "prim::If" not in replay.ir
  assert replay.ir.count("aten::square[") + replay.ir.count("aten::pow[") == 1 + mutate


def test_external_eager_scope_does_not_supply_native_capture_values():
  @graph.cacheable
  def cached(x):
    return x.square()

  with torch.inference_mode(), graph.cache_scope():
    x = torch.ones(1)
    eager = cached(x)
    capture = graph.GraphCapture("external-scope")
    captured = capture.capture_torch(cached, x)
    assert eager is not captured
    assert cached(x) is eager
  replay = capture.compile_torch()
  torch.testing.assert_close(replay(x + 1), torch.tensor([4.0]))


def test_inferred_owner_namespace_and_frozen_input_fields():
  from dataclasses import dataclass

  @dataclass(frozen=True)
  class Features:
    tensor: torch.Tensor

  class Owner:
    def __init__(self):
      self.calls = 0

    def get(self, features, dtype):
      @graph.cacheable(namespace=self)
      def prepare(features, dtype):
        self.calls += 1
        return features.tensor.to(dtype).square()
      return prepare(features, dtype)

  left, right = Owner(), Owner()
  x = torch.arange(4., dtype=torch.float32)
  with graph.cache_scope():
    baseline = left.get(Features(x), torch.float32)
    assert left.get(Features(x), torch.float32) is baseline
    assert left.get(Features(x), torch.float64).dtype == torch.float64
    assert right.get(Features(x), torch.float32) is not baseline
    x.add_(1.)
    torch.testing.assert_close(left.get(Features(x), torch.float64), x.double().square())
  assert left.calls == 3
  assert right.calls == 1
