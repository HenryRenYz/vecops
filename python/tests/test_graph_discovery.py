# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Fake discovery shares the real selector and eliminates later kernel builds."""

import pytest
import torch
import vecops
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
from vecops.graph import GraphCapture


def region(x):
  return (x.square() + 1).to(torch.bfloat16).float() * 2


@pytest.mark.parametrize("borrow", [False, True])
@pytest.mark.parametrize("has_offset", [False, True])
@pytest.mark.parametrize("recorded", [False, True])
def test_fake_region_collects_without_executing_or_binding_storage(borrow, has_offset, recorded):
  from vecops.graph._discovery import discover_recorded_requests
  from vecops.graph.torch import metadata_mode

  x = torch.ones(3, 64)
  seed = torch.tensor([23])

  def apply(value, offset):
    return region(value) + (offset + 5).float() if has_offset else region(value)

  with vecops.BuildSession(reuse_sdk=False) as build, metadata_mode() as mode:
    with vecops.collect_compile_requests() as collector:
      collector.discover_graph_artifacts = True
      inputs = mode.from_tensor(x), mode.from_tensor(seed)
      if recorded:
        capture = GraphCapture("integer-offset-discovery")
        result = capture.capture_torch_metadata(apply, *inputs)
        discover_recorded_requests(capture, borrow_outputs=borrow)
      else:
        result = vecops.region(apply, borrow_outputs=borrow)(*inputs)
    assert isinstance(result, FakeTensor)
    assert result.shape == x.shape
    assert collector.graph_kernels
    assert collector.requests
    assert any(kernel.source.name == "_IntScalar.cpp"
               for kernel in collector.graph_kernels.values()) is has_offset
    # Earlier tests or invocations may already have prepared an interned
    # kernel. Discovery must not initiate builds, irrespective of that state.
    assert not any(event['kind'] in {'native', 'bridges', 'sdk', 'graph-executor'}
                   for event in build.events)


@pytest.mark.parametrize("memory_graph", [False, True])
def test_bulk_precompile_includes_pointwise_before_real_graph_binding(monkeypatch, memory_graph):
  monkeypatch.setenv("VECOPS_THREAD_POOL", "native")
  x = torch.arange(192, dtype=torch.float32).reshape(3, 64) / 193
  with vecops.BuildSession(parallelism=4) as build, torch.inference_mode():
    result = vecops.precompile(vecops.region(region, borrow_outputs=True), x, parallelism=4, capture_graph=memory_graph)
    assert result.collected >= 4
    if memory_graph:
      result.graph.validate()
      # Factory elaboration must not add compiler/backend bookkeeping kernels
      # to the model's semantic memory program.
      unexpected = [event.name for event in result.graph.events if event.kind == 'operator' and not event.name.startswith('aten.')]
      assert not unexpected, unexpected
    # Capture/lowering timers are diagnostic events, not artifact builds.
    def build_events():
      return [event for event in build.events if event['kind'] in {'native', 'bridges', 'sdk'}]
    frontiers = list(build_events())
    capture = GraphCapture("discovered-pointwise")
    capture.capture_torch(region, x)
    executable = capture.compile_torch(native_pointwise=True, borrow_outputs=True)
    assert build_events() == frontiers
    torch.testing.assert_close(executable(x), region(x), rtol=0, atol=0)


@pytest.mark.parametrize("borrow_at_lowering", (False, True))
def test_recorded_artifact_selection_reaches_lowering(monkeypatch, borrow_at_lowering):
  from vecops.graph import _pointwise_plan
  from vecops.graph._discovery import discover_recorded_requests
  from vecops.graph._metadata import bind_metadata, metadata_mode

  x = torch.ones(3, 64)
  capture = GraphCapture("projected-pointwise")

  def discover(value):
    capture.capture_torch_metadata(region, value)
    discover_recorded_requests(capture, borrow_outputs=True)

  with vecops.BuildSession(parallelism=2), torch.inference_mode():
    with metadata_mode() as mode:
      with vecops.collect_compile_requests() as collector:
        collector.discover_graph_artifacts = True
        discover(mode.from_tensor(x))
    vecops.compile_batch(collector.requests, execution_parallelism=2)
    for kernel in collector.graph_kernels.values():
      kernel._graph_artifact_prepared = True
    bind_metadata(capture, (x,))
    calls = []
    select = _pointwise_plan.select_tape

    def counted(*args):
      calls.append(args[-1])
      return select(*args)

    monkeypatch.setattr(_pointwise_plan, "select_tape", counted)
    replay = capture.compile_torch(native_pointwise=True, borrow_outputs=borrow_at_lowering)
    assert calls == ([] if borrow_at_lowering else [False])
    torch.testing.assert_close(replay(x), region(x), rtol=0, atol=0)


@pytest.mark.parametrize("legacy_full_graph", [False, True])
def test_discovery_cache_restores_full_graph_on_demand(tmp_path, monkeypatch, legacy_full_graph):
  from weakref import ref

  from vecops.graph.discovery_cache import DiscoveryCache
  from vecops.graph.metadata_regions import MetadataRegions
  from vecops.graph.template_cache import TemplateStore

  model = torch.nn.Linear(3, 4)
  capture = GraphCapture("discovery")
  capture.capture_torch(model, torch.ones(2, 3))
  graph = capture._torch_execution_graph
  store = TemplateStore(tmp_path, identity="discovery")

  with vecops.collect_compile_requests() as collector:
    writer = DiscoveryCache(model, MetadataRegions(), store, planning_summary=True)
    writer.save(collector, graph)
  assert store.writes == 2, writer.reason
  full_key = store.load("discovery")["full_graph_key"]
  assert store.load(full_key)["graph"]["template_rows"] == 2
  assert full_key == "discovery-full-rows-" + store.loaded_entry[1]
  if legacy_full_graph:
    payload = store.load("discovery")
    full_key = "discovery-full"
    store.save(full_key, {"graph": graph.to_dict()})
    store.save("discovery", {**payload, "discovery_version": 2, "full_graph_key": full_key})

  reads = []
  load = store.load

  def record_read(key):
    reads.append(key)
    return load(key)

  monkeypatch.setattr(store, "load", record_read)
  with vecops.collect_compile_requests() as collector:
    reader = DiscoveryCache(model, MetadataRegions(), store, planning_summary=True,
                            defer_planning_graph=True)
    reader.load(collector)
  if legacy_full_graph:
    assert not reader.hit
    assert 'unsupported discovery cache version' in reader.reason
    assert reads == ['discovery']
    return
  assert reader.hit, reader.reason
  assert reader.planning_graph_loader().content_digest() == graph.state_access_summary().content_digest()
  assert reads == ["discovery"]
  load_full = reader.graph_loader
  ownership = ref(reader)
  del reader
  assert ownership() is None
  restored = load_full()
  assert reads == ["discovery", full_key]
  assert restored.to_dict() == graph.to_dict()
  restored.events[0].attributes["local-edit"] = True
  assert load_full().to_dict() == graph.to_dict()
