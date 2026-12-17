# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Strict optional calibration through the public runtime factory, without payload allocation."""

import pytest

from memory_runtime_fixtures import m as native


def _hardware():
    runtime = native.discover_linux_runtime()
    cpu_numa_ids = [int(binding.labels['os_numa']) for binding in runtime.describe_bindings()
                    if binding.backend == 'linux_cpu']
    assert cpu_numa_ids
    return f"""schema='memory-model/0.4'
name='public runtime calibration test'
[units]
bandwidth='GiB/s'
[groups]
coherent_region={{count='runtime'}}
[agents]
compute={{per='coherent_region',count={len(cpu_numa_ids)},bind='cpu-numa',physical_ids={cpu_numa_ids},capabilities=['host_load_store']}}
[pools]
storage={{per='compute',capacity='discover',bind='cpu-attached',owner='compute',service='controller'}}
[resources]
controller={{per='compute',read=1000,write=1000,sharing='read_write'}}
[paths]
read_path={{agent='compute',pool='storage',where='any',bandwidth={{read=80,write=80}},mapping='direct'}}
"""


OVERLAY = """schema='memory-calibration/0.4'
name='synthetic contract test; not hardware qualification'
[units]
bandwidth='GiB/s'
[models]
'access:read_path'='reference_stream'
[profiles.reference_stream]
read={cpu_cores=[16],bandwidth=[40]}
provenance={quality='reference',source='synthetic regression',implementation='test-workload'}
"""


def _open(tmp_path, *, controls):
    hardware = _hardware()
    hardware_path, calibration_path = tmp_path / "hardware.toml", tmp_path / "calibration.toml"
    hardware_path.write_text(hardware)
    calibration_path.write_text(OVERLAY)
    options = native.LinuxRuntimeOptions()
    if controls:
        expanded = native.expand_hardware_template(hardware, {"coherent_region": 1})
        actual = native.CalibrationControl()
        actual.cpu_cores = 16
        actual.implementation = "test-workload"
        options.calibration_controls = {a.id: actual for a in expanded.graph.agents}
    return native.open_runtime(str(hardware_path), calibration_file=str(calibration_path), options=options)


def _query(runtime):
    view = runtime.view(runtime.current_scope())
    query = native.AccessQuery()
    query.agent = view.executable_agents[0]
    segment = native.PlacedSegment()
    segment.offset_bytes = 0
    segment.size_bytes = 4096
    segment.pool = view.allocatable_pools[0]
    endpoint = native.TransferEndpoint()
    endpoint.address_space = next(p.address_space for p in view.graph.pools if p.id == segment.pool)
    endpoint.segments = [segment]
    query.memory = endpoint
    query.access = native.AccessMode.read
    query.payload_bytes = 4096
    context = native.CostContext()
    context.view_epoch = view.epoch
    context.execution_slots = {query.agent: 16}  # authorization is not the curve's actual control
    return view, query, context


def test_explicit_controls_and_detached_performance_database(tmp_path):
    runtime = _open(tmp_path, controls=True)
    view, query, context = _query(runtime)
    cost = runtime.costs.estimate_access(view, query, context)
    assert cost.total_us == pytest.approx(4096 * 1e6 / (40 * 2**30))
    assert cost.quality == native.CostQuality.reference
    assert not cost.missing_facts
    database = runtime.performance()
    assert database["bindings"]
    assert database["profiles"]["reference_stream"]["read"]["cpu_cores"] == [16]
    database["profiles"]["reference_stream"]["read"]["bandwidth"][0] = 1
    assert runtime.performance()["profiles"]["reference_stream"]["read"]["bandwidth"] == [40]
    assert runtime.physical_graph.access[0].bandwidth["read"] == 80


def test_slots_do_not_supply_missing_implementation_or_thread_control(tmp_path):
    runtime = _open(tmp_path, controls=False)
    view, query, context = _query(runtime)
    assert runtime.costs.estimate_access(view, query, context).total_us == pytest.approx(4096 * 1e6 / (80 * 2**30))


def test_unsupported_semantics_fail_instead_of_partial_overlay(tmp_path):
    hardware = tmp_path / "hardware.toml"
    calibration = tmp_path / "calibration.toml"
    hardware.write_text(_hardware())
    calibration.write_text(OVERLAY + "\n[methods]\nread={profile='reference_stream',extra_write='256 KiB'}\n")
    with pytest.raises(RuntimeError, match="calibration.unsupported"):
        native.open_runtime(str(hardware), calibration_file=str(calibration))


def test_sdma_shared_channel_is_explicit_optional_control():
    options = native.LinuxSdmaOptions()
    assert options.shared_channel == 0
    options.shared_channel = None
    assert options.shared_channel is None
    options.shared_channel = 7
    assert options.shared_channel == 7
    with pytest.raises((TypeError, OverflowError)):
        options.shared_channel = -1
