# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Normalize rank-local timing receipts without inferring transport activity."""

from contextlib import contextmanager
import os
import re
import sys
from time import get_clock_info
from uuid import UUID


KINDS = ("cpu", "mpi", "sdma", "wait")
_STAT_PREFIXES = ("copy_", "sdma_", "range_cpu_", "cross_socket_cpu_")
TRACE_CLOCK = "CLOCK_MONOTONIC"


def _python_clock_is_monotonic():
    info = get_clock_info("perf_counter")
    return (sys.platform == "linux" and info.implementation == "clock_gettime(CLOCK_MONOTONIC)"
            and info.monotonic and not info.adjustable)


def trace_clock_domain(placement):
    """Attest the rank's wall clock and active Linux time namespace once per run."""
    if not _python_clock_is_monotonic():
        return dict(status="unavailable", reason="perf_counter is not attested as Linux CLOCK_MONOTONIC")
    host, boot = placement.get("host"), placement.get("boot_id")
    if not isinstance(host, str) or not host.strip() or not _valid_boot_id(boot):
        return dict(status="unavailable", reason="live host or boot identity is unavailable")
    try:
        target = os.readlink("/proc/self/ns/time")
        namespace = os.stat("/proc/self/ns/time")
    except OSError:
        return dict(status="unavailable", reason="active Linux time namespace is unavailable")
    if namespace.st_ino <= 0 or namespace.st_dev < 0 or target != f"time:[{namespace.st_ino}]":
        return dict(status="unavailable", reason="active Linux time namespace identity is inconsistent")
    return dict(status="attested", clock=TRACE_CLOCK, host=host, boot_id=boot,
                time_namespace=dict(device=namespace.st_dev, inode=namespace.st_ino))


def _valid_boot_id(value):
    if not isinstance(value, str):
        return False
    try:
        boot = UUID(value)
    except ValueError:
        return False
    return boot.int != 0 and str(boot) == value


def _clock_key(clock):
    if not isinstance(clock, dict) or clock.get("status") != "attested" or clock.get("clock") != TRACE_CLOCK:
        return None
    host, boot, run = clock.get("host"), clock.get("boot_id"), clock.get("run_id")
    namespace = clock.get("time_namespace")
    if (not isinstance(host, str) or not host.strip() or not _valid_boot_id(boot)
            or not isinstance(run, str) or not re.fullmatch(r"[0-9a-f]{32}", run)
            or not isinstance(namespace, dict)):
        return None
    device, inode = namespace.get("device"), namespace.get("inode")
    if type(device) is not int or device < 0 or type(inode) is not int or inode <= 0:
        return None
    return run, host, boot, device, inode


def shared_trace_clock(first, second):
    """Check the domain of two rank receipts. Samples must also attest their trace windows."""
    if not isinstance(first, dict) or not isinstance(second, dict):
        return False
    key = _clock_key(first.get("trace_clock"))
    if key is None or key != _clock_key(second.get("trace_clock")):
        return False
    _, host, boot, _, _ = key
    placements = (first.get("placement"), second.get("placement"))
    return all(isinstance(place, dict) and (place.get("host"), place.get("boot_id")) == (host, boot)
               for place in placements)


def trace_window(domain, observation, start, stop):
    """Expose the window's absolute origin only for a qualified trace and run."""
    if _clock_key(domain) is None:
        reason = domain.get("reason") if isinstance(domain, dict) else None
        return dict(status="unavailable", reason=reason or "trace clock domain is unavailable")
    observation = observation or {}
    if observation.get("interval_clock") != TRACE_CLOCK:
        return dict(status="unavailable", reason=(observation.get("interval_clock_reason")
                                                  or "observer did not attest CLOCK_MONOTONIC intervals"))
    return dict(status="attested", start_ns=start, end_ns=stop)


def _union(spans):
    merged = []
    for first, last in sorted(spans):
        if merged and first <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(last, merged[-1][1]))
        else:
            merged.append((first, last))
    return merged


def _length(spans):
    return sum(last - first for first, last in spans)


def phase_metrics(observation, start, stop, *, trace=False, independent_compute_window=None):
    """Merge intervals in one rank and round. Unknown durations remain null."""
    if stop < start:
        raise ValueError("timing window ends before it starts")
    observation = observation or {}
    declared = observation.get("coverage", {})
    coverage = {kind: declared.get(kind, "unavailable") for kind in KINDS}
    if set(coverage.values()) - {"complete", "partial", "unavailable"}:
        raise ValueError("unknown phase coverage value")
    spans = {kind: [] for kind in KINDS}
    retained = []
    for interval in observation.get("intervals", ()):
        kind = interval["kind"]
        first, last = interval["start_ns"], interval["end_ns"]
        if kind not in spans or type(first) is not int or type(last) is not int or last < first:
            raise ValueError(f"invalid phase interval {interval!r}")
        if coverage[kind] == "unavailable":
            raise ValueError(f"interval without available coverage for {kind}")
        first, last = max(first, start), min(last, stop)
        if first < last:
            spans[kind].append((first, last))
            if trace:
                bounds = {**interval, "start_ns": first - start, "end_ns": last - start}
                if first != interval["start_ns"]:
                    bounds["start_clipped"] = True
                if last != interval["end_ns"]:
                    bounds["end_clipped"] = True
                retained.append(bounds)
    for kind in spans:
        spans[kind] = _union(spans[kind])
    asynchronous = _union(spans["mpi"] + spans["sdma"])
    covered = _union(spans["cpu"] + asynchronous)
    measured = {kind: _length(values) if coverage[kind] != "unavailable" else None
                for kind, values in spans.items()}
    asynchronous_complete = coverage["mpi"] == coverage["sdma"] == "complete"
    cpu_and_async_complete = asynchronous_complete and coverage["cpu"] == "complete"
    observed_cpu = measured["cpu"]
    observed_async = (_length(asynchronous)
                      if measured["mpi"] is not None or measured["sdma"] is not None else None)
    outside_observed = stop - start - _length(covered)
    observed_overlap = (observed_cpu + observed_async - _length(covered)
                        if observed_cpu is not None and observed_async is not None else None)
    result = dict(
        coverage=coverage,
        sync_cpu_ns=observed_cpu if coverage["cpu"] == "complete" else None,
        mpi_inflight_ns=measured["mpi"] if coverage["mpi"] == "complete" else None,
        sdma_inflight_ns=measured["sdma"] if coverage["sdma"] == "complete" else None,
        async_inflight_ns=observed_async if asynchronous_complete else None,
        sync_async_overlap_ns=observed_overlap if cpu_and_async_complete else None,
        wait_interval_ns=measured["wait"] if coverage["wait"] == "complete" else None,
        outside_cpu_and_async_ns=outside_observed if cpu_and_async_complete else None,
        observed_sync_cpu_ns=observed_cpu,
        observed_async_inflight_ns=observed_async,
        observed_sync_async_overlap_ns=observed_overlap,
        observed_wait_interval_ns=measured["wait"],
        outside_cpu_and_async_upper_bound_ns=(outside_observed
                                              if observed_cpu is not None or observed_async is not None else None),
        observed_ns=measured,
        counters=observation.get("counters", {}),
    )
    if "counter_window" in observation:
        result["counter_window"] = observation["counter_window"]
    if "dropped_intervals" in observation:
        result["dropped_intervals"] = observation["dropped_intervals"]
    sdma_device = observation.get("sdma_device")
    if type(sdma_device) is int and sdma_device >= 0:
        result["sdma_device"] = sdma_device
    if observation.get("reason"):
        result["reason"] = observation["reason"]
    if independent_compute_window is not None:
        first, last = independent_compute_window
        if not start <= first <= last <= stop:
            raise ValueError("independent compute is outside the measured execution window")
        common_clock = observation.get("interval_clock") == TRACE_CLOCK and _python_clock_is_monotonic()
        result["observed_compute_async_overlap_ns"] = (
            sum(max(0, min(end, last) - max(begin, first)) for begin, end in asynchronous)
            if observed_async is not None and common_clock else None
        )
        if trace:
            result["independent_compute_window"] = dict(start_ns=first - start, end_ns=last - start)
    if trace:
        result["intervals"] = retained
    return result


class _Observation:
    def __init__(self):
        self.receipt = {}

    def record(self, start_ns, finish_ns):
        return self.receipt


@contextmanager
def observed_round(_level, *, statistics, native, synchronous_intervals=()):
    """Collect VecOps' optional interval instrumentation plus independent counters."""
    values = _Observation()
    begin = getattr(native, "begin_phase_trace", None)
    end = getattr(native, "end_phase_trace", None)
    trace_available = begin is not None and end is not None
    if trace_available:
        begin()
    else:
        values.receipt["reason"] = "loaded SDK has no phase interval observation"
    try:
        # Finish observer preparation before peers enter the timed rendezvous.
        before = statistics()
        yield values
    finally:
        if trace_available:
            values.receipt = end()
    after = statistics()
    values.receipt["counter_window"] = "entry_barrier_and_execution"
    prefixes = _STAT_PREFIXES + (("profile_",) if os.environ.get("VECOPS_COMM_PROFILE_PHASES") == "1" else ())
    values.receipt["counters"] = {
        key: value-before[key] for key, value in after.items()
        if key != "sdma_device" and key.startswith(prefixes)
        and type(value) is int and type(before.get(key)) is int and value >= before[key]
    }
    if synchronous_intervals:
        # Provider intervals use native timestamps. Only insert Python-side
        # elapsed calls when both sources select the same attested clock.
        if values.receipt.get("interval_clock") == TRACE_CLOCK and _python_clock_is_monotonic():
            values.receipt["intervals"] = [*values.receipt.get("intervals", ()), *synchronous_intervals]
            values.receipt["coverage"] = {**values.receipt.get("coverage", {}), "cpu": "partial"}
            values.receipt["counters"].update({
                f"{span['phase']}_ns": span["end_ns"] - span["start_ns"] for span in synchronous_intervals
            })
        else:
            reason = values.receipt.get("reason")
            detail = "Python and provider clocks do not attest a common pointwise interval domain"
            values.receipt["reason"] = f"{reason}. {detail}" if reason else detail
    first_device, last_device = before.get("sdma_device"), after.get("sdma_device")
    if type(first_device) is int and type(last_device) is int and first_device == last_device >= 0:
        values.receipt["sdma_device"] = last_device
