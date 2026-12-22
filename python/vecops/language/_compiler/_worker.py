# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Transport immutable lowering inputs between local compiler processes."""

from __future__ import annotations

import copyreg
import importlib
import io
import os
import pickle
import signal
import sys
import time
import traceback
from dataclasses import replace
from types import MappingProxyType, ModuleType

from .._debug.session import DebugSession, current_session
from .frontend.capture import DSL_MODULES


def _mapping(items):
  return MappingProxyType(items)


def _module(name):
  if name not in DSL_MODULES:
    raise ValueError(f"unsupported lowering module {name}")
  return importlib.import_module(name)


def encode(value):
  stream = io.BytesIO()
  pickler = pickle.Pickler(stream, protocol=pickle.HIGHEST_PROTOCOL)
  pickler.dispatch_table = {
    **copyreg.dispatch_table,
    MappingProxyType: lambda value: (_mapping, (dict(value),)),
    ModuleType: lambda value: (_module, (value.__name__,)),
  }
  pickler.dump(value)
  return stream.getvalue()


def lower(inputs, *, capture_stages=False):
  from .backends.cpu.backend import CPUBackend
  from .environment import registry_fingerprint

  ir, out_idx, target, pipeline, options, debug, python_source, registry = inputs
  if registry_fingerprint() != registry:
    raise RuntimeError("lowering worker has a different compiler registry")
  session = DebugSession(debug, capture_stages=capture_stages or debug.trace != "off")
  if python_source is not None:
    session.sources["python"] = python_source
  token = current_session.set(session)
  start = time.perf_counter()
  cpu_start = time.process_time()
  try:
    artifact = CPUBackend().lower(
      ir, out_idx, target=target, pipeline=pipeline,
      options={**options, "_debug_session": session, "debug_prints": debug.prints,
               "max_print_elements": debug.max_print_elements, "debug_timeline": debug.timeline},
    )
    session.sources["kernel"] = artifact.source
    session.lowering_cpu_seconds = time.process_time() - cpu_start
    return artifact, session, time.perf_counter() - start
  finally:
    current_session.reset(token)


def main(grant=None):
  # Keep the protocol separate from diagnostics written by Python passes.
  output = sys.stdout.buffer
  sys.stdout = sys.stderr
  while True:
    try:
      budget, cpus, inputs = pickle.load(sys.stdin.buffer)
    except EOFError:
      return
    descriptor = affinity = None
    try:
      if budget is not None:
        from ..._build_launcher import acquire_slot

        queued = time.perf_counter_ns()
        slot, descriptor = acquire_slot(*budget)
        acquired = time.perf_counter_ns()
        if cpus:
          affinity = os.sched_getaffinity(0)
          allowed = affinity if grant is None else grant
          if not set(cpus) <= allowed:
            raise ValueError(f"lowering CPUs outside worker affinity grant: {cpus} vs {sorted(allowed)}")
          target = {cpus[slot % len(cpus)]}
          os.sched_setaffinity(0, target)
          if os.sched_getaffinity(0) != target:
            raise RuntimeError("lowering CPU assignment is no longer available")
          import json
          (budget[0] / f"lower-{os.getpid()}-{acquired}.json").write_text(json.dumps({
              "requested": cpus, "allowed": sorted(allowed), "bound": sorted(os.sched_getaffinity(0)),
              "slot": slot, "queued_ns": queued, "started_ns": acquired,
          }))
      if hasattr(signal, "alarm"):
        signal.alarm(2400)
      # Native batch compilation consumes source and timing only. Inspecting a
      # completed kernel runs local lowering against the exact saved inputs.
      artifact, session, seconds = lower(inputs, capture_stages=False)
      result = encode((True, (replace(artifact, kernel=None, lowered=None, backend_ir=None), session, seconds)))
    except Exception:
      result = encode((False, traceback.format_exc()))
    finally:
      if hasattr(signal, "alarm"):
        signal.alarm(0)
      if affinity is not None:
        os.sched_setaffinity(0, affinity)
      if descriptor is not None:
        os.close(descriptor)
    output.write(result)
    output.flush()


if __name__ == "__main__":
  main()
