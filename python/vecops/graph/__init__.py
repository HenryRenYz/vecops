# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Framework-neutral model execution graph capture.

Use :class:`GraphCapture` directly from framework adapters, or pass
``capture_graph=True`` to :func:`vecops.precompile` for the Torch adapter.
"""

from ._execution_weights import event_execution_weights
from ._resident_state import ResidentStateFacts
from ._resources import GraphMemoryPreparation
from ._variants import SessionVariants
from ._domain import ShapeDomain
from ._scan import ScanRows, scan
from ._structured_loop import StructuredLoopReplay, compile_structured_loop
from .capture import (
  GraphCapture,
  LoopHandle,
  current_capture,
  declare_loop,
  enter_scope,
  leave_scope,
  mark_alias,
  mark_outputs,
  mark_retained,
  mark_tensor,
  wrap_region,
)
from ._value_cache import CacheBindings, cache_scope, cacheable
from .ir import (
  AccessKind,
  Event,
  ExecutionGraph,
  Loop,
  LoopSample,
  StorageValue,
  TensorKind,
  TensorMetadata,
  TensorUse,
  TensorValue,
)

def is_recording(*, executable=False):
  """Whether graph recording (optionally executable metadata) is active."""
  capture = current_capture()
  return capture is not None and (not executable or capture.recording_executable_metadata)


def is_staging():
  """True when operator effects must be recordable, including request discovery."""
  from .._precompile import is_precompiling
  return is_recording() or is_precompiling()


def is_collecting_requests():
  """Request sampling excludes complete projected executable bodies."""
  from .._precompile import is_precompiling
  capture = current_capture()
  return is_precompiling() and not (capture is not None and capture.recording_projected_regions)


def provision_communication_capacity(plans,*,providers=(),allow_growth=True):
  """Probe or provision stopped graph transport groups before graph admission."""
  from ._replay import provision_communication_capacity as provision
  return provision(plans,providers=providers,allow_growth=allow_growth)


__all__ = [
  "is_recording", "is_staging", "is_collecting_requests",
  "SessionVariants",
  "ShapeDomain",
  "ResidentStateFacts",
  "AccessKind",
  "Event",
  "ExecutionGraph",
  "GraphCapture",
  "GraphMemoryPreparation",
  "cache_scope",
  "cacheable",
  "CacheBindings",
  "compile_structured_loop",
  "event_execution_weights",
  "ScanRows",
  "scan",
  "provision_communication_capacity",
  "Loop",
  "LoopSample",
  "LoopHandle",
  "StorageValue",
  "StructuredLoopReplay",
  "TensorKind",
  "TensorMetadata",
  "TensorUse",
  "TensorValue",
  "current_capture",
  "declare_loop",
  "enter_scope",
  "leave_scope",
  "mark_alias",
  "mark_outputs",
  "mark_retained",
  "mark_tensor",
  "wrap_region",
]
