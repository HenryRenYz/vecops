# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Pythonic compiler/runtime API; low-level bindings live in :mod:`vecops._C`."""

from __future__ import annotations

import os

from . import _C, _graph_template_native

if not hasattr(_graph_template_native, 'shape_opcodes') or not hasattr(_graph_template_native, 'lifetimes'):
  raise ImportError("VecOps native graph ABI mismatch. Reinstall the matching Python package and native extensions.")

from . import graph, planner

if hasattr(_C, "memory"):
  from . import memory as memory
from .graph.region import Region, region, region_stats
from .graph.compiled import Dim, compile
from .graph import scan
from ._build_session import BuildSession
from ._compiler import Compiler, cached_artifact_execution, default_cache_dir
from ._dtype import (
  Const,
  DType,
  bfloat16,
  bool_,
  float16,
  float32,
  float64,
  int8,
  int16,
  int32,
  int64,
  normalize_dtype,
  uint8,
  uint16,
  uint32,
  uint64,
)
from ._operator import Operator
from ._precompile import (
  CompileRequest,
  CompileRequestCollector,
  PrecompileResult,
  collect_compile_requests,
  compile_batch,
  is_discovering_graph_artifacts,
  is_precompiling,
  precompile,
)
from ._schema import Dynamic, KernelDef, TensorAccess, TensorDef, TensorMeta, ValueDef
from ._thread_pool import cpu_thread_limit, cpu_thread_pool_capacity, native_thread_pool_region


def prepare_torch_runtime(options=None, *, prepare_rank=None, prepare_exchange=None, **kwargs) -> None:
  """Prepare the Torch runtime, kernel build rules and shared startup kernels."""
  import warnings
  from contextlib import nullcontext
  from ._build_session import build_frontier, current_build_session
  from ._compiler import require_native_build_api
  from ._installation import installed_preparation, preparing_root

  require_native_build_api()
  defaults = {
      "runtime": True,
      "cmake": True,
      "kernels": True,
      "communication": False,
      "resident_pool": os.environ.get("VECOPS_THREAD_POOL", "").strip().lower() == "torch-resident",
      "parallelism": None,
  }
  settings = {**({} if options is None else options), **kwargs}
  for name in settings.keys() - defaults.keys():
    warnings.warn(f"Unknown VecOps runtime preparation option: {name!r}", stacklevel=2)
  enabled = defaults | {name: settings[name] for name in defaults.keys() & settings.keys()}
  parallelism = enabled.pop("parallelism")
  if any(enabled[name] for name in ("runtime", "kernels", "communication", "resident_pool")):
    import torch
  if any(enabled.values()):
    installed = installed_preparation()
    if installed is not None:
      from ._byte_transfer import byte_copy_parallelism
      from ._torch_pool import _resident_pool_artifact

      enabled["runtime"] = False
      enabled["cmake"] = False
      if enabled["communication"] and installed.communication:
        enabled["communication"] = False
      if enabled["kernels"]:
        width = byte_copy_parallelism()
        needed = {width, min(width, cpu_thread_pool_capacity())}
        enabled["kernels"] = not needed.issubset(installed.byte_copy_workers)
      if enabled["resident_pool"]:
        _resident_pool_artifact(torch)
        enabled["resident_pool"] = False
  distributed = prepare_exchange is not None
  if distributed != (prepare_rank is not None):
    raise ValueError("preparation rank and exchange must be supplied together")
  if distributed:
    # Installed runtimes may have different kernel coverage. Every participant
    # enters the same phases, passing empty requests for installed variants.
    from ._byte_transfer import byte_copy_parallelism
    from ._precompile import _prepare_distributed
    workers = byte_copy_parallelism()
    lanes = min(workers, cpu_thread_pool_capacity())
    missing = enabled["kernels"]
    states = prepare_exchange("runtime.requirements", (
        missing, missing and workers != lanes, any(enabled.values()) and _C._artifact_read_only()))
    if any(row[2] for row in states):
      raise RuntimeError("missing runtime components in read-only preparation")
    enabled["kernels"] = any(row[0] for row in states)
  if any(enabled.values()) and _C._artifact_read_only() and not distributed:
    raise RuntimeError("prepare_torch_runtime requires a writable build context for missing components")
  if not any(enabled.values()):
    return
  with (nullcontext() if current_build_session() is not None else BuildSession(parallelism=parallelism)):
    if enabled["runtime"]:
      from ._torch_bridge_build import runtime_artifact

      runtime_artifact(torch, build=True)
    if enabled["kernels"]:
      from ._byte_transfer import byte_copy_parallelism, collect_byte_copy
      from ._weight_pack import collect_default_weight_packs

      with build_frontier("runtime-kernels", validate=False):
        with collect_compile_requests() as collector:
          if not distributed or missing:
            collect_byte_copy()
          byte_copy_requests = collector.requests
          if not distributed or missing:
            collect_default_weight_packs()
        torch_workers = byte_copy_parallelism()
        native_workers = min(torch_workers, cpu_thread_pool_capacity())
        if distributed:
          _prepare_distributed(collector.requests, prepare_rank, prepare_exchange, parallelism, torch_workers)
          if any(row[1] for row in states):
            requests = byte_copy_requests if native_workers != torch_workers else ()
            _prepare_distributed(requests, prepare_rank, prepare_exchange, parallelism, native_workers)
        else:
          compile_batch(collector.requests, parallelism=parallelism, execution_parallelism=torch_workers)
          if native_workers != torch_workers:
            compile_batch(byte_copy_requests, parallelism=parallelism, execution_parallelism=native_workers)
    if enabled["cmake"]:
      Compiler().prepare(common_headers=preparing_root() is not None)
    if enabled["communication"]:
      from .distributed._build import _communication_artifact

      _communication_artifact(torch)
    if enabled["resident_pool"]:
      from ._torch_pool import _resident_pool_artifact

      _resident_pool_artifact(torch)


def set_flush_subnormals(enabled: bool) -> None:
  """Set hardware subnormal flushing for this thread and vecops workers.

  Call before creating non-vecops worker pools so their new threads inherit
  the mode. Existing vecops workers apply the environment setting at each
  logical task entry. Other already-running thread pools need their own
  per-thread setup.
  """
  if not isinstance(enabled, bool):
    raise TypeError("enabled must be a bool")
  if not _C.flush_subnormals_supported():
    raise RuntimeError("hardware subnormal flushing is unsupported on this architecture")
  os.environ["VECOPS_FLUSH_SUBNORMALS"] = "1" if enabled else "0"
  _C.set_current_thread_flush_subnormals(enabled)


def current_thread_flush_subnormals() -> bool:
  """Return whether the calling thread has hardware subnormal flushing on."""
  return bool(_C.current_thread_flush_subnormals())

__all__ = [  # noqa: RUF022 - retain the established public API grouping
  "_C",
  "Compiler",
  "BuildSession",
  "CompileRequest",
  "CompileRequestCollector",
  "Const",
  "DType",
  "Dynamic",
  "KernelDef",
  "Operator",
  "PrecompileResult",
  "TensorAccess",
  "TensorDef",
  "TensorMeta",
  "ValueDef",
  "cached_artifact_execution",
  "bfloat16",
  "bool_",
  "collect_compile_requests",
  "compile_batch",
  "current_thread_flush_subnormals",
  "default_cache_dir",
  "float16",
  "float32",
  "float64",
  "int8",
  "int16",
  "int32",
  "int64",
  "is_precompiling",
  "is_discovering_graph_artifacts",
  "normalize_dtype",
  "native_thread_pool_region",
  "cpu_thread_limit",
  "cpu_thread_pool_capacity",
  "graph",
  "Region",
  "region",
  "region_stats",
  "compile",
  "Dim",
  "scan",
  "planner",
  "precompile",
  "prepare_torch_runtime",
  "set_flush_subnormals",
  "uint8",
  "uint16",
  "uint32",
  "uint64",
]

if hasattr(_C, "memory"):
  __all__.append("memory")
