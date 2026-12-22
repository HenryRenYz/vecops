# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Declare kernels and materialize source through one lowering pipeline."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from concurrent.futures import FIRST_COMPLETED, wait
from contextlib import ExitStack
from copy import copy
from dataclasses import replace
from pathlib import Path
from threading import BoundedSemaphore

from ... import _C
from ..._cache_lock import file_lock
from ..._compiler import Compiler, sdk_observation
from ..._generated_sources import GeneratedSources
from ..._identity import compiler_identity, digest, implementation_identity, include_roots, source_inputs
from ..._operator import DeferredOperator, Operator
from .._debug.options import DebugOptions
from .._debug.report import DebugInfo, lower
from .._debug.session import DebugSession
from .._runtime.binding import _normalize_out_idx
from .._runtime.kernel import CompiledKernel, _CompiledCore
from ..template import TemplateFunction
from .backends.cpu.source import _build_definition
from .cache import _compile_cache, _compile_lock, _compiler_key, _compiler_policy_key, _recipe_id, _source_identity
from .environment import registry_fingerprint
from .pipeline import persistent_pass_options, uses_builtin_passes


def _strict_dsl_compiler(compiler: Compiler) -> Compiler:
  """Disable implicit contraction for DSL arithmetic, preserving explicit FMA."""
  result = copy(compiler)
  result.environment = dict(compiler.environment)
  result._translation_unit_cflags = (*compiler._translation_unit_cflags, "-ffp-contract=off")
  result.cflags = (*compiler.cflags, "-ffp-contract=off")
  result._native_compiler = None
  return result


class Lowering:
  """One frozen source declaration; runtime requests share it across shapes."""

  def __init__(self, template, compiler, indices, pipeline, options, debug):
    self.template = template
    self.compiler = compiler
    self.indices = indices
    self.pipeline = pipeline
    self.options = dict(options or {})
    self.debug = debug
    with sdk_observation():
      self.implementation = implementation_identity()
      self.registry = registry_fingerprint()
    self.policy = _compiler_key(compiler)
    persistent_options, unknown = persistent_pass_options(self.options)
    self.local_reason = None
    if pipeline is not None or debug is not None:
      self.local_reason = "custom pipeline or debugging options"
    elif unknown is not None:
      self.local_reason = f"process-local pass options {unknown}"
    elif not uses_builtin_passes():
      self.local_reason = "process-local pass registry"
    self.shareable = self.local_reason is None
    if self.shareable:
      self.options = dict(persistent_options)
    options_key = ("builtin-pass-options-v1", persistent_options) if self.shareable else self.options
    self.semantic_key = digest((template.ir.canonical(), indices, self.implementation, self.registry,
                                compiler.target, compiler.vector_state.env_token, pipeline, options_key, debug))
    self.build_identity = None
    self.declaration_key = None
    self.directory = None
    self.result = None

  @property
  def source_root(self):
    return self.compiler.cache_dir.parent / "dsl-sources"

  def identify(self):
    if self.directory is None:
      from .backends.cpu.target import compiler_target

      self.build_identity = compiler_identity(self.compiler)
      self.target = compiler_target(self.compiler, self.build_identity)
      key = digest(("dsl-lowering-v3", self.semantic_key, self.target))
      self.declaration_key = digest((key, self.build_identity))
      self.directory = self.source_root / key

  def inputs(self):
    self.identify()
    return (self.template.ir, self.indices, self.target, self.pipeline,
            {**self.options, "_vector_state": self.compiler.vector_state},
            self.debug or DebugOptions(), self.template.debug._session.sources.get("python"), self.registry)

  def _cached(self):
    if not self.shareable:
      return None
    try:
      return GeneratedSources.load(self.directory)
    except (OSError, ValueError, TypeError, KeyError):
      return None

  def _publish(self, artifact):
    files = (("kernel.cpp", artifact.source), *artifact.translation_units)
    names = [name for name, _ in files]
    if len(names) != len(set(names)) or any(Path(name).name != name or not name.endswith(".cpp") for name in names):
      raise ValueError("lowering must emit distinct, relative C++ translation-unit names")
    implementation = implementation_identity()
    if self.registry != registry_fingerprint() or self.policy != _compiler_key(self.compiler):
      raise RuntimeError("lowering inputs changed while generating C++")
    if implementation != self.implementation:
      raise RuntimeError("the DSL implementation changed while generating C++")
    directory = self.directory if self.shareable else self.directory / digest(files)
    directory.mkdir(parents=True, exist_ok=True)
    with file_lock(directory / ".lock"):
      cached = self._cached()
      if cached is not None:
        if tuple((path.name, path.read_text()) for path in cached.paths) != files:
          raise RuntimeError("equivalent DSL requests generated different C++ sources")
        return cached
      record = []
      with tempfile.TemporaryDirectory(dir=directory) as staging:
        staging = Path(staging)
        for name, content in files:
          data = content.encode()
          (staging / name).write_bytes(data)
          record.append((name, hashlib.sha256(data).hexdigest()))
        (staging / "sources.json").write_text(json.dumps({"version": 1, "files": record}))
        for name in (*names, "sources.json"):
          os.replace(staging / name, directory / name)
    return GeneratedSources(directory, tuple(record))

  def bind(self, operator, *, cached=None, output=None):
    if not cached:
      artifact, session, _ = output
      # Start a fresh observation *after* lowering. Publication must not
      # inherit any of the earlier cache lookup's verified contents.
      with sdk_observation():
        self._bind_bundle(operator, self._publish(artifact), session, artifact)
      return
    session = DebugSession(self.debug or DebugOptions())
    session.sources.update(self.template.debug._session.sources)
    session.sources["kernel"] = cached.paths[0].read_text()
    self._bind_bundle(operator, cached, session, None)

  def _bind_bundle(self, operator, bundle, session, artifact):
    cached_files = bundle.paths
    ir = replace(self.template.ir, source=cached_files[0], translation_units=cached_files[1:])
    recipe = (f"language-generated-v2:{ir.recipe_id or ir.name}" if self.shareable
              else _recipe_id(ir, _source_identity(ir)))
    native_operator = Operator(
      ir.source, operator.kernel_def, self.compiler, recipe_id=recipe,
      dependencies=ir.dependencies, translation_units=ir.translation_units, build_identity=self.build_identity,
      _generated_sources=bundle if self.shareable else None,
    )
    previous = self.result.debug
    debug = DebugInfo(session, name=ir.name, compiler=self.compiler,
                      cache={**previous._cache, "lowering_hit": artifact is None,
                             "source_path": str(ir.source), "source_identity": native_operator._source_identity,
                             "build_identity": self.build_identity})
    debug.owner = self.result
    debug._validate_cache = previous._validate_cache
    debug._validate_binding = previous._validate_binding
    if artifact is not None and artifact.kernel is not None and session.capture_stages:
      self._set_ir(artifact, debug)
    previous.__dict__.update(debug.__dict__)
    self.result.source = ir.source
    self.result.generated_source = session.sources["kernel"]
    self.template.debug = previous
    operator._resolved = native_operator

  def prepare(self, operator):
    prepare_lowerings((operator,), parallelism=1)

  def _set_ir(self, artifact, debug):
    debug.diagnostics = tuple(artifact.kernel.diagnostics)
    self.result.kernel_ir = artifact.kernel
    self.result.vector_ir = artifact.lowered
    self.result.backend_ir = artifact.backend_ir

  def inspect(self, operator):
    from ._worker import lower as lower_source

    with operator._lock:
      if "kernel_ir" not in self.result.__dict__:
        artifact, session, _ = lower_source(self.inputs(), capture_stages=True)
        if artifact.source != self.result.generated_source:
          raise RuntimeError("inspected DSL source differs from the materialized declaration")
        debug = self.result.debug
        debug._session = session
        self._set_ir(artifact, debug)


def prepare_lowerings(operators, *, parallelism, cache_only=False):
  """Resolve declarations before passing a mixed source batch to CMake."""
  from ..._build_session import build_frontier
  from ._worker import lower as lower_source

  pending = tuple(dict.fromkeys(op for op in operators if isinstance(op, DeferredOperator)))
  if not pending:
    return ()
  waiting = []
  with build_frontier("lowering-cache-lookup", validate=False, declarations=len(pending)):
    for op in pending:
      with op._lock, sdk_observation():
        if op._resolved is not None:
          continue
        op.lowering.identify()
        hit = op.lowering._cached()
        if hit is not None:
          op.lowering.bind(op, cached=hit)
        elif not cache_only and (op.compiler.cache_mode == _C.ArtifactCacheMode.cache_only
                                 or _C._artifact_read_only()):
          if op.lowering.local_reason is not None:
            raise ImportError(f"cache-only DSL lowering cannot recover {op.kernel_def.name} "
                              f"with {op.lowering.local_reason}")
          raise ImportError(f"cache-only DSL lowering artifact not found for {op.kernel_def.name} "
                            f"(source bundle {op.lowering.directory.name})")
        else:
          waiting.append(op)
  if cache_only or not waiting:
    return tuple(waiting)

  # Protect source generation, not only publication. Acquiring in path
  # order keeps independent sessions with overlapping batches deadlock-free.
  directories = sorted({op.lowering.directory for op in waiting if op.lowering.shareable})
  with ExitStack() as locks:
    for directory in directories:
      directory.mkdir(parents=True, exist_ok=True)
      locks.enter_context(file_lock(directory / ".lowering.lock"))
    cold = []
    for op in waiting:
      with op._lock:
        if op._resolved is not None:
          continue
        if cached := op.lowering._cached():
          op.lowering.bind(op, cached=cached)
        else:
          cold.append(op)
    if cold:
      _lower_missing(cold, parallelism, lower_source)
  return ()


def _lower_missing(waiting, parallelism, lower_source):
  from ..._build_session import build_frontier, current_build_session
  from ._lowering_pool import LoweringPool

  session = current_build_session()
  use_pool = parallelism > 1 and any(op.lowering.shareable for op in waiting)
  pool = None
  if use_pool:
    pool = session.lowering_pool() if session is not None else LoweringPool(min(parallelism, 8))
  with build_frontier("dsl-lowering", validate=False, declarations=len(waiting)):
    try:
      gate = BoundedSemaphore(parallelism) if use_pool else None
      futures = {}
      local = []
      for op in waiting:
        if pool is not None and op.lowering.shareable:
          futures[pool.submit(op.lowering.inputs(), gate)] = op
        else:
          local.append(op)

      # Native consumers validate individual source manifests. Publish each
      # ready set under the existing ordered source locks. Keep snapshot
      # validation batched and drain all submitted work even on failure.
      failure = None
      while futures or local:
        if local:
          ready = [(op, None) for op in local]
          local.clear()
        else:
          done, _ = wait(futures, return_when=FIRST_COMPLETED)
          ready = [(futures.pop(future), future) for future in done]
        completed = []
        for op, future in ready:
          try:
            if future is not None:
              output = future.result()
            elif op.lowering.shareable:
              # As with worker results, format full IR only on inspection.
              # Custom pipelines can have side effects and must run once.
              output = lower_source(op.lowering.inputs())
            else:
              output = lower_source(op.lowering.inputs(), capture_stages=True)
          except Exception as error:  # noqa: BLE001 -- drain peers before reraising
            error.add_note(f"while lowering DSL kernel {op.kernel_def.name}")
            if failure is None:
              failure = error
            continue
          completed.append((op, output))
          if session is not None:
            session.events.append({"kind": "dsl-lowering-kernel", "name": op.kernel_def.name,
                                   "seconds": output[-1], "cpu_seconds": output[1].lowering_cpu_seconds,
                                   "worker": future is not None})
        if failure is not None:
          continue
        try:
          if session is not None:
            session.checkpoint()
          for op, output in completed:
            with op._lock:
              if op._resolved is None:
                op.lowering.bind(op, output=output)
        except Exception as error:  # noqa: BLE001 -- drain peers before reraising
          failure = error
      if failure is not None:
        raise failure
    finally:
      if pool is not None and session is None:
        pool.close()


def compile(
  template_function: TemplateFunction,
  *,
  out_idx=None,
  compiler: Compiler | None = None,
  pipeline=None,
  pass_options=None,
  debug=None,
  _declare=False,
) -> CompiledKernel:
  """Declare a kernel, materializing explicit compiler requests on demand."""
  if not isinstance(template_function, TemplateFunction):
    raise TypeError("T.compile expects a T.template-decorated function")
  ir = template_function.ir
  original = compiler or template_function.compiler or Compiler()
  selected = original.snapshot()
  indices = _normalize_out_idx(out_idx, tuple(ir.signature.parameters.values()))
  is_dsl = ir.source is None
  if is_dsl:
    selected = _strict_dsl_compiler(selected)
    lowering = Lowering(template_function, selected, indices, pipeline, pass_options, debug)
    key = ("dsl", lowering.semantic_key, lowering.policy)
    implementation = lowering.implementation
  else:
    identity = _source_identity(ir)
    inputs = source_inputs(ir.source, include_roots(selected), (*ir.dependencies, *ir.translation_units),
                           definition_cwd=selected.definition_cwd,
                           inventory_excludes=selected._source_include_inventory_excludes)
    with sdk_observation():
      build_identity = compiler_identity(selected)
      implementation = implementation_identity()
    key = (ir.canonical(), indices, identity, inputs, build_identity, _compiler_key(selected))

  with _compile_lock:
    cacheable = not is_dsl or lowering.shareable
    core = _compile_cache.get(key) if cacheable else None
    hit = core is not None
    if not hit:
      definition, values, order = _build_definition(ir, indices, runtime_parallelism=is_dsl)
      if is_dsl:
        operation = DeferredOperator(selected, definition, lowering)
      else:
        operation = Operator(ir.source, definition, selected, recipe_id=_recipe_id(ir, identity),
                             dependencies=ir.dependencies, translation_units=ir.translation_units,
                             build_identity=build_identity)
      registration_key = (lowering.semantic_key, _compiler_key(selected, placement=False)) if is_dsl else key
      core = _CompiledCore(operation, definition, indices, values, order, digest(key), digest(registration_key))
      if cacheable:
        _compile_cache[key] = core
    if hit and is_dsl:
      result = core.operator.lowering.result
    else:
      result = CompiledKernel(core, template_function)
      if not is_dsl:
        result.generated_source = result.kernel_ir = result.vector_ir = result.backend_ir = None
      session = DebugSession(debug or DebugOptions()) if is_dsl else lower(template_function, debug=debug).debug._session
      session.sources.update(template_function.debug._session.sources)
      result.debug = DebugInfo(session, name=ir.name, compiler=selected,
                              cache={"core_hit": hit, "lowering_hit": False, "key": core.cache_digest,
                                     "source_path": str(ir.source) if ir.source else None})
      if not is_dsl:
        result.debug._cache.update(build_identity=build_identity, source_identity=identity)
      result.debug.owner = result
      if is_dsl:
        lowering.result = result
    policy = _compiler_policy_key(original)
    result.debug._validate_binding = lambda vector_state=None: (
      (selected.is_environment_current() if vector_state is None else selected.vector_state == vector_state)
      and _compiler_policy_key(original) == policy
      and (is_dsl or source_inputs(
        ir.source, include_roots(selected), (*ir.dependencies, *ir.translation_units),
        definition_cwd=selected.definition_cwd,
        inventory_excludes=selected._source_include_inventory_excludes) == inputs)
    )

    def validate_cache():
      with sdk_observation():
        return (
          result.debug._validate_binding()
          and implementation_identity() == implementation
          and (not is_dsl or registry_fingerprint() == lowering.registry)
        )

    result.debug._validate_cache = validate_cache
    template_function.debug = result.debug
  if is_dsl and not _declare:
    from ..._precompile import is_precompiling

    if not is_precompiling():
      _ = core.operator.native
      if hit:
        # The core owns source and IR, while this inspection records a cache hit
        # without rewriting the previous caller's diagnostics.
        report_owner = result
        result = copy(report_owner)
        result.debug = copy(report_owner.debug)
        result.debug.owner = result
        result.debug._cache = {**report_owner.debug._cache, "core_hit": True, "lowering_hit": True}
        template_function.debug = result.debug
  return result
