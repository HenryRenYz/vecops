# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Public lazy runtime operators used by the language compiler."""

from __future__ import annotations

from pathlib import Path
from threading import RLock
from typing import Any
from weakref import WeakValueDictionary

from . import _C
from ._compiler import Compiler
from ._dtype import DType, normalize_dtype
from ._schema import KernelDef, TensorAccess, TensorDef, TensorMeta

# Only Python declarations can attest a transferable recipe. Raw expert-level
# C++ Operators remain valid, but are prepared by their originating process.
_declarations = WeakValueDictionary()


def declaration_for(operator):
    if isinstance(operator, DeferredOperator):
        return operator
    return _declarations.get(operator._handle)


def native_operator(operator):
    return operator.native if isinstance(operator, DeferredOperator) else operator


class DeferredOperator:
    """A source declaration whose native provider is constructed by preparation."""

    def __init__(self, compiler, kernel_def, lowering):
        self.kernel_def = kernel_def
        self.compiler = compiler
        self.lowering = lowering
        self._handle = -id(self)
        self._resolved = None
        self._lock = RLock()

    @property
    def source(self):
        return self._resolved.source if self._resolved is not None else None

    @property
    def native(self):
        with self._lock:
            if self._resolved is None:
                self.lowering.prepare(self)
            return self._resolved.native

    def __call__(self, *args, **kwargs):
        from ._precompile import maybe_collect_call

        values = Operator._specializations(self, kwargs)
        if maybe_collect_call(self, self.kernel_def._native(), args, values, name=self.kernel_def.name):
            return
        return self.native(*args, **values)

    def compile_for(self, *args, **kwargs):
        self.native
        return self._resolved.compile_for(*args, **kwargs)


class Operator:
  """One declarative source kernel with cache-aware lazy artifact resolution.

  The language compiler or expert callers provide a C++ source path and
  :class:`KernelDef` directly. Construction
  fingerprints source and builds native dispatch state, but it does not invoke
  CMake or allocate tensor storage.
  """

  def __init__(
    self,
    source: str | Path,
    kernel_def: KernelDef,
    compiler: Compiler | None = None,
    *,
    recipe_id: str | None = None,
    dependencies=(),
    translation_units=(),
    build_identity: str | None = None,
    _generated_sources=None,
  ) -> None:
    resolved_source = Path(source).expanduser()
    self._source_is_absolute = resolved_source.is_absolute()
    self.source = resolved_source.resolve()
    self._translation_units = tuple((self.source.parent / Path(path).expanduser()).resolve() for path in translation_units)
    if self.source in self._translation_units or len(set(self._translation_units)) != len(self._translation_units):
      raise ValueError("translation units must be distinct from the entry source and each other")
    self._dependencies = tuple(dependencies)
    self._generated_sources = _generated_sources
    if _generated_sources is not None and tuple(path.resolve() for path in _generated_sources.paths) != (
      self.source, *self._translation_units
    ):
      raise ValueError("operator sources must match the generated manifest")
    self.kernel_def = kernel_def
    self.compiler = (compiler or Compiler()).snapshot()
    from ._identity import (
      _source_input_diff,
      _write_build_input_trace,
      compiler_identity,
      digest,
      operator_inputs,
    )

    inputs = operator_inputs(self.compiler, self.source, self._dependencies, self._translation_units)
    source_identity = (_generated_sources.identity(inputs) if _generated_sources is not None else
                       digest((inputs, self._translation_units) if self._translation_units else inputs))
    if build_identity is None:
      try:
        build_identity = compiler_identity(self.compiler)
      except ImportError:
        if self.compiler.cache_mode != _C.ArtifactCacheMode.cache_only:
          raise
        # Preserve lazy construction in runtime-only installations. This
        # namespace cannot match any attested artifact, so invocation misses.
        build_identity = "unattested-build-inputs"
    namespace = f"{self.compiler.cache_namespace};inputs={build_identity}"
    # Consulted only by the native compiler on a cache miss, never by a
    # prepared invocation's execution path.
    source_path, selected = self.source, self.compiler
    dependencies, translation_units = self._dependencies, self._translation_units

    from ._compiler import sdk_observation

    @sdk_observation()
    def validate_inputs():
      from ._build_session import current_build_session
      session = current_build_session()
      if session is not None:
        session.validate_publication()
      # The operator owns an immutable VL/SVL snapshot and compile definitions.
      # A batch may contain several such snapshots, and can build on a thread
      # with another current length. Validate content/policy, not that worker's
      # mutable ISA state. The generated entry adapter checks invocation state.
      current_inputs = operator_inputs(selected, source_path, dependencies, translation_units)
      source_equal = current_inputs == inputs
      current_identity = None
      compiler_equal = None
      if source_equal:
        current_identity = compiler_identity(selected)
        compiler_equal = current_identity == build_identity
      if not source_equal or compiler_equal is False:
        _write_build_input_trace(
          {
            "event": "operator_input_validation",
            "source": str(source_path),
            "source_inputs_equal": source_equal,
            "compiler_identity_equal": compiler_equal,
            "expected_compiler_identity": build_identity if source_equal else None,
            "current_compiler_identity": current_identity,
            "source_diff": _source_input_diff(inputs, current_inputs)
            if not source_equal
            else {"changed_count": 0, "paths": []},
          },
          compiler=selected,
        )
      if source_equal and compiler_equal:
        from ._prepared_toolchain import generation_valid

        return generation_valid(getattr(selected, "_prepared_generation", None))
      return False

    source_options = {"translation_units": self._translation_units} if self._translation_units else {}
    if _generated_sources is not None:
      source_options["generated_source_root"] = _generated_sources.directory.resolve()
    self._native = _C.Operator(
      self.source,
      kernel_def._native(),
      None if selected.cache_mode == _C.ArtifactCacheMode.cache_only else lambda: selected.build_backend,
      self.compiler.cache_mode,
      self.compiler.cache_dir,
      namespace,
      recipe_id or f"{kernel_def.name}:{source_identity}",
      source_identity,
      validate_inputs,
      **source_options,
    )
    self._build_identity = build_identity
    self._source_identity = source_identity
    self._recipe_id = recipe_id
    _declarations[self._native._handle] = self

  @property
  def native(self) -> _C.Operator:
    """Return the expert-level pybind object backing this Python wrapper."""
    return self._native

  def _specializations(self, kwargs: dict[str, Any]) -> dict[str, Any]:
    result = dict(kwargs)
    for name, kind in self.kernel_def.values.items():
      if kind is DType and name in result:
        result[name] = normalize_dtype(result[name])
    return result

  def __call__(self, *args, **kwargs):
    """Bind, resolve, and synchronously invoke this operator."""
    specializations = self._specializations(kwargs)
    from ._precompile import maybe_collect_call

    if maybe_collect_call(
      self._native,
      self.kernel_def._native(),
      args,
      specializations,
      name=self.kernel_def.name,
      source=str(self.source),
    ):
      outputs = tuple(
        argument
        for argument, parameter in zip(args, self.kernel_def.parameters)
        if isinstance(parameter, TensorDef) and parameter.access != TensorAccess.input
      )
      return outputs[0] if len(outputs) == 1 else outputs
    return self._native(*args, **specializations)

  def compile_for(self, *args, **kwargs) -> None:
    """Prepare a matching executable without requiring tensor storage or executing it."""
    native_arguments = []
    for index, argument in enumerate(args):
      if isinstance(argument, TensorMeta):
        native_arguments.append(argument._native())
      elif index < len(self.kernel_def.parameters) and isinstance(self.kernel_def.parameters[index], TensorDef):
        writable = self.kernel_def.parameters[index].access != TensorAccess.input
        native_arguments.append(_C.TensorView(argument, writable=writable))
      else:
        native_arguments.append(argument)
    specializations = self._specializations(kwargs)
    self._native.prepare(_C.KernelCall(native_arguments, specializations))


__all__ = ["Operator"]
