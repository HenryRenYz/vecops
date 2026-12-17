# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Template declaration and independent source/DSL capture."""

from __future__ import annotations

import functools
import inspect
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable

from ._debug.report import DebugInfo, InspectionMixin
from ._dtype import DType
from .expr import Const, Dynamic, IntExpr, _float_bits
from .types import TensorType, normalize_tensor_annotation


def _bind_names(value: Any, name: str) -> None:
  if isinstance(value, (Const, Dynamic)):
    value.bind_name(name)
  elif isinstance(value, tuple):
    for index, item in enumerate(value):
      _bind_names(item, f"{name}_{index}")
  elif isinstance(value, dict):
    for key, item in value.items():
      _bind_names(item, str(key))


def _expression_leaves(value: Any):
  if isinstance(value, IntExpr):
    yield from _expression_leaves(value.left)
    yield from _expression_leaves(value.right)
  elif isinstance(value, Dynamic):
    yield value
    for constraint in (value.alignment, value.lower, value.upper):
      if isinstance(constraint, Const):
        yield constraint
  elif isinstance(value, Const):
    yield value


def _tensor_leaves(tensor: TensorType):
  for dimension in (*tensor.shape, *tensor.concrete_strides):
    yield from _expression_leaves(dimension)


@dataclass(frozen=True)
class _CaptureAlias:
  """An additional source-constexpr name for an existing captured value.

  Keep the original value reference rather than copying/rebinding its symbol:
  annotations, shared dimension constraints and delayed batch captures must
  continue to refer to the same original object.
  """

  name: str
  value: Const

  def canonical(self):
    return ("source-capture-alias", self.name, self.value.canonical())


@dataclass(frozen=True, slots=True)
class _DTypeBinding:
  """Export an immutable dtype under a C++ specialization symbol."""

  name: str
  dtype: DType

  def canonical(self):
    return ("source-dtype", self.name, self.dtype.canonical())


def _bind_annotation_symbols(annotations: Mapping[str, Any], captures: list[Any]) -> None:
  """Give anonymous annotation leaves stable names before schema/IR capture.

  TensorType-only factories need not keep dimensions in the
  decorator's Python frame. Traverse parameters in signature order, preserving
  object aliases, and reserve explicit capture names. Never use object IDs in
  the names or cache identity: equivalent fresh factories must share artifacts.
  Literal Const leaves remain literals rather than extra specialization args.
  """
  leaves = [
    leaf
    for annotation in annotations.values()
    if isinstance(annotation, TensorType)
    for leaf in _tensor_leaves(annotation)
  ]
  reserved = {leaf.name for leaf in (*leaves, *captures) if getattr(leaf, "name", None)}
  for index, leaf in enumerate(leaves):
    if not isinstance(leaf, Dynamic) or leaf.name is not None:
      continue
    stem = f"__dsl_dynamic_{index}"
    name, suffix = stem, 0
    while name in reserved:
      suffix += 1
      name = f"{stem}_{suffix}"
    leaf.bind_name(name)
    reserved.add(name)


def _evaluate_annotations(function: Callable[..., Any], local_scope: Mapping[str, Any]) -> dict[str, Any]:
  result = {}
  namespace = dict(function.__globals__)
  namespace.update(local_scope)
  for name, value in function.__annotations__.items():
    if name == "return":
      continue
    evaluated = eval(value, namespace, namespace) if isinstance(value, str) else value
    annotation = normalize_tensor_annotation(evaluated)
    result[name] = annotation if isinstance(annotation, TensorType) else DType(annotation)
  return result


def _resolve_source(
  function: Callable[..., Any], source: str | Path | None, source_root: str | Path | None
) -> Path | None:
  if source is None:
    return None
  path = Path(source).expanduser()
  if path.is_absolute():
    return path.resolve()
  if source_root is not None:
    return (Path(source_root).expanduser() / path).resolve()
  filename = inspect.getsourcefile(function) or function.__code__.co_filename
  if not filename or filename.startswith("<"):
    raise ValueError("relative template source requires a file-backed function or source_root")
  return (Path(filename).resolve().parent / path).resolve()


@dataclass(frozen=True)
class TemplateIR:
  """Immutable Python frontend description before output/access lowering."""

  name: str
  signature: inspect.Signature
  annotations: Mapping[str, Any]
  captures: tuple[Any, ...]
  source: Path | None
  dependencies: tuple[Path, ...]
  recipe_id: str | None
  origin: str
  body: Any = None
  translation_units: tuple[Path, ...] = ()
  inplace: tuple[tuple[str, str], ...] = ()

  def canonical(self):
    parameters = []
    for parameter in self.signature.parameters.values():
      annotation = self.annotations.get(parameter.name, parameter.annotation)
      if isinstance(annotation, TensorType):
        parameters.append(
          (
            parameter.name,
            "tensor",
            tuple(item.canonical() for item in annotation.shape),
            None if annotation.strides is None else tuple(item.canonical() for item in annotation.strides),
            _canonical_value(annotation.dtype),
            annotation.optional,
            annotation.access,
            parameter.kind.name,
          )
        )
      else:
        parameters.append((parameter.name, "scalar", _canonical_value(annotation), _canonical_value(parameter.default), parameter.kind.name))
    canonical = (
      self.name,
      tuple(parameters),
      tuple(_canonical_value(value) for value in self.captures),
      str(self.source) if self.source else None,
      tuple(map(str, self.dependencies)),
      self.recipe_id,
      self.body.identity if self.body is not None else None,
    )
    if self.translation_units:
      canonical = (*canonical, tuple(map(str, self.translation_units)))
    return (*canonical, ('inplace', self.inplace)) if self.inplace else canonical


def _canonical_value(value: Any):
  if type(value) is float:
    return ("float64", _float_bits(value))
  if hasattr(value, "canonical"):
    return value.canonical()
  if value is None or isinstance(value, (str, bytes, float, bool, int)):
    return (type(value).__name__, value)
  return (type(value).__module__, type(value).__qualname__, repr(value))


class TemplateFunction(InspectionMixin):
  """A captured kernel declaration consumed by :func:`vecops.language.compile`."""

  def __init__(self, function: Callable[..., Any], ir: TemplateIR, compiler: Any = None) -> None:
    functools.update_wrapper(self, function)
    self.function = function
    self.ir = ir
    self.compiler = compiler
    self.__signature__ = ir.signature
    self.debug = DebugInfo(name=ir.name)
    self.debug.owner = self
    try:
      self.debug._session.sources["python"] = inspect.getsource(function)
    except (OSError, TypeError):
      pass
    if ir.source is not None:
      self.debug._session.sources["kernel"] = ir.source.read_text()

  def lower(self, **kwargs):
    from ._debug.report import lower

    return lower(self, **kwargs)

  def __call__(self, *args, **kwargs):
    raise TypeError("TemplateFunction must be passed to T.compile or returned from a T.jit function")


def template(
  function: Callable[..., Any] | None = None,
  *,
  source: str | Path | None = None,
  source_root: str | Path | None = None,
  compiler: Any = None,
  recipe_id: str | None = None,
  dependencies=(),
  translation_units=(),
  inplace=(),
):
  """Capture a kernel without executing it: C++ source or source-parsed DSL.

  Source templates export referenced Const and DType values under their lexical
  names. Concrete tensor dtypes keep their own type identity.
  With explicit C++ source, translation_units are additional files compiled
  beside the adapter and linked into the same kernel artifact. Like dependencies,
  relative paths are resolved beside the main source.

  DSL authors may declare an audited ``inplace=((input_name, output_name),)``
  pair when old values are read before their first overwrite, including across
  concurrently executing tiles. This requires complete tensor arguments with
  identical layouts. It lets replay prove and apply storage reuse independently
  of the author contract. Eager calls retain their supplied output buffers.
  """
  caller = inspect.currentframe().f_back
  local_scope = dict(caller.f_locals) if caller is not None else {}

  def decorate(target: Callable[..., Any]) -> TemplateFunction:
    for name, value in local_scope.items():
      _bind_names(value, name)
    annotations = _evaluate_annotations(target, local_scope)
    signature = inspect.signature(target)
    captures: list[Any] = []
    seen: set[int] = set()
    aliases: set[tuple[int, str]] = set()

    def add(value: Any) -> None:
      if isinstance(value, IntExpr):
        for leaf in _expression_leaves(value):
          add(leaf)
        return
      if isinstance(value, tuple):
        for item in value:
          add(item)
        return
      if isinstance(value, dict):
        for item in value.values():
          add(item)
        return
      if not isinstance(value, (Const, Dynamic)):
        return
      identity = id(value)
      if identity not in seen:
        seen.add(identity)
        captures.append(value)

    def add_named(value: Any, name: str) -> None:
      _bind_names(value, name)
      add(value)
      if source is None:
        return  # DSL body capture already retains its Python name environment.
      if isinstance(value, tuple):
        for index, item in enumerate(value):
          add_named(item, f"{name}_{index}")
      elif isinstance(value, dict):
        for key, item in value.items():
          add_named(item, str(key))
      elif isinstance(value, DType):
        captures.append(_DTypeBinding(name, value))
      elif isinstance(value, Const) and value.name != name:
        identity = (id(value), name)
        if identity not in aliases:
          aliases.add(identity)
          captures.append(_CaptureAlias(name, value))

    for parameter in signature.parameters.values():
      annotation = annotations.get(parameter.name, parameter.annotation)
      if isinstance(annotation, TensorType):
        for value in _tensor_leaves(annotation):
          add(value)

    closure = inspect.getclosurevars(target)
    for name in target.__code__.co_freevars:
      if name in closure.nonlocals:
        value = closure.nonlocals[name]
        add_named(value, name)
    for name, value in closure.globals.items():
      add_named(value, name)

    _bind_annotation_symbols(annotations, captures)

    resolved = _resolve_source(target, source, source_root)
    if resolved is not None and not resolved.is_file():
      raise FileNotFoundError(f"template kernel source does not exist: {resolved}")
    dependency_paths = tuple(
      (resolved.parent / Path(item)).resolve()
      if resolved is not None and not Path(item).is_absolute()
      else Path(item).expanduser().resolve()
      for item in dependencies
    )
    if translation_units and resolved is None:
      raise ValueError("translation_units require an explicit C++ template source")
    units = tuple((resolved.parent / Path(item).expanduser()).resolve() for item in translation_units) if resolved else ()
    missing = [path for path in (*dependency_paths, *units) if not path.is_file()]
    if missing:
      raise FileNotFoundError(f"template dependency does not exist: {missing[0]}")
    origin = inspect.getsourcefile(target) or target.__code__.co_filename
    body = None
    inplace_pairs = tuple(inplace)
    if inplace_pairs and (resolved is not None or any(
      type(pair) is not tuple or len(pair) != 2 or not all(type(name) is str for name in pair)
      for pair in inplace_pairs
    )):
      raise ValueError('inplace requires named DSL tensor argument pairs')
    if len(inplace_pairs) > 1:
      raise ValueError('a template can declare one inplace tensor argument pair')
    if resolved is None:
      from ._compiler.frontend.capture import capture

      body = capture(target, local_scope)
    ir = TemplateIR(
      f"{target.__module__}.{target.__qualname__}",
      signature,
      MappingProxyType(annotations),
      tuple(captures),
      resolved,
      dependency_paths,
      recipe_id,
      origin,
      body,
      units,
      inplace_pairs,
    )
    return TemplateFunction(target, ir, compiler)

  if function is not None:
    return decorate(function)
  return decorate


__all__ = ["TemplateFunction", "TemplateIR", "template"]
