# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Immutable source/helper capture and semantic cache identity."""

from __future__ import annotations

import ast
import hashlib
import inspect
import textwrap
import tokenize
from dataclasses import dataclass
from functools import lru_cache
from types import MappingProxyType, ModuleType

from ... import _dtype as DT
from ... import fp
from ..._debug.options import PrintTarget
from ...dsl import DSLFunction, ExecutionLayout, Intrinsic, Reducer, Vector
from ...expr import Const, Dynamic, IntExpr, _float_bits
from .. import ir as I
from .diagnostics import DSLError

VERSION = "vecops-dsl-11"
DSL_MODULES = {
  "vecops",
  "vecops.language",
  "vecops.language.dsl",
  "vecops.language.aes",
  "vecops.language.sme",
  "vecops.language.sve",
  "vecops.language.amx",
  "vecops.language.library",
  "vecops.language.random",
  "vecops.language.debug",
  "vecops.language.fp",
}


def symbol(value):
  if isinstance(value, Const):
    return I.literal(value.value)
  if isinstance(value, Dynamic):
    if value.name is None:
      raise DSLError("unbound dynamic value: expose its symbol in a template tensor annotation")
    return I.Expr(I.ScalarType(DT.int64), "symbol", data=value.name)
  if isinstance(value, IntExpr):
    return I.binary(value.op, symbol(value.left), symbol(value.right))
  if isinstance(value, (bool, int, float)):
    return I.literal(value)
  return value


@dataclass(frozen=True)
class Body:
  tree: ast.FunctionDef
  environment: object
  identity: str
  filename: str
  first_line: int
  inline: bool = True


@dataclass(frozen=True)
class SelfCall:
  """A frozen lexical self-reference, never a live host-function lookup."""

  name: str


@dataclass(frozen=True)
class CapturedReducer:
  body: Body
  identity: object
  associative: bool


def capture(function, local_scope=None, *, inline=True):
  """Snapshot one lexical helper graph, sharing repeated frozen dependencies."""
  return _capture(function, local_scope, inline, set(), {})


class CaptureGraph:
  """Share frozen helper bodies across expansions in one compiler pass.

  A graph captures the functions' lexical environments on first use. It is
  owned by the caller's pass and can bind the same immutable bodies to
  different operands, overrides and names on each expansion.
  """

  def __init__(self):
    self._bodies = {}

  def capture(self, function, *, inline=True):
    return _capture(function, None, inline, set(), self._bodies)


def _capture(function, local_scope, inline, active, bodies):
  if function in active:
    raise DSLError("recursive DSL helper dependency")
  key = function, inline
  if key in bodies:
    return bodies[key]
  active.add(function)
  try:
    body = _capture_body(function, local_scope, inline,
                         lambda helper, inline=True: _capture(helper, None, inline, active, bodies))
  finally:
    active.remove(function)
  bodies[key] = body
  return body


def _tuple_capture_identity(value):
  if isinstance(value, tuple):
    return ("tuple", tuple(_tuple_capture_identity(item) for item in value))
  if type(value) is float:
    return ("float64", _float_bits(value))
  return repr(value)


@dataclass(frozen=True)
class _Syntax:
  tree: ast.FunctionDef
  references: frozenset
  defaults: frozenset
  attributes: tuple
  semantic_source: str


@lru_cache(maxsize=256)
def _syntax(lines):
  tree = ast.parse(textwrap.dedent("".join(lines)))
  target = next((node for node in tree.body if isinstance(node, ast.FunctionDef)), None)
  if target is None:
    raise DSLError("DSL definition must be a regular Python function")
  # Python's closure/name inventory avoids capturing unrelated factory locals.
  references = {
    node.id
    for statement in target.body
    for node in ast.walk(statement)
    if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
  }
  default_names = {
    node.id
    for value in (*target.args.defaults, *target.args.kw_defaults)
    if value is not None
    for node in ast.walk(value)
    if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
  }
  paths = []
  # Exclude decorators and source locations from semantic identity.
  target.decorator_list = []
  for node in ast.walk(target):
    if not isinstance(node, ast.Attribute):
      continue
    attributes = []
    root = node
    while isinstance(root, ast.Attribute):
      attributes.append(root.attr)
      root = root.value
    if not isinstance(root, ast.Name):
      continue
    paths.append((root.id, tuple(attributes)))
  return _Syntax(target, frozenset(references), frozenset(default_names), tuple(paths),
                 ast.dump(target, include_attributes=False))


@lru_cache(maxsize=128)
def _recipe_syntax(source, first_line):
  # Key the immutable grammar by actual text. Never retain an environment,
  # inferred parameter value, filename stamp or mutable dependency graph.
  return _syntax(tuple(inspect.getblock(source.splitlines(keepends=True)[first_line - 1:])))


def _capture_body(function, local_scope, inline, capture_dependency):
  try:
    if function.__module__ and function.__module__.startswith("vecops.language._library."):
      first_line = function.__code__.co_firstlineno
      with tokenize.open(function.__code__.co_filename) as stream:
        syntax = _recipe_syntax(stream.read(), first_line)
    else:
      lines, first_line = inspect.getsourcelines(function)
      syntax = _syntax(tuple(lines))
  except (OSError, TypeError) as error:
    raise DSLError("DSL kernels require inspectable Python source") from error
  target, references, default_names = syntax.tree, syntax.references, syntax.defaults
  closure = inspect.getclosurevars(function)
  namespace = dict(function.__globals__)
  namespace.update(local_scope or {})
  namespace.update(closure.nonlocals)
  environment = {}
  fingerprints = []
  used_names = (set(function.__code__.co_freevars) | set(function.__code__.co_names)) & references
  for name in sorted(used_names | default_names):
    if name not in namespace:
      continue
    value = namespace[name]
    if isinstance(value, Reducer):
      body = capture_dependency(value.function)
      key = (body.identity, value.identity, value.associative)
      value = CapturedReducer(body, value.identity, value.associative)
    elif isinstance(value, DSLFunction):
      if value.function is function:
        value = SelfCall(value.__qualname__)
        key = ("self", value.name)
      else:
        value = capture_dependency(value.function, inline=value.inline)
        key = value.identity
    elif isinstance(value, type) and value in (Vector, ExecutionLayout, DT.DType, fp.Interval, fp.Dyadic, fp.OrNaN):
      key = value.__name__
    elif isinstance(value, (Const, Dynamic, IntExpr)):
      value = symbol(value)
      key = repr(value)
    elif isinstance(value, DT.DType):
      key = value.canonical()
    elif isinstance(value, ModuleType):
      if value.__name__ not in DSL_MODULES:
        raise DSLError(f"unsupported captured module {value.__name__}")
      key = value.__name__
    elif value is __import__("builtins").print:
      value = Intrinsic("print")
      key = "builtin.print"
    elif type(value) is float:
      key = ("float64", _float_bits(value))
    elif isinstance(value, (str, bool, int, float, type(None), Intrinsic, Vector, ExecutionLayout, PrintTarget,
                            fp.Interval, fp.Dyadic, fp.OrNaN, fp.Special)):
      key = repr(value)
    elif isinstance(value, tuple):

      def freeze_tuple(item, capture_name=name):
        if isinstance(item, tuple):
          return tuple(freeze_tuple(v) for v in item)
        if isinstance(item, (Const, Dynamic, IntExpr)):
          return symbol(item)
        if isinstance(item, DT.DType):
          return item
        if isinstance(item, (str, bool, int, float, type(None), Vector, Intrinsic,
                             fp.Interval, fp.Dyadic, fp.OrNaN, fp.Special)):
          return item
        try:
          return DT.DType(item)
        except (TypeError, ValueError) as error:
          raise DSLError(f"capture {capture_name!r} must be immutable kernel data") from error

      value = freeze_tuple(value)
      key = _tuple_capture_identity(value)
    else:
      try:
        value = DT.DType(value)
        key = value.canonical()
      except (TypeError, ValueError) as error:
        raise DSLError(f"unsupported mutable/host capture {name!r}: {type(value).__name__}") from error
    environment[name] = value
    fingerprints.append((name, key))
  for root_name, attributes in syntax.attributes:
    value = environment.get(root_name)
    for attribute in reversed(attributes):
      if not isinstance(value, ModuleType) or value.__name__ not in DSL_MODULES:
        value = None
        break
      value = getattr(value, attribute, None)
    if isinstance(value, DSLFunction):
      if value.function is function:
        value = SelfCall(value.__qualname__)
        key = ("self", value.name)
      else:
        value = capture_dependency(value.function, inline=value.inline)
        key = value.identity
    elif isinstance(value, Intrinsic):
      key = value.name
    elif isinstance(value, DT.DType):
      key = value.canonical()
    else:
      continue
    name = ".".join((root_name, *reversed(attributes)))
    environment[name] = value
    fingerprints.append((name, key))
  identity = hashlib.sha256(
    (VERSION + ("" if inline else ":private-call") + syntax.semantic_source + repr(fingerprints)).encode()
  ).hexdigest()
  return Body(
    target, MappingProxyType(environment), identity, inspect.getsourcefile(function) or "<kernel>", first_line, inline
  )
