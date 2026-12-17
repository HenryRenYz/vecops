# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Shared expression DAG and structured-control traversal."""

from dataclasses import fields, is_dataclass, replace
from functools import cache
from operator import attrgetter

from . import kernel as I


def walk(expression):
  yield expression
  for argument in expression.args:
    yield from walk(argument)


def walk_unique(expression):
  """Preorder traversal of argument edges, visiting each expression once.

  Use for membership/trait checks, not use counts: ``walk`` deliberately
  preserves repeated incoming edges. Shape/data nodes are not argument edges;
  ``nodes`` includes those when an ownership traversal is required.
  """
  pending, seen = [expression], set()
  while pending:
    value = pending.pop()
    if id(value) in seen:
      continue
    seen.add(id(value))
    yield value
    pending.extend(reversed(value.args))


@cache
def node_fields(kind):
  return tuple(field.name for field in fields(kind))


@cache
def _node_values(kind):
  names = node_fields(kind)
  if len(names) > 1:
    return attrgetter(*names)
  if names:
    name, = names
    return lambda node: (getattr(node, name),)
  return lambda node: ()


def owned_values(node):
  """Dataclass children in declaration order, without per-node reflection."""
  return _node_values(type(node))(node)


def nodes(value, seen=None, *, skip=(), stop=()):
  """Preorder walk of owned IR, including shapes and metadata.

  Shared nodes are visited once. Skip prunes a node and its children. Stop
  yields the node and leaves its dependencies to a caller's semantic query.
  """
  seen = set() if seen is None else seen
  pending = [value]
  while pending:
    value = pending.pop()
    if skip and isinstance(value, skip):
      continue
    if isinstance(value, (tuple, list)):
      pending.extend(reversed(value))
    elif isinstance(value, I.Node):
      key = id(value)
      if key in seen:
        continue
      seen.add(key)
      yield value
      if not stop or not isinstance(value, stop):
        pending.extend(reversed(owned_values(value)))


def children(statement):
  from .pipeline import PipelineFor

  if isinstance(statement, PipelineFor):
    yield statement.loop.body
  if isinstance(statement, I.UnrolledFor):
    yield statement.copies
    yield statement.loop.body
  for name in ("body", "otherwise"):
    child = getattr(statement, name, None)
    if isinstance(child, I.Block):
      yield child


def values(block):
  for statement in block.statements:
    from .printing import FormattedText, Print

    if isinstance(statement, Print):

      def arguments(items):
        for item in items:
          if isinstance(item, I.Expr):
            yield item
          elif isinstance(item, FormattedText):
            yield from arguments(item.arguments)
          elif isinstance(item, tuple):
            yield from arguments(item)

      yield from arguments(statement.arguments)
      yield statement.flush
    if isinstance(statement, I.ReductionGroup):
      yield from values(I.Block([*statement.assignments, *statement.stores]))
    if isinstance(statement, I.ElementwiseGroup):
      yield from values(I.Block(list(statement.stores)))
    for name in ("value", "condition", "mask"):
      value = getattr(statement, name, None)
      if isinstance(value, I.Expr):
        yield value
    if isinstance(statement, I.IndexedStore):
      yield from statement.indices
    for child in children(statement):
      yield from values(child)


def map_expression_arguments(value, visit):
  """Rewrite argument edges while retaining the identity of an unchanged read."""
  args = tuple(visit(argument) for argument in value.args)
  # Structural equality would discard replacements between equal-valued DAG
  # nodes, such as a CSE substitution or a different lexical memory capture.
  return value if all(a is b for a, b in zip(args, value.args)) else replace(value, args=args)


def rewrite_expressions(ir, rewrite, *, with_original=False, rewrite_owned=None):
  """Rewrite the shared DAG, optionally exposing its pre-rewrite identity.

  ``with_original`` calls ``rewrite(changed, original)``. Identity-sensitive
  passes can then distinguish lexical captures even when rewriting an argument
  has already cloned the current expression. The default callback contract is
  unchanged; all references to one original still share the memoized result.
  An owned-node rewrite also visits expression-owned descriptors, including
  storage shape, layout and backing provenance.
  """
  memo = {}

  def visit(value):
    if isinstance(value, I.Expr):
      if id(value) not in memo:
        changed = map_expression_arguments(value, visit)
        if rewrite_owned is not None:
          data = visit(changed.data)
          if data is not changed.data:
            changed = replace(changed, data=data)
        memo[id(value)] = rewrite(changed, value) if with_original else rewrite(changed)
      return memo[id(value)]
    if isinstance(value, tuple):
      changed = tuple(visit(v) for v in value)
      return value if all(a is b for a, b in zip(value, changed)) else changed
    if isinstance(value, I.Block):
      if rewrite_owned is not None and id(value) in memo:
        return memo[id(value)]
      if rewrite_owned is not None:
        memo[id(value)] = value
      value.statements = [visit(s) for s in value.statements]
      return value
    if is_dataclass(value) and isinstance(value, I.Node):
      if rewrite_owned is not None and id(value) in memo:
        return memo[id(value)]
      changed = {name: visit(getattr(value, name)) for name in node_fields(type(value))}
      result = value if all(item is getattr(value, name) for name, item in changed.items()) else replace(value, **changed)
      if rewrite_owned is not None:
        result = memo[id(value)] = rewrite_owned(result)
      return result
    return value

  visit(ir.body)
  return ir
