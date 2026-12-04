# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Shared expression DAG and structured-control traversal."""

from dataclasses import fields, is_dataclass, replace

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


def nodes(value, seen=None, *, skip=(), stop=()):
  """Walk each owned IR node once, including data and shape metadata.

  Expression/shape graphs share nodes heavily; recursive tree expansion would
  make capability detection exponential for nested helper/reduction DAGs.
  ``skip`` omits matching nodes and their descendants. ``stop`` yields the
  matching node without descending into its owned metadata or arguments;
  use it when a memoized semantic query already covers those dependencies.
  """
  if seen is None:
    seen = set()
  if isinstance(value, skip):
    return
  if isinstance(value, (tuple, list)):
    for item in value:
      yield from nodes(item, seen, skip=skip, stop=stop)
  elif isinstance(value, I.Node) and id(value) not in seen:
    seen.add(id(value))
    yield value
    if isinstance(value, stop):
      return
    for field in fields(value):
      yield from nodes(getattr(value, field.name), seen, skip=skip, stop=stop)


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
      changed = {f.name: visit(getattr(value, f.name)) for f in fields(value)}
      result = value if all(item is getattr(value, name) for name, item in changed.items()) else replace(value, **changed)
      if rewrite_owned is not None:
        result = memo[id(value)] = rewrite_owned(result)
      return result
    return value

  visit(ir.body)
  return ir
