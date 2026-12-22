# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Kernel passes: canonicalize."""

from ... import ir as I
from ...analysis.keys import ExpressionKeys
from ...ir.traversal import declarations, rewrite_expressions
from ...operations import Trait, current
from ..manager import PassResult, register_pass


@register_pass("canonicalize-memory")
def canonicalize_memory(ir, context):
  uses = getattr(context, "uses", None)
  if uses is not None and uses.refresh(ir.body) and "cast" not in uses.operations:
    return PassResult(ir, changed=False)
  changed = False
  # A captured read is a value, not permission to re-read its storage after an
  # intervening write. Keep its argument edge so dependency/alias analysis and
  # historical snapshots continue to identify that exact lexical capture.
  # CPU cast(load) emission still fuses it to load_convert after resolving the
  # original read's snapshot; an unrelated later load retains its own identity.
  pending = [statement.value for statement in declarations(ir.body, context) if isinstance(statement, I.BindTile)]
  captured, seen = set(), set()
  catalog = context.environment.operations if context is not None else current()
  # Many successive bindings can share the same producer DAG. Visit their
  # union once, rather than expanding that DAG once per capture statement.
  while pending:
    value = pending.pop()
    if id(value) in seen:
      continue
    seen.add(id(value))
    if catalog.has(value, Trait.MEMORY_READ):
      captured.add(id(value))
    pending.extend(value.args)

  def canonicalize(expression, original):
    nonlocal changed
    if expression.op == "cast" and expression.args[0].op == "load":
      source = expression.args[0]
      if id(original.args[0]) not in captured and source.type.dtype == source.data.dtype:
        changed = True
        return I.Expr(expression.type, "load", source.args, source.data)
    return expression

  return PassResult(rewrite_expressions(ir, canonicalize, with_original=True, context=context, operation="cast"), changed=changed)


@register_pass("expression-cse", after=("canonicalize-memory",))
def expression_cse(ir, context):
  table = {}
  changed = False
  definitions, mutable = {}, set()
  for node in declarations(ir.body, context):
    if isinstance(node, I.Assign):
      definitions[node.target] = definitions.get(node.target, 0) + 1
      if not node.declare:
        mutable.add(node.target)
    elif isinstance(node, I.For):
      mutable.add(node.target)
  mutable.update(name for name, count in definitions.items() if count > 1)

  uses = getattr(context, "uses", None)
  # Structural keys for closed expressions may span cleanup groups.
  # Give all rounds a common shape-number namespace, but select the first
  # representative again in lexical order after every edit.
  if uses is not None and (len(uses.shape_numbers) >= 65536 or len(uses.expression_keys) >= 65536):
    uses.shape_numbers.clear()
    uses.expression_keys.clear()
  keys = ExpressionKeys(shape_numbers=uses.shape_numbers if uses is not None else None)
  stateful = uses.state_queries(mutable) if uses is not None else {}
  transient = {}

  def has_state(expression):
    if expression in stateful:
      return stateful[expression]
    if expression in transient:
      return transient[expression]
    memo = stateful if uses is None or uses.immutable(expression) else transient
    memo[expression] = (
      context.environment.operations.has(expression, Trait.STATE_REFERENCE)
      or expression.op == "local"
      and expression.data in mutable
      or any(has_state(argument) for argument in expression.args)
    )
    return memo[expression]

  def intern(expression):
    nonlocal changed
    if not context.environment.operations.has(expression, Trait.CSE):
      return expression
    if has_state(expression):
      return expression
    key = uses.expression_keys.get(expression) if uses is not None else None
    if key is None:
      key = keys.expression(expression)
      if uses is not None and id(expression) in uses.closed:
        uses.expression_keys[expression] = key
    result = table.setdefault(key, expression)
    changed |= result is not expression
    return result

  result = rewrite_expressions(ir, intern, context=context)
  has_state = None  # noqa: F811 -- release recursive closures and their IR
  return PassResult(result, changed=changed)
