# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Reusable semantic cleanup after IR-producing transforms.

These passes report actual changes for bounded fixed-point groups. They do
not reassociate floats, merge memory reads, speculate checks, or discard lazy
read provenance still needed by a consumer. Allocation/snapshot placement is
deliberately outside this layer.
"""

from dataclasses import fields, replace

from .... import _dtype as DT
from ... import ir as I
from ...analysis.effects import ValueEffects
from ...analysis.facts import ValueFacts, type_range
from ...ir.matmul import packed_contract
from ...ir.traversal import (
  BlockSummary,
  _frozen_ir_node,
  children,
  declarations,
  node_fields,
  nodes,
  same_sequence,
)
from ...operations import Trait
from ..manager import PassResult, register_pass


class _StableBlocks:
  """Reuse local cleanup only while a block and its nested inputs are stable."""

  def __init__(self, index):
    self.index = index
    self.statements = {}
    self.assumptions = None

  def unchanged(self, body):
    entry = self.statements.get(id(body))
    if entry is None or self.index is None or not same_sequence(entry[1], body.statements):
      return False
    for statement in entry[1]:
      nested = self.index.nested_blocks(statement)
      if nested is None or not all(map(self.unchanged, nested)):
        return False
    return True

  def finish(self, body, output):
    if same_sequence(body.statements, output):
      self.statements[id(body)] = body, tuple(output)
    else:
      self.statements.pop(id(body), None)
    body.statements = output


def _stable_blocks(context, assumptions=None):
  cache = getattr(context, "iteration_cache", None)
  state = None if cache is None else cache.get("stable-blocks")
  if state is None:
    state = _StableBlocks(getattr(context, "uses", None))
    if cache is not None:
      cache["stable-blocks"] = state
  if state.assumptions != assumptions:
    state.statements.clear()
    state.assumptions = assumptions
  return state


@register_pass("simplify-ir", stage="kernel-cleanup")
def simplify_ir(ir, context):
  changed = False
  memo = {}
  uses = getattr(context, "uses", None)
  effects = ValueEffects(context.environment.operations)
  blocks = _stable_blocks(context)

  def expression(value):
    nonlocal changed
    if uses is not None and value in uses.simplified:
      return value
    if id(value) in memo:
      return memo[id(value)]
    arguments = value.args
    # Do not even visit an unexecuted scalar arm: compile-time arithmetic or
    # shape checks in that arm need not be valid on the selected path.
    if value.op == "where" and isinstance(value.type, I.ScalarType):
      condition = expression(arguments[0])
      if type(I.constant(condition)) is bool:
        result = expression(arguments[1 if I.constant(condition) else 2])
        if result.type == value.type:
          memo[id(value)] = result
          changed = True
          return result
    if value.op in {"and", "or"} and isinstance(value.type, I.ScalarType):
      left = expression(arguments[0])
      if type(I.constant(left)) is bool and I.constant(left) == (value.op == "or"):
        memo[id(value)] = left
        changed = True
        return left
    args = tuple(expression(a) for a in arguments)
    result = value if all(a is b for a, b in zip(args, arguments)) else replace(value, args=args)
    if (
      len(args) == 2
      and all(isinstance(a.type, I.ScalarType) for a in args)
      and context.environment.operations.get(value).fold is not None
    ):
      # Reuse the language's typed integer identities and constant folding.
      # Never apply x*0, floating reassociation or unchecked narrowing here.
      try:
        candidate = I.binary(value.op, *args)
      except (ArithmeticError, ValueError, OverflowError):
        candidate = result
      if value.op == "broadcast_dim" and candidate.op == "literal":
        # A shape check has an explicit integer result type even if its
        # dimensions originated as weak literals. Preserve that provenance;
        # never use this rule to narrow a fold or to alter floating promotion.
        limits = type_range(result.type.dtype) if isinstance(result.type, I.ScalarType) else None
        if (
          limits is not None
          and result.type.dtype != DT.bool_
          and candidate.type.dtype == result.type.dtype
          and type(candidate.data) is int
          and limits.lower <= candidate.data <= limits.upper
        ):
          candidate = I.Expr(result.type, "literal", data=candidate.data)
        else:
          candidate = result
      if candidate.type == result.type and (candidate.op != result.op or candidate.op == "literal"):
        # Constructor identities can equate two structurally matching reads.
        # Captures have value/version identity: dropping a distinct read or
        # check is legal only with its own effect proof, even for min(x,x).
        selected_argument = any(candidate is argument for argument in args)
        if not (selected_argument or candidate.op == "literal") or all(
          argument is candidate or effects.discardable(argument) for argument in args
        ):
          result = candidate
    if result.op == "identity" and len(result.args) == 1 and result.args[0].type == result.type:
      result = result.args[0]
    if result is value and uses is not None and uses.immutable(value):
      uses.simplified.add(value)
    changed |= result is not value
    memo[id(value)] = result
    return result

  def visit(value):
    if isinstance(value, I.Expr):
      return expression(value)
    if isinstance(value, I.Block):
      block(value)
      return value
    if isinstance(value, tuple):
      result = tuple(visit(item) for item in value)
      return value if all(a is b for a, b in zip(value, result)) else result
    if isinstance(value, I.Node):
      updates = {name: visit(getattr(value, name)) for name in node_fields(type(value))}
      return value if all(item is getattr(value, key) for key, item in updates.items()) else replace(value, **updates)
    return value

  def block(body):
    nonlocal changed
    if blocks.unchanged(body):
      return
    output = []
    for statement in body.statements:
      if isinstance(statement, I.If):
        condition = expression(statement.condition)
        if type(I.constant(condition)) is bool:
          selected = statement.body if I.constant(condition) else statement.otherwise
          block(selected)
          output.extend(selected.statements)
          changed = True
          continue
      statement = visit(statement)
      if isinstance(statement, I.Assert) and I.constant(statement.condition) is True:
        changed = True
        continue
      output.append(statement)
    blocks.finish(body, output)

  block(ir.body)
  block = visit = expression = None  # noqa: F811 -- release recursive closures and their IR
  return PassResult(ir, changed=changed)


@register_pass("dead-store-elimination", stage="kernel-cleanup", after="simplify-ir", before="dead-code-elimination")
def dead_store_elimination(ir, context):
  """Eliminate overwritten private initialization without crossing effects.

  Only adjacent, complete, identical unmasked destinations qualify. The first
  value and address metadata must be harmless; the replacement cannot observe
  that private storage. Public/possibly aliased stores, historical captures,
  fences, partial writes and state owners keep their original order.
  """
  catalog = context.environment.operations
  facts = ValueFacts.from_kernel(ir)
  effects = ValueEffects(catalog, facts)
  private = frozenset(value.view.storage for value in declarations(ir.body, context)
                      if isinstance(value, I.Allocate) and value.view.owned)
  blocks = _stable_blocks(context, (private, facts.bindings))
  changed = False

  def overwritten(previous, current):
    if not isinstance(previous, I.Store) or not isinstance(current, I.Store):
      return False
    a, b = previous.destination, current.destination
    if previous.mask is not None or current.mask is not None or a.storage not in private or a.storage != b.storage:
      return False
    if a.dtype != b.dtype or len(a.shape) != len(b.shape):
      return False
    if not all(I.same_expr(x, y) for x, y in zip((*a.shape, *a.strides, a.offset), (*b.shape, *b.strides, b.offset))):
      return False
    if not effects.discardable(previous.value) or not all(
      effects.speculatable(value) for value in (*a.shape, *a.strides, a.offset)
    ):
      return False
    for value in nodes(current.value):
      if isinstance(value, I.View) and value.storage == a.storage:
        return False
      if isinstance(value, I.Expr):
        effect = catalog.get(value).effects
        if effect != "none" and not (effect == "read" and value.op == "load" and isinstance(value.data, I.View)):
          return False
    return True

  def visit(body):
    nonlocal changed
    if blocks.unchanged(body):
      return
    output = []
    for statement in body.statements:
      for child in children(statement):
        visit(child)
      if output and overwritten(output[-1], statement):
        output.pop()
        changed = True
      output.append(statement)
    blocks.finish(body, output)

  visit(ir.body)
  visit = None
  return PassResult(ir, changed=changed)


def _unused_state_checks(statement, effects):
  value = statement.value
  if not all(I.same_expr(a, b) for a, b in zip(statement.state.type.shape, value.type.shape)):
    # The backend checks shape equality for values with different metadata.
    return None
  if effects.discardable(value):
    return ()

  # A private packed read has a validation effect and a separate decode.
  # Retain the former at the original statement, even if the data is dead.
  while value.op == "identity" or (value.op == "value_transform" and value.data[0] == "slice"):
    owned = effects.owned_expressions(value)
    if owned is None or not all(effects.discardable(v) for v in (*owned, *value.args[1:])):
      return None
    value = value.args[0]
  if value.op != "packed_load" or not isinstance(value.data, I.PackedView):
    return None
  packed = value.data
  if not packed.view.owned or packed.origins or len(value.args) != 1:
    return None
  backing = value.args[0]
  if backing.op != "load" or backing.args or backing.data != packed.view:
    return None
  owned = effects.owned_expressions(value)
  if owned is None or not all(effects.discardable(v) for v in owned):
    return None
  return (packed_contract(packed)[1],)


def _local_liveness(body, entries):
  """Cache local reads, never transitive results across mutable control edges."""
  key = id(body)
  entry = entries.get(key)
  if entry is not None and entry.matches():
    return entry.result
  live_nodes, referenced_names, storage_uses = set(), set(), set()
  used_states = set()

  nested, updates, lists = [], [], {}
  stable = type(body.statements) is list
  statements = tuple(body.statements)
  for node in nodes(statements, skip=(I.BindTile, I.Allocate), stop=(I.Block,), _lists=lists):
    kind = type(node)
    if isinstance(node, I.Block):
      nested.append(node)
      continue
    if kind not in (I.Expr, I.ScalarType) and not _frozen_ir_node(kind):
      stable = False
    if isinstance(node, I.Expr):
      live_nodes.add(id(node))
      if node.op in {"local", "frozen", "symbol"} and isinstance(node.data, str):
        referenced_names.add(node.data)
      elif node.op == "state_ref":
        used_states.add(node.data.name)
    elif isinstance(node, I.View):
      storage_uses.add(node.storage)
    elif isinstance(node, I.UpdateState):
      used_states.add(node.state.name)
    elif isinstance(node, I.Assign) and not node.declare:
      updates.append(node)
  result = nested, live_nodes, referenced_names, storage_uses, used_states, updates
  return BlockSummary.record(entries, body, tuple(lists.values()), stable, result)


@register_pass("dead-code-elimination", stage="kernel-cleanup")
def dead_code_elimination(ir, context):
  effects = ValueEffects(context.environment.operations)
  index = getattr(context, "uses", None)
  entries = index.live if index is not None else {}
  pending, seen = [ir.body], set()
  live_nodes, referenced_names, storage_uses, used_states = set(), set(), set(), set()
  while pending:
    body = pending.pop()
    if id(body) in seen:
      continue
    seen.add(id(body))
    nested, live, names, storage, states, updates = _local_liveness(body, entries)
    # Recompute effect-dependent roots against the current operation catalog.
    referenced_names.update(node.target for node in updates if not effects.discardable(node.value))
    # Always retain the edge, even for an empty arm. Check emptiness on
    # each traversal so a subsequent insertion becomes visible immediately.
    for child in nested:
      if type(child.statements) is not list or child.statements:
        pending.append(child)
    live_nodes.update(live)
    referenced_names.update(names)
    storage_uses.update(storage)
    used_states.update(states)
  capture_memo = {}

  def live_capture(value):
    if isinstance(value, tuple):
      return any(live_capture(item) for item in value)
    if not isinstance(value, I.Node):
      return False
    if id(value) not in capture_memo:
      own = (
        isinstance(value, I.Expr)
        and id(value) in live_nodes
        and context.environment.operations.has(value, Trait.MEMORY_READ | Trait.STATE_REFERENCE)
      )
      capture_memo[id(value)] = own or any(live_capture(getattr(value, field.name)) for field in fields(value))
    return capture_memo[id(value)]

  changed = False

  def visit(body):
    nonlocal changed
    output = []
    for statement in body.statements:
      remove = False
      if isinstance(statement, I.Assign):
        # Drop dead pure updates together with their declaration. Keeping an
        # unused assignment after removing its declaration emits invalid C++.
        remove = statement.target not in referenced_names and effects.discardable(statement.value)
      elif isinstance(statement, I.BindTile):
        remove = id(statement.value) not in live_nodes and not live_capture(statement.value)
      elif isinstance(statement, I.DeclareState):
        name = statement.state.name
        if name not in used_states and name not in storage_uses:
          checks = _unused_state_checks(statement, effects)
          if checks is not None:
            output.extend(checks)
            remove = True
      elif isinstance(statement, I.Allocate):
        # Allocate is a lazy storage declaration; its metadata is only
        # evaluated at a real use. Workspace sites have distinct authority
        # and are deliberately not handled by this rule.
        remove = statement.view.storage not in storage_uses
      if remove:
        changed = True
        continue
      for child in children(statement):
        visit(child)
      output.append(statement)
    body.statements = output

  visit(ir.body)
  visit = live_capture = None  # noqa: F811 -- release recursive closures and their IR
  return PassResult(ir, changed=changed)
