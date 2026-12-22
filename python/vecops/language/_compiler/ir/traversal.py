# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Shared expression DAG and structured-control traversal."""

from dataclasses import dataclass, fields, is_dataclass, replace
from functools import cache
from operator import attrgetter

from . import kernel as I
from .collective import TeamReduce
from .pipeline import PipelineFor
from .printing import FormattedText, Print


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


STRUCTURE_EVENTS = (I.Assign, I.For, I.BindTile, I.Allocate, TeamReduce, I.Grid)


def nodes(value, seen=None, *, skip=(), stop=(), _lists=None, _structure=False, _closed=None):
  """Preorder walk of owned IR, including shapes and metadata.

  Shared nodes are visited once. Skip prunes a node and its children. Stop
  yields the node and leaves its dependencies to a caller's semantic query.
  An index may also collect mutable container owners during this same walk.
  """
  seen = set() if seen is None else seen
  pending = [value]
  expr, scalar, node, block = I.Expr, I.ScalarType, I.Node, I.Block
  while pending:
    value = pending.pop()
    kind = type(value)
    if skip and isinstance(value, skip):
      continue
    if kind is not expr and kind is not scalar:
      if kind is str or kind is int or value is None or kind is bool:
        continue
      if kind is tuple:
        pending.extend(reversed(value))
        continue
      if kind is list or issubclass(kind, (tuple, list)):
        if _lists is not None:
          if id(value) in _lists:
            continue
          _lists[id(value)] = value, tuple(value)
        pending.extend(reversed(value))
        continue
      if not issubclass(kind, node):
        continue
    key = id(value)
    if key in seen:
      continue
    if _structure and _closed is not None and key in _closed:
      continue
    seen.add(key)
    if not _structure or (kind is not expr and kind is not scalar):
      yield value
    if kind is scalar or (_structure and kind is block) or (stop and isinstance(value, stop)):
      continue
    if kind is expr:
      # Expression field order is type, op (string), args, data. Preserve
      # container visibility for mutable or extension argument sequences.
      if value.data is not None and type(value.data) not in (str, int, float, bool):
        pending.append(value.data)
      if type(value.args) is not tuple or skip and isinstance(value.args, skip):
        pending.append(value.args)
      elif value.args:
        pending.extend(reversed(value.args))
      pending.append(value.type)
    elif kind is block and not skip and type(value.statements) is list:
      # Its owner tracks the current sequence. If another edge aliases
      # this list it will independently record that container, too.
      pending.extend(reversed(value.statements))
    else:
      pending.extend(reversed(owned_values(value)))


def same_sequence(owner, items):
  """Compare against strong ordered references, including equal replacements."""
  return len(owner) == len(items) and all(x is y for x, y in zip(owner, items))


@dataclass(frozen=True)
class StructureIndex:
  declarations: tuple
  writes: tuple
  private_store_pairs: bool


def declarations(body, context=None):
  return structure_index(body, context).declarations


def _private_store_pair(statements):
  """Necessary adjacency for forwarding, independent of expression effects."""
  pending = False
  for statement in statements:
    if type(statement) is I.BindTile:
      continue
    if type(statement) is I.Store:
      if pending:
        return True
      pending = statement.destination.owned
    else:
      pending = False
  return False


@cache
def _frozen_ir_node(kind):
  params = getattr(kind, "__dataclass_params__", None)
  return kind.__module__.startswith(__package__ + ".") and params is not None and params.frozen


@dataclass(frozen=True, slots=True)
class BlockSummary:
  """Local analysis only. Children are edges, never cached transitive answers."""
  block: I.Block
  statements: tuple
  lists: tuple
  result: object

  @classmethod
  def record(cls, entries, block, lists, stable, result):
    # List aliases are independent witnesses, even if one is also the
    # statement list of another (possibly no longer reachable) block.
    key = id(block)
    if (stable and type(block) is I.Block and type(block.statements) is list
        and all(type(seq) is list for seq, _ in lists) and len(entries) < 8192):
      entries[key] = cls(block, tuple(block.statements), lists, result)
    else:
      entries.pop(key, None)
    return result

  def matches(self):
    current = self.block.statements
    return (type(current) is list and same_sequence(current, self.statements)
            and all(same_sequence(seq, old) for seq, old in self.lists))


def _local_structure(block, entries, closed):
  """Index just the immutable shell between mutable block boundaries.

  Never flatten child summaries into a parent. A child can be changed in
  place while its siblings and all enclosing statements retain identity.
  """
  statements = block.statements
  cached = entries.get(id(block))
  if cached is not None and cached.matches():
    return cached.result
  events, lists = [], {}
  stable = type(statements) is list
  for item in nodes(tuple(statements), _lists=lists, _structure=True, _closed=closed):
    kind = type(item)
    if kind is I.Block:
      events.append(item)
    else:
      if isinstance(item, STRUCTURE_EVENTS):
        events.append(item)
      if not _frozen_ir_node(kind):
        stable = False
  # A list may be reachable as both a block's statements and an
  # independently owned edge. Retain both witnesses even for empty lists.
  stable &= all(type(seq) is list for seq, _ in lists.values())
  result = tuple(events), _private_store_pair(statements), stable, tuple(lists.values())
  return BlockSummary.record(entries, block, result[3], stable, result)


def structure_index(body, context=None):
  """Replay local summaries in lexical order, counting shared sites once."""
  cache = getattr(context, "regions", None)
  if cache is None:
    cache = getattr(context, "analyses", None)
  if cache is None:
    cache = {}
  entries = cache.setdefault(_local_structure, {})
  closed = getattr(getattr(context, "uses", None), "closed", None)
  previous = cache.get(structure_index)
  if previous and previous[0] is body and all(
    type(block.statements) is list and same_sequence(block.statements, items) for block, items in previous[1]
  ) and all(same_sequence(seq, items) for seq, items in previous[3]):
    return previous[2]
  cache.pop(structure_index, None)
  sites, writes, witnesses, lists = [], [], [], []
  pending, seen = [body], set()
  pairs, stable = False, True
  while pending:
    node = pending.pop()
    if id(node) in seen:
      continue
    seen.add(id(node))
    if type(node) is I.Block:
      events, adjacent, valid, external = _local_structure(node, entries, closed)
      stable &= valid
      if valid:
        lists.extend(external)
        witnesses.append((node, tuple(node.statements)))
      pairs |= adjacent
      pending.extend(reversed(events))
    else:
      if isinstance(node, (I.Assign, I.For, I.BindTile, I.Allocate)):
        sites.append(node)
      if isinstance(node, (I.Assign, I.For, TeamReduce)):
        writes.append(node.target)
      elif isinstance(node, I.Grid):
        writes.extend(node.targets)
  index = StructureIndex(tuple(sites), tuple(writes), pairs)
  if stable:
    cache[structure_index] = body, witnesses, index, lists
  return index


def children(statement):
  if type(statement) in (I.Assign, I.BindTile, I.Store, I.Allocate, I.Assert, I.ArchitectureCall):
    return
  if isinstance(statement, PipelineFor):
    yield statement.loop.body
  if isinstance(statement, I.UnrolledFor):
    yield statement.copies
    yield statement.loop.body
  for name in ("body", "otherwise"):
    child = getattr(statement, name, None)
    if isinstance(child, I.Block):
      yield child


@dataclass(frozen=True)
class LexicalBlocks:
  """Control edges, distinct from ownership through expression metadata.

  Keep a strong reference to every owner. A second edge (even the other
  arm of the same If) makes the entire subtree multiply occurring.
  """
  blocks: dict
  parents: dict
  shared: frozenset

  def matches(self, root):
    return id(root) in self.blocks and self.blocks[id(root)][0] is root and all(
      same_sequence(block.statements, statements) for block, statements in self.blocks.values()
    )


def lexical_blocks(root, context=None):
  cache = getattr(context, "regions", None)
  if cache is not None:
    previous = cache.get(lexical_blocks)
    if previous is not None and previous[0] is root and previous[1].matches(root):
      return previous[1]
  blocks, parents, shared = {}, {}, set()
  pending = [(root, None)]
  stable = True
  while pending:
    block, edge = pending.pop()
    key = id(block)
    if key in blocks:
      shared.add(key)
      # Both arms of one If share the incoming environment, but neither
      # branch condition. Distinct owner sites share no lexical parent.
      if parents[key] is not None and (edge is None or parents[key][:2] != edge[:2]):
        parents[key] = None
      continue
    statements = tuple(block.statements)
    blocks[key] = block, statements
    parents[key] = edge
    for index, statement in enumerate(statements):
      if not _frozen_ir_node(type(statement)):
        stable = False
      pending.extend((child, (key, index, statement)) for child in children(statement))
  # Parents precede descendants on the first-visit tree. A cross edge
  # has already marked its target, so no path enumeration is necessary.
  if shared:
    for key, edge in parents.items():
      if edge is not None and edge[0] in shared:
        shared.add(key)
  result = LexicalBlocks(blocks, parents, frozenset(shared))
  if cache is not None and stable:
    cache[lexical_blocks] = root, result
  return result


def values(block):
  for statement in block.statements:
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
  if not value.args:
    return value
  if len(value.args) == 2:
    left, right = value.args
    a, b = visit(left), visit(right)
    return value if a is left and b is right else replace(value, args=(a, b))
  args = tuple(visit(argument) for argument in value.args)
  # Structural equality would discard replacements between equal-valued DAG
  # nodes, such as a CSE substitution or a different lexical memory capture.
  return value if all(a is b for a, b in zip(args, value.args)) else replace(value, args=args)


def rewrite_expressions(ir, rewrite, *, with_original=False, rewrite_owned=None, context=None, operation=None):
  """Rewrite the shared DAG, optionally exposing its pre-rewrite identity.

  ``with_original`` calls ``rewrite(changed, original)``. Identity-sensitive
  passes can then distinguish lexical captures even when rewriting an argument
  has already cloned the current expression. The default callback contract is
  unchanged; all references to one original still share the memoized result.
  An owned-node rewrite also visits expression-owned descriptors, including
  storage shape, layout and backing provenance.
  """
  index = getattr(context, "uses", None)
  if index is not None and rewrite_owned is None and index.refresh(ir.body):
    return index.rewrite(ir, rewrite, operation=operation, with_original=with_original)
  visit = _expression_visitor(rewrite, with_original, rewrite_owned)
  visit(ir.body)
  return ir


class _ExpressionVisitor:
  """Own rewrite tables only while the caller holds the bound visitor."""

  __slots__ = ("memo", "replacements", "rewrite", "rewrite_owned", "with_original")

  def __init__(self, rewrite, with_original, rewrite_owned, replacements=None):
    self.memo = {}
    self.replacements = replacements
    self.rewrite = rewrite
    self.rewrite_owned = rewrite_owned
    self.with_original = with_original

  def visit(self, value):
    memo, replacements, rewrite_owned = self.memo, self.replacements, self.rewrite_owned
    visit = self.visit
    kind = type(value)
    if replacements is not None:
      if kind is I.Expr:
        return replacements.get(value, value)
      if kind is I.Block:
        return value
    if kind is I.ScalarType and rewrite_owned is None:
      return value
    if value is None or kind is str or kind is bool or kind is int or kind is float or kind is bytes:
      return value
    if kind is I.Expr or isinstance(value, I.Expr):
      if id(value) not in memo:
        changed = map_expression_arguments(value, visit)
        if rewrite_owned is not None:
          data = visit(changed.data)
          if data is not changed.data:
            changed = replace(changed, data=data)
        memo[id(value)] = self.rewrite(changed, value) if self.with_original else self.rewrite(changed)
      return memo[id(value)]
    if isinstance(value, tuple):
      if not value:
        return value
      if kind is not tuple:
        changed = tuple(visit(v) for v in value)
        return value if all(a is b for a, b in zip(value, changed)) else changed
      for index, item in enumerate(value):
        result = visit(item)
        if result is not item:
          return (*value[:index], result, *(visit(v) for v in value[index + 1:]))
      return value
    if isinstance(value, I.Block):
      if rewrite_owned is not None and id(value) in memo:
        return memo[id(value)]
      if rewrite_owned is not None:
        memo[id(value)] = value
      value.statements = [visit(s) for s in value.statements]
      return value
    if isinstance(value, I.Node) and is_dataclass(value):
      if rewrite_owned is not None and id(value) in memo:
        return memo[id(value)]
      changed = {}
      for name in node_fields(kind):
        item = getattr(value, name)
        updated = visit(item)
        if updated is not item:
          changed[name] = updated
      result = replace(value, **changed) if changed else value
      if rewrite_owned is not None:
        result = memo[id(value)] = rewrite_owned(result)
      return result
    return value



def _expression_visitor(rewrite, with_original, rewrite_owned, replacements=None):
  return _ExpressionVisitor(rewrite, with_original, rewrite_owned, replacements).visit
