# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Run-local use lists for the ordinary expression rewrite contract.

Only argument edges are rewritten. A view owned by a statement is visible,
the same view owned by a load is not. Keep this graph separate from the
ownership walk used for verification and liveness.
"""

from ... import ir as I
from ...ir.traversal import (
  STRUCTURE_EVENTS,
  _expression_visitor,
  _frozen_ir_node,
  map_expression_arguments,
  nodes,
  owned_values,
  same_sequence,
)
from .incremental import _LEAVES


class UseIndex:
  """Compile immutable statement shells into ordered expression/block events.

  Revalidate all mutable boundaries at each consumer, including after a pass
  that returned the original IR or failed to report changes. An edit changes
  first-use order and can change the CSE representative in *other* blocks.
  Keep the common lexical prefix and rebuild only the remaining suffix
  from cached shells. Never replay an old substitution.
  """

  def __init__(self):
    self.shells = {}
    self.live = {}
    self.fact_scan = None
    self.root = None
    self.blocks = {}
    self.users = {}
    self.sites = {}
    self.order = []
    self.operations = {}
    self.checkpoints = []
    self.stateful = {}
    self.shape_numbers = {}
    self.expression_keys = {}
    self.mutable = None
    self.closed = {}
    self._unstable = {}
    self.simplified = set()
    self.opacity = {}

  def immutable(self, value):
    """Only closed builtin value DAGs can carry results between passes.

    An immutable Expr can still own mutable containers or extension objects.
    Check all owned edges here, even those the substitution graph ignores.
    """
    kind = type(value)
    if kind in _LEAVES:
      return True
    key = id(value)
    if key in self.closed:
      return True
    if key in self._unstable or len(self.closed) + len(self._unstable) >= 65536:
      return False
    if kind is tuple:
      children = value
    elif isinstance(value, I.Node) and _frozen_ir_node(kind) and not isinstance(value, STRUCTURE_EVENTS):
      children = owned_values(value)
    else:
      return False
    # A closed fragment cannot contain declarations, blocks or mutable
    # owners. The structural index can therefore prune this same fragment.
    self._unstable[key] = value
    if not all(map(self.immutable, children)):
      return False
    self.closed[key] = self._unstable.pop(key)
    return True

  def direct_expressions(self, statement):
    """Ownership sees lists that ordinary rewrites intentionally ignore."""
    events = self._shell(statement)
    entry = self.shells.get(id(statement))
    if entry is not None and entry[2]:
      return (item for item in events if type(item) is I.Expr)
    return (node for node in nodes(statement, skip=(I.Block,), stop=(I.Expr,)) if isinstance(node, I.Expr))

  def _shell(self, statement):
    key = id(statement)
    if key in self.shells:
      return self.shells[key][1]
    events = []
    complete = True
    pending = [statement]
    while pending:
      item = pending.pop()
      kind = type(item)
      if kind is I.Expr or kind is I.Block:
        events.append(item)
      elif kind is tuple:
        pending.extend(reversed(item))
      elif isinstance(item, I.Node):
        if not _frozen_ir_node(kind) or isinstance(item, (I.Expr, I.Block)):
          return None
        pending.extend(reversed(owned_values(item)))
      elif isinstance(item, list):
        complete = False
      elif isinstance(item, tuple):
        return None
    if len(self.shells) < 32768:
      nested = tuple(event for event in events if type(event) is I.Block)
      self.shells[key] = statement, events, complete, nested
    return events

  def nested_blocks(self, statement):
    """Lexical children outside expressions. None means unknown control edges."""
    self._shell(statement)
    entry = self.shells.get(id(statement))
    return entry[3] if entry is not None and entry[2] else None

  def _truncate(self, keep):
    """Undo only the suffix whose first-use order may have changed."""
    if not keep:
      # No surviving root depends on this graph. Drop even an incomplete
      # traversal (e.g. an unsupported argument after a valid predecessor).
      self.checkpoints.clear()
      self.order.clear()
      self.operations.clear()
      self.users.clear()
      self.sites.clear()
      return
    while len(self.checkpoints) > keep:
      root, _, stop = self.checkpoints.pop()
      locations = self.sites[root]
      locations.pop()
      if not locations:
        del self.sites[root]
      while len(self.order) > stop:
        value = self.order.pop()
        for arg in value.args:
          self.users[arg].pop()
        del self.users[value]
        self.operations[value.op] -= 1
        if not self.operations[value.op]:
          del self.operations[value.op]

  def refresh(self, root):
    if self.root is not None and self.root is root and all(
      type(block.statements) is list and same_sequence(block.statements, old)
      for block, old in self.blocks.values()
    ):
      return True
    self.root = None
    self.blocks.clear()
    active = set()
    cursor = 0

    def expression(value):
      if type(value) is not I.Expr or type(value.args) is not tuple or type(value.op) is not str:
        return False
      if value in self.users:
        return True
      if value in active or len(self.users) >= 65536:
        return False
      active.add(value)
      for arg in value.args:
        if not expression(arg):
          return False
        self.users[arg].append(value)
      active.remove(value)
      self.users[value] = []
      self.order.append(value)
      self.operations[value.op] = self.operations.get(value.op, 0) + 1
      return True

    def block(body):
      nonlocal cursor
      if (type(body) is not I.Block or type(body.statements) is not list
          or id(body) in self.blocks or len(self.blocks) >= 8192):
        return False
      items = tuple(body.statements)
      self.blocks[id(body)] = body, items
      for ordinal, statement in enumerate(items):
        events = self._shell(statement)
        if events is None:
          return False
        for event in events:
          if type(event) is I.Block:
            if not block(event):
              return False
            continue
          site = id(body), ordinal
          if cursor < len(self.checkpoints):
            previous, location, _ = self.checkpoints[cursor]
            if previous is event and location == site:
              cursor += 1
              continue
            self._truncate(cursor)
          stop = len(self.order)
          if not expression(event):
            return False
          self.sites.setdefault(event, []).append(site)
          self.checkpoints.append((event, site, stop))
          cursor += 1
      return True

    supported = block(root)
    block = expression = None  # noqa: F811 -- release recursive closures and their IR
    if not supported:
      self._truncate(0)
      return False
    self._truncate(cursor)
    self.root = root
    return True

  def state_queries(self, mutable):
    """A new assignment or loop induction invalidates local-read eligibility."""
    if mutable != self.mutable or len(self.stateful) >= 65536:
      self.mutable = frozenset(mutable)
      self.stateful.clear()
    return self.stateful

  def rewrite(self, ir, callback, *, operation=None, with_original=False):
    # Only a changed argument schedules its users. An opcode filter is
    # valid for callbacks that cannot change an unrelated operation.
    if operation and operation not in self.operations:
      return ir
    dirty, affected, replacements = set(), set(), {}
    for value in self.order:
      if value in dirty:
        current = map_expression_arguments(value, lambda x: replacements.get(x, x))
      elif operation and operation != value.op:
        continue
      else:
        current = value
      if operation and operation != value.op:
        result = current
      else:
        result = callback(current, value) if with_original else callback(current)
      if result is not value:
        replacements[value] = result
        dirty.update(self.users[value])
        affected.update(self.sites.get(value, ()))
    if affected:
      visit = _expression_visitor(None, False, None, replacements)
      edits = {}
      for key, ordinal in affected:
        _, old = self.blocks[key]
        if key not in edits:
          edits[key] = list(old)
        edits[key][ordinal] = visit(old[ordinal])
      for key, statements in edits.items():
        self.blocks[key][0].statements = statements
    return ir
