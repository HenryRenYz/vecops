# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Run-local fixed points and block invalidation for the builtin cleanup sequence."""

from .... import _dtype as DT
from ... import ir as I
from ...analysis.facts import geometry_inputs
from ...ir.traversal import lexical_blocks, owned_values, same_sequence

_LEAVES = frozenset((str, bytes, int, bool, float, type(None), DT.DType))


class CleanupWorklist:
  """A no-change round certifies its inputs, never a changed or exhausted round.

  A block may be shared, and a descendant can change under an unchanged
  statement. Keep strong sequence witnesses for *all* mutable containers,
  including lists and hidden blocks in expression metadata. Plugin payloads
  with unmodelled mutability disable reuse. Nothing survives PassManager.run.
  """

  def __init__(self):
    self.root = None
    self.sequences = []

  def unchanged(self, ir):
    return (self.root is ir.body and geometry_inputs(ir) == self.signature and all(
      same_sequence(owner.statements if is_block else owner, items)
      for owner, is_block, items in self.sequences
    ))

  def finish(self, ir, converged, *, closed=None):
    self.root = None
    self.sequences.clear()
    if not converged:
      return
    seen, pending = set(), [ir.body, *ir.bindings.values()]
    while pending:
      value = pending.pop()
      kind = type(value)
      if kind in _LEAVES or id(value) in seen or (closed is not None and id(value) in closed):
        continue
      seen.add(id(value))
      if kind is I.Block or kind is list:
        items = tuple(value.statements if kind is I.Block else value)
        self.sequences.append((value, kind is I.Block, items))
        pending.extend(items)
      elif kind is tuple:
        pending.extend(value)
      elif (isinstance(value, I.Node) and kind.__module__.startswith(I.__name__ + ".")
            and kind.__dataclass_params__.frozen):
        pending.extend(owned_values(value))
      else:
        return
    self.root = ir.body
    self.signature = geometry_inputs(ir)


class FactWorklist:
  """Propagate dirty child blocks to enclosing control flow.

  Siblings consume the live incoming environment, including absent bindings
  and alias versions. A clean block exports no facts to its parent. The
  parent still computes the complete write set and applies its kill rules.
  """

  def __init__(self):
    self.entries = {}
    self.writes = {}
    self.assumptions = None

  def begin(self, root, assumptions, lists, owned_blocks, *, layout=None):
    layout = layout or lexical_blocks(root)
    if layout.shared or layout.blocks.keys() != owned_blocks:
      # A program hidden in metadata has no lexical parent in this walk.
      self.entries.clear()
      self.writes.clear()
      return False
    if self.assumptions != assumptions or not all(
      same_sequence(seq, items) for seq, items in getattr(self, "extra_lists", ())
    ):
      self.entries.clear()
      self.writes.clear()
    self.assumptions = assumptions
    structural, dirty = set(), []
    for key, (body, statements) in layout.blocks.items():
      structural.add(id(body.statements))
      entry = self.entries.get(key)
      # Assert additionally depends on lexical geometry outside this block.
      if entry is None or not same_sequence(statements, entry[1]) or any(
        isinstance(s, I.Assert) for s in statements
      ):
        dirty.append(key)
    # A statement list can be referenced independently in expression
    # metadata, including after its owner receives a replacement list.
    self.extra_lists = []
    for seq in lists:
      if id(seq) in structural:
        structural.remove(id(seq))
      else:
        self.extra_lists.append((seq, tuple(seq)))
    invalid = set()
    while dirty:
      key = dirty.pop()
      if key not in invalid:
        invalid.add(key)
        if layout.parents[key] is not None:
          dirty.append(layout.parents[key][0])
    self.entries = {k: v for k, v in self.entries.items() if k in layout.blocks and k not in invalid}
    # Write sets depend on the subtree, never on incoming value facts.
    # Retain only summaries whose entire subtree survived validation.
    self.writes = {k: v for k, v in self.writes.items() if k in self.entries}
    return True

  def enter(self, body, scope):
    # Snapshot before the first statement can mutate the incoming scope.
    inputs = (scope.facts.bindings.copy(), scope.aliases.records.copy(), scope.aliases.versions.copy())
    previous = self.entries.get(id(body))
    if previous is not None and not scope.floating and inputs == previous[2]:
      return True
    self.entries[id(body)] = body, tuple(body.statements), None if scope.floating else inputs
    return False
