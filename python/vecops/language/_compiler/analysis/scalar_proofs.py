# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Request-local certificates for pure scalar queries at different program points."""

from .affine import _ScalarNumbers, _metadata_query


class ScalarInputs:
  """Shared numbering and read sets for pure numerical queries."""

  def __init__(self, catalog):
    state = _metadata_query.get()
    syntax = state.get("numbers") if state is not None else None
    self.syntax = syntax if syntax is not None and syntax.catalog is catalog else _ScalarNumbers(catalog)
    self.references = {}

  def names(self, value):
    number = self.syntax.number(value)
    if number not in self.references:
      if value.op == "frozen":
        # Partition normalization can materialize a frozen leaf as a
        # local. Branch refinement need not narrow both identically.
        names = frozenset((("frozen", value.data), ("local", value.data)))
      elif value.op in {"local", "raw", "symbol"}:
        names = frozenset(((value.op, value.data),))
      else:
        names = frozenset().union(*(self.names(arg) for arg in value.args))
      self.references[number] = names
    return self.references[number]

  def projection(self, value, facts):
    """Pure numerical input, independent of lexical spelling substitutions.

    Include absent facts, both views of frozen names and exact ranges.
    Register reads even on a hit so a later assignment invalidates any
    derived, identity-local result held by the caller.
    """
    number = self.syntax.number(value)
    if number >= 0:
      return None
    names = self.names(value)
    if not names:
      return number
    facts.queried.update(names)
    return number, frozenset((name, facts.bindings.get(name)) for name in names)


class ScalarProofs(ScalarInputs):
  """Project a lexical environment onto the free names of a frozen DAG.

  Missing bindings are inputs too. Follow live equalities, including the
  leaves of an already substituted RHS. A write kills the equality even
  when the captured interval remains unchanged. Retain strong subjects and
  use identity for rewrite results: a structural number alone would lose
  sharing, affecting DAG budgets. No memory, ownership or reachability
  conclusion is shared. An unsupported subgraph disables the whole query.
  """

  def __init__(self, catalog):
    super().__init__(catalog)
    self.results = {}
    self.safety = {}

  def key(self, value, facts, aliases):
    if self.syntax.number(value) >= 0:
      return None
    names = self.names(value)
    if not names:
      return value
    pending = list(names)
    seen = set()
    inputs = []
    while pending:
      key = pending.pop()
      if key in seen:
        continue
      seen.add(key)
      if len(seen) > aliases.max_dependencies:
        return None
      record = aliases.records.get(key)
      rhs = None
      if record is not None:
        if any(aliases.versions.get(k, 0) != v for k, v in record.dependencies):
          return None
        rhs = record.value
        if self.syntax.number(rhs) >= 0:
          return None
        pending.extend(self.names(rhs))
      inputs.append((key, facts.bindings.get(key), rhs))
    return value, tuple(inputs)

  def query(self, value, scope, compute):
    if len(self.results) < 32768:
      key = self.key(value, scope.facts, scope.aliases)
      if key is not None:
        if key not in self.results:
          self.results[key] = compute(value)
        return self.results[key]
    return compute(value)
