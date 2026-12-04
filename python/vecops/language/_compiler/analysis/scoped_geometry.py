# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Lexical proofs for equivalent integer coordinates and extents."""

from collections import Counter

from ... import _dtype as DT
from .. import ir as I
from ..ir.traversal import children, nodes
from .affine import branch_bounds, canonical_integer, expand_definitions, simplify_ordered
from .facts import IntegerFacts, ValueFacts, induction_facts


class GeometryScope:
  """Immutable facts for one statement. Normalized expressions are proof-only."""

  def __init__(self, raw, symbols, names, definitions, bounds):
    self.raw = raw
    self.symbols = symbols
    self.names = names
    self.definitions = definitions
    self.bounds = bounds
    self.admitted = {}
    self.normal = {}

  def immutable(self, value):
    if value not in self.admitted:
      answer = False
      if type(value.type) is I.ScalarType and value.type.dtype == DT.int64:
        if value.op == "literal":
          answer = type(value.data) is int and -(1 << 63) <= value.data < 1 << 63
        elif value.op in {"local", "frozen"}:
          answer = value.data in self.names and not value.args
        elif value.op == "raw":
          answer = value.data in self.raw and not value.args
        elif value.op == "symbol":
          answer = value.data in self.symbols and not value.args
        elif value.op == "streaming_lanes":
          answer = isinstance(value.data, DT.DType) and not value.args
        elif value.op == "cache_bytes":
          answer = value.data in {"L1", "L2", "L3", "LLC"} and not value.args
        elif value.op in {"add", "sub", "mul", "min", "max", "mod", "floordiv", "ceildiv", "broadcast_dim"}:
          answer = value.data is None and len(value.args) == 2 and all(self.immutable(a) for a in value.args)
      self.admitted[value] = answer
    return self.admitted[value]

  def normalized(self, value):
    if value not in self.normal:
      result = value
      if self.immutable(value):
        result = canonical_integer(expand_definitions(value, self.definitions))
        if self.bounds:
          result = canonical_integer(simplify_ordered(result, self.bounds))
      self.normal[value] = result
    return self.normal[value]

  def value_facts(self, base):
    bindings = dict(base)
    for name, (first, last) in self.bounds.items():
      facts = ValueFacts(bindings)
      low, high = facts.infer(first), facts.infer(last)
      if low is not None and high is not None and low.lower <= high.upper:
        bindings["local", name] = IntegerFacts(low.lower, high.upper)
    for name, expression in self.definitions.items():
      known = ValueFacts(bindings).infer(expression)
      if known is not None:
        bindings["local", name] = bindings["frozen", name] = known
    return ValueFacts(bindings)

  def same(self, first, second):
    if I.same_extent(first, second):
      return True
    return (
      self.immutable(first) and self.immutable(second)
      and I.same_extent(self.normalized(first), self.normalized(second))
    )

  def same_extents(self, first, second):
    return len(first) == len(second) and all(self.same(a, b) for a, b in zip(first, second))


class ScopedGeometry:
  """Collect dominating scalar definitions and bounds in the input kernel.

  Definitions of a repeatedly assigned name are opaque. In particular an
  immutable local captured before a mutable update cannot be substituted
  with the current value of a referenced local.
  """

  def __init__(self, kernel, bindings=None):
    self.bindings = bindings if bindings is not None else ValueFacts.from_kernel(kernel).bindings
    self.raw = frozenset(
      text for name, annotation in kernel.parameters.items()
      for text in (name, *(f"{name}.{kind}({axis})"
                           for kind in ("size", "stride") for axis in range(len(getattr(annotation, "shape", ())))))
    )
    self.symbols = frozenset(kernel.bindings)
    assignments = Counter()
    for node in nodes(kernel.body):
      if isinstance(node, (I.Assign, I.For, I.TeamReduce)):
        assignments.update((node.target,))
      elif isinstance(node, I.Grid):
        assignments.update(node.targets)
    self.single_definition = {name for name, count in assignments.items() if count == 1}
    self.blocks, self.parents, self.scopes = {}, {}, {}
    self._collect(kernel.body)

  def _collect(self, block):
    if id(block) in self.blocks:
      return
    self.blocks[id(block)] = tuple(block.statements)
    for index, statement in enumerate(block.statements):
      for child in children(statement):
        position = id(block), index, statement
        key = id(child)
        if key not in self.parents:
          self.parents[key] = position
        elif self.parents[key] != position:
          self.parents[key] = None
        self._collect(child)

  def at(self, block, index):
    return self._at(id(block), index)

  def _at(self, key, index):
    site = key, index
    if site in self.scopes:
      return self.scopes[site]
    names, definitions, bounds = set(), {}, {}
    parent = self.parents.get(key)
    if parent is not None:
      outer, ordinal, statement = parent
      previous = self._at(outer, ordinal)
      names.update(previous.names)
      definitions.update(previous.definitions)
      bounds.update(previous.bounds)

      def bound(name, low, high):
        if name in self.single_definition:
          names.add(name)
          if previous.immutable(low) and previous.immutable(high):
            bounds[name] = previous.normalized(low), previous.normalized(high)

      if type(statement) is I.For:
        step = I.constant(statement.step)
        if type(step) is int and step > 0:
          bound(statement.target, statement.start, I.binary("sub", statement.stop, I.literal(1)))
        elif type(step) is int and step < 0:
          bound(statement.target, I.binary("add", statement.stop, I.literal(1)), statement.start)
        elif all(previous.immutable(v) for v in (statement.start, statement.stop, statement.step)):
          fact = induction_facts(statement, previous.value_facts(self.bindings))
          if fact is not None:
            bound(statement.target, I.literal(fact.lower), I.literal(fact.upper))
      elif type(statement) is I.Grid:
        for name, extent in zip(statement.targets, statement.extents):
          bound(name, I.literal(0), I.binary("sub", extent, I.literal(1)))

      elif type(statement) is I.If and statement.body is not statement.otherwise:
        condition = statement.condition
        # Normalize only immutable integer leaves. Branch facts refine loop
        # intervals; arbitrary payload predicates provide no new geometry.
        def normalize_predicate(value):
          if value.op in {"lt", "le", "gt", "ge", "eq", "ne", "and", "or", "not"}:
            args = tuple(normalize_predicate(arg) for arg in value.args)
            if all(arg is not None for arg in args):
              return I.Expr(value.type, value.op, args, value.data)
          elif previous.immutable(value):
            return previous.normalized(value)
          return None

        predicate = normalize_predicate(condition)
        if predicate is not None:
          bounds = branch_bounds(predicate, bounds, taken=id(statement.body) == key)

    for statement in self.blocks[key][:index]:
      if type(statement) is I.Assign and statement.declare and statement.target in self.single_definition:
        scope = GeometryScope(self.raw, self.symbols, names, definitions, bounds)
        if scope.immutable(statement.value):
          definitions[statement.target] = scope.normalized(statement.value)
        names.add(statement.target)
    scope = self.scopes[site] = GeometryScope(self.raw, self.symbols, names, definitions, bounds)
    return scope
