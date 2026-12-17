# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Lexical proofs for equivalent integer coordinates and extents."""

from collections import Counter
from dataclasses import dataclass, replace
from functools import cached_property

from ... import _dtype as DT
from .. import ir as I
from ..ir.traversal import children, nodes, walk_unique
from .affine import (
  branch_bounds,
  canonical_integer,
  expand_definitions,
  ordered_select,
  positive_extent,
  simplify_ordered,
)
from .constraints import IterationConstraints
from .facts import IntegerFacts, ValueFacts, induction_facts


@dataclass(frozen=True)
class ClippedSpan:
  first: I.Expr
  last: I.Expr
  backing: I.Expr
  step: int

  @property
  def requested(self):
    return canonical_integer(I.binary("sub", self.last, self.first))


def clipped_span(length):
  """Recover requested and backed widths before projecting their common origin."""
  step = 1
  if length.op == "floordiv":
    length, divisor = length.args
    step = I.constant(divisor)
    if type(step) is not int or step <= 0:
      return None
    if step != 1:
      if length.op != "add" or I.constant(length.args[1]) != step - 1:
        return None
      length = length.args[0]
  if length.op != "sub" or length.type.dtype != DT.int64:
    return None
  end, start = length.args
  if end.op != "max" or start.op != "max":
    return None
  clipped_stop = next((b for a, b in (end.args, end.args[::-1]) if I.same_expr(a, start)), None)
  clipped_start = next((b for a, b in (start.args, start.args[::-1]) if I.constant(a) == 0), None)
  if clipped_stop is None or clipped_start is None or clipped_stop.op != "min" or clipped_start.op != "min":
    return None
  for extent, first in (clipped_start.args, clipped_start.args[::-1]):
    for candidate, last in (clipped_stop.args, clipped_stop.args[::-1]):
      if I.same_expr(extent, candidate):
        return ClippedSpan(first, last, extent, step)
  return None


def prove_writable_layout(shape, strides, facts, *, total):
  """Prove the writable-span contract for a bounded strided view.

  A stride may only follow axes whose largest possible span fits within its
  smallest absolute step. This is the same sufficient non-overlap test as the
  runtime check. Keep that check if an extent, stride, or its evaluation is
  unproved at the current program point.
  """
  if len(shape) != len(strides) or not all(total(value) for value in (*shape, *strides)):
    return False
  axes = []
  limit = DT.int64.integer_max
  for extent, stride in zip(shape, strides):
    count, step = facts.infer(extent), facts.infer(stride)
    if count is None or step is None or count.lower < 0 or step.lower < -limit or step.upper > limit:
      return False
    if count.upper <= 1:
      continue
    lo, hi = ((-step.upper, -step.lower) if step.upper < 0
              else (max(0, step.lower), max(-step.lower, step.upper)))
    axes.append((lo, hi, count.upper))
  covered = 1
  for lower, upper, extent in sorted(axes):
    if lower < covered:
      return False
    covered += (extent - 1) * upper
    if covered > limit:
      return False
  return True


class GeometryRelations:
  """Coordinate equality shared by layout selection and prepared memory proofs."""

  def same(self, first, second):
    return I.same_extent(first, second) or self.prove_equal(first, second)

  def same_extents(self, first, second):
    return len(first) == len(second) and all(self.same(a, b) for a, b in zip(first, second))

  def broadcast_operand(self, first, second, *, total):
    """Select an original operand when a checked merge is provably redundant.

    Both inputs must be safe to substitute, since evaluating their merge
    would normally evaluate them both even when one is a singleton.
    """
    if not total(first) or not total(second):
      return None
    one = I.literal(1)
    if self.same(first, one):
      return second
    if self.same(second, one) or self.same(first, second):
      return first
    return None


class GeometryScope(GeometryRelations):
  """Immutable facts for one statement. Normalized expressions are proof-only."""

  def __init__(self, raw, symbols, names, definitions, bounds, integer_facts):
    self.raw = raw
    self.symbols = symbols
    self.names = names
    self.definitions = definitions
    self.bounds = bounds
    self.integer_facts = integer_facts
    self.admitted = {}
    self.normal = {}
    self.broadcasts = {}

  @cached_property
  def constraints(self):
    return IterationConstraints(self.bounds)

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
        elif value.op == "worker_capacity":
          answer = not value.args
        elif value.op == "streaming_lanes":
          answer = isinstance(value.data, DT.DType) and not value.args
        elif value.op == "cache_bytes":
          answer = value.data in {"L1", "L2", "L3", "LLC"} and not value.args
        elif value.op == "packing_size":
          # Packing geometry is immutable even when computing its size
          # requires overflow/target checks. Users that move evaluation
          # also need a separate totality proof or a guard.
          answer = len(value.args) == 2 and all(self.immutable(a) for a in value.args)
        elif value.op in {"add", "sub", "mul", "min", "max", "mod", "floordiv", "ceildiv", "broadcast_dim"}:
          answer = value.data is None and len(value.args) == 2 and all(self.immutable(a) for a in value.args)
        elif value.op == "where":
          ordered = ordered_select(value)
          answer = ordered is not value and all(self.immutable(a) for a in ordered.args)
      self.admitted[value] = answer
    return self.admitted[value]

  def normalized(self, value):
    if value not in self.normal:
      result = value
      if self.immutable(value):
        result = canonical_integer(expand_definitions(value, self.definitions))
        if self.bounds:
          result = canonical_integer(simplify_ordered(result, self.bounds))
        result = self._fold_broadcasts(result)
      self.normal[value] = result
    return self.normal[value]

  def _fold_broadcasts(self, value):
    if value not in self.broadcasts:
      args = tuple(self._fold_broadcasts(arg) for arg in value.args)
      if value.op == "broadcast_dim":
        first, second = args
        if I.constant(first) == 1:
          result = second
        elif I.constant(second) == 1 or I.same_extent(first, second):
          result = first
        else:
          result = replace(value, args=args)
      else:
        result = value if all(a is b for a, b in zip(args, value.args)) else replace(value, args=args)
      self.broadcasts[value] = result
    return self.broadcasts[value]

  def total(self, value, effects):
    """Prove that checked shape metadata can be replaced at this site."""
    memo = {}

    def visit(expression):
      if expression not in memo:
        memo[expression] = effects.discardable(expression) or (
          expression.op == "broadcast_dim" and self.immutable(expression)
          and self.broadcast_operand(*expression.args, total=visit) is not None
        )
      return memo[expression]

    return visit(value)

  def exact_extent(self, value, effects):
    """Return a literal size only for an admitted, discardable expression."""
    if self.immutable(value) and self.total(value, effects):
      normalized = self.normalized(value)
      exact = I.constant(normalized)
      if exact is None:
        fact = effects.facts.infer(normalized)
        exact = fact.constant if fact is not None else None
      if type(exact) is int and exact >= 0:
        return I.literal(exact)
    return value

  def value_facts(self, base, *, keys=None):
    bindings = dict(base)
    for name, (first, last) in self.bounds.items():
      coordinates = (("local", name), ("frozen", name)) if isinstance(name, str) else (name,)
      if keys is not None and keys.isdisjoint(coordinates):
        continue
      facts = ValueFacts(bindings)
      low, high = facts.infer(first), facts.infer(last)
      if low is not None and high is not None and low.lower <= high.upper:
        for key in coordinates:
          existing = bindings.get(key, IntegerFacts(low.lower, high.upper))
          narrowed = existing.restrict(low.lower, high.upper)
          if narrowed is not None:
            bindings[key] = narrowed
    for name, expression in self.definitions.items():
      if keys is not None and ("local", name) not in keys and ("frozen", name) not in keys:
        continue
      known = ValueFacts(bindings).infer(expression)
      if known is not None:
        bindings["local", name] = bindings["frozen", name] = known
    for key, known in self.integer_facts.items():
      previous = bindings.get(key)
      if previous is None:
        bindings[key] = known
      else:
        narrowed = previous.restrict(known.lower, known.upper, known.divisor or 1, known.residue)
        if narrowed is not None:
          bindings[key] = narrowed
    return ValueFacts(bindings)

  def prove_equal(self, first, second):
    return (
      self.immutable(first) and self.immutable(second)
      and I.same_extent(self.normalized(first), self.normalized(second))
    )

  def predicate(self, condition):
    def normalize_predicate(value):
      if value.op in {"lt", "le", "gt", "ge", "eq", "ne", "and", "or", "not"}:
        args = tuple(normalize_predicate(argument) for argument in value.args)
        if all(argument is not None for argument in args):
          return I.Expr(value.type, value.op, args, value.data)
      elif self.immutable(value):
        return self.normalized(value)
      elif type(value.type) is I.ScalarType and value.type.dtype == DT.bool_ and not value.args:
        if value.op == "literal" and type(value.data) is bool:
          return value
        if value.op == "raw" and value.data in self.raw:
          return value
        if value.op in {"local", "frozen"} and value.data in self.names:
          return value
      return None

    return normalize_predicate(expand_definitions(condition, self.definitions))

  def refine(self, condition, base, *, taken=True):
    """Refine affine intervals and typed integer facts on the same edge."""
    predicate = self.predicate(condition)
    if predicate is None or predicate.op == "literal":
      return self.bounds, self.integer_facts
    bounds = dict(self.bounds)
    for value in walk_unique(predicate):
      if value.op == "local" and self.immutable(value):
        bounds.setdefault(value.data, (I.literal(DT.int64.integer_min), I.literal(DT.int64.integer_max)))
    # The normalized predicate no longer contains expandable definitions.
    # Use only roots and local bounds referenced by this predicate.
    keys = {(value.op, value.data) for value in walk_unique(predicate)
            if value.op in {"raw", "symbol", "local", "frozen"}}
    additions = self.value_facts(base, keys=keys).refinement(predicate, taken=taken) if keys else {}
    facts = {**self.integer_facts, **additions} if additions else self.integer_facts
    return branch_bounds(predicate, bounds, taken=taken), facts


def block_has_no_fallthrough(block):
  """Whether every execution that reaches the block leaves on a control edge."""
  return any(
    isinstance(statement, I.Control) and statement.kind in {"break", "continue"}
    or isinstance(statement, I.Exit)
    or isinstance(statement, I.If)
    and block_has_no_fallthrough(statement.body) and block_has_no_fallthrough(statement.otherwise)
    for statement in block.statements
  )


def team_capacity(statement):
  capacity = I.Expr(I.ScalarType(DT.int64), "worker_capacity")
  workers = I.constant(statement.workers)
  if type(workers) is int and workers > 0:
    return I.binary("min", capacity, I.literal(workers))
  return capacity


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
    self.entry = id(kernel.body)
    self.blocks, self.parents, self.positions, self.scopes, self.captures = {}, {}, {}, {}, {}
    self._collect(kernel.body)

  def _collect(self, block):
    if id(block) in self.blocks:
      return
    self.blocks[id(block)] = tuple(block.statements)
    for index, statement in enumerate(block.statements):
      position = id(block), index
      self.positions[id(statement)] = position if id(statement) not in self.positions else None
      if type(statement) is I.Assign and statement.declare and statement.target in self.single_definition:
        self.captures[statement.target] = statement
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

  def for_statement(self, statement):
    """The lexical point before a uniquely occurring statement."""
    return self._at(*(self.positions.get(id(statement)) or (self.entry, 0)))

  def capture(self, name, scope):
    """Return a dominating capture and the point where it was evaluated."""
    statement = self.captures.get(name)
    if statement is not None and name in scope.names and self.positions[id(statement)] is not None:
      return statement.value, self.for_statement(statement)
    return None

  def _at(self, key, index):
    prefixes = self.scopes.get(key)
    if prefixes is None:
      prefixes = self.scopes[key] = [self._entry_scope(key)]
    # Visit each dominating statement once, including when clients query
    # sibling scopes or ask for earlier statements after later ones.
    while len(prefixes) <= index:
      statement = self.blocks[key][len(prefixes) - 1]
      prefixes.append(self._advance(prefixes[-1], statement))
    return prefixes[index]

  def _entry_scope(self, key):
    names, definitions, bounds, integer_facts = set(), {}, {}, {}
    raw = self.raw
    parent = self.parents.get(key)
    if parent is not None:
      outer, ordinal, statement = parent
      previous = self._at(outer, ordinal)
      raw = previous.raw
      names.update(previous.names)
      definitions.update(previous.definitions)
      bounds.update(previous.bounds)
      integer_facts = previous.integer_facts

      def bound(name, low, high):
        if name in self.single_definition:
          names.add(name)
          if previous.immutable(low) and previous.immutable(high):
            bounds[name] = previous.normalized(low), previous.normalized(high)

      if type(statement) in {I.For, I.UnrolledFor}:
        from ..operations import current

        loop = statement.loop if type(statement) is I.UnrolledFor else statement
        increment = previous.normalized(loop.step)
        step = I.constant(increment)
        if positive_extent(increment, current()):
          bound(loop.target, loop.start, I.binary("sub", loop.stop, I.literal(1)))
        elif type(step) is int and step < 0:
          bound(loop.target, I.binary("add", loop.stop, I.literal(1)), loop.start)
        elif all(previous.immutable(v) for v in (loop.start, loop.stop, loop.step)):
          fact = induction_facts(loop, previous.value_facts(self.bindings))
          if fact is not None:
            bound(loop.target, I.literal(fact.lower), I.literal(fact.upper))
      elif type(statement) is I.Grid:
        for name, extent in zip(statement.targets, statement.extents):
          bound(name, I.literal(0), I.binary("sub", extent, I.literal(1)))
      elif type(statement) is I.Team:
        capacity = team_capacity(statement)
        count, worker = f"{statement.name}.worker_count()", f"{statement.name}.worker_id()"
        raw = raw | {count, worker}
        bounds["raw", count] = I.literal(1), capacity
        bounds["raw", worker] = I.literal(0), I.binary(
          "sub", I.Expr(I.ScalarType(DT.int64), "raw", data=count), I.literal(1)
        )

      elif type(statement) is I.If and statement.body is not statement.otherwise:
        bounds, integer_facts = previous.refine(statement.condition, self.bindings, taken=id(statement.body) == key)

    return GeometryScope(raw, self.symbols, names, definitions, bounds, integer_facts)

  def _advance(self, scope, statement):
    names, definitions, bounds = scope.names, scope.definitions, scope.bounds
    integer_facts = scope.integer_facts
    if type(statement) is I.Assign and statement.declare and statement.target in self.single_definition:
      # The assignment has already evaluated its RHS. Its result can carry
      # dominated bounds even when the RHS must stay opaque, for example
      # when it captures a tile extent derived from data or mutable state.
      names = names | {statement.target}
      value = statement.value
      if scope.immutable(value) or (
        type(value.type) is I.ScalarType and value.type.dtype == DT.bool_ and scope.predicate(value) is not None
      ):
        definitions = {**definitions, statement.target: expand_definitions(value, definitions)}
    elif type(statement) is I.Assert:
      bounds, integer_facts = scope.refine(statement.condition, self.bindings)
    elif type(statement) is I.If:
      exits_body = block_has_no_fallthrough(statement.body)
      exits_otherwise = block_has_no_fallthrough(statement.otherwise)
      if exits_body != exits_otherwise:
        bounds, integer_facts = scope.refine(statement.condition, self.bindings, taken=exits_otherwise)
    if names is scope.names and definitions is scope.definitions and bounds is scope.bounds and integer_facts is scope.integer_facts:
      return scope
    return GeometryScope(scope.raw, self.symbols, names, definitions, bounds, integer_facts)
