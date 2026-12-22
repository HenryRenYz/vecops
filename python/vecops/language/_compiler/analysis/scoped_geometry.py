# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Lexical proofs for equivalent integer coordinates and extents."""

from collections import Counter
from dataclasses import replace
from functools import cached_property

from ...._layout import disjoint_axes
from ... import _dtype as DT
from .. import ir as I
from ..ir.traversal import lexical_blocks, structure_index, walk_unique
from .affine import (
  branch_bounds,
  canonical_integer,
  expand_definitions,
  ordered_select,
  positive_extent,
  simplify_ordered,
)
from .constraints import IterationConstraints
from .facts import IntegerFacts, ValueFacts, geometry_inputs, grid_coordinate, induction_facts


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
  return disjoint_axes(axes, limit=limit)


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

    result = visit(value)
    visit = None
    return result

  def writable_layout(self, view, bindings, catalog):
    """Discharge the full layout check before splitting a store into rows.

    Prove evaluation of the original operands independently of the
    normalized ranges. A safe row does not imply disjoint output rows.
    """
    from .effects import ValueEffects

    facts = self.value_facts(bindings)
    effects = ValueEffects(catalog, facts)
    if not all(self.total(v, effects) for v in (*view.shape, *view.strides)):
      return False
    return prove_writable_layout(
      tuple(map(self.normalized, view.shape)),
      tuple(map(self.normalized, view.strides)),
      facts,
      total=lambda value: self.total(value, effects),
    )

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
    # Definitions have already been expanded to immutable roots. Bind
    # those roots (including congruences) before evaluating captures.
    facts = ValueFacts(base)

    def narrow(key, known):
      existing = facts.bindings.get(key)
      if existing is not None:
        known = existing.restrict(known.lower, known.upper, known.divisor or 1, known.residue)
      if known is not None and known != existing:
        if key in facts.queried:
          facts.memo.clear()
          facts.owned.clear()
          facts.queried.clear()
        facts.bindings[key] = known

    for key, known in self.integer_facts.items():
      narrow(key, known)
    for name, (first, last) in self.bounds.items():
      coordinates = (("local", name), ("frozen", name)) if isinstance(name, str) else (name,)
      low, high = facts.infer(first), facts.infer(last)
      if low is not None and high is not None and low.lower <= high.upper:
        bound = IntegerFacts(low.lower, high.upper)
        for key in coordinates:
          narrow(key, bound)
    for name, expression in self.definitions.items():
      if keys is not None and ("local", name) not in keys and ("frozen", name) not in keys:
        continue
      known = facts.infer(expression)
      if known is not None:
        narrow(("local", name), known)
        narrow(("frozen", name), known)
    return ValueFacts(facts.bindings)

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

    result = normalize_predicate(expand_definitions(condition, self.definitions))
    normalize_predicate = None
    return result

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

  @classmethod
  def for_kernel(cls, kernel, context, bindings=None):
    """Reuse immutable geometry only while the complete index is current.

    The index itself witnesses ordered block and metadata lists. An
    uncacheable structure gives a fresh index and thus always misses.
    Mutable ABI annotations are projected again on every lookup.
    """
    from ..operations import current

    cache = getattr(context, "regions", None)
    if cache is None:
      return cls(kernel, bindings)
    key = geometry_inputs(kernel, bindings)
    index = structure_index(kernel.body, context)
    previous = cache.get(cls)
    catalog = current()
    if previous is not None and previous[0] is index and previous[1] is catalog and previous[2] == key:
      return previous[3]
    geometry = cls(kernel, key[2], context=context)
    cache[cls] = index, catalog, key, geometry
    return geometry

  def __init__(self, kernel, bindings=None, *, context=None):
    self.bindings = bindings if bindings is not None else ValueFacts.from_kernel(kernel).bindings
    self.raw = frozenset(
      text for name, annotation in kernel.parameters.items()
      for text in (name, *(f"{name}.{kind}({axis})"
                           for kind in ("size", "stride") for axis in range(len(getattr(annotation, "shape", ())))))
    )
    self.symbols = frozenset(kernel.bindings)
    # Unique owned nodes, not execution counts. Preserve lexical positions
    # separately, including repeated occurrences of one shared statement.
    assignments = Counter(structure_index(kernel.body, context).writes)
    self.single_definition = {name for name, count in assignments.items() if count == 1}
    self.entry = id(kernel.body)
    layout = lexical_blocks(kernel.body, context)
    self.parents = layout.parents
    self.blocks = {key: statements for key, (_, statements) in layout.blocks.items()}
    self.positions, self.scopes, self.captures = {}, {}, {}
    for key, statements in self.blocks.items():
      for index, statement in enumerate(statements):
        identity = id(statement)
        unique = key not in layout.shared and identity not in self.positions
        self.positions[identity] = (key, index) if unique else None
        if type(statement) is I.Assign and statement.declare and statement.target in self.single_definition:
          self.captures[statement.target] = statement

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
        if loop.target in self.single_definition and all(
          previous.immutable(v) for v in (loop.start, loop.stop, loop.step)
        ):
          fact = induction_facts(loop, previous.value_facts(self.bindings))
          if fact is not None:
            if loop.target not in bounds:
              bound(loop.target, I.literal(fact.lower), I.literal(fact.upper))
            integer_facts = {**integer_facts, ("local", loop.target): fact, ("frozen", loop.target): fact}
      elif type(statement) is I.Grid:
        for name, extent in zip(statement.targets, statement.extents, strict=True):
          bound(name, I.literal(0), I.binary("sub", extent, I.literal(1)))
          fact = grid_coordinate(I.constant(extent))
          if name in self.single_definition and fact is not None and fact.constant is not None:
            definitions[name] = I.literal(fact.constant)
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
