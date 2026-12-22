# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Classify replayable scratch without changing lexical storage identity."""

from dataclasses import dataclass, replace
from functools import cached_property

from .... import _dtype as DT
from ... import ir as I
from ...analysis.affine import (
  canonical_integer,
  expand_definitions,
  logical_join,
  nonnegative_extent,
  positive_extent,
  simplify_ordered,
)
from ...analysis.constraints import IterationConstraints
from ...analysis.effects import ValueEffects
from ...analysis.facts import IntegerFacts, ValueFacts
from ...analysis.scoped_geometry import ScopedGeometry
from ...analysis.view_footprints import clipped_span
from ...ir.traversal import walk_unique
from .geometry import total_geometry
from .invariants import EntryGeometry


@dataclass(frozen=True)
class ScratchCapacity:
  shape: tuple[I.Expr, ...]
  checked: bool




class _CapacityFacts(ValueFacts):
  def infer(self, value):
    if value.op == "packing_size" and value.type.dtype == DT.int64:
      # Only used after sizing succeeded in the guard. Do not use this
      # range as evidence that the packing operation itself is total.
      dtype, _ = value.data
      return IntegerFacts(0, DT.int64.integer_max // dtype.itemsize)
    return super().infer(value)


class ScratchGeometry:
  """Capacity proof shared by declared, materialized and historical views."""

  def __init__(self, kernel, catalog, *, context=None):
    self.context = context
    self.kernel = kernel
    self.catalog = catalog
    self.effects = ValueEffects(catalog, ValueFacts.from_kernel(kernel))
    self.checked_effects = ValueEffects(catalog, _CapacityFacts(self.effects.facts.bindings))
    self.domains, self.memo, self.guards, self.entry_checks = {}, {}, {}, {}

  @cached_property
  def lexical(self):
    return ScopedGeometry.for_kernel(self.kernel, self.context, self.effects.facts.bindings)

  @cached_property
  def entry(self):
    return EntryGeometry(self.kernel, self.catalog)

  def domain(self, scope):
    if scope not in self.domains:
      # ABI metadata remains an input of the descriptor. Branch facts about
      # these inputs may prove legality without maximizing across all calls.
      bounds = {
        name: pair for name, pair in scope.bounds.items()
        if isinstance(name, str) or name[0] == "raw" and name[1] in scope.raw - self.lexical.raw
      }
      self.domains[scope] = IterationConstraints(bounds) if len(bounds) < len(scope.bounds) else scope.constraints
    return self.domains[scope]

  def entry_shape(self, shape, *, statement=None):
    scope = self.lexical.for_statement(statement)
    values = tuple(expand_definitions(extent, scope.definitions) for extent in shape)
    return values if all(self.entry.metadata(extent) for extent in values) else None

  def entry_guard(self, condition):
    """Use only total metadata tests when describing unexecuted branches."""
    if self.entry.metadata(condition) and all(
      value.op in {"literal", "raw", "symbol", "eq", "ne", "lt", "le", "gt", "ge", "and", "or", "not"}
      for value in walk_unique(condition)
    ):
      return condition
    return None

  def guard(self, statement):
    key = id(statement)
    if key not in self.guards:
      self.guards[key] = statement, self._guard(statement)
    return self.guards[key][1]

  def _guard(self, statement):
    scope = self.lexical.for_statement(statement)
    if isinstance(statement, I.If):
      return self.entry_guard(expand_definitions(statement.condition, scope.definitions))
    if isinstance(statement, I.UnrolledFor):
      statement = statement.loop
    step = expand_definitions(statement.step, scope.definitions)
    increment = I.constant(step)
    if type(increment) is not int and not positive_extent(step, self.catalog):
      return None
    start, stop = (expand_definitions(v, scope.definitions) for v in (statement.start, statement.stop))
    activity = self.domain(scope).loop_activity(start, stop, ascending=increment is None or increment > 0)
    return None if activity is None else self.entry_guard(activity)

  def capacity_check(self, value):
    """Guard optional entry bounds so a tighter ceiling cannot introduce a trap."""
    if value not in self.entry_checks:
      self.entry_checks[value] = self._capacity_check(value)
    return self.entry_checks[value]

  def _capacity_check(self, value):
    # Cache geometry is process-wide, unlike lane queries that can depend on
    # the kernel's execution mode. Reuse the geometry emitter's totality rule.
    if self.effects.speculatable(value) or (value.op == "cache_bytes" and total_geometry(value)):
      return I.literal(True)
    if value.op not in {"add", "sub", "mul", "min", "max", "floordiv", "ceildiv", "mod", "packing_size"}:
      return None
    if value.type.dtype != DT.int64 or any(arg.type.dtype != DT.int64 for arg in value.args):
      return None
    left, right = value.args
    checks = tuple(self.capacity_check(arg) for arg in value.args)
    if any(check is None for check in checks):
      return None
    safe = logical_join("and", *checks)
    if value.op in {"min", "max"}:
      return safe
    if value.op in {"floordiv", "ceildiv", "mod"}:
      return safe if positive_extent(right, self.catalog) else logical_join("and", safe, I.binary("gt", right, I.literal(0)))
    if value.op in {"add", "sub", "mul"} and self.checked_effects.overflow_safe(value):
      return safe
    kind, data = ("scratch_packing_fits", value.data) if value.op == "packing_size" else ("scratch_arithmetic_fits", value.op)
    return logical_join("and", safe, I.Expr(I.ScalarType(DT.bool_), kind, (left, right), data))

  def constant_ceiling(self, value):
    fact = self.effects.facts.infer(value)
    if fact is not None and 0 <= fact.lower <= fact.upper < DT.int64.integer_max:
      return I.literal(fact.upper)
    return None

  def intersect(self, first, second):
    if first is None or second is None or I.same_expr(first, second):
      return first if first is not None else second
    first_safe = self.capacity_check(first)
    second_safe = self.capacity_check(second)
    if second_safe is None:
      # A static ceiling can preserve a useful bound without evaluating its
      # original expression at the entry in a different execution mode.
      second = self.constant_ceiling(second)
      if second is None:
        return first
      second_safe = I.literal(True)
    # Add a guarded candidate only when a total fallback exists. Joining
    # two partial bounds would require duplicating their nested branches.
    if I.constant(first_safe) is not True:
      if I.constant(second_safe) is not True:
        return first
      first, second, second_safe = second, first, first_safe
      if second_safe is None:
        second = self.constant_ceiling(second)
        if second is None:
          return first
        second_safe = I.literal(True)
    result = I.binary("min", first, second)
    if I.constant(second_safe) is not True:
      result = I.Expr(result.type, "where", (second_safe, result, first))
    # Both branches are safe under their own path. A parent expression can
    # reuse this result without opening its guards again.
    self.entry_checks[result] = I.literal(True)
    return result

  def upper(self, value, scope):
    key = value, scope
    if key not in self.memo:
      self.memo[key] = self._upper(value, scope)
    return self.memo[key]

  def _upper(self, value, scope):
    if self.entry.metadata(value):
      return I.binary("max", I.literal(0), value)
    # Preserve a clipped span's independent limits before a projection
    # introduces end-point arithmetic depending on the same moving origin.
    span = clipped_span(value)
    if span is None:
      structural = self._structural_upper(value, scope)
    else:
      requested, backing = (self.upper(part, scope) for part in (canonical_integer(span.requested), span.backing))
      structural = self.intersect(backing, requested)
      if structural is not None and span.step != 1:
        structural = I.binary("ceildiv", structural, I.literal(span.step))
    domain = self.domain(scope)
    endpoint = domain.extent_endpoint(value) if domain.bounds else None
    if endpoint is not None:
      # Projection can introduce redundant arms such as
      # min(INT64_MAX - 1 + lanes, tile - 1 + lanes). Scratch arithmetic
      # checks both inputs eagerly. Eliminate dominated bounds before
      # emitting them, without relaxing checks on the live expression.
      endpoint = simplify_ordered(canonical_integer(endpoint, distribute=False), domain.bounds)
      if not self.entry.metadata(endpoint):
        endpoint = None
    projected = None if endpoint is None else I.binary("max", I.literal(0), endpoint)
    if projected is None or structural is None:
      return projected if projected is not None else structural
    projected_check = self.capacity_check(projected)
    if I.constant(projected_check) is not True:
      if projected_check is not None and I.constant(self.capacity_check(structural)) is True:
        return self.intersect(structural, projected)
      # Use a proven numerical ceiling without moving its evaluation to the
      # entry, where a lane query could see a different streaming mode.
      bound = self.constant_ceiling(projected)
      if bound is None:
        return structural if I.constant(self.capacity_check(structural)) is True else projected
      projected = bound
    return self.intersect(projected, structural)

  def _structural_upper(self, value, scope):
    if value.op in {"local", "frozen"}:
      capture = self.lexical.capture(value.data, scope)
      if capture is not None:
        source, at = capture
        return self.upper(expand_definitions(source, at.definitions), at)
    if value.op == "packing_size":
      upper = tuple(self.upper(arg, scope) for arg in value.args)
      if all(arg is not None for arg in upper):
        return replace(value, args=upper)
    # Payload values may have an explicit ceiling independent of the
    # payload itself. Both selected arms must be bounded before reserving.
    args = value.args[1:] if value.op == "where" else value.args
    if (
      value.op in {"add", "min", "max", "where", "broadcast_dim"}
      and value.type.dtype == DT.int64
      and all(arg.type.dtype == DT.int64 for arg in args)
    ):
      parts = tuple(part for arg in args if (part := self.upper(arg, scope)) is not None)
      if value.op == "min" and parts:
        return parts[0] if len(parts) == 1 else self.intersect(*parts)
      if len(parts) == len(args) == 2:
        return I.binary("add" if value.op == "add" else "max", *parts)
    if value.op in {"floordiv", "ceildiv"} and value.type.dtype == DT.int64:
      numerator, divisor = value.args
      if self.entry.metadata(divisor) and positive_extent(divisor, self.catalog):
        upper = self.upper(numerator, scope)
        if upper is not None:
          return I.binary(value.op, upper, divisor)
    if value.op == "mul" and value.type.dtype == DT.int64:
      for index, factor in enumerate(value.args):
        if self.entry.metadata(factor) and nonnegative_extent(factor, self.catalog):
          upper = self.upper(value.args[1 - index], scope)
          if upper is not None:
            return I.binary("mul", upper, factor)
    if value.op == "sub" and value.type.dtype == DT.int64 and type(I.constant(value.args[1])) is int:
      first, second = value.args
      upper = self.upper(first, scope)
      if upper is not None:
        return I.binary("max", I.literal(0), I.binary("sub", upper, second))
    return self.constant_ceiling(value)

  def allocation(self, statement):
    scope = self.lexical.for_statement(statement)
    domain = self.domain(scope)
    if domain.empty():
      return ScratchCapacity((I.literal(0),), False)
    dimensions = statement.view.shape
    capacity = self.capacity(dimensions, statement=statement)
    if capacity is None:
      return None
    effects = ValueEffects(self.catalog, scope.value_facts(self.effects.facts.bindings))
    checked = False
    for extent in dimensions:
      value = expand_definitions(extent, scope.definitions)
      fact = effects.facts.infer(value)
      if not effects.speculatable(value) or (
        (fact is None or fact.lower < 0)
        and domain.predicate(I.binary("ge", value, I.literal(0))) is not True
      ):
        checked = True
        break
    return ScratchCapacity(capacity, checked)

  def capacity(self, shape, *, origin=None, statement=None):
    scope = self.lexical.for_statement(statement)
    if self.domain(scope).empty():
      return (I.literal(0),)

    def upper(extent):
      return self.upper(expand_definitions(extent, scope.definitions), scope)

    capacity = tuple(upper(extent) for extent in shape)
    # A clipped or transposed view cannot expose more elements per axis
    # than its mapped root. Snapshot storage uses the same logical shape.
    region = getattr(origin, "region", None)
    if (
      region is not None
      and len(shape) == len(origin.shape) == len(region.axes)
      and all(I.same_expr(a, b) for a, b in zip(shape, origin.shape))
    ):
      capacity = tuple(
        self.intersect(extent, upper(region.root_shape[axis]))
        if type(axis) is int and 0 <= axis < len(region.root_shape) and region.steps[axis] > 0 else extent
        for extent, axis in zip(capacity, region.axes)
      )
    return capacity if all(extent is not None for extent in capacity) else None
