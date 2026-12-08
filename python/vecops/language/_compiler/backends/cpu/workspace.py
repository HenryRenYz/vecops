# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Classify replayable scratch without changing lexical storage identity."""

import re
from dataclasses import replace

from .... import _dtype as DT
from ... import ir as I
from ...analysis.affine import (
  canonical_integer,
  expand_definitions,
  interval_endpoint,
  metadata_reference,
  nonnegative_extent,
  positive_extent,
)
from ...analysis.effects import ValueEffects
from ...analysis.facts import ValueFacts
from ...ir.traversal import nodes, walk_unique
from ...operations import Trait


def team_capacity(statement):
  capacity = I.Expr(I.ScalarType(DT.int64), "worker_capacity")
  workers = I.constant(statement.workers)
  if type(workers) is int and workers > 0:
    return I.binary("min", capacity, I.literal(workers))
  return capacity


def _clipped_slice(value):
  """Recover the requested endpoints and backing extent of a clipped slice."""
  if value.op != "sub":
    return None
  end, start = value.args
  if end.op != "max" or start.op != "max":
    return None
  index = next((i for i, item in enumerate(end.args) if I.same_expr(item, start)), None)
  zero = next((i for i, item in enumerate(start.args) if I.constant(item) == 0), None)
  if index is None or zero is None:
    return None
  end, first = end.args[1 - index], start.args[1 - zero]
  if end.op != "min" or first.op != "min":
    return None
  for index, extent in enumerate(first.args):
    for position, candidate in enumerate(end.args):
      if I.same_expr(extent, candidate):
        return first.args[1 - index], end.args[1 - position], extent
  return None


class ScratchGeometry:
  """Capacity proof shared by declared, materialized and historical views."""

  def __init__(self, kernel, catalog):
    self.kernel = kernel
    self.catalog = catalog
    self.effects = ValueEffects(catalog, ValueFacts.from_kernel(kernel))
    self.definitions, self.ranges, self.memo = {}, {}, {}
    mutable, scopes = set(), []

    def add_range(name, lower, upper):
      previous = self.ranges.get(name)
      if previous is not None:
        if all(I.same_expr(a, b) for a, b in zip(previous, (lower, upper))):
          return
        lower = I.binary("min", previous[0], lower)
        upper = I.binary("max", previous[1], upper)
      self.ranges[name] = lower, upper

    for statement in nodes(kernel.body, skip=(I.Expr, I.View)):
      if isinstance(statement, I.Assign):
        if not statement.declare or statement.target in self.definitions:
          mutable.add(statement.target)
        else:
          self.definitions[statement.target] = statement.value
      elif isinstance(statement, (I.Grid, I.For, I.Team)):
        scopes.append(statement)
    for name in mutable:
      self.definitions.pop(name, None)
    for statement in scopes:
      if isinstance(statement, I.Grid):
        for name, extent in zip(statement.targets, statement.extents, strict=True):
          add_range(name, I.literal(0), I.binary("sub", extent, I.literal(1)))
      elif isinstance(statement, I.Team):
        capacity = team_capacity(statement)
        add_range(("raw", f"{statement.name}.worker_id()"), I.literal(0), I.binary("sub", capacity, I.literal(1)))
        add_range(("raw", f"{statement.name}.worker_count()"), I.literal(1), capacity)
      else:
        increment = expand_definitions(statement.step, self.definitions)
        step = I.constant(increment)
        if positive_extent(increment, catalog):
          add_range(statement.target, statement.start, I.binary("sub", statement.stop, I.literal(1)))
        elif type(step) is int and step < 0:
          add_range(statement.target, I.binary("add", statement.stop, I.literal(1)), statement.start)
    self.ranges = {
      name: tuple(expand_definitions(edge, self.definitions) for edge in endpoints)
      for name, endpoints in self.ranges.items()
      if name not in mutable
    }

  def metadata(self, value, *, scalar_arguments=False, stable_load=None):
    for expression in walk_unique(value):
      kind = expression.type
      if not isinstance(kind, I.ScalarType) or (not kind.dtype.is_integer and kind.dtype != DT.bool_):
        return False
      if expression.op in {"literal", "worker_capacity", "lanes", "streaming_lanes", "cache_bytes"}:
        continue
      if expression.op == "load" and stable_load is not None and stable_load(expression):
        continue
      if expression.op in {"local", "frozen"}:
        return False
      if expression.op == "symbol":
        binding = self.kernel.bindings.get(expression.data)
        if binding is None or binding.op != "raw" or not self.metadata(binding):
          return False
        continue
      if expression.op == "raw":
        if scalar_arguments and self.kernel.parameters.get(expression.data) == kind.dtype:
          continue
        match = isinstance(expression.data, str) and re.fullmatch(
          r"([A-Za-z_]\w*)\.(size|stride)\((\d+)\)", expression.data
        )
        annotation = self.kernel.parameters.get(match[1]) if match else None
        if not (hasattr(annotation, "shape") and int(match[3]) < len(annotation.shape)):
          return False
        continue
      if (
        not expression.args
        or self.catalog.get(expression).effects != "none"
        or self.catalog.has(
          expression, Trait.MEMORY_READ | Trait.REDUCTION | Trait.STATE_REFERENCE | Trait.UNSTABLE_EXTENT
        )
        or self.effects.owned_expressions(expression) != ()
      ):
        return False
    return True

  def dependencies(self, value):
    # An inner bound may depend on an outer induction variable. Freeze only
    # the variables reached by this view, in their original lexical order.
    def references(value):
      return {
        name
        for expression in nodes(value)
        if isinstance(expression, I.Expr) and (name := metadata_reference(expression)) in self.ranges
      }

    names = references(value)
    pending = list(names)
    while pending:
      name = pending.pop()
      extra = references(self.ranges[name]) - names
      names.update(extra)
      pending.extend(extra)
    return {name: bounds for name, bounds in self.ranges.items() if name in names}

  def entry_shape(self, shape, *, scalar_arguments=False):
    values = tuple(expand_definitions(extent, self.definitions) for extent in shape)
    return values if all(self.metadata(extent, scalar_arguments=scalar_arguments) for extent in values) else None

  def branch_guard(self, condition):
    """Use only total metadata tests when describing unexecuted branches."""
    condition = expand_definitions(condition, self.definitions)
    if self.metadata(condition) and all(
      value.op in {"literal", "raw", "symbol", "eq", "ne", "lt", "le", "gt", "ge", "and", "or", "not"}
      for value in walk_unique(condition)
    ):
      return condition
    return None

  def upper(self, original):
    if original in self.memo:
      return self.memo[original]
    value = expand_definitions(original, self.definitions)
    result = self._upper(value)
    self.memo[original] = result
    return result

  def _upper(self, value):
    if self.metadata(value):
      return I.binary("max", I.literal(0), value)
    if value.op == "packing_size":
      upper = tuple(self._upper(arg) for arg in value.args)
      if all(arg is not None for arg in upper):
        return replace(value, args=upper)
    span = _clipped_slice(value)
    if span is not None:
      start, stop, extent = span
      # Clipping to a nonnegative extent cannot widen the requested span.
      requested = self._upper(canonical_integer(I.binary("sub", stop, start)))
      backing = self._upper(extent)
      if requested is not None and backing is not None:
        return I.binary("min", requested, backing)
      if requested is not None or backing is not None:
        return requested if requested is not None else backing
    ranges = self.dependencies(value)
    if ranges:
      upper = interval_endpoint(value, ranges, upper=True)
      if upper is not None and self.metadata(upper):
        return I.binary("max", I.literal(0), upper)
    # Payload values may have an explicit ceiling independent of the
    # payload itself. Both selected arms must be bounded before reserving.
    args = value.args[1:] if value.op == "where" else value.args
    if (
      value.op in {"add", "min", "max", "where", "broadcast_dim"}
      and value.type.dtype == DT.int64
      and all(arg.type.dtype == DT.int64 for arg in args)
    ):
      parts = tuple(part for arg in args if (part := self._upper(arg)) is not None)
      if value.op == "min" and parts:
        return parts[0] if len(parts) == 1 else I.binary("min", *parts)
      if len(parts) == len(args) == 2:
        return I.binary("add" if value.op == "add" else "max", *parts)
    if value.op in {"floordiv", "ceildiv"} and value.type.dtype == DT.int64:
      numerator, divisor = value.args
      if self.metadata(divisor) and positive_extent(divisor, self.catalog):
        upper = self._upper(numerator)
        if upper is not None:
          return I.binary(value.op, upper, divisor)
    if value.op == "mul" and value.type.dtype == DT.int64:
      for index, factor in enumerate(value.args):
        if self.metadata(factor) and nonnegative_extent(factor, self.catalog):
          upper = self._upper(value.args[1 - index])
          if upper is not None:
            return I.binary("mul", upper, factor)
    if value.op == "sub" and value.type.dtype == DT.int64 and type(I.constant(value.args[1])) is int:
      first, second = value.args
      upper = self._upper(first)
      if upper is not None:
        return I.binary("max", I.literal(0), I.binary("sub", upper, second))
    facts = self.effects.facts.infer(value)
    if facts is not None and 0 <= facts.upper < (1 << 63) - 1 and facts.lower >= 0:
      return I.literal(facts.upper)
    return None

  def capacity(self, shape, *, origin=None):
    capacity = tuple(self.upper(extent) for extent in shape)
    if all(extent is not None for extent in capacity):
      return capacity
    # A clipped or transposed view cannot expose more elements per axis
    # than its mapped root. Snapshot storage uses the same logical shape.
    region = getattr(origin, "region", None)
    if (
      region is not None
      and len(shape) == len(origin.shape) == len(region.axes)
      and all(I.same_expr(a, b) for a, b in zip(shape, origin.shape))
    ):
      backing = tuple(
        extent
        if extent is not None
        else self.upper(region.root_shape[axis])
        if type(axis) is int and 0 <= axis < len(region.root_shape)
        else None
        for extent, axis in zip(capacity, region.axes)
      )
      if all(extent is not None for extent in backing):
        return backing
    return None
