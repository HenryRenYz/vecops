# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Project lexical integer constraints onto values available at a boundary."""

from ... import _dtype as DT
from .. import ir as I
from ..ir.traversal import nodes
from .affine import (
  affine_contains,
  canonical_integer,
  compare_zero,
  interval_endpoint,
  logical_join,
  prove_order,
  simplify_ordered,
)


def local_references(value):
  """Include locals captured in shape, layout and provenance data."""
  return frozenset(
    expr.data for expr in nodes(value)
    if isinstance(expr, I.Expr) and expr.op in {"local", "frozen"}
  )


_negate = {"lt": "ge", "le": "gt", "gt": "le", "ge": "lt", "eq": "ne", "ne": "eq"}




class IterationConstraints:
  """A lexical set of inclusive integer bounds with dependent endpoints.

  Each coordinate's bounds can refer to preceding coordinates and inputs.
  An endpoint is a conservative bound for every reachable point. A
  sufficient predicate may certify a contract, but failure of that predicate
  never establishes a counterexample. A checked consumer can evaluate the
  original obligation on the exact domain when a proof is inconclusive.
  """

  def __init__(self, bounds):
    self.bounds = dict(bounds)
    self.endpoints = {}
    self.extent_endpoints = {}
    self.sufficient_conditions = {}
    self._empty = None

  def endpoint(self, value, *, upper):
    key = value, upper
    if key not in self.endpoints:
      endpoint = interval_endpoint(value, self.bounds, upper=upper)
      if endpoint is not None and affine_contains(endpoint, self.bounds, {}):
        endpoint = None
      self.endpoints[key] = endpoint
    return self.endpoints[key]

  def extent_endpoint(self, value):
    """Project integer geometry while retaining correlated lattice arms."""
    if value not in self.extent_endpoints:
      # Keep clamps intact until loop bounds prove a clipped origin equal to
      # its coordinate. Then distribute the remaining clip and cancel the
      # origin before projecting widths and their rounded quotients.
      compact = canonical_integer(value, distribute=False)
      normalized = canonical_integer(simplify_ordered(compact, self.bounds))
      bound = self.endpoint(normalized, upper=True)
      self.extent_endpoints[value] = bound if bound is not None else self.endpoint(value, upper=True)
    return self.extent_endpoints[value]

  def empty(self):
    if self._empty is None:
      preceding = {}
      self._empty = False
      for name, (lo, hi) in self.bounds.items():
        # An inconsistent inner range can be proved over a superset of the
        # outer domain. An expression referring forward cannot be projected.
        if not any(affine_contains(v, self.bounds.keys() - preceding.keys(), {}) for v in (lo, hi)):
          space = IterationConstraints(preceding)
          width = space.endpoint(I.binary("sub", hi, lo), upper=True)
          if width is not None and I.constant(compare_zero(width, "lt")) is True:
            self._empty = True
            break
        preceding[name] = lo, hi
    return self._empty

  def loop_activity(self, start, stop, *, ascending):
    """A necessary condition for the body to execute at least once."""
    if self.empty():
      return I.literal(False)
    if not affine_contains(start, self.bounds, {}) and not affine_contains(stop, self.bounds, {}):
      return I.binary("lt" if ascending else "gt", start, stop)
    distance = I.binary("sub", stop, start) if ascending else I.binary("sub", start, stop)
    upper = self.endpoint(distance, upper=True)
    return None if upper is None else compare_zero(upper, "gt")

  def loop_stop(self, start, stop, *, ascending):
    """Drop clamp arms that cannot contribute any point to the loop."""
    clamp, cannot_enter = ("max", "le") if ascending else ("min", "ge")
    while stop.op == clamp:
      first, second = stop.args
      for arm, keep in ((first, second), (second, first)):
        if self.predicate(I.binary(cannot_enter, arm, start)) is True:
          stop = keep
          break
      else:
        break
    return stop

  def sufficient(self, condition):
    """Return an invariant condition implying the obligation at every point."""
    if self.empty():
      return I.literal(True)
    return self._sufficient(condition)

  def _sufficient(self, condition, *, negate=False):
    key = condition, negate
    if key not in self.sufficient_conditions:
      self.sufficient_conditions[key] = self._derive_sufficient(condition, negate=negate)
    return self.sufficient_conditions[key]

  def _derive_sufficient(self, condition, *, negate):
    op = condition.op
    if op == "not":
      return self._sufficient(condition.args[0], negate=not negate)
    if op in {"and", "or"}:
      if negate:
        op = "and" if op == "or" else "or"
      first, second = (self._sufficient(arg, negate=negate) for arg in condition.args)
      if op == "or":
        return logical_join(op, first if first is not None else I.literal(False),
                      second if second is not None else I.literal(False))
      return None if first is None or second is None else logical_join(op, first, second)
    if op in _negate and all(
      isinstance(arg.type, I.ScalarType) and arg.type.dtype == DT.int64 for arg in condition.args
    ):
      op = _negate[op] if negate else op
      if not affine_contains(condition, self.bounds, {}):
        proof = compare_zero(I.binary("sub", *condition.args), op)
        if type(I.constant(proof)) is bool:
          return proof
        return I.binary(op, *condition.args)
      difference = I.binary("sub", *condition.args)
      if op in {"lt", "le", "gt", "ge"} and prove_order(difference, self.bounds, op=op):
        return I.literal(True)
      if op in {"lt", "le", "ne", "eq"}:
        hi = self.endpoint(difference, upper=True)
        below = None if hi is None else compare_zero(hi, "lt" if op == "ne" else "le" if op == "eq" else op)
        if op in {"le", "lt"}:
          return below
      if op in {"gt", "ge", "ne", "eq"}:
        lo = self.endpoint(difference, upper=False)
        above = None if lo is None else compare_zero(lo, "gt" if op == "ne" else "ge" if op == "eq" else op)
        if op in {"ge", "gt"}:
          return above
      if op == "ne":
        return above if below is None else below if above is None else logical_join("or", below, above)
      return None if below is None or above is None else logical_join("and", below, above)
    if affine_contains(condition, self.bounds, {}):
      return None
    if not negate:
      return condition
    literal = I.constant(condition)
    return I.literal(not literal) if type(literal) is bool else I.Expr(condition.type, "not", (condition,))

  def predicate(self, condition):
    """Return True for a proof, False for uniform violation, or None."""
    sufficient = self.sufficient(condition)
    if sufficient is not None and I.constant(sufficient) is True:
      return True
    opposite = self._sufficient(condition, negate=True)
    return False if opposite is not None and I.constant(opposite) is True else None
