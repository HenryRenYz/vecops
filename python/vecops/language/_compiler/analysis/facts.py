# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Shared integer ranges/congruences from validated ABI metadata and value DAGs.

Arithmetic facts are retained only when the complete interval fits the result
dtype. No wraparound or signed-overflow assumption is used to justify a rewrite.
Facts describe values, not permission to drop their evaluation; callers must
independently check effects/traps. Floating values are deliberately unknown.
"""

import math
from dataclasses import dataclass
from functools import cache

from ... import _dtype as DT
from ...expr import Const, Dynamic, IntExpr
from ...types import TensorType
from .. import ir as I
from ..ir.traversal import walk_unique
from .view_footprints import clipped_span


@dataclass(frozen=True)
class IntegerFacts:
  lower: int
  upper: int
  divisor: int = 1
  residue: int = 0

  @property
  def constant(self):
    return self.lower if self.lower == self.upper else None

  def multiple_of(self, divisor):
    return divisor > 0 and (
      self.constant is not None
      and self.constant % divisor == 0
      or self.divisor % divisor == 0
      and self.residue % divisor == 0
    )

  def restrict(self, lower, upper, divisor=1, residue=0):
    """Intersect with an interval and, optionally, another residue class."""
    lower, upper = max(self.lower, lower), min(self.upper, upper)
    if lower > upper:
      return None
    if self.divisor == 0:
      return self if lower <= self.residue <= upper and self.residue % divisor == residue % divisor else None
    common = math.gcd(self.divisor, divisor)
    difference = residue - self.residue
    if difference % common:
      return None
    scale = divisor // common
    multiple = (difference // common * pow(self.divisor // common, -1, scale)) % scale if scale > 1 else 0
    modulus = self.divisor * scale
    offset = (self.residue + self.divisor * multiple) % modulus
    lower += (offset - lower) % modulus
    upper -= (upper - offset) % modulus
    return IntegerFacts(lower, upper, modulus, offset) if lower <= upper else None

  def hull(self, other):
    """Enclose either alternative using one interval and congruence."""
    first, second = self.constant, other.constant
    a, b = self.residue if first is None else first, other.residue if second is None else second
    divisor = math.gcd(self.divisor if first is None else 0, other.divisor if second is None else 0, a - b)
    return IntegerFacts(min(self.lower, other.lower), max(self.upper, other.upper), divisor, a % divisor if divisor else a)


@cache
def type_range(dtype):
  if dtype == DT.bool_:
    return IntegerFacts(0, 1)
  if dtype.is_integer:
    return IntegerFacts(dtype.integer_min, dtype.integer_max)
  return None


def _integer(value):
  value = value.value if isinstance(value, Const) else value
  return value if type(value) is int else None


def _abi_tensor_dimensions(kernel):
  for name, parameter in getattr(kernel, "parameters", {}).items():
    if type(parameter) is not TensorType or parameter.optional:
      continue
    for operation, dimensions in (("size", parameter.shape), ("stride", parameter.concrete_strides)):
      for axis, dimension in enumerate(dimensions):
        yield f"{name}.{operation}({axis})", dimension


def abi_metadata_constants(kernel):
  """Exact immutable int64 metadata guaranteed by validated tensor arguments.

  Observed dynamic dimensions, bounds and arbitrary raw expressions do not
  establish these equalities. Optional descriptors may be absent, so querying
  their metadata still requires the original presence check.
  """
  constants = {}
  for spelling, dimension in _abi_tensor_dimensions(kernel):
    value = dimension.compile_value if type(dimension) is IntExpr else _integer(dimension)
    if type(value) is int and -(1 << 63) <= value < 1 << 63:
      constants[spelling] = value
  return constants


def abi_metadata_aliases(kernel):
  """Express admitted dimensions in terms of their canonical ABI reads."""
  bindings = getattr(kernel, "bindings", {})
  aliases = {}

  def expression(dimension):
    value = _integer(dimension)
    if value is not None:
      return I.literal(value)
    if isinstance(dimension, Dynamic):
      binding = bindings.get(dimension.name)
      return binding if binding is not None and binding.op == "raw" and not binding.args else None
    if isinstance(dimension, IntExpr):
      left, right = expression(dimension.left), expression(dimension.right)
      if left is not None and right is not None:
        return I.binary(dimension.op, left, right)
    return None

  for spelling, dimension in _abi_tensor_dimensions(kernel):
    if isinstance(dimension, (Dynamic, IntExpr)):
      canonical = expression(dimension)
      if canonical is not None:
        aliases[spelling] = canonical
  return aliases


class ValueFacts:
  """Program-point facts with DAG memoization and queried binding keys.

  ``queried`` includes absent bindings: adding a fact can invalidate a proof
  that previously lacked a local range or used a full ABI interval. A scope may preserve its
  caches only when none of the bindings queried since its last reset change.
  """

  def __init__(self, bindings=None):
    self.bindings = dict(bindings or {})
    self.memo = {}
    self.owned = {}
    self.queried = set()

  @classmethod
  def from_kernel(cls, kernel):
    bindings = {("raw", name): IntegerFacts(value, value, 0, value)
                for name, value in abi_metadata_constants(kernel).items()}

    dimensions = tuple(_abi_tensor_dimensions(kernel))
    for spelling, value in dimensions:
      if not isinstance(value, Dynamic) or not value.name:
        continue
      limits = type_range(DT.int64)
      lower, upper = _integer(value.lower), _integer(value.upper)
      alignment = _integer(value.alignment) or 1
      if alignment < 1:
        continue
      lower = max(limits.lower, lower if lower is not None else limits.lower,
                  0 if ".size(" in spelling else limits.lower)
      upper = min(limits.upper, upper if upper is not None else limits.upper)
      key = ("symbol", value.name)
      fact = bindings.get(key, limits).restrict(lower, upper, alignment)
      if fact is not None:
        bindings[key] = fact
    for spelling, dimension in dimensions:
      if isinstance(dimension, Dynamic) and ("symbol", dimension.name) in bindings:
        bindings["raw", spelling] = bindings["symbol", dimension.name]
    return cls(bindings)

  def infer(self, value):
    if id(value) in self.memo:
      return self.memo[id(value)]
    self.owned[id(value)] = value
    limits = type_range(value.type.dtype) if isinstance(value.type, I.ScalarType) else None
    result = None
    if limits is not None:
      if value.op == "literal" and type(value.data) in (int, bool) and limits.lower <= value.data <= limits.upper:
        result = IntegerFacts(int(value.data), int(value.data), 0, int(value.data))
      elif value.op in {"symbol", "raw", "local", "frozen"}:
        key = value.op, value.data
        self.queried.add(key)
        # ABI leaves have their declared runtime types. An auto local need
        # not: int8 + a Python integer executes as int64 in emitted C++.
        # Only an established definition may give a local a narrow range.
        result = self.bindings.get(key, limits if value.op in {"symbol", "raw"} else None)
        if result is not None and not limits.lower <= result.lower <= result.upper <= limits.upper:
          result = None
      elif value.op == "cache_bytes" and value.type.dtype == DT.int64:
        result = limits
      elif value.op == "lanes" and value.type.dtype == DT.int64:
        dtype, power = value.data
        if 0 <= power <= 62:
          scale = 1 << power
          # A native word is at most 256 bytes even when the streaming and
          # ordinary widths differ. Negative virtual scales can still trap.
          upper = (256 // dtype.itemsize) * scale
          if upper <= limits.upper:
            result = IntegerFacts(scale, upper, scale, 0)
      elif value.op == "streaming_lanes":
        key = value.op, value.data
        self.queried.add(key)
        result = self.bindings.get(key)
      elif value.op == "cast" and value.type.dtype.is_signed_integer:
        operand = value.args[0]
        fact = self.infer(operand)
        if fact is not None and limits.lower <= fact.lower <= fact.upper <= limits.upper:
          result = fact
      elif value.op == "not" and value.args[0].type.dtype == DT.bool_:
        fact = self.infer(value.args[0])
        if fact is not None and fact.constant is not None:
          opposite = 1 - fact.constant
          result = IntegerFacts(opposite, opposite, 0, opposite)
      elif value.op == "where" and value.type.dtype == DT.int64 and all(
        operand.type == value.type for operand in value.args[1:]
      ):
        predicate = self.infer(value.args[0])
        if predicate is not None and predicate.constant is not None:
          result = self.infer(value.args[1 if predicate.constant else 2])
        else:
          first, second = (self.infer(operand) for operand in value.args[1:])
          if first is not None and second is not None:
            result = first.hull(second)
      elif value.op == "neg" and value.args[0].type.dtype == DT.int64 and value.type.dtype == DT.int64:
        fact = self.infer(value.args[0])
        if fact is not None and limits.lower <= -fact.upper <= -fact.lower <= limits.upper:
          result = IntegerFacts(-fact.upper, -fact.lower, fact.divisor, -fact.residue)
      elif len(value.args) == 2 and self.integer_semantics_modeled(value):
        a, b = (self.infer(argument) for argument in value.args)
        if a is not None and b is not None:
          result = self.binary(value.op, a, b, limits)
          if result is not None and value.op == "sub" and value.args[0].op == value.args[1].op == "max":
            result = self._window_length(value, limits) or result
    self.memo[id(value)] = result
    return result

  def _window_length(self, value, limits):
    """For nonnegative s, width and E, length = min(width, max(0, E-s)).

    Keep the original evaluation and its overflow obligations. This is a
    numerical projection, independent of the number of inactive tiles.
    """
    span = clipped_span(value)
    if span is None or (width := span.window_width()) is None:
      return None
    start, size, limit = (self.infer(v) for v in (span.first, width, span.backing))
    if any(f is None or f.lower < 0 for f in (start, size, limit)):
      return None
    remaining = self.binary("sub", limit, start, limits)
    active = self.binary("max", IntegerFacts(0, 0), remaining, limits)
    return self.binary("min", size, active, limits)

  def integer_semantics_modeled(self, value):
    """Whether integer facts can preserve this operation's C++ conversions.

    Scalar integer promotion is not normalized in IR. In particular, usual
    signed/unsigned conversions cannot be replaced by mathematical integer
    comparisons, and typed min/division helpers convert their operands first.
    Check this before rewriting operands into literals, whose C++ type may
    differ from that of the original binding.
    """
    # Unsigned IR literals and auto locals need not execute in their nominal
    # unsigned type. Until that promotion is explicit, keep the whole scalar
    # expression rather than partially replacing its operands with literals.
    if isinstance(value.type, I.ScalarType) and value.type.dtype.is_unsigned_integer:
      return False
    operations = {"add", "sub", "mul", "min", "max", "floordiv", "ceildiv", "mod", "bit_and",
                  "lt", "le", "gt", "ge", "eq", "ne"}
    if value.op not in operations or len(value.args) != 2:
      return True
    if any(not isinstance(a.type, I.ScalarType) or type_range(a.type.dtype) is None for a in value.args):
      return False
    if any(a.type.dtype.is_unsigned_integer for a in value.args):
      return False
    if value.op in {"min", "max", "floordiv", "ceildiv", "mod"}:
      limits = type_range(value.type.dtype)
      arguments = tuple(self.infer(a) for a in value.args)
      return limits is not None and all(
        a is not None and limits.lower <= a.lower <= a.upper <= limits.upper for a in arguments
      )
    return True

  def ordered_operand(self, value):
    """Find the selected operand of an integer min/max from disjoint ranges."""
    if value.op not in {"min", "max"} or not self.integer_semantics_modeled(value):
      return None
    left, right = (self.infer(argument) for argument in value.args)
    if left is None or right is None:
      return None
    if left.upper <= right.lower:
      return int(value.op == "max")
    if right.upper <= left.lower:
      return int(value.op == "min")
    return None

  def arithmetic_fits(self, value):
    """Prove one integer operation fits, without signed or unsigned wrapping.

    Callers check children separately. An unknown interval is not a proof of
    safe arithmetic, even when a surrounding predicate has a constant range.
    """
    limits = type_range(value.type.dtype) if isinstance(value.type, I.ScalarType) else None
    if limits is None or value.op not in {"add", "sub", "mul", "neg"}:
      return True
    arguments = tuple(self.infer(argument) for argument in value.args)
    if not arguments or any(argument is None for argument in arguments):
      return False
    a = arguments[0]
    if value.op == "neg":
      lower, upper = -a.upper, -a.lower
    else:
      b = arguments[1]
      if value.op == "add":
        lower, upper = a.lower + b.lower, a.upper + b.upper
      elif value.op == "sub":
        lower, upper = a.lower - b.upper, a.upper - b.lower
      else:
        products = (a.lower * b.lower, a.lower * b.upper, a.upper * b.lower, a.upper * b.upper)
        lower, upper = min(products), max(products)
    return limits.lower <= lower <= upper <= limits.upper

  @staticmethod
  def binary(op, a, b, limits):
    lo, hi, divisor, residue = limits.lower, limits.upper, 1, 0
    if op in {"add", "sub"}:
      lo = a.lower + b.lower if op == "add" else a.lower - b.upper
      hi = a.upper + b.upper if op == "add" else a.upper - b.lower
      divisor = math.gcd(a.divisor, b.divisor)
      residue = a.residue + b.residue if op == "add" else a.residue - b.residue
    elif op == "mul":
      products = (a.lower * b.lower, a.lower * b.upper, a.upper * b.lower, a.upper * b.upper)
      lo, hi = min(products), max(products)
      am, ar = (0, a.constant) if a.constant is not None else (a.divisor, a.residue)
      bm, br = (0, b.constant) if b.constant is not None else (b.divisor, b.residue)
      divisor, residue = math.gcd(am * bm, am * br, bm * ar), ar * br
    elif op in {"min", "max"}:
      operation = min if op == "min" else max
      lo, hi = operation(a.lower, b.lower), operation(a.upper, b.upper)
      # Restrict each winning arm before joining. In min(B, E-i*B)
      # only the last residue below B can survive alongside B. This
      # handles partial grids and max(0, ...) without assuming coverage.
      if not limits.lower <= lo <= hi <= limits.upper:
        return None
      if a.upper <= b.lower:
        return a if op == "min" else b
      if b.upper <= a.lower:
        return b if op == "min" else a
      left, right = a.restrict(lo, hi), b.restrict(lo, hi)
      if left is None or right is None:
        return left or right
      return left.hull(right)
    elif op in {"floordiv", "ceildiv", "mod"}:
      if b.lower <= 0 <= b.upper:
        return None
      if op == "mod":
        if b.constant is not None:
          d = b.constant
          lo, hi = (0, d - 1) if d > 0 else (d + 1, 0)
          divisor, residue = math.gcd(a.divisor, abs(d)), a.residue % d
        else:
          lo, hi = (0, b.upper - 1) if b.lower > 0 else (b.lower + 1, 0)
      else:
        if a.lower <= limits.lower <= a.upper and b.lower <= -1 <= b.upper:
          return None
        endpoints = tuple(x // y if op == "floordiv" else -(-x // y)
                          for x in (a.lower, a.upper) for y in (b.lower, b.upper))
        lo, hi = min(endpoints), max(endpoints)
        if (b.constant is not None and 0 < a.upper - a.lower == a.divisor
            and (a.lower - a.residue) % a.divisor == 0):
          # Two feasible lengths. Map both through rounding before
          # joining, so padding cannot invent a third intermediate size.
          divisor, residue = hi - lo, lo
        elif b.constant is not None and a.divisor % abs(b.constant) == 0:
          divisor = a.divisor // abs(b.constant)
          residue = (a.residue // b.constant if op == "floordiv" else -(-a.residue // b.constant))
    elif op == "bit_and" and (a.constant is not None or b.constant is not None):
      value, mask = (a, b.constant) if b.constant is not None else (b, a.constant)
      if mask < 0:
        return None
      lo, hi = 0, mask
      known = value.divisor & -value.divisor
      if known == 0 or mask < known:
        lo = hi = value.residue & mask
    elif op in {"and", "or"}:
      short = int(op == "or")
      if any(fact.constant is not None and bool(fact.constant) == short for fact in (a, b)):
        lo = hi = short
      elif a.constant is not None and b.constant is not None:
        lo = hi = 1 - short
    elif op in {"lt", "le", "gt", "ge", "eq", "ne"}:
      outcome = None
      if op in {"lt", "le", "gt", "ge"}:
        x, y = (b, a) if op in {"gt", "ge"} else (a, b)
        inclusive = op in {"le", "ge"}
        if x.upper <= y.lower if inclusive else x.upper < y.lower:
          outcome = True
        elif x.lower > y.upper if inclusive else x.lower >= y.upper:
          outcome = False
      elif (a.upper < b.lower or b.upper < a.lower
            or (common := math.gcd(a.divisor, b.divisor)) and (a.residue - b.residue) % common):
        outcome = op == "ne"
      elif a.constant is not None and b.constant is not None:
        outcome = (a.constant == b.constant) == (op == "eq")
      if outcome is not None:
        lo = hi = int(outcome)
    else:
      return None
    if not limits.lower <= lo <= hi <= limits.upper:
      # The executable may have been promoted wider than its nominal IR
      # type. Its mathematical result is not bounded by that nominal type.
      return None
    return IntegerFacts(lo, hi, divisor, residue).restrict(lo, hi)

  def refinement(self, condition, *, taken=True, native_locals=False):
    changes = {}
    for key, fact in self._predicate_facts(condition, taken=taken, native_locals=native_locals):
      previous = changes.get(key, self.bindings.get(key, type_range(DT.int64)))
      narrowed = previous.restrict(fact.lower, fact.upper, fact.divisor or 1, fact.residue)
      if narrowed is not None and narrowed != previous:
        changes[key] = narrowed
    return changes

  def _predicate_facts(self, condition, *, taken=True, native_locals=False):
    """Return narrowed integer leaf facts on a successful boolean edge.

    Callers establish purity and that the referenced definitions are live at
    this site. A contradictory condition gives no new usable fact.
    Native metadata consumers may start an otherwise unknown local at the
    full signed int64 interval. Scalar codegen can require stricter type proof.
    """
    if condition.op == "not":
      return self._predicate_facts(condition.args[0], taken=not taken, native_locals=native_locals)
    if condition.op == ("and" if taken else "or"):
      return tuple(pair for arg in condition.args
                   for pair in self._predicate_facts(arg, taken=taken, native_locals=native_locals))
    if condition.op in {"and", "or"}:
      left, right = (self.refinement(a, taken=taken, native_locals=native_locals) for a in condition.args)
      # Either edge can establish the disjunction. A missing fact contributes
      # the incoming domain, so only keys narrowed by both edges matter.
      return tuple((key, fact.hull(right[key])) for key, fact in left.items() if key in right)
    inverted = {"lt": "ge", "le": "gt", "gt": "le", "ge": "lt", "eq": "ne", "ne": "eq"}
    op = condition.op
    if op not in inverted or not self.integer_semantics_modeled(condition):
      return ()
    if not taken:
      op = inverted[op]
    answer = []
    for position, value in enumerate(condition.args):
      predicate = op if position == 0 else {"lt": "gt", "le": "ge", "gt": "lt", "ge": "le"}.get(op, op)
      other = self.infer(condition.args[1 - position])
      if other is None or value.type.dtype != DT.int64:
        continue
      modulus = 1
      residue = 0
      if value.op == "mod" and predicate == "eq" and other.constant is not None:
        value, divisor = value.args
        modulus, residue = I.constant(divisor), other.constant
        if type(modulus) is not int or modulus <= 1 or not 0 <= residue < modulus:
          continue
      elif predicate == "ne":
        continue
      if value.op not in {"raw", "symbol", "local", "frozen"}:
        continue
      key = (value.op, value.data)
      fact = self.bindings.get(key)
      if fact is None:
        if not native_locals or value.op != "local":
          continue
        fact = type_range(DT.int64)
      if modulus != 1:
        lo, hi = fact.lower, fact.upper
      else:
        lo = other.lower + (predicate == "gt") if predicate in {"ge", "gt", "eq"} else fact.lower
        hi = other.upper - (predicate == "lt") if predicate in {"le", "lt", "eq"} else fact.upper
      narrowed = fact.restrict(lo, hi, modulus, residue)
      if narrowed is not None and narrowed != fact:
        answer.append((key, narrowed))
    return tuple(answer)


def geometry_inputs(kernel, bindings=None):
  """Reproject mutable ABI metadata before reusing lexical analyses."""
  ranks = tuple((name, len(getattr(arg, "shape", ()))) for name, arg in kernel.parameters.items())
  base = ValueFacts.from_kernel(kernel).bindings if bindings is None else dict(bindings)
  return ranks, tuple(kernel.bindings.items()), base


def grid_coordinate(upper):
  """Range inside an active grid only. An empty axis binds no coordinate."""
  if type(upper) is int and 0 < upper <= DT.int64.integer_max:
    return IntegerFacts(0, upper - 1)
  return None


def induction_facts(loop, facts):
  """Bound a canonical signed-native For inside its body, never after it.

  The caller proves stable/total bounds and no writes to the induction slot.
  The final increment must fit too: no overflow-based loop reasoning, even
  on the increment which would exit the loop.
  """
  step = facts.infer(loop.step)
  descending = type(literal := I.constant(loop.step)) is int and literal < 0
  if step is None or (step.upper >= 0 if descending else step.lower <= 0):
    return None
  limits = type_range(DT.int64)
  # uint64 comparisons against a negative native counter have different C++
  # promotions. Leave that mixed-sign domain unoptimized.
  if any(value.type.dtype == DT.uint64 for value in (loop.start, loop.stop, loop.step)):
    return None
  start, stop = facts.infer(loop.start), facts.infer(loop.stop)
  if start is None or stop is None or not limits.lower <= step.lower <= step.upper <= limits.upper:
    return None
  if not all(limits.lower <= value.lower <= value.upper <= limits.upper for value in (start, stop)):
    return None
  lower, upper = (stop.lower + 1, start.upper) if descending else (start.lower, stop.upper - 1)
  divisor = math.gcd(start.divisor, step.divisor, step.residue)
  residue = start.residue % divisor
  lower += (residue - lower) % divisor
  upper -= (upper - residue) % divisor
  if lower > upper or not limits.lower <= lower + step.lower <= upper + step.upper <= limits.upper:
    return None
  return IntegerFacts(lower, upper, divisor, residue)


@dataclass(frozen=True)
class ScalarAlias:
  value: I.Expr
  dependencies: frozenset


class ScalarAliases:
  """Lexical scalar equalities, separately versioned from interval facts.

  Callers prove exact integer types, effects and total arithmetic at definition
  and use. A dependency write invalidates recomputation, not the stored
  snapshot's independent interval. Missing alias lookups are memo dependencies
  too. Definitions retain shared Expr DAGs and never expand recursively at use.
  """

  max_nodes = 64
  max_dependencies = 64

  def __init__(self, records=None, versions=None):
    self.records = dict(records or {})
    self.versions = dict(versions or {})
    self.queried = set()
    self.dependents = {}
    for key, record in self.records.items():
      for dependency, _version in record.dependencies:
        self.dependents.setdefault(dependency, set()).add(key)

  def copy(self):
    return ScalarAliases(self.records, self.versions)

  @classmethod
  def bounded(cls, value):
    return all(index < cls.max_nodes for index, _node in enumerate(walk_unique(value)))

  def lookup(self, value):
    key = value.op, value.data
    self.queried.add(key)
    record = self.records.get(key)
    if record is not None and all(self.versions.get(name, 0) == version for name, version in record.dependencies):
      return record.value
    return None

  def dependencies(self, value):
    result = set()
    for node in walk_unique(value):
      if node.op in {"local", "frozen"}:
        key = node.op, node.data
        result.add((key, self.versions.get(key, 0)))
        record = self.records.get(key)
        if record is not None:
          result.update(record.dependencies)
        if len(result) > self.max_dependencies:
          # Refuse the equality instead of truncating a dependency. A long
          # copy chain can share one Expr yet accumulate unbounded versions.
          return None
    return frozenset(result)

  def write(self, names):
    keys = {(operation, name) for name in names for operation in ("local", "frozen")}
    invalid = keys | {owner for key in keys for owner in self.dependents.get(key, ())}
    changed = set()
    for key in invalid:
      record = self.records.pop(key, None)
      if record is not None:
        changed.add(key)
        for dependency, _version in record.dependencies:
          self.dependents[dependency].discard(key)
          if not self.dependents[dependency]:
            del self.dependents[dependency]
    for key in keys:
      self.versions[key] = self.versions.get(key, 0) + 1
    return changed

  def define(self, name, value, dependencies):
    assert len(dependencies) <= self.max_dependencies
    record = ScalarAlias(value, dependencies)
    keys = {("local", name), ("frozen", name)}
    assert not any(key in self.records for key in keys), "write must precede the new definition"
    for key in keys:
      self.records[key] = record
      for dependency, _version in dependencies:
        self.dependents.setdefault(dependency, set()).add(key)
    return keys
