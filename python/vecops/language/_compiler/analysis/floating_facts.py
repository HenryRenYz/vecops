# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Floating input facts on the stable scalar values seen by a guard."""

import math
import struct

from ... import _dtype as DT, fp
from .. import ir as I
from ..operations.pointwise import interval_of


def scalar_name(value):
  if (
    type(value) is I.Expr and isinstance(value.type, I.ScalarType)
    and value.type.dtype.is_floating
    and value.op in {"local", "frozen"} and not value.args and type(value.data) is str
  ):
    return value.data
  return None


def _bound(value, dtype):
  if value.op == "cast" and value.type.dtype == dtype:
    value = value.args[0]
  if value.op != "literal" or type(value.data) not in (int, float):
    return None
  number = value.data
  if type(number) is int and abs(number) >= 1 << 53 or math.isnan(number):
    return None
  # Attaching a fact requires the exact comparison threshold. Leave a
  # nonrepresentable literal to the ordinary assertion code.
  try:
    if dtype == DT.float16:
      representable = struct.unpack("e", struct.pack("e", number))[0] == number
    elif dtype in (DT.float32, DT.bfloat16):
      bits = struct.pack(">f", number)
      representable = struct.unpack(">f", bits)[0] == number
      if dtype == DT.bfloat16:
        representable = representable and bits[2:] == b"\0\0"
    else:
      representable = True
  except (OverflowError, struct.error):
    return None
  return number if representable else None


def _comparison(condition, taken):
  left, right = condition.args
  operation = condition.op
  name = scalar_name(left)
  if name is None:
    left, right = right, left
    name = scalar_name(left)
    operation = {"lt": "gt", "le": "ge", "gt": "lt", "ge": "le"}.get(operation, operation)
  if name is None:
    return
  bound = _bound(right, left.type.dtype)
  if bound is None:
    return
  # A false ordered comparison can admit NaN. A false inequality is an
  # equality and a true inequality can admit NaN as well as both half-lines.
  allows_nan = not taken and operation in {"lt", "le", "gt", "ge"}
  if not taken:
    operation = {"lt": "ge", "le": "gt", "gt": "le", "ge": "lt", "eq": "ne", "ne": "eq"}[operation]
  infinity = math.inf
  if operation == "eq":
    interval = fp.interval(bound, bound)
  elif operation == "ne":
    return
  elif operation in {"lt", "le"}:
    interval = fp.interval(-infinity, bound, upper_open=operation == "lt" and bound != -infinity)
  else:
    interval = fp.interval(bound, infinity, lower_open=operation == "gt" and bound != infinity)
  yield name, fp.or_nan(interval) if allows_nan else interval


def _ranges(condition, taken):
  grouped = {}
  for name, fact in predicate_facts(condition, taken):
    grouped.setdefault(name, []).append(fact)
  for name, facts in grouped.items():
    intervals = [interval_of(fact) for fact in facts if isinstance(fact, (fp.Interval, fp.OrNaN))]
    if not intervals:
      continue
    lower = max(interval.lower for interval in intervals)
    upper = min(interval.upper for interval in intervals)
    lower_open = any(interval.lower == lower and interval.lower_open for interval in intervals)
    upper_open = any(interval.upper == upper and interval.upper_open for interval in intervals)
    if lower > upper or (lower == upper and (lower_open or upper_open)):
      continue
    allows_nan = all(isinstance(fact, fp.OrNaN) for fact in facts)
    yield name, (fp.interval(lower, upper, lower_open, upper_open), allows_nan)


def _nan_name(condition, taken):
  if condition.op == "not":
    return _nan_name(condition.args[0], not taken)
  if taken and condition.op == "isnan" and condition.data is None:
    return scalar_name(condition.args[0])
  return None


def _alternative(left, right, taken):
  left_ranges = dict(_ranges(left, taken))
  right_ranges = dict(_ranges(right, taken))
  for name in sorted(left_ranges.keys() & right_ranges.keys()):
    (a, a_nan), (b, b_nan) = left_ranges[name], right_ranges[name]
    lower, upper = min(a.lower, b.lower), max(a.upper, b.upper)
    lower_open = all(x.lower_open for x in (a, b) if x.lower == lower)
    upper_open = all(x.upper_open for x in (a, b) if x.upper == upper)
    combined = fp.interval(lower, upper, lower_open, upper_open)
    yield name, fp.or_nan(combined) if a_nan or b_nan else combined
  for branch, ranges in ((left, right_ranges), (right, left_ranges)):
    name = _nan_name(branch, taken)
    if name in ranges:
      yield name, fp.or_nan(ranges[name][0])


def predicate_facts(condition, taken=True):
  """Return facts established by an already executed scalar predicate edge."""
  if condition.op == "not":
    yield from predicate_facts(condition.args[0], not taken)
  elif condition.op == ("and" if taken else "or"):
    for argument in condition.args:
      yield from predicate_facts(argument, taken)
  elif condition.op == ("or" if taken else "and"):
    yield from _alternative(*condition.args, taken)
  elif condition.op == ("isfinite" if taken else "isnan") and condition.data is None:
    name = scalar_name(condition.args[0])
    if name is not None:
      yield name, fp.finite if taken else fp.no_nan
  elif condition.op in {"lt", "le", "gt", "ge", "eq", "ne"}:
    yield from _comparison(condition, taken)
