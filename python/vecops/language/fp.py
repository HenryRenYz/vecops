# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Immutable floating-point input facts for DSL assumptions."""

from dataclasses import dataclass
from enum import Enum
import math


class Special(Enum):
  NO_NAN = "no_nan"
  FINITE = "finite"


@dataclass(frozen=True)
class Dyadic:
  significand: int
  exponent: int

  def __post_init__(self):
    if (
      type(self.significand) is not int or abs(self.significand) >= 1 << 53
      or type(self.exponent) is not int or not -1074 <= self.exponent <= 971
    ):
      raise ValueError("dyadic requires a 53-bit significand and an exponent in [-1074, 971]")

  def value(self):
    return math.ldexp(self.significand, self.exponent)


def _endpoint(value):
  if isinstance(value, Dyadic):
    return value.value()
  if type(value) is float and not math.isnan(value):
    return value
  if type(value) is int:
    try:
      if float(value) == value:
        return value
    except OverflowError:
      pass
  raise ValueError("interval endpoints must be exact binary64 values, infinities or dyadics")


@dataclass(frozen=True)
class Interval:
  lower: int | float | Dyadic
  upper: int | float | Dyadic
  lower_open: bool = False
  upper_open: bool = False

  def __post_init__(self):
    lo, hi = _endpoint(self.lower), _endpoint(self.upper)
    if type(self.lower_open) is not bool or type(self.upper_open) is not bool:
      raise ValueError("interval endpoint flags must be boolean")
    if lo > hi or lo == hi and (self.lower_open or self.upper_open):
      raise ValueError("floating-point interval is empty")

  def contains(self, value):
    lo, hi = _endpoint(self.lower), _endpoint(self.upper)
    return (lo < value if self.lower_open else lo <= value) and (
      value < hi if self.upper_open else value <= hi
    )

  @property
  def lower_value(self):
    return _endpoint(self.lower)

  @property
  def upper_value(self):
    return _endpoint(self.upper)


@dataclass(frozen=True)
class OrNaN:
  interval: Interval

  def __post_init__(self):
    if not isinstance(self.interval, Interval):
      raise ValueError("or_nan requires an interval")


no_nan = Special.NO_NAN
finite = Special.FINITE
interval = Interval
dyadic = Dyadic
or_nan = OrNaN
nonpositive_or_nan = or_nan(interval(-math.inf, 0))
radians_pi_over_4 = interval(-float.fromhex("0x1.921fb54442d18p-1"), float.fromhex("0x1.921fb54442d18p-1"))
radians_pi_over_2 = interval(-float.fromhex("0x1.921fb54442d18p+0"), float.fromhex("0x1.921fb54442d18p+0"))
inf = math.inf

__all__ = [
  "dyadic", "finite", "inf", "interval", "no_nan", "nonpositive_or_nan", "or_nan",
  "radians_pi_over_2", "radians_pi_over_4",
]
