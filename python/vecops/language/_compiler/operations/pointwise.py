# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Type and option contracts for same-shape scalar and vector operations."""

from __future__ import annotations

from dataclasses import dataclass

from ... import fp
from ..._dtype import DType


FUSED_SIGNS = {
  "fmadd": (False, False),
  "fmsub": (False, True),
  "fnmadd": (True, False),
  "fnmsub": (True, True),
}


@dataclass(frozen=True)
class Pointwise:
  """One result, preserving the common broadcast geometry of its operands."""

  domain: str = "numeric"
  predicate: bool = False
  count_operand: int | None = None
  masked: bool = False
  assumptions: bool = False
  subnormals: DType | str | None = None
  integer_overflow: bool = False

  def __post_init__(self):
    if self.domain not in {"numeric", "floating", "fused", "integer", "predicate"}:
      raise ValueError("invalid pointwise operand domain")
    if self.subnormals not in (None, "strict", "all") and not isinstance(self.subnormals, DType):
      raise ValueError("invalid pointwise subnormal policy")


@dataclass(frozen=True)
class PointwiseOptions:
  """Static options. Runtime mask and inactive values are normal IR operands."""

  accuracy: str = "strict"
  assumptions: tuple = ()
  preserve_subnormals: bool = False
  masked: bool = False
  merge: bool = False
  overflow: str | None = None
  zero: bool = False


@dataclass(frozen=True)
class PointwiseCall:
  """An option-bearing arithmetic call, kept out of algebraic operator rewrites."""

  operation: str
  options: PointwiseOptions


def normalize_assumptions(value):
  if value is None:
    return ()
  facts = value if isinstance(value, tuple) else (value,)
  if not facts or any(not isinstance(fact, (fp.Special, fp.Interval, fp.OrNaN)) for fact in facts):
    raise ValueError("assume expects a T.fp fact or a tuple of T.fp facts")
  return tuple(dict.fromkeys(facts))


def interval_of(fact):
  return fact.interval if isinstance(fact, fp.OrNaN) else fact


def admits_zero(facts):
  """Whether a padded zero satisfies all facts supplied to a math CPO."""
  return all(isinstance(fact, fp.Special) or interval_of(fact).contains(0) for fact in facts)


def proves_nonpositive(facts):
  return any(
    isinstance(fact, (fp.Interval, fp.OrNaN)) and interval_of(fact).upper_value <= 0
    for fact in facts
  )
