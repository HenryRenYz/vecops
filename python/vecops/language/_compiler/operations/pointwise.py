# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Type and option contracts for same-shape scalar and vector operations."""

from __future__ import annotations

from dataclasses import dataclass

from ..._dtype import DType


@dataclass(frozen=True)
class Pointwise:
  """One result, preserving the common broadcast geometry of its operands."""

  domain: str = "numeric"
  predicate: bool = False
  count_operand: int | None = None
  masked: bool = False
  assumptions: bool = False
  subnormals: DType | str | None = None

  def __post_init__(self):
    if self.domain not in {"numeric", "floating", "integer", "predicate"}:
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


def normalize_assumptions(value):
  """Normalize string flags or closed, numeric intervals to immutable facts."""
  if value is None:
    return ()
  if isinstance(value, str) or (
    isinstance(value, tuple) and len(value) == 2 and all(type(v) in {int, float} for v in value)
  ):
    value = (value,)
  if not isinstance(value, tuple) or not value:
    raise ValueError("assume expects a floating-point fact or a tuple of facts")
  result = []
  for fact in value:
    if (
      isinstance(fact, str)
      and fact in {"no_nan", "finite", "nonpositive_or_nan"}
      or (
        isinstance(fact, tuple)
        and len(fact) == 2
        and all(type(v) in {int, float} for v in fact)
        and fact[0] <= fact[1]
        and all(type(v) is not int or abs(v) < 1 << 53 for v in fact)
      )
    ):
      result.append(fact)
    else:
      raise ValueError("invalid floating-point assumption")
  return tuple(dict.fromkeys(result))
