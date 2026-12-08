# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Backend-independent scalar, tile and logical vector types."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ... import _dtype as DT
if TYPE_CHECKING:
  from .kernel import Expr


class Node:
  """Marker for owned IR dataclasses, independent of their module location."""


@dataclass(frozen=True)
class ScalarType(Node):
  dtype: DT.DType
  # Only untyped Python literals are weak. Explicit casts, ABI arguments and
  # typed compiler literals remain strong specialization/computation values.
  # This is promotion metadata, not a storage dtype qualifier: semantic dtype
  # validation compares dtype, while mutable scalar slots drop the weak hint.
  weak: bool = False

  @property
  def is_predicate(self):
    return self.dtype == DT.bool_


@dataclass(frozen=True)
class TileType(Node):
  dtype: DT.DType
  shape: tuple[Expr, ...]
  mask: bool = False

  @property
  def is_predicate(self):
    return self.mask or self.dtype == DT.bool_


@dataclass(frozen=True)
class VectorTag(Node):
  """Logical tag, independent of the native Vec's representation limits."""

  N: int | None = None
  pow: int = 0
  domain: str = "simd"
  basis_dtype: DT.DType | None = None


@dataclass(frozen=True)
class VectorType(TileType):
  tag: VectorTag = field(default_factory=VectorTag)
