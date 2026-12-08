# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Matrix products retain operand DAGs, accumulator and packing provenance.

Logical B is [K,N], unlike the C++ operator's [N,K] convention. Packed
operands record that distinction explicitly; a physical buffer is never
mistaken for a dense logical tensor.
"""

from __future__ import annotations

from dataclasses import dataclass

from ... import _dtype as DT
from .kernel import Assert, Expr
from .types import Node, ScalarType


@dataclass(frozen=True)
class PackedView(Node):
  view: object
  shape: tuple
  side: str
  format: str
  # Logical panel origin; shape above still describes the original physical
  # packed ABI. Slicing must never recompute physical strides from panel sizes.
  origins: tuple = ()
  streaming_bytes: object | None = None


def packed_contract(packed, *, output=False):
  """Build the physical bounds check shared by producers and readers."""
  spatial, reduction = packed.shape if packed.side == "A" else packed.shape[::-1]
  count = Expr(ScalarType(DT.int64), "packing_size", (spatial, reduction), (packed.view.dtype, packed.format))
  args = (count,) if packed.streaming_bytes is None else (count, packed.streaming_bytes)
  check = Expr(ScalarType(DT.bool_), "packed_storage_valid", args, packed.view)
  direction = "output" if output else "input"
  return count, Assert(check, f"packed {direction} buffer too small or invalid storage layout")


@dataclass(frozen=True)
class Pack(Node):
  source: object
  destination: PackedView


@dataclass(frozen=True)
class DotOptions(Node):
  tiled: bool = False
  packing: str = "auto"
  implementation: str = "auto"
  block_m: int | None = None
  block_n: int | None = None
  block_k: int | None = None
