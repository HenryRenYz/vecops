# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Matrix products retain operand DAGs, accumulator and packing provenance.

Logical B is [K,N], unlike the C++ operator's [N,K] convention. Packed
operands record that distinction explicitly; a physical buffer is never
mistaken for a dense logical tensor.
"""

from __future__ import annotations

from dataclasses import dataclass

from .types import Node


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
