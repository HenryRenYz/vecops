# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Explicit numeric conversion semantics retained through vector scheduling."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ConversionPolicy:
  wrap: bool = False
  fits_destination: bool = False
  preserve_subnormals: bool = False


@dataclass(frozen=True)
class LaneConversion:
  phase: int
  ratio: int
  narrowing: bool
  wrap: bool = False


@dataclass(frozen=True)
class MemoryHints:
  aligned: bool = False
  non_temporal: bool = False
  split: bool = False
