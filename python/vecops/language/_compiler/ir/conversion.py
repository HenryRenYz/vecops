# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Explicit numeric conversion semantics retained through vector scheduling."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ConversionPolicy:
  wrap: bool = False
  fits_destination: bool = False
  preserve_subnormals: bool = False
  unordered: bool = False


def unordered_conversion_geometry(value):
  """Return the complete destination descriptor independently of scheduling."""
  if value.op != "convert_policy" or not value.data.unordered:
    return None
  from .kernel import constant

  extent, = value.type.shape
  if extent.op == "lanes":
    basis, power = extent.data
    return True, power + value.type.dtype.itemsize.bit_length() - basis.itemsize.bit_length()
  return False, constant(extent)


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
