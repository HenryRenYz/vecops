# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Composable per-row quantization and per-row/column dequantization."""

from .. import dsl as T


@T.func
def quantize(value, multipliers, zero_point):
  """FP32 affine map, then truncate/saturate into U8; NaN maps to zero.

  Multipliers broadcast per logical row and zero_point is shared. Multiply
  and add remain separate FP32 operations; use a distinct explicit producer
  when FMA or intermediate rounding is required. This helper does not change
  the behavior of ordinary user casts or recognize arbitrary affine DAGs.
  """
  value = T.as_value(value)
  T.static_assert(value.dtype == T.float32)
  affine = value * T.cast(T.as_value(multipliers), T.float32) + T.cast(T.as_value(zero_point), T.float32)
  bits = T.bitcast(affine, T.uint32)
  finite_or_infinite = T.where((bits & 2147483647) > 2139095040, 0.0, affine)
  return T.cast(T.max(0.0, T.min(255.0, finite_or_infinite)), T.uint8)


@T.func
def dequantize(value, row_scale, column_scale):
  """I32 -> FP32, then row-scale multiply, then column-scale multiply."""
  value = T.as_value(value)
  T.static_assert(value.dtype == T.int32)
  return T.cast(value, T.float32) * T.cast(T.as_value(row_scale), T.float32) * T.cast(T.as_value(column_scale), T.float32)
