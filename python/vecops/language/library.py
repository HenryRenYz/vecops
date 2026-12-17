# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Visible DSL algorithms; no opaque C++ operator calls.

Load with the desired accumulation dtype first. Layernorm uses centered
variance by default; softmax subtracts the maximum. Large tiles stream; the
compiler may cache reused expensive expressions instead of recomputing them.
"""

from . import dsl as T
from ._library.attention import (
  alloc_attention_kv,
  pack_attention_blocks,
  pack_attention_kv_tile,
  pack_shared_attention_kv,
  plan_shared_attention_kv,
  prepare_attention_key_mask,
  scaled_dot_product_attention,
  shared_attention_kv_views,
)
from ._library.batched_matmul import batched_matmul
from ._library.math import layernorm_axis, layernorm_row, rmsnorm, sigmoid, silu, softmax
from ._library.packing import pack_b_compensated
from ._library.registers import pack_interleave, transpose_registers
from ._library.runtime_quant_int8 import dequantize as dequantize_per_row_column
from ._library.runtime_quant_int8 import quantize as quantize_per_row_u8

__all__ = [
  "batched_matmul",
  "dequantize_per_row_column",
  "layernorm",
  "pack_attention_blocks",
  "pack_interleave",
  "pack_b_compensated",
  "prepare_attention_key_mask",
  "quantize_per_row_u8",
  "rmsnorm",
  "scaled_dot_product_attention",
  "alloc_attention_kv",
  "pack_attention_kv_tile",
  "pack_shared_attention_kv",
  "plan_shared_attention_kv",
  "shared_attention_kv_views",
  "sigmoid",
  "silu",
  "softmax",
  "transpose_copy",
  "transpose_registers",
]


@T.func
def _norm_parameter(parameter, shape, axis, dtype):
  parameter = T.cast(T.as_value(parameter), dtype)
  if len(parameter.shape) == 1:
    for _ in T.unroll(len(shape) - axis - 1):
      parameter = T.expand_dims(parameter, -1)
  offset = len(shape) - len(parameter.shape)
  T.static_assert(offset >= 0)
  for i in T.unroll(len(parameter.shape)):
    assert parameter.shape[i] == 1 or parameter.shape[i] == shape[offset + i], "layernorm parameter shape mismatch"
  return parameter


@T.func
def layernorm(x, *, axis=-1, scale=None, bias=None, compute_dtype=None, eps=1e-5,
              variance="centered", unroll=2, fused_moments=False, affine="separate"):
  """Normalize one axis, then apply optional scale and bias in the compute dtype.

  Rank-one parameters align with the normalized axis. Higher-rank parameters
  use trailing-axis broadcasting, and scalar parameters apply to every lane.
  The result computes in float32 by default, preserving float64 input.
  In moments mode fused_moments rounds the square and its accumulation once.
  Set affine="fused" with both scale and bias for one affine rounding.
  """
  x = T.as_value(x)
  if compute_dtype is None:
    if x.dtype != T.float32 and x.dtype != T.float64:
      x = T.cast(x, T.float32)
  else:
    x = T.cast(x, compute_dtype)
    T.static_assert(x.dtype == T.float32 or x.dtype == T.float64)
  rank = len(x.shape)
  T.static_assert(rank >= 1 and -rank <= axis and axis < rank)
  axis = axis % rank
  if rank == 2 and axis == 1:
    result = T.map_rows(layernorm_row, x, eps=eps, variance=variance, unroll=unroll, fused_moments=fused_moments)
  else:
    result = layernorm_axis(x, axis=axis, eps=eps, variance=variance, unroll=unroll, fused_moments=fused_moments)
  if affine == "fused":
    T.static_assert(scale is not None and bias is not None, "fused layernorm affine requires scale and bias")
    result = T.fmadd(result, _norm_parameter(scale, x.shape, axis, x.dtype),
                     _norm_parameter(bias, x.shape, axis, x.dtype))
  else:
    T.static_assert(affine == "separate", "invalid layernorm affine policy")
    if scale is not None:
      result = result * _norm_parameter(scale, x.shape, axis, x.dtype)
    if bias is not None:
      result = result + _norm_parameter(bias, x.shape, axis, x.dtype)
  return result


@T.func
def transpose_copy(source, destination, *, compute_dtype=None, implementation="auto"):
  """Transpose two memory axes with fused boundary conversion.

  CPU lowering specializes shape/dtype/layout into register butterflies or
  SME ZA moves; unusual strides retain gather/scatter. This helper is rank 2;
  automatic store planning also handles leading batch axes. `transpose`
  itself remains a zero-copy view operation.
  `implementation='vector'/'sme'/'gather'` is an explicit backend override.
  """
  T.static_assert(len(source.shape) == 2)
  T.static_assert(len(destination.shape) == 2)
  if (
    implementation != "sme"
    and (source.shape[0] == 1 or source.shape[1] == 1)
    and source.strides[1] == 1
    and source.strides[0] == source.shape[1]
    and destination.strides[1] == 1
    and destination.strides[0] == destination.shape[1]
  ):
    # A dense single-row/column transpose has identical linear order. Avoid
    # both a register permutation and one-vector-per-output-row traversal.
    if compute_dtype is None:
      T.copy(
        T.reshape(source, (source.shape[0] * source.shape[1],)),
        T.reshape(destination, (destination.shape[0] * destination.shape[1],)),
      )
    else:
      T.store(
        T.reshape(destination, (destination.shape[0] * destination.shape[1],)),
        T.load(T.reshape(source, (source.shape[0] * source.shape[1],)), dtype=compute_dtype),
      )
  else:
    if compute_dtype is None:
      T.copy(T.transpose(source), destination, implementation=implementation)
    else:
      T.store(destination, T.load(T.transpose(source), dtype=compute_dtype), implementation=implementation)
