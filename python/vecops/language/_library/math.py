# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Stable, composable AF3-style math; no opaque native operator calls."""

from .. import dsl as T

NEGATIVE_INFINITY = float("-inf")


@T.func
def softmax_inverse(denominator, accuracy="strict"):
  """Softmax's scalar normalization factor in the accumulation dtype.

  Strict uses ordinary IEEE division of a dtype-typed one. Fast/Estimate
  retain the native reciprocal tier; explicit ``T.rcp`` is unaffected.
  """
  denominator = T.as_value(denominator)
  if accuracy == "strict":
    result = T.cast(1, denominator.dtype) / denominator
  else:
    result = T.rcp(denominator, accuracy=accuracy)
  return result


@T.func
def sigmoid(x, *, accuracy="fast"):
  """Stable sigmoid with one nonpositive exponential and one division.

  Small-float inputs compute in float32 and a surrounding cast controls storage.
  NaNs propagate, infinities map to 0 and 1, and both signed zeros map to 1/2.
  The exponential uses the requested accuracy, including its subnormal behavior.
  """
  x = T.as_value(x)
  if x.dtype == T.float16 or x.dtype == T.bfloat16:
    x = T.cast(x, T.float32)
  one = T.cast(1, x.dtype)
  exponent = T.exp_neg(-T.abs(x), accuracy=accuracy)
  positive = one / (one + exponent)
  return T.where(x >= 0, positive, exponent * positive)


@T.func
def silu(x, *, accuracy="fast"):
  """Multiply by stable sigmoid, including IEEE NaN for negative infinity."""
  x = T.as_value(x)
  return x * sigmoid(x, accuracy=accuracy)


@T.func
def _inverse_std(variance, x, axis, eps):
  stabilized = variance + T.cast(eps, x.dtype)
  if len(x.shape) == 1:
    # A singleton tile preserves the vector value through row writeback.
    return T.rsqrt(T.full((1,), stabilized, dtype=x.dtype))
  return T.expand_dims(T.rsqrt(stabilized), axis)


@T.func
def layernorm_row(x, *, eps=1e-5, variance="centered", unroll=2, fused_moments=False):
  """One visible statistics/elementwise algorithm for every row schedule."""
  return layernorm_axis(x, axis=0, eps=eps, variance=variance, unroll=unroll, fused_moments=fused_moments)


@T.func
def layernorm_axis(x, *, axis, eps, variance, unroll, fused_moments=False):
  count = x.shape[axis]
  inv_count = T.cast(1, x.dtype) / count
  mean = T.reduce_add(x, axis=axis, unroll=unroll) * inv_count
  if variance == "moments":
    if fused_moments:
      total_squared = T.reduce_sum_squares(x, axis=axis, unroll=unroll)
    else:
      total_squared = T.reduce_add(x * x, axis=axis, unroll=unroll)
    var = T.max(total_squared * inv_count - mean * mean, T.cast(0, x.dtype))
    if len(x.shape) > 1:
      mean = T.expand_dims(mean, axis)
    centered = x - mean
  else:
    T.static_assert(variance == "centered")
    T.static_assert(not fused_moments)
    if len(x.shape) > 1:
      mean = T.expand_dims(mean, axis)
    centered = x - mean
    var = T.reduce_add(centered * centered, axis=axis, unroll=unroll) * inv_count
  return centered * _inverse_std(var, x, axis, eps)


@T.func
def softmax_row(x, *, unroll=2, accuracy="strict"):
  maximum = T.reduce_max(x, unroll=unroll)
  exponent = T.exp_neg(x - maximum, accuracy=accuracy)
  denominator = T.reduce_add(exponent, unroll=unroll)
  inverse = softmax_inverse(denominator, accuracy=accuracy)
  return exponent * inverse


@T.func
def rmsnorm_row(x, *, eps=1e-5, unroll=2):
  variance = T.reduce_add(x * x, unroll=unroll) / T.cast(x.shape[0], x.dtype)
  return x * _inverse_std(variance, x, 0, eps)


@T.func
def masked_softmax_row(scores, *, accuracy="fast", unroll=2):
  maximum = T.reduce_max(scores, unroll=unroll)
  safe_maximum = T.where(maximum == T.cast(NEGATIVE_INFINITY, scores.dtype), T.cast(0, scores.dtype), maximum)
  probability = T.exp_neg(scores - safe_maximum, accuracy=accuracy)
  total = T.reduce_add(probability, unroll=unroll)
  safe_total = T.where(total > T.cast(0, scores.dtype), total, T.cast(1, scores.dtype))
  return probability * softmax_inverse(safe_total, accuracy=accuracy)


@T.func
def rmsnorm(x, *, eps=1e-5, axis=-1, unroll=2):
  x = T.as_value(x)
  if x.dtype == T.float16 or x.dtype == T.bfloat16:
    x = T.cast(x, T.float32)
  if len(x.shape) == 2 and (axis == -1 or axis == 1):
    return T.map_rows(rmsnorm_row, x, eps=eps, unroll=unroll)
  count = x.shape[axis]
  variance = T.reduce_add(x * x, axis=axis, unroll=unroll) / count
  return x * _inverse_std(variance, x, axis, eps)


@T.func
def masked_softmax(x, mask=None, *, axis=-1, accuracy="fast", unroll=2):
  """Finite-logit softmax; masked/empty rows produce zero, never 0/0.

  Numeric mask values use nonzero truth semantics. Mask/bias remain explicit
  expression operands, so callers can fuse them before a dot or store.
  """
  x = T.as_value(x)
  if x.dtype == T.float16 or x.dtype == T.bfloat16:
    x = T.cast(x, T.float32)
  if mask is None:
    valid = True
  else:
    # T.where already normalizes numeric truth values and preserves native
    # predicate tiles; comparing a predicate Vec to integer zero is invalid.
    valid = T.as_value(mask)
  negative_infinity = T.cast(NEGATIVE_INFINITY, x.dtype)
  scores = T.where(valid, x, negative_infinity)
  if len(x.shape) == 2 and (axis == -1 or axis == 1):
    return T.map_rows(masked_softmax_row, scores, accuracy=accuracy, unroll=unroll)
  maximum = T.reduce_max(scores, axis=axis, unroll=unroll)
  safe_maximum = T.where(maximum == negative_infinity, T.cast(0, x.dtype), maximum)
  if len(x.shape) > 1:
    safe_maximum = T.expand_dims(safe_maximum, axis)
  probability = T.where(valid, T.exp_neg(scores - safe_maximum, accuracy=accuracy), T.cast(0, x.dtype))
  total = T.reduce_add(probability, axis=axis, unroll=unroll)
  safe_total = T.where(total > 0, total, T.cast(1, x.dtype))
  if len(x.shape) > 1:
    safe_total = T.expand_dims(safe_total, axis)
  return probability / safe_total
