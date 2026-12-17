# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Stable, composable AF3-style math; no opaque native operator calls."""

from .. import dsl as T

@T.func
def softmax_inverse(denominator, accuracy="strict"):
  """Softmax's normalization factor in the accumulation dtype.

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
def sigmoid(x, *, exp_accuracy="fast"):
  """Stable sigmoid with one nonpositive exponential and one division.

  Small-float inputs compute in float32 and a surrounding cast controls storage.
  NaNs propagate, infinities map to 0 and 1, and both signed zeros map to 1/2.
  The exponential uses the requested accuracy, including its subnormal behavior.
  """
  x = T.as_value(x)
  if x.dtype == T.float16 or x.dtype == T.bfloat16:
    x = T.cast(x, T.float32)
  one = T.cast(1, x.dtype)
  exponent = T.exp(-T.abs(x), accuracy=exp_accuracy)
  positive = one / (one + exponent)
  return T.where(x >= 0, positive, exponent * positive)


@T.func
def silu(x, *, exp_accuracy="fast"):
  """Multiply by stable sigmoid, including IEEE NaN for negative infinity."""
  x = T.as_value(x)
  return x * sigmoid(x, exp_accuracy=exp_accuracy)


@T.func
def _inverse_std(variance, x, axis, eps):
  stabilized = variance + T.cast(eps, x.dtype)
  if len(x.shape) == 1:
    # Keep the row statistic scalar so the epilogue broadcasts the result
    # instead of evaluating a broadcast rsqrt in each channel group.
    return T.rsqrt(stabilized)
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
def _softmax_axis(scores, *, axis, exp_accuracy, inverse_accuracy, unroll, all_masked_zero):
  row_maximum = T.reduce_max(scores, axis=axis, unroll=unroll)
  if all_masked_zero:
    maximum = T.where(row_maximum == T.cast(-scores.dtype.inf, scores.dtype),
                      T.cast(0, scores.dtype), row_maximum)
  else:
    maximum = row_maximum
  if len(scores.shape) > 1:
    maximum = T.expand_dims(maximum, axis)
  exponent = T.exp(scores - maximum, accuracy=exp_accuracy, assume=T.fp.nonpositive_or_nan)
  total = T.reduce_add(exponent, axis=axis, unroll=unroll)
  if all_masked_zero:
    denominator = T.where(total > T.cast(0, scores.dtype), total, T.cast(1, scores.dtype))
  else:
    denominator = total
  inverse = softmax_inverse(denominator, accuracy=inverse_accuracy)
  if len(scores.shape) > 1:
    inverse = T.expand_dims(inverse, axis)
  return exponent * inverse


@T.func
def _softmax_row(scores, *, exp_accuracy, inverse_accuracy, unroll, all_masked_zero):
  return _softmax_axis(scores, axis=0, exp_accuracy=exp_accuracy, inverse_accuracy=inverse_accuracy,
                       unroll=unroll, all_masked_zero=all_masked_zero)


@T.func
def _online_softmax_row(scores, *, exp_accuracy, inverse_accuracy, unroll, all_masked_zero):
  width = scores.shape[0]
  block_width = 256 // scores.dtype.itemsize
  blocks = T.ceildiv(width, block_width)
  cache = T.alloc((width,), dtype=scores.dtype)
  maxima = T.alloc((blocks,), dtype=scores.dtype)
  sums = T.alloc((blocks,), dtype=scores.dtype)
  zero = T.cast(0, scores.dtype)
  negative_infinity = T.cast(-scores.dtype.inf, scores.dtype)
  for block in T.serial(blocks, unroll=1):
    begin = block * block_width
    end = T.min(begin + block_width, width)
    T.store(cache[begin:end], scores[begin:end])
    values = T.load(cache[begin:end])
    maximum = T.reduce_max(values, unroll=unroll)
    exponent = T.exp(values - T.where(maximum == negative_infinity, zero, maximum),
                     accuracy=exp_accuracy, assume=T.fp.nonpositive_or_nan)
    T.store(maxima[block], maximum)
    T.store(sums[block], T.reduce_add(exponent, unroll=unroll))
    T.store(cache[begin:end], exponent)
  maximum = T.reduce_max(T.load(maxima), unroll=unroll)
  correction = T.exp(T.load(maxima) - T.where(maximum == negative_infinity, zero, maximum),
                     accuracy=exp_accuracy, assume=T.fp.nonpositive_or_nan)
  total = T.reduce_add(correction * T.load(sums), unroll=unroll)
  if T.isfinite(maximum) and T.isfinite(total) and total > zero:
    T.store(maxima, correction * softmax_inverse(total, accuracy=inverse_accuracy))
    for block in T.serial(blocks, unroll=1):
      begin = block * block_width
      end = T.min(begin + block_width, width)
      T.store(cache[begin:end], T.load(cache[begin:end]) * T.load(maxima[block]))
  else:
    T.store(cache, _softmax_row(scores, exp_accuracy=exp_accuracy, inverse_accuracy=inverse_accuracy,
                                unroll=unroll, all_masked_zero=all_masked_zero))
  return T.load(cache)


@T.func
def _online_softmax(scores, *, axis, exp_accuracy, inverse_accuracy, unroll, all_masked_zero):
  rank = len(scores.shape)
  if rank == 1:
    return _online_softmax_row(scores, exp_accuracy=exp_accuracy, inverse_accuracy=inverse_accuracy,
                               unroll=unroll, all_masked_zero=all_masked_zero)
  order = ()
  inverse_order = ()
  for i in T.unroll(rank):
    if i != axis:
      order = order + (i,)
    inverse_order = inverse_order + (i if i < axis else rank - 1 if i == axis else i - 1,)
  order = order + (axis,)
  ordered = T.transpose(scores, axes=order)
  rows = T.shape_product(ordered.shape[:-1])
  matrix = T.reshape(ordered, (rows, ordered.shape[-1]))
  normalized = T.alloc(matrix.shape, dtype=scores.dtype)
  for row in T.serial(rows, unroll=1):
    output = _online_softmax_row(matrix[row, :], exp_accuracy=exp_accuracy, inverse_accuracy=inverse_accuracy,
                                unroll=unroll, all_masked_zero=all_masked_zero)
    T.store(normalized[row, :], output)
  return T.transpose(T.reshape(T.load(normalized), ordered.shape), axes=inverse_order)


@T.func
def _softmax_input(x, compute_dtype):
  x = T.as_value(x)
  if compute_dtype is not None:
    compute_dtype = T.DType(compute_dtype)
    T.static_assert(compute_dtype == T.float32 or compute_dtype == T.float64)
    x = T.cast(x, compute_dtype)
  elif x.dtype != T.float32 and x.dtype != T.float64:
    x = T.cast(x, T.float32)
  return x


@T.func
def softmax(x, mask=None, *, axis=-1, unroll=2, accuracy="strict", inverse_accuracy=None,
            compute_dtype=None, all_masked=None, strategy="stable"):
  """Normalize one axis with maximum subtraction in FP32 or FP64.

  The active logits must be finite. Negative infinity can mark an inactive
  entry before this call. A supplied mask uses boolean or nonzero truth semantics.
  Masked entries in a nonempty row yield zero. Fully masked rows yield zero
  with a mask and NaNs otherwise unless all_masked selects "zero" or "nan".

  Accuracy selects the exponential tier and defaults the normalization tier.
  Inverse accuracy "strict" uses ordinary division. "online" caches per-block
  exponentials and rebases them to the row maximum.
  """
  scores = _softmax_input(x, compute_dtype)
  rank = len(scores.shape)
  T.static_assert(rank >= 1 and -rank <= axis and axis < rank, "softmax axis is out of range")
  axis = axis % rank
  T.static_assert(strategy == "stable" or strategy == "online", "invalid softmax strategy")
  T.static_assert(all_masked is None or all_masked == "zero" or all_masked == "nan",
                  "invalid fully masked softmax policy")
  if all_masked is None:
    all_masked_zero = mask is not None
  else:
    all_masked_zero = all_masked == "zero"
  if inverse_accuracy is None:
    inverse_accuracy = accuracy
  if mask is not None:
    scores = T.where(T.as_predicate(mask), scores, T.cast(-scores.dtype.inf, scores.dtype))
  if strategy == "online":
    return _online_softmax(scores, axis=axis, exp_accuracy=accuracy, inverse_accuracy=inverse_accuracy,
                           unroll=unroll, all_masked_zero=all_masked_zero)
  if rank == 2 and axis == 1:
    return T.map_rows(_softmax_row, scores, exp_accuracy=accuracy, inverse_accuracy=inverse_accuracy,
                      unroll=unroll, all_masked_zero=all_masked_zero)
  return _softmax_axis(scores, axis=axis, exp_accuracy=accuracy, inverse_accuracy=inverse_accuracy,
                       unroll=unroll, all_masked_zero=all_masked_zero)


@T.func
def rmsnorm_row(x, *, eps=1e-5, unroll=2):
  variance = T.reduce_add(x * x, unroll=unroll) / T.cast(x.shape[0], x.dtype)
  return x * _inverse_std(variance, x, 0, eps)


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
