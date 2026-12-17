# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-FileCopyrightText: 2026 HenryRenYz and af3-torchneo contributors
# SPDX-License-Identifier: MIT
"""SDPA composed from dot and reductions with bounded score storage."""

from .. import dsl as T


def plan_shared_attention_kv(*, batches, heads, queries, query_tile, keys, key_dim,
                             value_dim, storage, workers, workspace_bytes=None):
  """Choose how many writer tasks each K/V pair needs and its backing bytes.

  Query tasks that fit in one worker wave consume their sources directly.
  A single tile per head also has no reuse. When an execution supplies an
  explicit workspace limit, account for complete packed K and V
  panels across every batch and head before enabling sharing. The caller
  supplies the resolved packed B format used by the attention kernel.
  """
  from ...packing import packed_b_layout

  if min(batches, heads, keys, key_dim, value_dim, workers, query_tile) <= 0 or queries <= query_tile:
    return 0, 0
  tiles = (queries + query_tile - 1) // query_tile
  if batches * heads * tiles <= workers:
    return 0, 0
  key_bytes = packed_b_layout(keys, key_dim, storage).bytes
  value_bytes = packed_b_layout(value_dim, keys, storage).bytes
  backing_bytes = batches * heads * (key_bytes + value_bytes)
  # Compare bytes against repeated reads of the same logical operands. Skip
  # sharing when the padded backing alone costs more than those avoided reads.
  logical_bytes = batches * heads * keys * (key_dim + value_dim) * storage.dtype.itemsize
  if backing_bytes > (tiles - 1) * logical_bytes:
    return 0, backing_bytes
  if workspace_bytes is not None and backing_bytes > workspace_bytes:
    return 0, backing_bytes
  # With few heads, split the two independent panel writes to use idle workers.
  writers_per_head = 1 if workers <= batches * heads else 2
  return writers_per_head, backing_bytes


@T.func
def alloc_attention_kv(batches, heads, key_shape, value_shape, key_dtype, value_dtype, *, format):
  """Allocate whole K/V backing for one attention kernel's lifetime."""
  key_size = T.packed_size((key_shape[1], key_shape[0]), dtype=key_dtype, side="B", format=format)
  value_size = T.packed_size(value_shape, dtype=value_dtype, side="B", format=format)
  return (T.alloc((batches, heads, key_size), dtype=key_dtype),
          T.alloc((batches, heads, value_size), dtype=value_dtype))


@T.func
def pack_shared_attention_kv(key, value, *, format, groups):
  """Pack immutable [batch, head, token, dim] K/V once for all query tiles."""
  T.static_assert(len(key.shape) == 4 and len(value.shape) == 4)
  T.static_assert(groups == 1 or groups == 2)
  batches, heads, keys, key_dim = key.shape
  assert batches == value.shape[0] and heads == value.shape[1] and keys == value.shape[2]
  packed_key, packed_value = alloc_attention_kv(
    batches, heads, (keys, key_dim), (keys, value.shape[3]), key.dtype, value.dtype, format=format,
  )
  for batch, head, group in T.grid(batches, heads, groups):
    if groups == 1 or group == 0:
      T.pack_into(T.transpose(key[batch, head, :, :]), packed_key[batch, head, :], side="B", format=format)
    if groups == 1 or group == 1:
      T.pack_into(value[batch, head, :, :], packed_value[batch, head, :], side="B", format=format)
  return packed_key, packed_value


@T.func
def shared_attention_kv_views(backings, key_shape, value_shape, batch, head, *, format):
  """Read one head's packed operands after all producer tasks finish."""
  packed_key, packed_value = backings
  return (
    T.packed_view(packed_key[batch, head, :], (key_shape[1], key_shape[0]), side="B", format=format),
    T.packed_view(packed_value[batch, head, :], value_shape, side="B", format=format),
  )


@T.func
def pack_attention_kv_tile(key, value, packed_key, packed_value, *,
                           tile, tile_rows, keys, panel, k_tile, format):
  """Write one tile of a disjoint, panel-aligned projection directly to K/V backing."""
  key_dim, value_dim = key.shape[1], value.shape[1]
  active = key.shape[0]
  T.static_assert(tile_rows > 0 and panel > 0 and k_tile > 0)
  T.static_assert(tile_rows % panel == 0 and tile_rows % k_tile == 0)
  begin = tile * tile_rows
  assert tile >= 0 and begin < keys and active == T.min(tile_rows, keys - begin)
  assert value.shape[0] == active
  key_pitch = T.packed_size((key_dim, tile_rows), dtype=key.dtype, side="B", format=format)
  key_length = T.packed_size((key_dim, active), dtype=key.dtype, side="B", format=format)
  start = tile * key_pitch
  T.pack_into(T.transpose(key), packed_key[start:start + key_length], side="B", format=format)

  # V tiles own disjoint reduction intervals within each spatial panel.
  full_pitch = T.packed_size((keys, panel), dtype=value.dtype, side="B", format=format)
  tile_pitch = T.packed_size((tile_rows, panel), dtype=value.dtype, side="B", format=format)
  length = T.packed_size((active, panel), dtype=value.dtype, side="B", format=format)
  for column_panel in T.serial(T.ceildiv(value_dim, panel), unroll=1):
    first = column_panel * panel
    last = T.min(first + panel, value_dim)
    offset = column_panel * full_pitch + tile * tile_pitch
    T.pack_into(value[:, first:last], packed_value[offset:offset + length], side="B", format=format)


@T.func
def prepare_attention_key_mask(mask):
  """Prepare an unchanged key mask once for a series of query tiles.

  The returned view is for read-only use as `key_mask`. Targets with
  costly byte-to-predicate conversion may cache a word per Boolean lane.
  """
  if mask is not None and mask.dtype == T.bool_ and T._attention_schedule().widen_reused_key_mask:
    T.static_assert(len(mask.shape) == 1)
    words = T.alloc(mask.shape, dtype=T.int32)
    T.store(words, T.cast(T.load(mask), T.int32))
    return words
  return mask


@T.func
def pack_attention_blocks(key, value, *, block_k, format="auto", lazy=False):
  """Prepare reusable K/V panels, optionally filling them on first use.

  A lazy cache is private to one owner and one immutable K/V pair. Create it
  outside the query-tile loop and do not share it between concurrent tasks.
  """
  T.static_assert(len(key.shape) == 2 and len(value.shape) == 2 and block_k > 0)
  assert key.shape[0] == value.shape[0]
  count = T.ceildiv(key.shape[0], block_k)
  maximum_rows = T.min(key.shape[0], block_k)
  key_size = T.packed_size((key.shape[1], maximum_rows), dtype=key.dtype, side="B", format=format)
  value_size = T.packed_size((maximum_rows, value.shape[1]), dtype=value.dtype, side="B", format=format)
  packed_key = T.alloc((count, key_size), dtype=key.dtype)
  packed_value = T.alloc((count, value_size), dtype=value.dtype)
  if lazy:
    ready = T.alloc((count,), dtype=T.bool_)
    T.store(ready, False)
    return T._attention_blocks(key, value, packed_key, packed_value, ready, block_k, format)
  for block in T.serial(count):
    start = block * block_k
    end = start + block_k
    T.pack_into(T.transpose(key[start:end, :]), packed_key[block, :], side="B", format=format)
    T.pack_into(value[start:end, :], packed_value[block, :], side="B", format=format)
  return T._attention_blocks(key, value, packed_key, packed_value, None, block_k, format)


@T.func
def _attention_score_row(score, row, key_mask, query_mask, *, attention_mask, causal, query_offset, key_offset):
  scores = T.load(score[row, :])
  if key_mask is None:
    valid = scores == scores
  else:
    valid = _attention_keep(key_mask)
  if query_mask is not None:
    valid = valid & _attention_keep(query_mask[row])
  if attention_mask is not None:
    valid = valid & _attention_keep(attention_mask[row, :])
  if causal:
    valid = valid & (T.indices(scores.shape, axis=0) + key_offset <= row + query_offset)
  return scores, valid


@T.func
def _attention_keep(mask):
  return T.as_predicate(T.load(mask))


@T.func
def _attention_maximum(previous, block, negative_infinity, zero):
  updated = T.max(previous, block)
  return updated, T.where(updated == negative_infinity, zero, updated)


@T.func
def _materialized_probabilities(score, probability, denominator, *, accuracy,
                               scale=None, bias=None, key_mask=None, query_mask=None, attention_mask=None,
                               causal=False, query_offset=0, key_offset=0):
  """Normalize a complete score row before rounding its probabilities."""
  negative_infinity = T.cast(-score.dtype.inf, score.dtype)
  zero = T.cast(0, score.dtype)
  one = T.cast(1, score.dtype)
  for row in T.serial(score.shape[0], unroll=1):
    if scale is None:
      logits = T.load(score[row, :])
    else:
      logits, valid = _attention_score_row(
        score, row, key_mask, query_mask, attention_mask=attention_mask, causal=causal, query_offset=query_offset, key_offset=key_offset,
      )
      if bias is None:
        logits = logits * scale
      else:
        logits = T.fmadd(logits, scale, T.load(bias[row, :], dtype=score.dtype))
      logits = T.where(valid, logits, negative_infinity)
    maximum = T.reduce_max(logits, axis=0)
    weights = T.exp(logits - T.where(maximum == negative_infinity, zero, maximum), accuracy=accuracy, assume=T.fp.nonpositive_or_nan)
    total = T.reduce_add(weights, axis=0)
    T.store(probability[row, :], weights)
    T.store(denominator[row], T.where(total > zero, total, one))


@T.func
def _dense_materialized_attention(query, key, value, result, *, scale, bias, key_mask, query_mask, attention_mask,
                                  causal, query_offset, key_offset, acc_dtype, probability_dtype,
                                  accuracy, implementation, packed_kv):
  rows, keys = query.shape[0], key.shape[0]
  score = T.alloc((rows, keys), dtype=acc_dtype)
  probability = T.alloc(score.shape, dtype=probability_dtype)
  denominator = T.alloc((rows,), dtype=acc_dtype)
  k = T.transpose(key) if packed_kv is None else packed_kv[0]
  v = value if packed_kv is None else packed_kv[1]
  T.store(score, T.dot(query, k, acc_dtype=acc_dtype, implementation=implementation))
  _materialized_probabilities(score, probability, denominator, accuracy=accuracy, scale=scale,
                              bias=bias, key_mask=key_mask, query_mask=query_mask, attention_mask=attention_mask,
                              causal=causal, query_offset=query_offset, key_offset=key_offset)
  update = T.dot(probability, v, acc_dtype=acc_dtype, implementation=implementation)
  T.store(result, update / T.expand_dims(T.load(denominator), 1))


@T.func
def _update_attention_rows(score, probability, maximum, denominator, correction, *,
                           scale, bias, key_mask, query_mask, causal, query_offset, key_offset, accuracy, attention_mask=None):
  """Decorate QK scores where the maximum and probability consume them."""
  dtype = score.dtype
  zero = T.cast(0, dtype)
  negative_infinity = T.cast(-dtype.inf, dtype)
  for row in T.serial(score.shape[0], unroll=1):
    scores, valid = _attention_score_row(
      score, row, key_mask, query_mask, attention_mask=attention_mask, causal=causal, query_offset=query_offset, key_offset=key_offset,
    )
    if bias is None:
      scores = scores * scale
    else:
      scores = T.fmadd(scores, scale, T.load(bias[row, :], dtype=dtype))
    block_maximum = T.reduce_max(T.where(valid, scores, negative_infinity), axis=0)
    previous_maximum = T.load(maximum[row])
    next_maximum, safe_maximum = _attention_maximum(previous_maximum, block_maximum, negative_infinity, zero)
    delta = previous_maximum - safe_maximum
    # An unchanged maximum gives the recurrence's exact multiplicative identity.
    rescale = T.where(
      previous_maximum == negative_infinity, zero,
      T.where(delta == zero, T.cast(1, dtype), T.exp(delta, accuracy=accuracy, assume=T.fp.nonpositive_or_nan)),
    )
    weights = T.exp(scores - safe_maximum, accuracy=accuracy, assume=T.fp.nonpositive_or_nan, mask=valid, zero=True)
    # Both sinks consume the FP score vector before probability is rounded.
    total = T.reduce_add(weights, axis=0)
    T.store(probability[row, :], weights)
    T.store(correction[row], rescale)
    T.store(denominator[row], T.fmadd(T.load(denominator[row]), rescale, total))
    T.store(maximum[row], next_maximum)


@T.func
def _update_attention_block(score, probability, maximum, denominator, correction, *,
                           scale, bias, key_mask, query_mask, causal, query_offset, key_offset, accuracy, attention_mask=None):
  """Decorate one QK row while folding its maximum, then form probabilities."""
  dtype = score.dtype
  zero = T.cast(0, dtype)
  negative_infinity = T.cast(-dtype.inf, dtype)
  for row in T.serial(score.shape[0], unroll=1):
    scores, valid = _attention_score_row(
      score, row, key_mask, query_mask, attention_mask=attention_mask, causal=causal, query_offset=query_offset, key_offset=key_offset,
    )
    scores = scores * scale
    if bias is not None:
      scores = scores + T.load(bias[row, :], dtype=dtype)
    if key_mask is None:
      valid = valid & (scores == scores)
    masked_scores = T.where(valid, scores, negative_infinity)
    block_maximum = T.reduce_max(masked_scores, axis=0)
    T.store(score[row, :], masked_scores)
    previous_maximum = T.load(maximum[row])
    next_maximum, safe_maximum = _attention_maximum(previous_maximum, block_maximum, negative_infinity, zero)
    delta = T.where(previous_maximum == negative_infinity, negative_infinity, previous_maximum - safe_maximum)
    T.store(correction[row], delta)
    T.store(maximum[row], next_maximum)
  # The recurrence is independent across query rows. Evaluate the exponent
  # over the whole row block so the native vector lanes do independent work.
  T.store(correction, T.exp(T.load(correction), accuracy=accuracy, assume=T.fp.nonpositive_or_nan))
  for row in T.serial(score.shape[0], unroll=1):
    scores = T.load(score[row, :])
    next_row_maximum = T.load(maximum[row])
    safe_row_maximum = T.where(next_row_maximum == negative_infinity, zero, next_row_maximum)
    weights = T.exp(scores - safe_row_maximum, accuracy=accuracy, assume=T.fp.nonpositive_or_nan)
    # Both sinks consume the FP score vector before probability is rounded.
    total = T.reduce_add(weights, axis=0)
    T.store(probability[row, :], weights)
    T.store(denominator[row], T.load(denominator[row]) * T.load(correction[row]) + total)


@T.func
def _attention_panels(query, key_tile, value_tile, packed_blocks, packed_query, packed_kv, *,
                      slot, block, begin, end, format):
  if packed_kv is not None:
    return query, packed_kv[0][:, begin:end], packed_kv[1][begin:end, :]
  if packed_blocks is None:
    return query, T.transpose(key_tile), value_tile
  packed_key, packed_value = packed_blocks.packed_key, packed_blocks.packed_value
  left = query
  if packed_query is not None:
    if slot == 0:
      T.pack_into(query, packed_query, side="A", format=format)
    ready = packed_blocks.ready
    if not T.load(ready[block]):
      T.pack_into(T.transpose(key_tile), packed_key[block, :], side="B", format=format)
      T.pack_into(value_tile, packed_value[block, :], side="B", format=format)
      T.store(ready[block], True)
    left = T.packed_view(packed_query, query.shape, side="A", format=format)
  key_panel = T.packed_view(packed_key[block, :], (key_tile.shape[1], key_tile.shape[0]),
                            side="B", format=format)
  value_panel = T.packed_view(packed_value[block, :], value_tile.shape, side="B", format=format)
  return left, key_panel, value_panel


@T.func
def _finish_assembled_attention(score, probability, denominator, selected, result, *,
                                assemble_packed, value_columns, packed_format, acc_dtype,
                                accuracy, implementation):
  _materialized_probabilities(score, probability, denominator, accuracy=accuracy)
  if assemble_packed:
    right = T.packed_view(selected, (score.shape[1], value_columns), side="B", format=packed_format)
  else:
    right = selected
  update = T.dot(probability, right, acc_dtype=acc_dtype, implementation=implementation)
  T.store(result, update / T.expand_dims(T.load(denominator), 1))


@T.func
def _assembled_attention(query, key, value, result, block_indices, packed_blocks, packed_query, packed_kv, *,
                         capacity, block_k, scale, bias, query_mask, key_mask, attention_mask, causal, query_offset,
                         key_offset, packed_format, acc_dtype, probability_dtype, accuracy, implementation,
                         assemble_packed):
  """Normalize a bounded set of sparse scores before a single PV product."""
  slots = block_indices.shape[0]
  blocks = T.ceildiv(key.shape[0], block_k)
  if assemble_packed:
    # Packed B stores a K span per spatial panel. Determine the final K pitch
    # before copying rows so early termination works for every panel.
    used = 0
    for slot in T.serial(slots, unroll=1):
      index = T.cast(T.load(block_indices[slot]), T.int64)
      if index < 0:
        break
      assert index < blocks, "attention block index out of range"
      used += 1
    slots = used
    span = T.packed_panel_width(value.dtype, format=packed_format)
    panels = T.ceildiv(value.shape[1], span)
    block_pitch = T.packed_size((block_k, span), dtype=value.dtype, side="B", format=packed_format)
    cached_values = packed_blocks.packed_value
    source_capacity = T.packed_size((T.min(block_k, key.shape[0]), span), dtype=value.dtype,
                                    side="B", format=packed_format)
    if slots > 0:
      assert cached_values.shape[1] >= panels * source_capacity and cached_values.strides[1] == 1, (
        "packed value buffer too small or invalid storage layout"
      )
    # Allocate from the descriptor bound. The live prefix supplies the
    # destination pitch without making workspace capacity depend on indices.
    packed_capacity = T.packed_size((capacity, value.shape[1]), dtype=value.dtype, side="B", format=packed_format)
    selected_buffer = T.alloc((packed_capacity,), dtype=value.dtype)
    selected_values = T.reshape(selected_buffer[:panels * slots * block_pitch], (panels, slots * block_pitch))
  else:
    selected_buffer = T.alloc((capacity, value.shape[1]), dtype=value.dtype)
    selected_values = selected_buffer
  score = T.alloc((query.shape[0], capacity), dtype=acc_dtype)
  probability = T.alloc(score.shape, dtype=probability_dtype)
  denominator = T.alloc((query.shape[0],), dtype=acc_dtype)
  negative_infinity = T.cast(-acc_dtype.inf, acc_dtype)
  cursor = 0
  for slot in T.serial(slots, unroll=1):
    block = T.cast(T.load(block_indices[slot]), T.int64)
    if block < 0:
      break
    assert block < blocks, "attention block index out of range"
    begin = block * block_k
    end = begin + block_k
    key_tile = key[begin:end, :]
    value_tile = value[begin:end, :]
    length = key_tile.shape[0]
    # Keep every slot aligned in the assembled product. Mask any unused
    # score columns and zero their value rows before the combined PV.
    offset = slot * block_k
    part = score[:, offset:offset + length]
    left, right, value_panel = _attention_panels(
      query, key_tile, value_tile, packed_blocks, packed_query, packed_kv,
      slot=slot, block=block, begin=begin, end=end, format=packed_format,
    )
    logits = T.dot(left, right, acc_dtype=acc_dtype, implementation=implementation)
    if key_mask is None:
      valid = logits == logits
    else:
      valid = T.expand_dims(_attention_keep(key_mask[begin:end]), 0)
    if query_mask is not None:
      valid = valid & T.expand_dims(_attention_keep(query_mask), 1)
    if attention_mask is not None:
      valid = valid & _attention_keep(attention_mask[:, begin:end])
    if causal:
      valid = valid & (T.indices(logits.shape, axis=1) + key_offset + begin
                       <= T.indices(logits.shape, axis=0) + query_offset)
    if bias is None:
      decorated = logits * scale
    else:
      decorated = T.fmadd(logits, scale, T.load(bias[:, begin:end], dtype=acc_dtype))
    T.store(part, T.where(valid, decorated, negative_infinity))
    if assemble_packed:
      # A short source block can have a smaller K pitch in every panel.
      source_pitch = T.packed_size((length, span), dtype=value.dtype, side="B", format=packed_format)
      source = T.reshape(cached_values[block, :panels * source_pitch], (panels, source_pitch))
      destination = slot * block_pitch
      T.copy(source, selected_values[:, destination:destination + source_pitch])
      if source_pitch < block_pitch:
        T.store(selected_values[:, destination + source_pitch:destination + block_pitch], 0)
    else:
      values = selected_values[offset:offset + length, :]
      if packed_kv is not None or packed_blocks is not None and packed_query is None:
        T.store(values, T.as_value(value_panel))
      else:
        T.copy(value_tile, values)
      if length < block_k:
        T.store(selected_values[offset + length:offset + block_k, :], 0)
    if length < block_k:
      T.store(score[:, offset + length:offset + block_k], negative_infinity)
    cursor = (slot + 1) * block_k
  if cursor > 0:
    # A complete block list can retain the allocation's bounded reduction
    # extent through both softmax and PV. The shorter list uses its live views
    # so absent blocks never contribute even when stored values are nonfinite.
    if cursor == capacity:
      _finish_assembled_attention(score, probability, denominator, selected_buffer, result,
                                  assemble_packed=assemble_packed, value_columns=value.shape[1],
                                  packed_format=packed_format, acc_dtype=acc_dtype,
                                  accuracy=accuracy, implementation=implementation)
    else:
      prefix = selected_buffer if assemble_packed else selected_values[:cursor, :]
      _finish_assembled_attention(score[:, :cursor], probability[:, :cursor], denominator, prefix, result,
                                  assemble_packed=assemble_packed, value_columns=value.shape[1],
                                  packed_format=packed_format, acc_dtype=acc_dtype,
                                  accuracy=accuracy, implementation=implementation)
  else:
    T.store(result, 0)


@T.func
def scaled_dot_product_attention(
  query,
  key,
  value,
  output,
  *,
  scale=None,
  bias=None,
  query_mask=None,
  key_mask=None,
  attention_mask=None,
  block_indices=None,
  packed_blocks=None,
  packed_format="auto",
  packed_kv=None,
  causal=False,
  query_offset=0,
  key_offset=0,
  block_k=64,
  acc_dtype=T.float32,
  probability_dtype=None,
  accuracy="fast",
  implementation="auto",
  strategy="auto",
  epilogue=None,
  epilogue_operands=(),
):
  """One rank-two query tile against streamed K/V, with bounded scratch.

  Inputs are memory views, K is [keys,head_dim], V is [keys,value_dim].
  Optional operands are specialized in the outer factory, not nullable runtime
  tensors. All-masked/zero-key rows return zero. Low-dtype probability rounding
  defaults to V.dtype to permit AMX/SME; request float32 explicitly to avoid it.
  attention_mask optionally provides a [queries, keys] keep mask and composes
  with the per-axis and causal masks. strategy selects streaming, materialized
  scores, or automatic cache-bounded scheduling.
  An optional epilogue(result, epilogue_operands) transforms the normalized
  accumulator at its output store, before conversion to output.dtype. The
  returned value is the normalized accumulator before this transformation.
  A signed integer block_indices view streams the selected blocks in order.
  Repeated blocks are counted repeatedly. The first negative index ends the
  stream, and a preceding index beyond the last key block is an error.
  Eligible native BF16 schedules can normalize a selected block group
  together before one PV product.
  Pass the result of pack_attention_blocks as packed_blocks to reuse
  the same key/value packing in several query tiles. Both calls must use
  the same block length and storage format.
  Alternatively, packed_kv supplies two read-only B-packed views of the
  complete K.T and V matrices. The reduction schedule can borrow the whole
  operands or project individual blocks. With automatic scheduling, a
  separate packed copy of a dense input retains the input's working-set
  charge. Views of the packed input itself do not add a second charge.
  Do not combine packed_kv with packed_blocks.
  """
  T.static_assert(len(query.shape) == 2 and query.dtype.is_floating, "attention Q must be a rank-two float view")
  T.static_assert(len(key.shape) == 2 and key.dtype.is_floating, "attention K must be a rank-two float view")
  T.static_assert(len(value.shape) == 2 and value.dtype.is_floating, "attention V must be a rank-two float view")
  T.static_assert(len(output.shape) == 2 and output.dtype.is_floating, "attention output must be a rank-two float view")
  T.static_assert(block_k > 0, "attention block size must be positive")
  acc_dtype = T.DType(acc_dtype)
  T.static_assert(acc_dtype == T.float32 or acc_dtype == T.float64, "invalid attention accumulation dtype")
  assert query.shape[1] == key.shape[1], "attention Q/K feature dimensions differ"
  assert key.shape[0] == value.shape[0], "attention K/V sequence lengths differ"
  assert output.shape[0] == query.shape[0] and output.shape[1] == value.shape[1], "attention output shape mismatch"
  if bias is not None:
    T.static_assert(len(bias.shape) == 2)
    assert bias.shape[0] == query.shape[0] and bias.shape[1] == key.shape[0]
  if query_mask is not None:
    T.static_assert(len(query_mask.shape) == 1)
    assert query_mask.shape[0] == query.shape[0]
  if key_mask is not None:
    T.static_assert(len(key_mask.shape) == 1)
    assert key_mask.shape[0] == key.shape[0]
  if attention_mask is not None:
    T.static_assert(len(attention_mask.shape) == 2)
    assert attention_mask.shape[0] == query.shape[0] and attention_mask.shape[1] == key.shape[0]
  T.static_assert(strategy == "auto" or strategy == "materialized" or strategy == "streaming")
  if block_indices is not None:
    T.static_assert(len(block_indices.shape) == 1)
    T.static_assert(block_indices.dtype == T.int32 or block_indices.dtype == T.int64)
  if scale is None:
    assert query.shape[1] > 0
    scale = T.rsqrt(T.cast(query.shape[1], acc_dtype))
  if probability_dtype is None:
    probability_dtype = value.dtype
  probability_dtype = T.DType(probability_dtype)
  T.static_assert(probability_dtype.is_floating)
  blocks = T.ceildiv(key.shape[0], block_k)
  packed_query = None
  if packed_kv is not None:
    T.static_assert(packed_blocks is None and len(packed_kv) == 2)
    whole_key, whole_value = packed_kv
    T.static_assert(whole_key.dtype == key.dtype and whole_value.dtype == value.dtype)
    assert whole_key.shape[0] == key.shape[1] and whole_key.shape[1] == key.shape[0]
    assert whole_value.shape[0] == value.shape[0] and whole_value.shape[1] == value.shape[1]
  if packed_blocks is not None:
    T._validate_attention_blocks(packed_blocks, key, value, block_k, packed_format)
    assert T.view_disjoint(output, key) and T.view_disjoint(output, value), "attention output aliases cached K/V"
    if packed_blocks.ready is not None:
      query_size = T.packed_size(query.shape, dtype=query.dtype, side="A", format=packed_format)
      packed_query = T.alloc((query_size,), dtype=query.dtype)
  schedule = T._attention_schedule()
  assemble_packed = (schedule.assemble_packed and packed_blocks is not None
                     and (packed_format == "auto" or packed_format == "sme")
                     and (implementation == "auto" or implementation == "sme"))
  assemble_sparse = schedule.assemble_sparse and (implementation == "auto" or implementation == "amx")
  materialize_dense = (schedule.materialize_dense and implementation == "auto"
                       and block_indices is None and packed_blocks is None)
  if strategy == "materialized" or (strategy == "auto"
      and (materialize_dense or ((assemble_sparse or assemble_packed) and block_indices is not None))
      and accuracy != "strict"
      and query.dtype == key.dtype == value.dtype == probability_dtype == T.bfloat16
      and acc_dtype == T.float32):
    result = _cache_bounded_attention(
      query, key, value, block_indices, packed_blocks, packed_query, packed_kv, blocks=blocks, block_k=block_k,
      scale=T.cast(scale, acc_dtype), bias=bias, query_mask=query_mask, key_mask=key_mask, attention_mask=attention_mask,
      causal=causal, query_offset=query_offset, key_offset=key_offset, packed_format=packed_format,
      acc_dtype=acc_dtype, probability_dtype=probability_dtype, accuracy=accuracy, implementation=implementation,
      assemble_packed=assemble_packed and strategy == "auto", force_materialized=strategy == "materialized",
    )
  else:
    result = _online_attention(
      query, key, value, block_indices, packed_blocks, packed_query, packed_kv, blocks=blocks, block_k=block_k,
      scale=T.cast(scale, acc_dtype), bias=bias, query_mask=query_mask, key_mask=key_mask, attention_mask=attention_mask,
      causal=causal, query_offset=query_offset, key_offset=key_offset, packed_format=packed_format,
      acc_dtype=acc_dtype, probability_dtype=probability_dtype, accuracy=accuracy, implementation=implementation,
    )
  T.store(output, result if epilogue is None else epilogue(result, epilogue_operands))
  return result


@T.func
def _cache_bounded_attention(query, key, value, block_indices, packed_blocks, packed_query, packed_kv, *,
                              blocks, block_k, scale, bias, query_mask, key_mask, attention_mask, causal, query_offset,
                              key_offset, packed_format, acc_dtype, probability_dtype, accuracy, implementation,
                              assemble_packed, force_materialized=False):
  # Count score/probability storage, selected V and their packed copies.
  # The divisions prove that the capacity product fits before we form it.
  budget = T.cache_bytes("L2") // 4
  rows, columns = query.shape[0], value.shape[1]
  slots = blocks if block_indices is None else block_indices.shape[0]
  assembled = False
  if force_materialized:
    assembled = True
  elif block_indices is None:
    # Budget full score/probability rows and each independently stored K/V
    # operand. Sharing a panel across workers preserves the dense schedule.
    width = key.shape[1]
    if 0 < rows and rows <= budget and columns <= budget and width <= budget and slots > 1:
      bytes_per_key = rows * (acc_dtype.itemsize + 2 * probability_dtype.itemsize)
      if packed_kv is None:
        bytes_per_key += key.dtype.itemsize * width + value.dtype.itemsize * columns
      else:
        bytes_per_key += T.cast(T.view_disjoint(key, packed_kv[0]), T.int64) * key.dtype.itemsize * width
        bytes_per_key += T.cast(T.view_disjoint(value, packed_kv[1]), T.int64) * value.dtype.itemsize * columns
      assembled = key.shape[0] <= budget // bytes_per_key
  elif rows > 0 and columns > 0 and rows <= budget and columns <= budget and slots > 1:
    span = T.packed_panel_width(value.dtype, format=packed_format if assemble_packed else "amx")
    bytes_per_key = rows * (acc_dtype.itemsize + 2 * probability_dtype.itemsize)
    value_copies = 1 if assemble_packed else 3
    bytes_per_key += value_copies * T.ceildiv(columns, span) * span * value.dtype.itemsize
    assembled = slots <= budget // bytes_per_key // block_k
    if assemble_packed:
      # Each assembled slot must end at a native packed K group boundary.
      quantum = T.packed_size((1, span), dtype=value.dtype, side="B", format=packed_format) // span
      assembled = assembled and block_k % quantum == 0
  result = T.alloc((rows, columns), dtype=acc_dtype)
  if assembled:
    if block_indices is None:
      _dense_materialized_attention(
        query, key, value, result, scale=scale, bias=bias, query_mask=query_mask, key_mask=key_mask, attention_mask=attention_mask,
        causal=causal, query_offset=query_offset, key_offset=key_offset, acc_dtype=acc_dtype,
        probability_dtype=probability_dtype, accuracy=accuracy, implementation=implementation, packed_kv=packed_kv,
      )
    else:
      _assembled_attention(
        query, key, value, result, block_indices, packed_blocks, packed_query, packed_kv, capacity=slots * block_k,
        block_k=block_k, scale=scale, bias=bias, query_mask=query_mask, key_mask=key_mask, attention_mask=attention_mask, causal=causal,
        query_offset=query_offset, key_offset=key_offset, packed_format=packed_format, acc_dtype=acc_dtype,
        probability_dtype=probability_dtype, accuracy=accuracy, implementation=implementation,
        assemble_packed=assemble_packed,
      )
  else:
    T.store(result, _online_attention(
      query, key, value, block_indices, packed_blocks, packed_query, packed_kv, blocks=blocks, block_k=block_k,
      scale=scale, bias=bias, query_mask=query_mask, key_mask=key_mask, attention_mask=attention_mask, causal=causal,
      query_offset=query_offset, key_offset=key_offset, packed_format=packed_format, acc_dtype=acc_dtype,
      probability_dtype=probability_dtype, accuracy=accuracy, implementation=implementation,
    ))
  return T.load(result)


@T.func
def _online_attention(query, key, value, block_indices, packed_blocks, packed_query, packed_kv, *,
                      blocks, block_k, scale, bias, query_mask, key_mask, attention_mask, causal, query_offset,
                      key_offset, packed_format, acc_dtype, probability_dtype, accuracy, implementation):
  slots = blocks if block_indices is None else block_indices.shape[0]
  negative_infinity = T.cast(-acc_dtype.inf, acc_dtype)
  maximum = T.alloc((query.shape[0],), dtype=acc_dtype)
  denominator = T.alloc((query.shape[0],), dtype=acc_dtype)
  correction = T.alloc((query.shape[0],), dtype=acc_dtype)
  T.store(maximum, negative_infinity)
  T.store(denominator, 0)
  accumulator = T.zeros((query.shape[0], value.shape[1]), dtype=acc_dtype)
  block_shape = (query.shape[0], T.min(block_k, key.shape[0]))
  score_storage = T.alloc(block_shape, dtype=acc_dtype)
  probability_storage = T.alloc(block_shape, dtype=probability_dtype)
  for slot in T.serial(slots, unroll=1):
    block = slot if block_indices is None else T.cast(T.load(block_indices[slot]), T.int64)
    if block_indices is not None:
      if block < 0:
        break
      assert block < blocks, "attention block index out of range"
    begin = block * block_k
    end = begin + block_k
    key_tile = key[begin:end, :]
    length = key_tile.shape[0]
    score_tile = score_storage[:, :length]
    probability_tile = probability_storage[:, :length]
    query_operand, key_operand, value_operand = _attention_panels(
      query, key_tile, value[begin:end, :], packed_blocks, packed_query, packed_kv,
      slot=slot, block=block, begin=begin, end=end, format=packed_format,
    )
    T.store(score_tile, T.dot(query_operand, key_operand, acc_dtype=acc_dtype, implementation=implementation))
    if T._attention_schedule().blocked_rescale:
      _update_attention_block(
        score_tile, probability_tile, maximum, denominator, correction,
        scale=T.cast(scale, acc_dtype), bias=None if bias is None else bias[:, begin:end],
        key_mask=None if key_mask is None else key_mask[begin:end],
        query_mask=query_mask, attention_mask=None if attention_mask is None else attention_mask[:, begin:end],
        causal=causal, query_offset=query_offset,
        key_offset=begin + key_offset, accuracy=accuracy,
      )
    else:
      _update_attention_rows(
        score_tile, probability_tile, maximum, denominator, correction,
        scale=T.cast(scale, acc_dtype), bias=None if bias is None else bias[:, begin:end],
        key_mask=None if key_mask is None else key_mask[begin:end],
        query_mask=query_mask, attention_mask=None if attention_mask is None else attention_mask[:, begin:end],
        causal=causal, query_offset=query_offset,
        key_offset=begin + key_offset, accuracy=accuracy,
      )
    accumulator = T.dot(
      probability_tile,
      value_operand,
      acc=accumulator * T.expand_dims(T.load(correction), 1),
      acc_dtype=acc_dtype, implementation=implementation,
    )
  denominator = T.load(denominator)
  safe_denominator = T.where(denominator > 0, denominator, T.cast(1, acc_dtype))
  result = accumulator / T.expand_dims(safe_denominator, 1)
  return result
