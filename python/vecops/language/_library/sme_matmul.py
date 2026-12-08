# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Typed SME matrix recipes with grouped K, ZA seeds and fused boundaries.

I8/I32 uses four-byte groups (all sign pairs), I16/I64 four halfwords,
I16/I32 two halfwords, F16/BF16 two halfwords, and F32/F64 one element.
Producer packing, initial accumulators and output epilogues are source DSL;
only typed vector/ZA instructions execute in the no-throw streaming owner.
External fractional-K inputs borrow their complete prefix and privately repair
one terminal group per spatial panel; neither padding nor the caller is modified.
"""

from .. import dsl as T
from .. import sme
from .matrix_recipe import finish_matrix, grouped_operand, seed_accumulator
from .sme_packing import pack_fringe, pack_grouped_view


@T.func
def _repair_packed_tail(source, destination, reduction, group):
  """Copy only the terminal group and clear its invalid storage lanes.

  External padding has no numerical promise. The complete K prefix stays in
  the checked borrowed view; only the final group needs private storage.
  Capacity/nonaliasing checks remain at the caller's packed boundary. The
  repair is necessary even if a particular packer normally writes zeros:
  external NaN/Inf K padding must not enter MOPA. Selection performs no
  arithmetic on discarded lanes, and never modifies caller-owned storage.
  """
  # Only the low one/two index bits matter. A modulo-256 byte sequence keeps
  # the same group offsets even for SVL > 128B, and avoids an int64 index
  # vector wider than scalable SVE's four-word limit. Cast the scalar bound
  # too, so numeric promotion does not widen the comparison back to int64.
  valid = ((T.cast(T.arange(source.shape[2]), T.uint8) & (group - 1))
           < T.cast(reduction % group, T.uint8))
  for panel in T.serial(source.shape[0], unroll=1):
    tail = T.load(source[panel, source.shape[1] - 1, :])
    T.store(destination[panel, 0, :], T.where(valid, tail, 0))


@T.func
def _packed_operand(value, side, dtype, raw):
  # Keep the public SME [panel, K-group, 2*ZA-width*group] layout. A
  # rank-three logical transpose used to scalarize this entire hot path.
  # ZA's row/column moves transpose storage words, preserving all payload
  # bits, and pad only storage; producers never see a padded logical index.
  spatial = value.shape[0] if side == "A" else value.shape[1]
  reduction = value.shape[1] if side == "A" else value.shape[0]
  width = sme.streaming_lanes(dtype)
  group = dtype.itemsize // value.dtype.itemsize
  chunk = sme.streaming_lanes(value.dtype)
  assert reduction <= 9223372036854775807 - (chunk - 1), "SME packing extent overflow"
  panels = (spatial + 2 * width - 1) // (2 * width)
  # Whole physical K chunks keep interval checks independent of the final
  # logical group count. MOPA still consumes only ceil(logical K/group).
  packed = T.alloc((panels, (reduction + chunk - 1) // chunk * (chunk // group), 2 * width * group), dtype=value.dtype)
  if raw is not None:
    source = raw if side == "A" else T.transpose(raw)
    if source.strides[1] == 1 and source.dtype == dtype == T.float32:
      _pack_fp32_view(source, packed)
    elif source.strides[1] == 1 and spatial % (2 * width) == 0:
      _pack_view(source, packed, dtype, group)
    elif source.strides[1] == 1 and source.dtype == packed.dtype:
      word = T.uint64 if dtype.itemsize == 8 else T.uint32
      pack_grouped_view(source, packed, word, group)
    else:
      _pack_dense(value, side, packed, dtype, group)
  else:
    _pack_dense(value, side, packed, dtype, group)
  return packed


@T.func
def prepare_a(value, acc_dtype, raw=None):
  """Prepare trusted private A panels for reuse across N leaves.

  The three-dimensional View retains actual strides and whole-chunk K
  padding. Consumers must retain the same logical M/K domain, native dtype,
  accumulator dtype and streaming length; changing N does not change A.
  Private padding is zero-filled without evaluating producers outside their
  logical bounds. Preparing before output writes preserves captured reads
  when A aliases an output. This is not the public/external packed A ABI.
  ``raw`` must be the untransformed native-storage backing of ``value``;
  transformed/converting producers must pass None to retain their DAG.
  I16/I64 uses a separate grouped layout and is deliberately unsupported.
  """
  T.static_assert(acc_dtype != T.int64)
  return _packed_operand(T.as_value(value), "A", acc_dtype, raw)


@T.func
def prepare_b(value, acc_dtype, raw=None):
  """Prepare one trusted private B panel for reuse by several M leaves.

  The returned three-dimensional View preserves the allocation's actual
  panel/K-group strides, including whole-chunk K padding. It is tied to
  this logical B panel, accumulator dtype and streaming vector length;
  it is not an external/public packed ABI descriptor. Private packing
  already zeroes the fractional terminal group. I16/I64 retains its
  separate grouped layout and does not support this preparation callback.
  Group-one inputs can be prepared explicitly, but the default cache
  driver enables this callback only for grouped inputs whose accumulator
  elements are wider. Raw FP32/FP64 retain their existing A-packing policy.
  """
  T.static_assert(acc_dtype != T.int64)
  return _packed_operand(T.as_value(value), "B", acc_dtype, raw)


@T.func
def bounded_raw_fp32(a, b, output, leaf, block, *, resident_a, epilogue):
  """Share one complete K panel and bound the moving spatial extent."""
  step = T.max(1, block)
  width = sme.streaming_lanes(T.float32)
  span = 2 * width
  capacity = T.ceildiv(step, span)
  reduction = T.ceildiv(a.shape[1], width) * width
  moving = T.alloc((capacity, reduction, span), dtype=T.float32)
  if resident_a:
    packed_a = prepare_a(a, T.float32, raw=a)
    for start in T.serial(0, b.shape[1], step, unroll=1):
      end = start + T.min(step, b.shape[1] - start)
      right = b[:, start:end]
      _pack_fp32_view(T.transpose(right), moving)
      leaf((a, right), output[:, start:end], acc_dtype=T.float32, epilogue=epilogue,
           prepared_a=packed_a, prepared_b=moving, paired_fringe=True)
  else:
    packed_b = prepare_b(b, T.float32, raw=b)
    for start in T.serial(0, a.shape[0], step, unroll=1):
      end = start + T.min(step, a.shape[0] - start)
      left = a[start:end, :]
      _pack_fp32_view(left, moving)
      leaf((left, b), output[start:end, :], acc_dtype=T.float32, epilogue=epilogue,
           prepared_a=moving, prepared_b=packed_b, paired_fringe=True)


@T.func
def prepare_converted(raw, *, side, dtype, acc_dtype, other_extent, defer_widening=False):
  """Convert a proven native-strided load while writing private panels."""
  source = raw if side == "A" else T.transpose(raw)
  spatial, reduction = source.shape
  width = sme.streaming_lanes(acc_dtype)
  storage_dtype = raw.dtype if defer_widening else dtype
  chunk = sme.streaming_lanes(storage_dtype)
  group = acc_dtype.itemsize // dtype.itemsize
  # Keep the native packing loops on bounds understood by their interval proof.
  assert spatial <= 9223372036854775807 - 2 * width, "SME packing spatial extent overflow"
  assert reduction <= 9223372036854775807 - chunk, "SME packing reduction extent overflow"
  panels = (spatial + 2 * width - 1) // (2 * width)
  groups = (reduction + chunk - 1) // chunk * (chunk // group)
  packed = T.alloc(
    (panels, groups, 2 * width * group),
    dtype=storage_dtype,
  )
  if other_extent > 0 and spatial > 0 and reduction > 0:
    if defer_widening:
      _pack_narrow_group_one(source, packed)
    else:
      _pack_view(source, packed, acc_dtype, group)
  return packed


@T.func
def _pack_narrow_panel(source, packed, panel, rows, lanes):
  spatial, reduction = source.shape
  first = panel * lanes
  for k_block in T.serial(packed.shape[1] // lanes, unroll=1):
    k = k_block * lanes
    columns = T.min(lanes, reduction - k)
    for row in T.serial(rows, unroll=4):
      line = source[T.min(first + row, spatial - 1), k:k + columns]
      sme.load_hor(0, row, line, word_dtype=T.uint16)
    for column in T.serial(columns, unroll=4):
      sme.store_ver(0, column, packed[panel, k + column, :], word_dtype=T.uint16)


@T.func
def _pack_narrow_group_one(source, packed):
  """Transpose two FP32 spatial words through one narrow-storage ZA tile."""
  spatial = source.shape[0]
  with sme.region():
    lanes = sme.streaming_lanes(source.dtype)
    for panel in T.serial(spatial // lanes, unroll=1):
      _pack_narrow_panel(source, packed, panel, lanes, lanes)
    if spatial % lanes != 0:
      sme.zero_za()
      _pack_narrow_panel(source, packed, spatial // lanes, spatial % lanes, lanes)


@T.func
def _pack_dense(value, side, packed, dtype, group):
  logical = value if side == "A" else T.transpose(value)
  spatial = packed.shape[0] * 2 * sme.streaming_lanes(dtype)
  dense = T.alloc((spatial, logical.shape[1]), dtype=value.dtype)
  if spatial != logical.shape[0]:
    T.store(dense[logical.shape[0]:, :], T.zeros((spatial - logical.shape[0], logical.shape[1]), dtype=value.dtype))
  T.store(dense[:logical.shape[0], :], logical)
  _pack_view(dense, packed, dtype, group)


@T.func
def _pack_fp32_view(source, packed):
  """Transpose complete FP32 panels directly, clipping only the fringes."""
  spatial, reduction = source.shape
  with sme.region():
    width = sme.streaming_lanes(T.float32)
    for panel in T.serial(spatial // (2 * width), unroll=1):
      origin = panel * (2 * width)
      for chunk in T.serial(reduction // width, unroll=1):
        offset = chunk * width
        for row in T.serial(width, unroll=2):
          for tile in T.unroll(2):
            sme.load_hor(tile, row, source[origin + tile * width + row, offset:offset + width])
        for col in T.serial(width, unroll=2):
          for tile in T.unroll(2):
            sme.store_ver(tile, col, packed[panel, offset + col, tile * width:(tile + 1) * width])
      if reduction % width:
        tail = reduction - reduction % width
        pack_fringe(source, packed[panel, :, :], origin=origin, width=width, spatial=origin + 2 * width,
                    k_origin=tail, output_origin=tail, active_k=reduction % width)
    if spatial % (2 * width):
      last_panel = spatial // (2 * width)
      for tail_chunk in T.serial((reduction + width - 1) // width, unroll=1):
        tail_offset = tail_chunk * width
        pack_fringe(source, packed[last_panel, :, :], origin=last_panel * (2 * width), width=width, spatial=spatial,
                    k_origin=tail_offset, output_origin=tail_offset, active_k=T.min(width, reduction - tail_offset),
                    bounded_rows=True)


@T.func
def _pack_view(dense, packed, dtype, group):
  spatial, reduction = dense.shape
  with sme.region():
    pack_width = sme.streaming_lanes(dtype)
    chunk = sme.streaming_lanes(packed.dtype)
    for panel in T.serial(packed.shape[0], unroll=1):
      for chunk_index in T.serial((reduction + chunk - 1) // chunk, unroll=1):
        ki = chunk_index * chunk
        pack_fringe(dense, packed[panel, :, :], origin=panel * 2 * pack_width,
                    k_origin=ki, width=pack_width, active_k=T.min(chunk, reduction - ki),
                    spatial=spatial, output_origin=ki // group, bounded_rows=dense.dtype != packed.dtype)


@T.func
def _finish_row(tile, slice_index, destination, dtype, epilogue, row, column):
  if epilogue is None and destination.dtype == dtype:
    sme.store_hor(tile, slice_index, destination)
  else:
    value = sme.read_hor(tile, slice_index, destination.shape[0], dtype=dtype)
    if epilogue is not None:
      operands = (value, row, column)
      if epilogue.streaming_destination:
        operands = (*operands, sme.load(destination, dtype=dtype))
      for operand in T.unroll(len(epilogue.streaming_rows)):
        view, load_dtype = epilogue.streaming_rows[operand]
        end = column + destination.shape[0]
        source = view[column:end] if len(view.shape) == 1 else view[row, column:end]
        operands = (*operands, sme.load(source, dtype=load_dtype, prefix=value))
      value = sme.apply(epilogue, operands)
    sme.store(value, destination)


@T.func
def _row_operands_disjoint(loads, output):
  safe = True
  for operand in T.unroll(len(loads)):
    view, dtype = loads[operand]
    safe = safe and T.view_disjoint(view, output)
  return safe


@T.func
def _finish_column(tile, slice_index, destination, dtype):
  if destination.dtype == dtype:
    sme.store_ver(tile, slice_index, destination)
  else:
    value = sme.read_ver(tile, slice_index, destination.shape[0], dtype=dtype)
    sme.store(value, destination)


@T.func
def _grouped_tiles(
  a,
  b,
  output,
  *,
  initial,
  group,
  groups=None,
  raw_a=False,
  raw_b=False,
  initial_broadcast=None,
  full_packed_views=True,
  tail_a=None,
  tail_b=None,
  acc_dtype=None,
  initial_storage=None,
  epilogue=None,
  column_output=False,
  paired_fringe=False,
):
  if acc_dtype is None:
    acc_dtype = output.dtype
  if groups is None:
    groups = a.shape[0]
  # Each physical panel contains exactly two complete streaming words.
  # Expose them as separate axes once, instead of clipping a rank-three
  # slice at every MOPA operand load. This changes only the private view,
  # not the public packed ABI or the handling of external K padding.
  if full_packed_views and not raw_a and len(a.shape) == 3:
    a = T.reshape(a, (a.shape[0], a.shape[1], 2, a.shape[2] // 2))
  if full_packed_views and not raw_b and len(b.shape) == 3:
    b = T.reshape(b, (b.shape[0], b.shape[1], 2, b.shape[2] // 2))
  # FP64 has eight independently addressable ZA tiles. Reusing each A
  # gather across four column tiles reduces raw row-major A cache traffic.
  # Other accumulator widths retain their four-tile schedule; clipped
  # shapes continue to use the bounded one-tile path below.
  if (
    acc_dtype == T.float64
    and (
      output.shape[0] >= 2 * sme.streaming_lanes(acc_dtype)
      if paired_fringe
      else output.shape[0] % (2 * sme.streaming_lanes(acc_dtype)) == 0
    )
    and (
      output.shape[1] >= 4 * sme.streaming_lanes(acc_dtype)
      if paired_fringe
      else output.shape[1] % (4 * sme.streaming_lanes(acc_dtype)) == 0
    )
  ):
    _grouped_tiles_2x4(
      a,
      b,
      output,
      initial=initial,
      group=group,
      groups=groups,
      raw_a=raw_a,
      raw_b=raw_b,
      initial_broadcast=initial_broadcast,
      tail_a=tail_a,
      tail_b=tail_b,
      acc_dtype=acc_dtype,
      initial_storage=initial_storage,
      epilogue=epilogue,
      column_output=column_output,
      paired_fringe=paired_fringe,
    )
  elif paired_fringe or (
    output.shape[0] % (2 * sme.streaming_lanes(acc_dtype)) == 0
    and output.shape[1] % (2 * sme.streaming_lanes(acc_dtype)) == 0
  ):
    _grouped_tiles_2x2(
      a,
      b,
      output,
      initial=initial,
      group=group,
      groups=groups,
      raw_a=raw_a,
      raw_b=raw_b,
      initial_broadcast=initial_broadcast,
      tail_a=tail_a,
      tail_b=tail_b,
      acc_dtype=acc_dtype,
      initial_storage=initial_storage,
      epilogue=epilogue,
      column_output=column_output,
      paired_fringe=paired_fringe,
    )
  else:
    _grouped_tiles_1x1(
      a,
      b,
      output,
      initial=initial,
      group=group,
      groups=groups,
      raw_a=raw_a,
      raw_b=raw_b,
      initial_broadcast=initial_broadcast,
      tail_a=tail_a,
      tail_b=tail_b,
      acc_dtype=acc_dtype,
      initial_storage=initial_storage,
      epilogue=epilogue,
      column_output=column_output,
    )


@T.func
def _load_a(a, ki, mi, width, group, raw):
  dtype = T.float32 if group == 1 and (a.dtype == T.bfloat16 or a.dtype == T.float16) else a.dtype
  if raw:
    result = sme.load(a[mi:mi + width, ki], dtype=dtype, strided=True)
  elif len(a.shape) == 4:
    result = sme.load(a[mi // (2 * width), ki, mi // width % 2, :], dtype=dtype)
  elif len(a.shape) == 3:
    start = (mi % (2 * width)) * group
    result = sme.load(a[mi // (2 * width), ki, start:start + width * group], dtype=dtype)
  else:
    result = sme.load(a[ki, mi * group:(mi + width) * group], dtype=dtype)
  return result


@T.func
def _load_b(b, ki, ni, width, group, raw):
  dtype = T.float32 if group == 1 and (b.dtype == T.bfloat16 or b.dtype == T.float16) else b.dtype
  if raw:
    result = sme.load(b[ki, ni:ni + width], dtype=dtype, strided=True)
  elif len(b.shape) == 4:
    result = sme.load(b[ni // (2 * width), ki, ni // width % 2, :], dtype=dtype)
  elif len(b.shape) == 3:
    start = (ni % (2 * width)) * group
    result = sme.load(b[ni // (2 * width), ki, start:start + width * group], dtype=dtype)
  else:
    result = sme.load(b[ki, ni * group:(ni + width) * group], dtype=dtype)
  return result


@T.func
def _load_terminal_a(a, tail, ki, mi, width, group, raw):
  if tail is not None:
    result = _load_a(tail, 0, mi, width, group, False)
  else:
    result = _load_a(a, ki, mi, width, group, raw)
  return result


@T.func
def _load_terminal_b(b, tail, ki, ni, width, group, raw):
  if tail is not None:
    result = _load_b(tail, 0, ni, width, group, False)
  else:
    result = _load_b(b, ki, ni, width, group, raw)
  return result


@T.func
def _grouped_tiles_2x2(
  a,
  b,
  output,
  *,
  initial,
  group,
  groups,
  raw_a,
  raw_b,
  initial_broadcast=None,
  tail_a=None,
  tail_b=None,
  acc_dtype=None,
  initial_storage=None,
  epilogue=None,
  column_output=False,
  paired_fringe=False,
):
  if acc_dtype is None:
    acc_dtype = output.dtype
  prior_storage = output if initial_storage is None else initial_storage
  with sme.region():
    width = sme.streaming_lanes(acc_dtype)
    for mblock in T.serial(output.shape[0] // (2 * width), unroll=1):
      for nblock in T.serial(output.shape[1] // (2 * width), unroll=1):
        mi, ni = mblock * 2 * width, nblock * 2 * width
        # A complete seed overwrites every lane of all four accumulator tiles.
        # The fringe schedules still clear the inactive lanes.
        if not initial and initial_broadcast is None:
          sme.zero_za()
        if initial_broadcast is not None:
          for c in T.unroll(2):
            prior = sme.load(initial_broadcast[0, ni + c * width : ni + (c + 1) * width])
            for r in T.unroll(2):
              for row in T.serial(width, unroll=2):
                sme.write_hor(r * 2 + c, row, prior)
        elif initial:
          for r in T.unroll(2):
            for c in T.unroll(2):
              for row in T.serial(width, unroll=2):
                sme.load_hor(r * 2 + c, row, prior_storage[mi + r * width + row, ni + c * width : ni + (c + 1) * width])
        for ki in T.serial(groups - (1 if tail_a is not None or tail_b is not None else 0), unroll=2):
          a0 = _load_a(a, ki, mi, width, group, raw_a)
          a1 = _load_a(a, ki, mi + width, width, group, raw_a)
          b0 = _load_b(b, ki, ni, width, group, raw_b)
          b1 = _load_b(b, ki, ni + width, width, group, raw_b)
          sme.mopa(0, a0, b0, acc_dtype=acc_dtype)
          sme.mopa(1, a0, b1, acc_dtype=acc_dtype)
          sme.mopa(2, a1, b0, acc_dtype=acc_dtype)
          sme.mopa(3, a1, b1, acc_dtype=acc_dtype)
        if tail_a is not None or tail_b is not None:
          a0 = _load_terminal_a(a, tail_a, groups - 1, mi, width, group, raw_a)
          a1 = _load_terminal_a(a, tail_a, groups - 1, mi + width, width, group, raw_a)
          b0 = _load_terminal_b(b, tail_b, groups - 1, ni, width, group, raw_b)
          b1 = _load_terminal_b(b, tail_b, groups - 1, ni + width, width, group, raw_b)
          sme.mopa(0, a0, b0, acc_dtype=acc_dtype)
          sme.mopa(1, a0, b1, acc_dtype=acc_dtype)
          sme.mopa(2, a1, b0, acc_dtype=acc_dtype)
          sme.mopa(3, a1, b1, acc_dtype=acc_dtype)
        coalesce = epilogue is None and output.dtype.itemsize * 2 == acc_dtype.itemsize
        if coalesce and column_output:
          for c in T.unroll(2):
            for column in T.serial(width, unroll=2):
              first = sme.read_ver(c, column, width, dtype=acc_dtype)
              second = sme.read_ver(2 + c, column, width, dtype=acc_dtype)
              sme.store((first, second), output[mi:mi + 2 * width, ni + c * width + column])
        elif coalesce:
          for r in T.unroll(2):
            for row in T.serial(width, unroll=2):
              first = sme.read_hor(r * 2, row, width, dtype=acc_dtype)
              second = sme.read_hor(r * 2 + 1, row, width, dtype=acc_dtype)
              sme.store((first, second), output[mi + r * width + row, ni:ni + 2 * width])
        elif column_output:
          for r in T.unroll(2):
            for c in T.unroll(2):
              for column in T.serial(width, unroll=2):
                _finish_column(
                  r * 2 + c, column, output[mi + r * width : mi + (r + 1) * width, ni + c * width + column],
                  acc_dtype,
                )
        else:
          for r in T.unroll(2):
            for c in T.unroll(2):
              for row in T.serial(width, unroll=2):
                _finish_row(
                  r * 2 + c,
                  row,
                  output[mi + r * width + row, ni + c * width : ni + (c + 1) * width],
                  acc_dtype,
                  epilogue,
                  mi + r * width + row,
                  ni + c * width,
                )
    # Body and fringe share a single streaming-ZA ownership interval.
    if paired_fringe:
      paired_rows = output.shape[0] // (2 * width)
      paired_columns = output.shape[1] // (2 * width)
      row_tiles = (output.shape[0] + width - 1) // width
      column_tiles = (output.shape[1] + width - 1) // width
      for pair_mi in T.serial(paired_rows, unroll=1):
        for column_tile in T.serial(2 * paired_columns, column_tiles, unroll=1):
          ni = column_tile * width
          _grouped_tile_pair(
            a,
            b,
            output,
            pair_mi * (2 * width),
            ni,
            width,
            rows=True,
            initial=initial,
            group=group,
            groups=groups,
            raw_a=raw_a,
            raw_b=raw_b,
            initial_broadcast=initial_broadcast,
            tail_a=tail_a,
            tail_b=tail_b,
            acc_dtype=acc_dtype,
            initial_storage=initial_storage,
            epilogue=epilogue,
            column_output=column_output,
          )
      for row_tile in T.serial(2 * paired_rows, row_tiles, unroll=1):
        mi = row_tile * width
        for pair_ni in T.serial(paired_columns, unroll=1):
          _grouped_tile_pair(
            a,
            b,
            output,
            mi,
            pair_ni * (2 * width),
            width,
            rows=False,
            initial=initial,
            group=group,
            groups=groups,
            raw_a=raw_a,
            raw_b=raw_b,
            initial_broadcast=initial_broadcast,
            tail_a=tail_a,
            tail_b=tail_b,
            acc_dtype=acc_dtype,
            initial_storage=initial_storage,
            epilogue=epilogue,
            column_output=column_output,
          )
        for column_tile in T.serial(2 * paired_columns, column_tiles, unroll=1):
          ni = column_tile * width
          _grouped_tile_1x1(
            a,
            b,
            output,
            mi,
            ni,
            width,
            initial=initial,
            group=group,
            groups=groups,
            raw_a=raw_a,
            raw_b=raw_b,
            initial_broadcast=initial_broadcast,
            tail_a=tail_a,
            tail_b=tail_b,
            acc_dtype=acc_dtype,
            initial_storage=initial_storage,
            epilogue=epilogue,
            column_output=column_output,
          )


@T.func
def _grouped_tiles_2x4(
  a,
  b,
  output,
  *,
  initial,
  group,
  groups,
  raw_a,
  raw_b,
  initial_broadcast=None,
  tail_a=None,
  tail_b=None,
  acc_dtype=None,
  initial_storage=None,
  epilogue=None,
  column_output=False,
  paired_fringe=False,
):
  if acc_dtype is None:
    acc_dtype = output.dtype
  prior_storage = output if initial_storage is None else initial_storage
  with sme.region():
    width = sme.streaming_lanes(acc_dtype)
    for mblock in T.serial(output.shape[0] // (2 * width), unroll=1):
      for nblock in T.serial(output.shape[1] // (4 * width), unroll=1):
        mi, ni = mblock * 2 * width, nblock * 4 * width
        if not initial and initial_broadcast is None:
          sme.zero_za()
        if initial_broadcast is not None:
          for c in T.unroll(4):
            prior = sme.load(initial_broadcast[0, ni + c * width : ni + (c + 1) * width])
            for r in T.unroll(2):
              for row in T.serial(width, unroll=2):
                sme.write_hor(r * 4 + c, row, prior)
        elif initial:
          for r in T.unroll(2):
            for c in T.unroll(4):
              for row in T.serial(width, unroll=2):
                sme.load_hor(r * 4 + c, row, prior_storage[mi + r * width + row, ni + c * width : ni + (c + 1) * width])
        for ki in T.serial(groups - (1 if tail_a is not None or tail_b is not None else 0), unroll=2):
          left = ()
          right = ()
          for r in T.unroll(2):
            left = left + (_load_a(a, ki, mi + r * width, width, group, raw_a),)
          for c in T.unroll(4):
            right = right + (_load_b(b, ki, ni + c * width, width, group, raw_b),)
          for r in T.unroll(2):
            for c in T.unroll(4):
              sme.mopa(r * 4 + c, left[r], right[c], acc_dtype=acc_dtype)
        if tail_a is not None or tail_b is not None:
          left = ()
          right = ()
          for r in T.unroll(2):
            left = left + (_load_terminal_a(a, tail_a, groups - 1, mi + r * width, width, group, raw_a),)
          for c in T.unroll(4):
            right = right + (_load_terminal_b(b, tail_b, groups - 1, ni + c * width, width, group, raw_b),)
          for r in T.unroll(2):
            for c in T.unroll(4):
              sme.mopa(r * 4 + c, left[r], right[c], acc_dtype=acc_dtype)
        if column_output:
          for r in T.unroll(2):
            for c in T.unroll(4):
              for column in T.serial(width, unroll=2):
                _finish_column(
                  r * 4 + c, column, output[mi + r * width : mi + (r + 1) * width, ni + c * width + column],
                  acc_dtype,
                )
        else:
          for r in T.unroll(2):
            for c in T.unroll(4):
              for row in T.serial(width, unroll=2):
                _finish_row(
                  r * 4 + c,
                  row,
                  output[mi + r * width + row, ni + c * width : ni + (c + 1) * width],
                  acc_dtype,
                  epilogue,
                  mi + r * width + row,
                  ni + c * width,
                )
    # Body and fringe share a single streaming-ZA ownership interval.
    if paired_fringe:
      for mi in T.serial(0, output.shape[0] // (2 * width) * (2 * width), width, unroll=1):
        for ni in T.serial(output.shape[1] // (4 * width) * (4 * width), output.shape[1], width, unroll=1):
          _grouped_tile_1x1(
            a,
            b,
            output,
            mi,
            ni,
            width,
            initial=initial,
            group=group,
            groups=groups,
            raw_a=raw_a,
            raw_b=raw_b,
            initial_broadcast=initial_broadcast,
            tail_a=tail_a,
            tail_b=tail_b,
            acc_dtype=acc_dtype,
            initial_storage=initial_storage,
            epilogue=epilogue,
            column_output=column_output,
          )
      for mi in T.serial(output.shape[0] // (2 * width) * (2 * width), output.shape[0], width, unroll=1):
        for ni in T.serial(0, output.shape[1], width, unroll=1):
          _grouped_tile_1x1(
            a,
            b,
            output,
            mi,
            ni,
            width,
            initial=initial,
            group=group,
            groups=groups,
            raw_a=raw_a,
            raw_b=raw_b,
            initial_broadcast=initial_broadcast,
            tail_a=tail_a,
            tail_b=tail_b,
            acc_dtype=acc_dtype,
            initial_storage=initial_storage,
            epilogue=epilogue,
            column_output=column_output,
          )


@T.func
def _grouped_tile_pair(
  a,
  b,
  output,
  mi,
  ni,
  width,
  *,
  rows,
  initial,
  group,
  groups,
  raw_a,
  raw_b,
  initial_broadcast=None,
  tail_a=None,
  tail_b=None,
  acc_dtype=None,
  initial_storage=None,
  epilogue=None,
  column_output=False,
):
  """Share an operand across a two-tile fringe in the caller's ZA owner."""
  if acc_dtype is None:
    acc_dtype = output.dtype
  pair_m = mi
  pair_n = ni
  prior_storage = output if initial_storage is None else initial_storage
  sme.zero_za()
  for q in T.unroll(2):
    if initial_broadcast is not None:
      prior = sme.load(
        initial_broadcast[0, (pair_n + (0 if rows else q * width)) : (pair_n + (0 if rows else q * width)) + width]
      )
      for row in T.serial(T.min(width, output.shape[0] - (pair_m + (q * width if rows else 0))), unroll=2):
        sme.write_hor(q, row, prior)
    elif initial:
      for row in T.serial(T.min(width, output.shape[0] - (pair_m + (q * width if rows else 0))), unroll=2):
        sme.load_hor(
          q,
          row,
          prior_storage[
            (pair_m + (q * width if rows else 0)) + row,
            (pair_n + (0 if rows else q * width)) : (pair_n + (0 if rows else q * width)) + width,
          ],
        )
  for ki in T.serial(groups - (1 if tail_a is not None or tail_b is not None else 0), unroll=2):
    left = _load_a(a, ki, pair_m, width, group, raw_a)
    right = _load_b(b, ki, pair_n, width, group, raw_b)
    sme.mopa(0, left, right, acc_dtype=acc_dtype)
    if rows:
      left1 = _load_a(a, ki, pair_m + width, width, group, raw_a)
      sme.mopa(1, left1, right, acc_dtype=acc_dtype)
    else:
      right1 = _load_b(b, ki, pair_n + width, width, group, raw_b)
      sme.mopa(1, left, right1, acc_dtype=acc_dtype)
  if tail_a is not None or tail_b is not None:
    left = _load_terminal_a(a, tail_a, groups - 1, pair_m, width, group, raw_a)
    right = _load_terminal_b(b, tail_b, groups - 1, pair_n, width, group, raw_b)
    sme.mopa(0, left, right, acc_dtype=acc_dtype)
    if rows:
      left1 = _load_terminal_a(a, tail_a, groups - 1, pair_m + width, width, group, raw_a)
      sme.mopa(1, left1, right, acc_dtype=acc_dtype)
    else:
      right1 = _load_terminal_b(b, tail_b, groups - 1, pair_n + width, width, group, raw_b)
      sme.mopa(1, left, right1, acc_dtype=acc_dtype)
  for q in T.unroll(2):
    if column_output:
      for column in T.serial(T.min(width, output.shape[1] - (pair_n + (0 if rows else q * width))), unroll=2):
        _finish_column(
          q,
          column,
          output[
            (pair_m + (q * width if rows else 0)) : (pair_m + (q * width if rows else 0)) + width,
            (pair_n + (0 if rows else q * width)) + column,
          ],
          acc_dtype,
        )
    else:
      for row in T.serial(T.min(width, output.shape[0] - (pair_m + (q * width if rows else 0))), unroll=2):
        _finish_row(
          q,
          row,
          output[
            (pair_m + (q * width if rows else 0)) + row,
            (pair_n + (0 if rows else q * width)) : (pair_n + (0 if rows else q * width)) + width,
          ],
          acc_dtype,
          epilogue,
          (pair_m + (q * width if rows else 0)) + row,
          (pair_n + (0 if rows else q * width)),
        )


@T.func
def _grouped_tile_1x1(
  a,
  b,
  output,
  mi,
  ni,
  width,
  *,
  initial,
  group,
  groups,
  raw_a,
  raw_b,
  initial_broadcast=None,
  tail_a=None,
  tail_b=None,
  acc_dtype=None,
  initial_storage=None,
  epilogue=None,
  column_output=False,
):
  if acc_dtype is None:
    acc_dtype = output.dtype
  prior_storage = output if initial_storage is None else initial_storage
  sme.zero_za()
  if initial_broadcast is not None:
    prior = sme.load(initial_broadcast[0, ni : ni + width])
    for row in T.serial(T.min(width, output.shape[0] - mi), unroll=2):
      sme.write_hor(0, row, prior)
  elif initial:
    for row in T.serial(T.min(width, output.shape[0] - mi), unroll=2):
      sme.load_hor(0, row, prior_storage[mi + row, ni : ni + width])
  for ki in T.serial(groups - (1 if tail_a is not None or tail_b is not None else 0), unroll=2):
    left = _load_a(a, ki, mi, width, group, raw_a)
    right = _load_b(b, ki, ni, width, group, raw_b)
    sme.mopa(0, left, right, acc_dtype=acc_dtype)
  if tail_a is not None or tail_b is not None:
    left = _load_terminal_a(a, tail_a, groups - 1, mi, width, group, raw_a)
    right = _load_terminal_b(b, tail_b, groups - 1, ni, width, group, raw_b)
    sme.mopa(0, left, right, acc_dtype=acc_dtype)
  if column_output:
    for column in T.serial(T.min(width, output.shape[1] - ni), unroll=2):
      _finish_column(0, column, output[mi : mi + width, ni + column], acc_dtype)
  else:
    for row in T.serial(T.min(width, output.shape[0] - mi), unroll=2):
      _finish_row(0, row, output[mi + row, ni : ni + width], acc_dtype, epilogue, mi + row, ni)



@T.func
def _grouped_tiles_1x1(
  a,
  b,
  output,
  *,
  initial,
  group,
  groups,
  raw_a,
  raw_b,
  initial_broadcast=None,
  tail_a=None,
  tail_b=None,
  acc_dtype=None,
  initial_storage=None,
  epilogue=None,
  column_output=False,
):
  if acc_dtype is None:
    acc_dtype = output.dtype
  with sme.region():
    width = sme.streaming_lanes(acc_dtype)
    for mi in T.serial(0, output.shape[0], width, unroll=1):
      for ni in T.serial(0, output.shape[1], width, unroll=1):
        _grouped_tile_1x1(
          a,
          b,
          output,
          mi,
          ni,
          width,
          initial=initial,
          group=group,
          groups=groups,
          raw_a=raw_a,
          raw_b=raw_b,
          initial_broadcast=initial_broadcast,
          tail_a=tail_a,
          tail_b=tail_b,
          acc_dtype=acc_dtype,
          initial_storage=initial_storage,
          epilogue=epilogue,
          column_output=column_output,
        )


@T.func
def _register_fp32_narrow(a, packed_b, output, reduction):
  """Use two ZA tiles for A's transpose and two for a single output word."""
  width = sme.streaming_lanes(T.float32)
  rows = a.shape[0]
  assert rows == output.shape[0] and output.shape[1] == width, "SME narrow dot output shape mismatch"
  weights = T.reshape(packed_b[:reduction * 2 * width], (reduction, 2 * width))
  with sme.region():
    word = sme.streaming_lanes(T.float32)
    for block in T.serial((rows + 2 * word - 1) // (2 * word), unroll=1):
      origin = block * 2 * word
      sme.zero_za()
      for chunk in T.serial((reduction + word - 1) // word, unroll=1):
        begin = chunk * word
        count = T.min(word, reduction - begin)
        for tile in T.unroll(2):
          start = origin + tile * word
          for row in T.serial(T.max(0, T.min(word, rows - start)), unroll=2):
            sme.load_hor(2 + tile, row, a[T.min(start + row, rows - 1), begin:begin + count])
        for col in T.serial(count, unroll=2):
          rhs = sme.load(weights[begin + col, :word])
          for tile in T.unroll(2):
            lhs = sme.read_ver(2 + tile, col, T.max(0, T.min(word, rows - origin - tile * word)))
            sme.mopa(tile, lhs, rhs)
      for tile in T.unroll(2):
        first = origin + tile * word
        for row in T.serial(T.max(0, T.min(word, rows - first)), unroll=2):
          sme.store_hor(tile, row, output[T.min(first + row, rows - 1), :])


@T.func
def dot_into(
  inputs,
  output,
  *,
  acc=None,
  acc_dtype=T.float32,
  epilogue=None,
  raw_a=None,
  raw_b=None,
  packed_a=None,
  packed_b=None,
  broadcast_acc=False,
  pack_raw_inputs=False,
  prepared_b=None,
  prepared_a=None,
  paired_fringe=False,
  register_fp32_narrow=False,
):
  """Instruction leaf; raw-layout reuse packing is an explicit caller policy.

  Dot leaves retain raw group-one loads by default. Matmul may enable
  optional raw packing after its cache/packing policy selects this leaf.
  Grouping, padding and producer staging required by an instruction remain
  independent of this policy.
  prepared_b is a matching private three-dimensional View from prepare_b:
  its real strides and zero padding are retained rather than decoded or
  repaired as external packed_b storage. Grouped-input A preparation is
  unchanged; explicitly prepared group-one inputs enter the packed route.
  prepared_a similarly retains prepare_a's private M/full-K panels across
  N leaves. Neither prepared operand is repacked or treated as external
  padding; instruction groups still cover only the consumer's logical K.
  """
  a, b = inputs
  a, b = T.as_value(a), T.as_value(b)
  if prepared_a is not None:
    T.static_assert(acc_dtype != T.int64 and packed_a is None)
    T.static_assert(len(prepared_a.shape) == 3)
    T.static_assert(prepared_a.dtype == a.dtype or
                    a.dtype == T.float32 and (prepared_a.dtype == T.bfloat16 or prepared_a.dtype == T.float16))
  if prepared_b is not None:
    T.static_assert(acc_dtype != T.int64 and packed_b is None)
    T.static_assert(len(prepared_b.shape) == 3)
    T.static_assert(prepared_b.dtype == b.dtype or
                    b.dtype == T.float32 and (prepared_b.dtype == T.bfloat16 or prepared_b.dtype == T.float16))
  # Extra reshape/preflight work regressed the tiny externally packed
  # resident leaf (~22% at 16x16x8). Keep its existing physical slices;
  # full word views apply to instruction-private packing, whose K loops
  # amortize preparation. External poison-padding repair stays identical.
  # BF16's tiny raw resident leaf also lost ~4% to this preparation. Its
  # two-halfword path retains the original slices until full-view lowering
  # can eliminate the added checks without growing the shared leaf.
  full_packed_views = packed_a is None and packed_b is None and a.dtype != T.bfloat16
  m, n, k = a.shape[0], b.shape[1], a.shape[1]
  if m > 0 and n > 0:
    group = acc_dtype.itemsize // a.dtype.itemsize
    assert k <= 9223372036854775807 - (group - 1), "SME reduction extent overflow"
    kp = (k + group - 1) // group * group
    if register_fp32_narrow:
      _register_fp32_narrow(raw_a, packed_b, output, k)
    if prepared_a is None and prepared_b is None and group == 1 and raw_a is not None and raw_b is not None:
      # Keep the compile-time policy outside the runtime profitability call:
      # a disabled dot must not elaborate that call's metadata or cache query.
      if pack_raw_inputs:
        _raw_group_one(
          a,
          b,
          raw_a,
          raw_b,
          output,
          acc,
          acc_dtype,
          epilogue,
          broadcast_acc,
          paired_fringe=paired_fringe,
        )
      else:
        # Private output protects overlapping raw producers on the gather path.
        _buffered_output(
          raw_a,
          raw_b,
          output,
          acc,
          acc_dtype,
          epilogue,
          group,
          groups=k,
          raw_a=True,
          raw_b=True,
          broadcast_acc=broadcast_acc,
          paired_fringe=paired_fringe,
        )
    elif acc_dtype == T.int64:
      # I16/I64 uses four halfwords per 64-bit accumulator lane. The public
      # I16 SME packing ABI instead groups two halfwords into a dword.
      # Retain the dedicated layout until a separate 64-bit ABI is available.
      left = grouped_operand(a, side="A", group=group, spatial=m, reduction=kp)
      right = grouped_operand(b, side="B", group=group, spatial=n, reduction=kp)
      _output(
        left,
        right,
        output,
        acc,
        acc_dtype,
        epilogue,
        group,
        broadcast_acc=broadcast_acc,
        paired_fringe=paired_fringe,
      )
    else:
      width = sme.streaming_lanes(acc_dtype)
      assert m <= 9223372036854775807 - (2 * width - 1), "SME spatial extent overflow"
      assert n <= 9223372036854775807 - (2 * width - 1), "SME spatial extent overflow"
      if prepared_a is not None:
        # Whole-chunk private storage can exceed logical ceil(K/group).
        # Keep its native strides and let _input_b select only logical groups.
        _input_b(
          prepared_a,
          b,
          packed_b,
          raw_b,
          output,
          acc,
          acc_dtype,
          epilogue,
          group,
          kp,
          width,
          broadcast_acc,
          full_packed_views,
          prepared_b=prepared_b,
          paired_fringe=paired_fringe,
        )
      elif packed_a is not None:
        shape_a = ((m + 2 * width - 1) // (2 * width), kp // group, 2 * width * group)
        source_a = T.reshape(packed_a[: shape_a[0] * kp * 2 * width], shape_a)
        if k % group == 0:
          _input_b(
            source_a,
            b,
            packed_b,
            raw_b,
            output,
            acc,
            acc_dtype,
            epilogue,
            group,
            kp,
            width,
            broadcast_acc,
            full_packed_views,
            prepared_b=prepared_b,
            paired_fringe=paired_fringe,
          )
        else:
          saved_a = T.alloc((shape_a[0], 1, shape_a[2]), dtype=a.dtype)
          _repair_packed_tail(source_a, saved_a, k, group)
          _input_b(
            source_a,
            b,
            packed_b,
            raw_b,
            output,
            acc,
            acc_dtype,
            epilogue,
            group,
            kp,
            width,
            broadcast_acc,
            full_packed_views,
            tail_a=saved_a,
            prepared_b=prepared_b,
            paired_fringe=paired_fringe,
          )
      else:
        left = _packed_operand(a, "A", acc_dtype, raw_a)
        _input_b(
          left,
          b,
          packed_b,
          raw_b,
          output,
          acc,
          acc_dtype,
          epilogue,
          group,
          kp,
          width,
          broadcast_acc,
          full_packed_views,
          prepared_b=prepared_b,
          paired_fringe=paired_fringe,
        )


@T.func
def _raw_group_one(
  a, b, raw_a, raw_b, output, acc, dtype, epilogue, broadcast_acc, paired_fringe=False
):
  # MOPA consumes spatial vectors. A's M-contiguous and B's N-contiguous
  # native layouts already provide them without a transposition copy.
  if raw_a.strides[0] == 1 and raw_b.strides[1] == 1:
    _buffered_output(
      raw_a,
      raw_b,
      output,
      acc,
      dtype,
      epilogue,
      1,
      groups=a.shape[1],
      raw_a=True,
      raw_b=True,
      broadcast_acc=broadcast_acc,
      paired_fringe=paired_fringe,
    )
  elif _prefer_raw_packing(a.shape[0], b.shape[1], a.shape[1], dtype):
    if raw_a.strides[0] == 1:
      packed_right_only = _packed_operand(b, "B", dtype, raw_b)
      _buffered_output(
        raw_a,
        packed_right_only,
        output,
        acc,
        dtype,
        epilogue,
        1,
        groups=a.shape[1],
        raw_a=True,
        broadcast_acc=broadcast_acc,
        paired_fringe=paired_fringe,
      )
    elif raw_b.strides[1] == 1:
      packed_left_only = _packed_operand(a, "A", dtype, raw_a)
      _buffered_output(
        packed_left_only,
        raw_b,
        output,
        acc,
        dtype,
        epilogue,
        1,
        groups=a.shape[1],
        raw_b=True,
        broadcast_acc=broadcast_acc,
        paired_fringe=paired_fringe,
      )
    else:
      left = _packed_operand(a, "A", dtype, raw_a)
      right = _packed_operand(b, "B", dtype, raw_b)
      _output(
        left,
        right,
        output,
        acc,
        dtype,
        epilogue,
        1,
        groups=a.shape[1],
        broadcast_acc=broadcast_acc,
        paired_fringe=paired_fringe,
      )
  else:
    _buffered_output(
      raw_a,
      raw_b,
      output,
      acc,
      dtype,
      epilogue,
      1,
      groups=a.shape[1],
      raw_a=True,
      raw_b=True,
      broadcast_acc=broadcast_acc,
      paired_fringe=paired_fringe,
    )


@T.func
def _input_b(
  left,
  b,
  packed_b,
  raw_b,
  output,
  acc,
  dtype,
  epilogue,
  group,
  kp,
  width,
  broadcast_acc,
  full_packed_views,
  tail_a=None,
  prepared_b=None,
  paired_fringe=False,
):
  if prepared_b is not None:
    # Consume only logical groups; private chunk padding changes each
    # physical panel's K stride and must never be flattened into public ABI.
    _output(
      left,
      prepared_b,
      output,
      acc,
      dtype,
      epilogue,
      group,
      groups=kp // group,
      broadcast_acc=broadcast_acc,
      full_packed_views=full_packed_views,
      tail_a=tail_a,
      paired_fringe=paired_fringe,
    )
  elif packed_b is not None:
    shape_b = ((b.shape[1] + 2 * width - 1) // (2 * width), kp // group, 2 * width * group)
    source_b = T.reshape(packed_b[: shape_b[0] * kp * 2 * width], shape_b)
    if b.shape[0] % group == 0:
      _output(
        left,
        source_b,
        output,
        acc,
        dtype,
        epilogue,
        group,
        groups=kp // group,
        broadcast_acc=broadcast_acc,
        full_packed_views=full_packed_views,
        tail_a=tail_a,
        paired_fringe=paired_fringe,
      )
    else:
      saved_b = T.alloc((shape_b[0], 1, shape_b[2]), dtype=b.dtype)
      _repair_packed_tail(source_b, saved_b, b.shape[0], group)
      _output(
        left,
        source_b,
        output,
        acc,
        dtype,
        epilogue,
        group,
        groups=kp // group,
        broadcast_acc=broadcast_acc,
        full_packed_views=full_packed_views,
        tail_a=tail_a,
        tail_b=saved_b,
        paired_fringe=paired_fringe,
      )
  else:
    right = _packed_operand(b, "B", dtype, raw_b)
    _output(
      left,
      right,
      output,
      acc,
      dtype,
      epilogue,
      group,
      groups=kp // group,
      broadcast_acc=broadcast_acc,
      full_packed_views=full_packed_views,
      tail_a=tail_a,
      paired_fringe=paired_fringe,
    )


@T.func
def _output(
  left,
  right,
  output,
  acc,
  acc_dtype,
  epilogue,
  group,
  *,
  groups=None,
  broadcast_acc=False,
  full_packed_views=True,
  tail_a=None,
  tail_b=None,
  paired_fringe=False,
):
  narrow = acc_dtype == T.float32 and (output.dtype == T.bfloat16 or output.dtype == T.float16)
  if epilogue is None:
    if output.dtype == acc_dtype and output.strides[1] == 1:
      if acc is not None and broadcast_acc:
        prior = _broadcast_seed(acc, output.shape[1], acc_dtype)
        _grouped_tiles(
          left,
          right,
          output,
          initial=False,
          group=group,
          groups=groups,
          initial_broadcast=prior,
          full_packed_views=full_packed_views,
          tail_a=tail_a,
          tail_b=tail_b,
          paired_fringe=paired_fringe,
        )
      else:
        if acc is not None:
          T.store(output, T.broadcast_to(T.cast(T.as_value(acc), acc_dtype), output.shape))
        _grouped_tiles(
          left,
          right,
          output,
          initial=acc is not None,
          group=group,
          groups=groups,
          full_packed_views=full_packed_views,
          tail_a=tail_a,
          tail_b=tail_b,
          paired_fringe=paired_fringe,
        )
    elif (
      output.strides[1] == 1 and acc is None and narrow
      and T.min(output.shape[0], output.shape[1]) >= 2 * sme.streaming_lanes(acc_dtype)
      and (
        paired_fringe or (
          output.shape[0] % (2 * sme.streaming_lanes(acc_dtype)) == 0
          and output.shape[1] % (2 * sme.streaming_lanes(acc_dtype)) == 0
        )
      )
    ):
      # Two neighboring ZA words convert to one narrow memory word.
      _fused_output(
        left, right, output, acc, acc_dtype, None, group,
        groups=groups, broadcast_acc=broadcast_acc, full_packed_views=full_packed_views,
        tail_a=tail_a, tail_b=tail_b,
        paired_fringe=paired_fringe,
      )
    elif output.strides[0] == 1 and (output.dtype == acc_dtype or narrow):
      _fused_output(
        left,
        right,
        output,
        acc,
        acc_dtype,
        None,
        group,
        groups=groups,
        broadcast_acc=broadcast_acc,
        full_packed_views=full_packed_views,
        tail_a=tail_a,
        tail_b=tail_b,
        column_output=True,
        paired_fringe=paired_fringe,
      )
    else:
      _buffered_output(
        left,
        right,
        output,
        acc,
        acc_dtype,
        epilogue,
        group,
        groups=groups,
        broadcast_acc=broadcast_acc,
        full_packed_views=full_packed_views,
        tail_a=tail_a,
        tail_b=tail_b,
        paired_fringe=paired_fringe,
      )
  elif epilogue.streaming_pointwise and output.dtype.itemsize <= acc_dtype.itemsize:
    if output.strides[1] == 1 and _row_operands_disjoint(epilogue.streaming_rows, output):
      _fused_output(
        left,
        right,
        output,
        acc,
        acc_dtype,
        epilogue,
        group,
        groups=groups,
        broadcast_acc=broadcast_acc,
        full_packed_views=full_packed_views,
        tail_a=tail_a,
        tail_b=tail_b,
        paired_fringe=paired_fringe,
      )
    else:
      _buffered_output(
        left,
        right,
        output,
        acc,
        acc_dtype,
        epilogue,
        group,
        groups=groups,
        broadcast_acc=broadcast_acc,
        full_packed_views=full_packed_views,
        tail_a=tail_a,
        tail_b=tail_b,
        paired_fringe=paired_fringe,
      )
  else:
    _buffered_output(
      left,
      right,
      output,
      acc,
      acc_dtype,
      epilogue,
      group,
      groups=groups,
      broadcast_acc=broadcast_acc,
      full_packed_views=full_packed_views,
      tail_a=tail_a,
      tail_b=tail_b,
      paired_fringe=paired_fringe,
    )


@T.func
def _fused_output(
  left,
  right,
  output,
  acc,
  dtype,
  epilogue,
  group,
  *,
  groups=None,
  broadcast_acc=False,
  full_packed_views=True,
  tail_a=None,
  tail_b=None,
  column_output=False,
  paired_fringe=False,
):
  # Producers are already privately packed (or checked nonaliasing external
  # panels). Snapshot the entire initializer before the first output write;
  # an initializer may alias C or broadcast its first row. Any in-place
  # epilogue read sees only the destination lanes it is about to overwrite.
  if acc is not None and broadcast_acc:
    prior = _broadcast_seed(acc, output.shape[1], dtype)
    _grouped_tiles(
      left,
      right,
      output,
      initial=False,
      group=group,
      groups=groups,
      initial_broadcast=prior,
      full_packed_views=full_packed_views,
      tail_a=tail_a,
      tail_b=tail_b,
      acc_dtype=dtype,
      epilogue=epilogue,
      column_output=column_output,
      paired_fringe=paired_fringe,
    )
  elif acc is not None:
    initial = T.alloc(output.shape, dtype=dtype)
    seed_accumulator(acc, initial, output.shape[0], output.shape[1], dtype)
    _grouped_tiles(
      left,
      right,
      output,
      initial=True,
      group=group,
      groups=groups,
      initial_storage=initial,
      full_packed_views=full_packed_views,
      tail_a=tail_a,
      tail_b=tail_b,
      acc_dtype=dtype,
      epilogue=epilogue,
      column_output=column_output,
      paired_fringe=paired_fringe,
    )
  else:
    _grouped_tiles(
      left,
      right,
      output,
      initial=False,
      group=group,
      groups=groups,
      full_packed_views=full_packed_views,
      tail_a=tail_a,
      tail_b=tail_b,
      acc_dtype=dtype,
      epilogue=epilogue,
      column_output=column_output,
      paired_fringe=paired_fringe,
    )


@T.func
def _broadcast_seed(acc, columns, dtype):
  # Snapshot before any output write, including a bias alias of C's first row.
  # Repeated ZA row writes preserve +/-0 and NaN payloads. MOPA with a vector
  # of ones would introduce floating-point arithmetic into initialization.
  prior = T.alloc((1, columns), dtype=dtype)
  T.store(prior, T.broadcast_to(T.cast(T.as_value(acc), dtype), prior.shape))
  return prior


@T.func
def _buffered_output(
  left,
  right,
  output,
  acc,
  dtype,
  epilogue,
  group,
  *,
  groups=None,
  raw_a=False,
  raw_b=False,
  broadcast_acc=False,
  full_packed_views=True,
  tail_a=None,
  tail_b=None,
  paired_fringe=False,
):
  result = T.alloc(output.shape, dtype=dtype)
  if acc is not None and broadcast_acc:
    prior = _broadcast_seed(acc, output.shape[1], dtype)
    _grouped_tiles(
      left,
      right,
      result,
      initial=False,
      group=group,
      groups=groups,
      raw_a=raw_a,
      raw_b=raw_b,
      initial_broadcast=prior,
      full_packed_views=full_packed_views,
      tail_a=tail_a,
      tail_b=tail_b,
      paired_fringe=paired_fringe,
    )
  else:
    if acc is not None:
      seed_accumulator(acc, result, output.shape[0], output.shape[1], dtype)
    _grouped_tiles(
      left,
      right,
      result,
      initial=acc is not None,
      group=group,
      groups=groups,
      raw_a=raw_a,
      raw_b=raw_b,
      full_packed_views=full_packed_views,
      tail_a=tail_a,
      tail_b=tail_b,
      paired_fringe=paired_fringe,
    )
  finish_matrix(result, output, epilogue=epilogue)


@T.func
def _prefer_raw_packing(m, n, k, dtype):
  # Optional matmul reuse policy; plain dot never requests this predicate.
  # Amortize transposition over several register tiles and enough K work.
  # Count packing in the operation's timing. Keep tiny and nonresident
  # problems on their bounded direct path. Division avoids M+N overflow.
  return (m >= 2 * sme.streaming_lanes(dtype) and n >= 2 * sme.streaming_lanes(dtype)
          and k >= 64 and m <= 2 * T.cache_bytes("L2") // k // dtype.itemsize - n)


@T.func
def _direct_dot(a, b, output, paired_fringe=False):
  """Raw dot traversal, with one lexical owner and no optional online pack."""
  if output.shape[0] > 0 and output.shape[1] > 0:
    _grouped_tiles(
      a, b, output, initial=False, group=1, groups=a.shape[1], raw_a=True, raw_b=True, paired_fringe=paired_fringe
    )


@T.func
def direct_dot(a, b, output, paired_fringe=False):
  """Protect overlapping raw producers before entering the one ZA owner.

  Copies are scalar-element storage and only occur on the overlap branch.
  They are alias preservation, not matrix-instruction packing. Neither dot
  family nor cache traversal is chosen in the native instruction printer.
  Optional reuse packing belongs to the matmul caller rather than this dot.
  """
  T.static_assert(a.dtype == b.dtype and b.dtype == output.dtype)
  T.static_assert(a.dtype == T.float32 or a.dtype == T.float64)
  assert a.shape[1] == b.shape[0], "incompatible SME dot reduction extents"
  assert output.shape[0] == a.shape[0] and output.shape[1] == b.shape[1], "SME dot output shape mismatch"
  if T.view_disjoint(a, output) and T.view_disjoint(b, output):
    _direct_dot(a, b, output, paired_fringe=paired_fringe)
  else:
    saved_a = T.alloc(a.shape, dtype=a.dtype)
    saved_b = T.alloc(b.shape, dtype=b.dtype)
    T.copy(a, saved_a)
    T.copy(b, saved_b)
    _direct_dot(saved_a, saved_b, output, paired_fringe=paired_fringe)
