# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Serial batched products and explicit shared-operand flattening in the DSL."""

from .. import dsl as T


@T.func
def batched_matmul(
  a,
  b,
  *,
  acc=None,
  batch_size=None,
  acc_dtype=None,
  BM=None,
  BN=None,
  BK=None,
  packing="auto",
  implementation="auto",
  strategy="auto",
  raw_inputs=None,
  shared_packing=False,
):
  """Compute [batch,M,K] @ [batch,K,N], allowing either input to be shared.

  Inputs are logical views or computation values with rank two or three;
  rank-two inputs are shared, and a rank-three batch extent of one broadcasts.
  The result has shape [batch,M,N], and initializers broadcast to that shape.
  By default batch is the broadcast extent of A and B. An explicit batch_size
  can repeat shared operands to the requested extent.
  ``auto`` uses optional raw_inputs layout hints for bounded shared-input
  folds; hints select scheduling but never replace producer reads. Missing
  or unmergeable hints retain serial products. ``serial`` preserves
  independent rank-two products. Explicit ``rows`` folds
  batch*M for shared B; ``columns`` folds batch*N for shared A. These are
  logical transforms: unusual strides may need staging and are
  never asserted to be zero-copy. Block/packing options reach each rank-two
  product unchanged; the folded shape is the scheduling problem in a fold.

  A complete private result protects reads from cross-batch overlap with the
  caller's eventual destination. The "grid" strategy launches independent
  batches. Explicit shared_packing=True
  prepares each rank-two shared operand once before traversal.
  """
  a, b = T.as_value(a), T.as_value(b)
  T.static_assert(len(a.shape) == 2 or len(a.shape) == 3)
  T.static_assert(len(b.shape) == 2 or len(b.shape) == 3)
  T.static_assert(strategy == "auto" or strategy == "serial" or strategy == "rows" or strategy == "columns" or strategy == "grid")
  a_batches = a.shape[0] if len(a.shape) == 3 else 1
  b_batches = b.shape[0] if len(b.shape) == 3 else 1
  batches = (b_batches if a_batches == 1 else a_batches) if batch_size is None else batch_size
  m, k = a.shape[-2], a.shape[-1]
  n = b.shape[-1]
  assert b.shape[-2] == k, "batched matmul contraction extent mismatch"
  if len(a.shape) == 3:
    assert a.shape[0] == batches or a.shape[0] == 1, "incompatible A batch extent"
  if len(b.shape) == 3:
    assert b.shape[0] == batches or b.shape[0] == 1, "incompatible B batch extent"
  if acc_dtype is None:
    if (a.dtype == T.int8 or a.dtype == T.uint8) and (b.dtype == T.int8 or b.dtype == T.uint8):
      acc_dtype = T.int32
    elif (a.dtype == T.int16 or a.dtype == T.uint16) and (b.dtype == T.int16 or b.dtype == T.uint16):
      acc_dtype = T.int64
    elif a.dtype == T.float64 or b.dtype == T.float64:
      acc_dtype = T.float64
    else:
      acc_dtype = T.float32
  acc_dtype = T.cast(0, acc_dtype).dtype
  shape = (batches, m, n)
  partial = T.alloc(shape, dtype=acc_dtype)
  if acc is not None:
    initial = T.broadcast_to(T.cast(T.as_value(acc), acc_dtype), shape)
  if raw_inputs is not None:
    raw_a, raw_b = raw_inputs
    T.static_assert(len(raw_a.shape) == len(a.shape) and len(raw_b.shape) == len(b.shape))
    assert raw_a.shape[-2] == m and raw_a.shape[-1] == k, "raw A hint shape mismatch"
    assert raw_b.shape[-2] == k and raw_b.shape[-1] == n, "raw B hint shape mismatch"
    if len(a.shape) == 3:
      assert raw_a.shape[0] == a.shape[0], "raw A hint batch mismatch"
    if len(b.shape) == 3:
      assert raw_b.shape[0] == b.shape[0], "raw B hint batch mismatch"
  if shared_packing:
    if len(a.shape) == 2:
      a = T.pack(a, side="A", format="auto")
    if len(b.shape) == 2:
      b = T.pack(b, side="B", format="auto")
  if strategy == "auto" and raw_inputs is not None:
    if _auto_rows(a, b, raw_a, batches, m, n, k):
      _execute(
        a,
        b,
        partial,
        None if acc is None else initial,
        acc_dtype,
        BM,
        BN,
        BK,
        packing,
        implementation,
        "rows",

      )
    elif _auto_columns(a, b, raw_b, batches, m, n, k):
      _execute(
        a,
        b,
        partial,
        None if acc is None else initial,
        acc_dtype,
        BM,
        BN,
        BK,
        packing,
        implementation,
        "columns",

      )
    else:
      _execute(
        a,
        b,
        partial,
        None if acc is None else initial,
        acc_dtype,
        BM,
        BN,
        BK,
        packing,
        implementation,
        "serial",

      )
  else:
    _execute(
      a,
      b,
      partial,
      None if acc is None else initial,
      acc_dtype,
      BM,
      BN,
      BK,
      packing,
      implementation,
      "serial" if strategy == "auto" else strategy,

    )
  return T.load(partial)


@T.func
def _execute(a, b, partial, initial, acc_dtype, BM, BN, BK, packing, implementation, mode):
  batches, m, n = partial.shape
  k = a.shape[-1]
  if mode == "rows":
    T.static_assert(len(a.shape) == 3)
    if len(b.shape) == 3:
      assert b.shape[0] == 1, "row flatten requires shared B"
      shared_b = b[0, :, :]
    else:
      shared_b = b
    assert a.shape[0] == batches, "row flatten requires an unbroadcast A batch"
    flat_a = T.reshape(a, (batches * m, k))
    flat_output = T.reshape(partial, (batches * m, n))
    result = T.matmul(
      flat_a,
      shared_b,
      acc=None if initial is None else T.reshape(initial, (batches * m, n)),
      acc_dtype=acc_dtype,
      BM=BM,
      BN=BN,
      BK=BK,
      packing=packing,
      implementation=implementation,
    )
    T.store(flat_output, result)
  elif mode == "columns":
    T.static_assert(len(b.shape) == 3)
    if len(a.shape) == 3:
      assert a.shape[0] == 1, "column flatten requires shared A"
      shared_a = a[0, :, :]
    else:
      shared_a = a
    assert b.shape[0] == batches, "column flatten requires an unbroadcast B batch"
    flat_b = T.reshape(T.transpose(b, axes=(1, 0, 2)), (k, batches * n))
    flat_output = T.alloc((m, batches * n), dtype=acc_dtype)
    result = T.matmul(
      shared_a,
      flat_b,
      acc=None if initial is None else T.reshape(T.transpose(initial, axes=(1, 0, 2)), (m, batches * n)),
      acc_dtype=acc_dtype,
      BM=BM,
      BN=BN,
      BK=BK,
      packing=packing,
      implementation=implementation,
    )
    T.store(flat_output, result)
    for column_batch in T.serial(batches, unroll=1):
      T.store(partial[column_batch, :, :], T.load(flat_output[:, column_batch * n : (column_batch + 1) * n]))
  else:
    if mode == "serial":
      for batch in T.serial(batches, unroll=1):
        _batch_program(a, b, partial, initial, batch, acc_dtype, BM, BN, BK, packing, implementation)
    else:
      for batch in T.grid(batches):
        _batch_program(a, b, partial, initial, batch, acc_dtype, BM, BN, BK, packing, implementation)


@T.func
def _batch_program(a, b, partial, initial, batch, acc_dtype, BM, BN, BK, packing, implementation):
  left = a if len(a.shape) == 2 else a[0 if a.shape[0] == 1 else batch, :, :]
  right = b if len(b.shape) == 2 else b[0 if b.shape[0] == 1 else batch, :, :]
  result = T.matmul(
    left,
    right,
    acc=None if initial is None else initial[batch, :, :],
    acc_dtype=acc_dtype,
    BM=BM,
    BN=BN,
    BK=BK,
    packing=packing,
    implementation=implementation,
  )
  T.store(partial[batch, :, :], result)


@T.func
def _auto_rows(a, b, raw_a, batches, m, n, k):
  if len(a.shape) == 3:
    shared_b = True if len(b.shape) == 2 else b.shape[0] == 1
    result = (
      shared_b
      and a.shape[0] == batches
      and batches > 1
      and m > 0
      and m <= 16
      and n > 0
      and k > 0
      and batches <= 64 // T.max(1, m)
      and raw_a.strides[2] == 1
      and raw_a.strides[1] == k
      and raw_a.strides[0] == m * k
    )
  else:
    result = False
  return result


@T.func
def _auto_columns(a, b, raw_b, batches, m, n, k):
  if len(b.shape) == 3:
    shared_a = True if len(a.shape) == 2 else a.shape[0] == 1
    result = (
      shared_a
      and b.shape[0] == batches
      and batches >= 4
      and m == 1
      and n > 0
      and k > 0
      and n <= 64 // T.max(1, batches)
      and raw_b.strides[2] == 1
      and raw_b.strides[0] == n
      and raw_b.strides[1] == batches * n
    )
  else:
    result = False
  return result
