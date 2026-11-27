# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Carry-only scans and scans over tensor slices or existing state rows."""
from dataclasses import dataclass

from .capture import current_capture
from ._value_cache import _lowering


@dataclass(frozen=True, slots=True)
class ScanRows:
  """Indexable per-step pytrees, with storage kept in the original rows."""
  rows: tuple


def _length(length, available):
  if length is None:
    if available is None:
      raise ValueError("scan requires length when xs is absent")
    return available
  if type(length) is not int or length < 0:
    raise ValueError("scan length must be a nonnegative integer")
  if available is not None and length > available:
    raise ValueError("scan length exceeds the input axis")
  return length


def scan(body, init, xs=None, *, length=None, dim=0, reverse=False, indexed=False,
         sample_limit=None, distinct_state=False, structured_replay=False):
  """Return the final carry with no accumulated output sequence.

  Body accepts `carry` or `(carry, x)`. With indexed=True, the index is
  prepended. Tensor pytrees are sliced with views along dim. ScanRows takes
  existing rows without stacking them. The explicit structured compiler
  stages the body once and binds concrete Tensor rows for the replay lifetime.
  Ordinary eager execution records observed iterations
  in an active semantic capture. sample_limit is a request-discovery hint;
  distinct_state preserves per-row observation in a semantic capture.
  """
  builder = _lowering.get()
  if builder is not None:
    return builder.scan(body, init, xs, length=length, dim=dim,
                        reverse=reverse, indexed=indexed)

  from torch.utils._pytree import tree_flatten, tree_unflatten

  row = None
  if isinstance(xs, ScanRows):
    row = xs.rows.__getitem__
    length = _length(length, len(xs.rows))
  elif xs is not None:
    leaves, spec = tree_flatten(xs)
    if not leaves:
      raise ValueError("scan tensor inputs need at least one leaf")
    available = leaves[0].size(dim)
    if any(value.size(dim) != available for value in leaves[1:]):
      raise ValueError("scan inputs must have the same axis length")
    length = _length(length, available)

    def row(index):
      return tree_unflatten([value.select(dim, index) for value in leaves], spec)
  else:
    length = _length(length, None)

  capture = current_capture()
  observed = (length if sample_limit is None or (distinct_state and capture is not None)
              else min(length, _length(sample_limit, None)))
  indexes = range(length - 1, length - observed - 1, -1) if reverse else range(observed)

  def apply(index, carry):
    operands = (carry,) if row is None else (carry, row(index))
    return body(index, *operands) if indexed else body(*operands)

  carry = init
  if capture is None:
    for index in indexes:
      carry = apply(index, carry)
    return carry
  loop = capture.declare_loop(getattr(body, "__qualname__", "scan"), length, attributes={
      "adapter": "vecops.graph.scan", "reverse": reverse, "with_inputs": xs is not None,
      **({"structured_replay": True} if structured_replay else {}),
  })
  try:
    for position, index in enumerate(indexes):
      role = "prologue" if position == 0 else "steady_sample"
      with loop.iteration(index, role=role, inputs=carry) as state:
        carry = apply(index, carry)
        state["outputs"] = carry
  finally:
    loop.close()
  return carry
