# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Framework-independent logical geometry for counter-based samples."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import IntEnum
from typing import Iterable, SupportsIndex

from ._key import Key, _integer, _MAX_SIZE, _require_key


class Distribution(IntEnum):
  # High Threefry counter word, fixed for stream format version 1.
  BITS = 0
  UNIFORM = 1
  NORMAL = 2


@dataclass(frozen=True, slots=True)
class StreamDescriptor:
  """Logical sample positions, starting at origin and decoding inner axes first."""

  key: Key
  origin: int
  width: int
  step: int
  axes: tuple[tuple[int, int], ...]

  def __post_init__(self):
    _require_key(self.key)
    if type(self.origin) is not int or not 0 <= self.origin <= _MAX_SIZE:
      raise ValueError("stream origin must fit in a nonnegative int64")
    if type(self.width) is not int or not 0 <= self.width <= _MAX_SIZE:
      raise ValueError("stream width must fit in a nonnegative int64")
    if not isinstance(self.axes, tuple) or any(type(axis) is not tuple or len(axis) != 2 for axis in self.axes):
      raise TypeError("stream outer axes must be immutable extent/stride pairs")
    lo = hi = self.origin
    for extent, stride in ((self.width, self.step), *self.axes):
      if type(extent) is not int or type(stride) is not int or not 0 <= extent <= _MAX_SIZE:
        raise ValueError("invalid stream extent or stride")
      if not -_MAX_SIZE <= stride <= _MAX_SIZE or stride == 0:
        raise ValueError("stream strides must be nonzero and fit in int64")
      delta = max(0, extent - 1) * stride
      lo += min(0, delta)
      hi += max(0, delta)
    if not 0 <= lo <= hi <= _MAX_SIZE:
      raise ValueError("stream positions must fit in a nonnegative int64")

  @property
  def contiguous(self) -> bool:
    return not self.axes and self.step == 1


@dataclass(frozen=True, slots=True)
class SliceKey:
  """A stream bound to the rank-preserving rectangular slice from slice_key."""

  global_shape: tuple[int, ...]
  shape: tuple[int, ...]
  descriptor: StreamDescriptor

  def __post_init__(self):
    if not isinstance(self.descriptor, StreamDescriptor):
      raise TypeError("slice requires a StreamDescriptor")
    if type(self.global_shape) is not tuple or type(self.shape) is not tuple:
      raise TypeError("slice shapes must be immutable tuples")
    if len(self.shape) != len(self.global_shape) or any(
      type(local) is not int or type(total) is not int or not 0 <= local <= total <= _MAX_SIZE
      for local, total in zip(self.shape, self.global_shape)
    ):
      raise ValueError("slice extents must be within the global shape")
    actual = self.descriptor.width * math.prod(n for n, _ in self.descriptor.axes)
    if actual != math.prod(self.shape) or math.prod(self.global_shape) > _MAX_SIZE:
      raise ValueError("stream descriptor length must agree with the slice and global shapes")

  @property
  def key(self) -> Key:
    return self.descriptor.key


def shape_tuple(shape: Iterable[SupportsIndex]) -> tuple[int, ...]:
  result = tuple(_integer(extent, "extent") for extent in shape)
  if any(extent < 0 or extent > _MAX_SIZE for extent in result):
    raise ValueError("tensor extents must fit in a nonnegative int64")
  if math.prod(result) > _MAX_SIZE:
    raise ValueError("logical tensor contains more than 2**63 - 1 elements")
  return result


def slice_key(stream: Key, global_shape: Iterable[SupportsIndex], index=Ellipsis) -> SliceKey:
  """Bind a stream to global row-major element positions in a rectangular slice.

  Slices follow Python start/stop/step semantics. Missing axes select the
  whole axis. The result keeps all axes, and the sampler infers its shape.
  """
  stream = _require_key(stream)
  shape = shape_tuple(global_shape)
  if isinstance(index, slice) or index is Ellipsis:
    index = (index,)
  if not isinstance(index, tuple) or sum(item is Ellipsis for item in index) > 1:
    raise TypeError("index must be a slice or a tuple of slices and at most one ellipsis")
  explicit = sum(item is not Ellipsis for item in index)
  if explicit > len(shape):
    raise IndexError("too many slices for the global shape")
  tail = (slice(None),) * (len(shape) - explicit)
  if any(item is Ellipsis for item in index):
    index = tuple(axis for item in index for axis in (tail if item is Ellipsis else (item,)))
  else:
    index += tail
  local_shape, strides = [], []
  origin, dense_stride = 0, 1
  for extent, selection in zip(reversed(shape), reversed(index)):
    if not isinstance(selection, slice):
      raise TypeError("slice_key uses rank-preserving slices")
    start, stop, step = selection.indices(extent)
    length = len(range(start, stop, step))
    local_shape.append(length)
    strides.append(step * dense_stride if length > 1 else 0)
    origin += start * dense_stride
    dense_stride *= extent
  local_shape = tuple(reversed(local_shape))
  if 0 in local_shape:
    origin, width, step, axes = 0, 0, 1, ()
  else:
    width, step, axes = _collapse_axes(local_shape, tuple(reversed(strides)))
  return SliceKey(shape, local_shape, StreamDescriptor(stream, origin, width, step, axes))


def key_words(key: Key | SliceKey) -> tuple[int, int, int]:
  """Encode a contiguous stream as (origin, key word 0, key word 1) in int64."""
  if isinstance(key, Key):
    return 0, *key._signed_words()
  if isinstance(key, SliceKey) and key.descriptor.contiguous:
    return key.descriptor.origin, *key.key._signed_words()
  raise ValueError("key words require a contiguous logical interval")


def _collapse_axes(
  shape: tuple[int, ...], strides: tuple[int, ...]
) -> tuple[int, int, tuple[tuple[int, int], ...]]:
  # Merge exact affine runs, then expose the fast axis separately.
  # The remaining axes are ordered from the innermost to the outermost.
  axes = []
  for extent, stride in zip(shape, strides):
    if extent <= 1:
      continue
    if axes and axes[-1][1] == extent * stride:
      merged, _ = axes.pop()
      extent *= merged
    axes.append((extent, stride))
  width, step = axes.pop() if axes else (1, 1)
  return width, step, tuple(reversed(axes))
