# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Immutable stream identities and affine addressing for random tensors."""

from __future__ import annotations

import math
import operator
from dataclasses import dataclass
from hashlib import blake2b
from typing import Iterable, SupportsIndex

_FORMAT = b"VRK\x01"
_MAX_SIZE = (1 << 63) - 1


def _integer(value: SupportsIndex, name: str) -> int:
  if isinstance(value, bool):
    raise TypeError(f"{name} must be an integer")
  try:
    return operator.index(value)
  except TypeError:
    raise TypeError(f"{name} must be an integer") from None


def shape_tuple(shape: Iterable[SupportsIndex]) -> tuple[int, ...]:
  result = tuple(_integer(extent, "extent") for extent in shape)
  if any(extent < 0 or extent > _MAX_SIZE for extent in result):
    raise ValueError("tensor extents must fit in a nonnegative int64")
  if math.prod(result) > _MAX_SIZE:
    raise ValueError("logical tensor contains more than 2**63 - 1 elements")
  return result


@dataclass(frozen=True)
class Key:
  """Version 1 stream identity for the Threefry2x64 sampler.

  Use :func:`key` to construct a key from a seed. Serialization includes
  the stream format version and preserves the identity across processes.
  """

  _payload: bytes

  def __post_init__(self) -> None:
    if not isinstance(self._payload, bytes) or len(self._payload) != 16:
      raise ValueError("a random key requires 16 bytes")

  def to_bytes(self) -> bytes:
    return _FORMAT + self._payload

  @classmethod
  def from_bytes(cls, data: bytes) -> Key:
    if not isinstance(data, bytes) or len(data) != 20 or data[:4] != _FORMAT:
      raise ValueError("invalid or unsupported random key format")
    return cls(data[4:])

  def _signed_words(self) -> tuple[int, int]:
    return (
      int.from_bytes(self._payload[:8], "little", signed=True),
      int.from_bytes(self._payload[8:], "little", signed=True),
    )


def key(seed: SupportsIndex) -> Key:
  """Create a stream from a seed in the range accepted by torch.manual_seed."""
  seed = _integer(seed, "seed")
  if not -(1 << 63) <= seed < (1 << 64):
    raise ValueError("seed must be in [-2**63, 2**64 - 1]")
  return Key(blake2b(
    (seed % (1 << 64)).to_bytes(8, "little"), digest_size=16, person=b"vecops.seed.v1",
  ).digest())


def _require_key(value: Key) -> Key:
  if not isinstance(value, Key):
    raise TypeError("expected an unbound vecops random Key")
  return value


def _label(value: str | SupportsIndex) -> bytes:
  if isinstance(value, str):
    return b"s" + value.encode("utf-8")
  number = _integer(value, "stream label")
  magnitude = abs(number)
  return (b"n" if number < 0 else b"i") + magnitude.to_bytes((magnitude.bit_length() + 7) // 8, "little")


def fold_in(stream: Key, *labels: str | SupportsIndex) -> Key:
  """Derive a stream from an ordered path of UTF-8 names and integer IDs.

  Repeated calls compose as paths, and strings and integers occupy distinct
  namespaces. The parent stream never advances.
  """
  stream = _require_key(stream)
  for label in labels:
    stream = Key(blake2b(
      _label(label), key=stream._payload, digest_size=16, person=b"vecops.fold.v1",
    ).digest())
  return stream


def split(stream: Key, count: SupportsIndex = 2) -> tuple[Key, ...]:
  """Derive indexed child streams. Increasing count preserves earlier children."""
  stream = _require_key(stream)
  count = _integer(count, "count")
  if not 0 <= count <= _MAX_SIZE:
    raise ValueError("count must fit in a nonnegative int64")
  return tuple(
    Key(blake2b(i.to_bytes(8, "little"), key=stream._payload, digest_size=16, person=b"vecops.split.v1").digest())
    for i in range(count)
  )


@dataclass(frozen=True, init=False)
class SliceKey:
  """A stream bound to the rectangular slice produced by :func:`slice_key`."""

  key: Key
  global_shape: tuple[int, ...]
  shape: tuple[int, ...]
  _origin: int
  _width: int
  _step: int
  _axes: tuple[tuple[int, int], ...]

  def __init__(self, key: Key, global_shape, index) -> None:
    stream = _require_key(key)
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
    object.__setattr__(self, "key", stream)
    object.__setattr__(self, "global_shape", shape)
    object.__setattr__(self, "shape", local_shape)
    object.__setattr__(self, "_origin", origin)
    object.__setattr__(self, "_width", width)
    object.__setattr__(self, "_step", step)
    object.__setattr__(self, "_axes", axes)


def slice_key(stream: Key, global_shape: Iterable[SupportsIndex], index=Ellipsis) -> SliceKey:
  """Bind a stream to global row-major element positions in a rectangular slice.

  Slices follow Python start/stop/step semantics. Missing axes select the
  whole axis. The result keeps all axes, and the sampler infers its shape.
  """
  return SliceKey(stream, global_shape, index)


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
