# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Versioned host-side derivation for immutable random keys."""

from __future__ import annotations

import operator
from dataclasses import dataclass
from hashlib import blake2b
from typing import SupportsIndex

_FORMAT = b"VRK\x01"
_MAX_SIZE = (1 << 63) - 1


def _integer(value: SupportsIndex, name: str) -> int:
  if isinstance(value, bool):
    raise TypeError(f"{name} must be an integer")
  try:
    return operator.index(value)
  except TypeError:
    raise TypeError(f"{name} must be an integer") from None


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
  """Create a stream from a seed in [-2**63, 2**64 - 1]."""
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
