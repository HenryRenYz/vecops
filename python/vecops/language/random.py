# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Stateless random samples at explicit logical addresses inside a kernel."""

from . import dsl as T


@T.func
def uniform_pair(block, stream, key0, key1, *, dtype=T.float32, open_interval=False):
  """Draw two uniforms from a Threefry2x64 block.

  ``block`` and ``stream`` are the independent low and high uint64 counter
  words. Neither word depends on SIMD width or task ownership. All arguments
  support broadcasting. ``key0`` and ``key1`` are uint64 bit patterns.
  """
  dtype = T.DType(dtype)
  a, b = T.threefry2(T.cast(block, T.uint64), T.cast(stream, T.uint64), key0, key1)
  if dtype != T.float64:
    a = T.cast(a >> 32, T.uint32, overflow="wrap")
    b = T.cast(b >> 32, T.uint32, overflow="wrap")
  if open_interval:
    return T.uniform_open(a, dtype=dtype), T.uniform_open(b, dtype=dtype)
  return T.uniform_closed_open(a, dtype=dtype), T.uniform_closed_open(b, dtype=dtype)


@T.func
def uniform_at(index, stream, key0, key1, *, dtype=T.float32, open_interval=False):
  """Draw one uniform at a zero-based logical uint64 sample index."""
  i = T.cast(index, T.uint64)
  a, b = uniform_pair(i >> 1, stream, key0, key1, dtype=dtype, open_interval=open_interval)
  return T.where((i & 1) == 0, a, b)
