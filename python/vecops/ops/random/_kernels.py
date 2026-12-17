# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""CPU DSL kernels. Shapes, strides, stream keys and origins are runtime data."""

import vecops.language as T

from ._stream import Distribution


_TILE = 32768
_ROWS_PER_TILE = 256


def _sampler(kind, dtype):
  domain = int(kind)
  uniform = kind == Distribution.UNIFORM
  normal = kind == Distribution.NORMAL

  @T.func
  def sample(block, k0, k1):
    if uniform:
      return T.random.uniform_pair(block, domain, k0, k1, dtype=dtype)
    a, b = T.threefry2(T.cast(block, T.uint64), domain, k0, k1)
    if normal and dtype != T.float64:
      # Use a 32-bit midpoint grid for their normal transform.
      a = T.cast(a >> 32, T.uint32, overflow="wrap")
      b = T.cast(b >> 32, T.uint32, overflow="wrap")
    if normal:
      return T.box_muller(a, b, dtype=dtype)
    elif dtype == T.uint64:
      return a, b
    else:
      return T.cast(a, dtype, overflow="wrap"), T.cast(b, dtype, overflow="wrap")

  return sample


@T.func
def _row_origin(projection, row, origin):
  remaining = row
  address = origin
  for axis in T.serial(projection.shape[0], unroll=1):
    extent = T.load(projection[axis, 0])
    stride = T.load(projection[axis, 1])
    address = address + (remaining % extent) * stride
    remaining = remaining // extent
  return address


def template(kind, dtype, layout):
  """One template per distribution, output dtype and address traversal."""
  width = T.dynamic(lower=1)
  sample = _sampler(kind, dtype)
  bits = kind == Distribution.BITS

  @T.func
  def sample_at(index, k0, k1):
    a, b = sample(index >> 1, k0, k1)
    return T.where((index & 1) == 0, a, b)

  @T.func
  def fill_row(dst, origin, step, k0, k1):
    if bits and layout != "stepped":
      parity = origin & 1
      for pair in T.simd(dst.shape[0] // 2 + ((dst.shape[0] & 1) | parity), vector=T.Vector(T.uint64), unroll=2):
        x, y = sample((origin >> 1) + pair, k0, k1)
        left = 2 * pair - parity
        right = left + 1
        T.scatter(dst, left, x, mask=left >= 0, unique=True)
        T.scatter(dst, right, y, mask=right < dst.shape[0], unique=True)
    else:
      i = T.arange(dst.shape[0])
      j = origin + i if layout != "stepped" else origin + i * step
      T.store(dst, sample_at(j, k0, k1))

  if layout in {"flat", "flat_key"}:
    @T.func
    def fill_flat(dst, origin, k0, k1):
      for block in T.grid(T.ceildiv(width, _TILE)):
        begin = block * _TILE
        active = T.min(width - begin, _TILE)
        fill_row(dst[begin:begin + active], origin + begin, 1,
                 T.bitcast(k0, T.uint64), T.bitcast(k1, T.uint64))

    if layout == "flat_key":
      @T.template
      def fill_from_key(dst: T.Tensor((width,), dtype=dtype, access="output"),
                        key: T.Tensor((3,), dtype=T.int64)):
        assert T.view_disjoint(dst, key), "random output overlaps the key words"
        origin = T.load(key[0])
        assert origin >= 0 and origin <= T.int64.integer_max - (width - 1), "random stream origin out of range"
        fill_flat(dst, origin, T.load(key[1]), T.load(key[2]))

      return fill_from_key

    @T.template
    def fill(dst: T.Tensor((width,), dtype=dtype, access="output"), origin: int, k0: int, k1: int):
      fill_flat(dst, origin, k0, k1)

    return fill

  rows = T.dynamic(lower=1)
  axes = T.dynamic(lower=0)

  if layout == "tiled_rows":
    @T.template
    def fill_tiled(
      dst: T.Tensor((rows, width), dtype=dtype, access="output"),
      projection: T.Tensor((axes, 2), dtype=T.int64),
      origin: int,
      step: int,
      k0: int,
      k1: int,
    ):
      for block in T.grid(T.ceildiv(rows, _ROWS_PER_TILE)):
        start = block * _ROWS_PER_TILE
        count = T.min(rows - start, _ROWS_PER_TILE)
        # Decode row origins into bounded worker-local storage, then sample
        # the whole tile. Short rows can share a native vector and its tail.
        indices = T.alloc((T.min(rows, _ROWS_PER_TILE), width), dtype=T.int64)
        for row in T.serial(count, unroll=1):
          address = _row_origin(projection, start + row, origin)
          T.store(indices[row, :], address + T.arange(width) * step)
        destination = T.reshape(dst[start:start + count, :], (count * width,))
        active_indices = T.reshape(indices[:count, :], (count * width,))
        T.store(destination, sample_at(T.load(active_indices), T.bitcast(k0, T.uint64), T.bitcast(k1, T.uint64)))

    return fill_tiled

  @T.template
  def fill_projected(
    dst: T.Tensor((rows, width), dtype=dtype, access="output"),
    projection: T.Tensor((axes, 2), dtype=T.int64),
    origin: int,
    step: int,
    k0: int,
    k1: int,
  ):
    for row in T.grid(rows, chunk=8):
      address = _row_origin(projection, row, origin)
      fill_row(dst[row, :], address, step, T.bitcast(k0, T.uint64), T.bitcast(k1, T.uint64))

  return fill_projected


@T.jit
def compiled(kind, dtype, layout):
  # A prepared Torch bridge already owns the executable. Let dispatch decide
  # whether the declaration needs source materialization on the first call.
  return template(kind, dtype, layout)
