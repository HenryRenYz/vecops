# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""CPU DSL kernels. Shapes, strides, stream keys and origins are runtime data."""

from functools import cache

import vecops.language as T


_TILE = 32768
_ROWS_PER_TILE = 256


# The high counter word is a versioned domain separator. It lets consumers
# reuse a logical stream across different distributions independently.
_DOMAINS = {"bits": 0, "uniform": 1, "normal": 2}


def _sampler(kind, dtype):
  domain = _DOMAINS[kind]

  @T.func
  def sample(block, k0, k1):
    a, b = T.threefry2(T.cast(block, "uint64"), domain, k0, k1)
    if kind != "bits" and dtype != "float64":
      # Float32 and narrower uniform grids only use the leading 24 bits.
      # Use a 32-bit midpoint grid for their normal transform.
      a = T.cast(a >> 32, "uint32", overflow="wrap")
      b = T.cast(b >> 32, "uint32", overflow="wrap")
    if kind == "normal":
      return T.box_muller(a, b, dtype=dtype)
    elif kind == "uniform":
      return T.uniform_closed_open(a, dtype=dtype), T.uniform_closed_open(b, dtype=dtype)
    elif dtype == "uint64":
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


@cache
def template(kind, dtype, layout):
  """One template per distribution, output dtype and address traversal."""
  width = T.dynamic(lower=1)
  sample = _sampler(kind, dtype)

  @T.func
  def sample_at(index, k0, k1):
    a, b = sample(index >> 1, k0, k1)
    return T.where((index & 1) == 0, a, b)

  @T.func
  def fill_row(dst, origin, step, k0, k1):
    if kind == "bits" and layout != "stepped":
      parity = origin & 1
      for pair in T.simd(dst.shape[0] // 2 + ((dst.shape[0] & 1) | parity), vector=T.Vector("uint64"), unroll=2):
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
                 T.bitcast(k0, "uint64"), T.bitcast(k1, "uint64"))

    if layout == "flat_key":
      @T.template
      def fill_from_key(dst: T.Tensor((width,), dtype=dtype, access="output"),
                        key: T.Tensor((3,), dtype="int64")):
        fill_flat(dst, T.load(key[0]), T.load(key[1]), T.load(key[2]))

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
      projection: T.Tensor((axes, 2), dtype="int64"),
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
        indices = T.alloc((count * width,), dtype="int64")
        for row in T.serial(count, unroll=1):
          address = _row_origin(projection, start + row, origin)
          T.store(indices[row * width:(row + 1) * width], address + T.arange(width) * step)
        destination = T.reshape(dst[start:start + count, :], (count * width,))
        T.store(destination, sample_at(T.load(indices), T.bitcast(k0, "uint64"), T.bitcast(k1, "uint64")))

    return fill_tiled

  @T.template
  def fill_projected(
    dst: T.Tensor((rows, width), dtype=dtype, access="output"),
    projection: T.Tensor((axes, 2), dtype="int64"),
    origin: int,
    step: int,
    k0: int,
    k1: int,
  ):
    for row in T.grid(rows, chunk=8):
      address = _row_origin(projection, row, origin)
      fill_row(dst[row, :], address, step, T.bitcast(k0, "uint64"), T.bitcast(k1, "uint64"))

  return fill_projected


@cache
def compiled(kind, dtype, layout):
  return T.compile(template(kind, dtype, layout))


@cache
def torch_kernel(kind, dtype, layout):
  return compiled(kind, dtype, layout).explicit_torch_function()
