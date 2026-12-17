# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Exact scalar projections through logical layout and conversion boundaries.

Keep the original memory read as an identity-bearing leaf. Consumers resolve
its snapshot/materialization rather than inventing a later read. Nonlocal,
masked and arithmetic values deliberately keep ordinary vector legalization.
"""

from dataclasses import replace

from ... import _dtype as DT
from .. import ir as I
from ..operations.pointwise import FUSED_SIGNS, PointwiseOptions, proves_nonpositive


def complete_grouped_prefix(source_extent, group, lane_multiple):
  """Prove every complete output chunk excludes a partial source group.

  Chunk widths may vary, but must be positive multiples of ``lane_multiple``.
  If the last output is partial and cannot end any such chunk, it belongs
  exclusively to the masked remainder. This also holds for scalable widths.
  The caller must establish traversal of this exact grouped-output domain.
  """
  if type(source_extent) is not int or source_extent < 0:
    return False
  if type(group) is not int or group < 1 or type(lane_multiple) is not int or lane_multiple < 1:
    return False
  return source_extent % group == 0 or ((source_extent + group - 1) // group) % lane_multiple != 0


def broadcast_coordinate(extent, coordinate):
  """Project one broadcast dimension, retaining a dynamic singleton guard."""
  known = I.constant(extent)
  if known == 1:
    return I.literal(0)
  if known is not None:
    return coordinate
  return I.Expr(I.ScalarType(DT.int64), "where", (I.binary("eq", extent, I.literal(1)), I.literal(0), coordinate))


def streaming_selection_supported(value, basis_dtype, *, staged=False, arithmetic=False):
  """A closed DAG fitting one native compute word in an SME FA64 owner.

  Compiler-planned writeback may use the native FP32 pointwise operations.
  Explicit selection helpers keep their more restrictive public contract.
  """
  from ..ir.traversal import walk_unique

  allowed = {
    "streaming_vector_ref",
    "literal",
    "raw",
    "symbol",
    "local",
    "frozen",
    "cast",
    "min",
    "max",
    "where",
    "eq",
    "ne",
    "lt",
    "le",
    "gt",
    "ge",
    "and",
    "or",
    "xor",
    "not",
    "mask_xor",
    "bit_and",
    "bit_or",
    "bit_xor",
  }
  if staged:
    allowed.add("region_argument")
  fp32 = {"abs", "neg", "add", "sub", "mul", "div", "exp", *FUSED_SIGNS} if arithmetic else set()

  def supported_arithmetic(node):
    if node.op not in fp32 or not isinstance(node.type, I.TileType) or node.type.dtype != DT.float32:
      return False
    if node.op != "exp":
      return True
    options = node.data
    return (
      isinstance(options, PointwiseOptions) and options.accuracy == "fast" and not options.masked
      and proves_nonpositive(options.assumptions)
    )
  return all(
    (
      node.op in allowed
      or supported_arithmetic(node)
    )
    and (
      not isinstance(node.type, I.TileType)
      or node.type.mask
      or node.type.dtype.itemsize <= basis_dtype.itemsize
    )
    for node in walk_unique(value)
  )


def row_window_source(value):
  """A source that can keep its identity and indexing under a row window."""
  return value.op == "load" or (
    value.op == "value_transform" and value.data[0] in
    {"row", "slice", "expand_dims", "squeeze", "broadcast_to", "transpose", "reshape"}
  )


def pointwise_matrix_projection(value, boundary, reference, row, column, extent, catalog, *, axis=1, operands=None,
                                exact_extent=None, same_extent=I.same_extent):
  """Project a pointwise caller DAG onto a matrix axis without new reads.

  Independent shape transforms and loads retain their original coordinates and
  identities behind ordinary value windows, so the standard alias planner
  still resolves historical captures. Extent equality proved at the matrix
  store preserves the matrix coordinate. Other axes use the ordinary
  singleton broadcast rules.
  """
  from ..operations import Trait

  memo = {}
  coordinates = (row, column)
  output_shape = boundary.type.shape
  if exact_extent is not None:
    output_shape = tuple(map(exact_extent, output_shape))
  output_width = output_shape[axis]

  def projected_coordinate(size, target, coordinate):
    return coordinate if same_extent(size, target) else broadcast_coordinate(size, coordinate)

  def visit(value):
    if value is boundary:
      return reference
    if operands is not None and id(value) in operands:
      return operands[id(value)]
    if isinstance(value.type, I.ScalarType):
      return value
    if id(value) in memo:
      return memo[id(value)]
    shape = value.type.shape if exact_extent is None else tuple(map(exact_extent, value.type.shape))
    if not 1 <= len(shape) <= 2:
      raise TypeError("pointwise matrix projection requires rank-one/two operands")
    matrix_axis = axis + len(shape) - 2
    singleton = matrix_axis < 0 or (
      I.constant(shape[matrix_axis]) == 1 and not same_extent(shape[matrix_axis], output_width)
    )
    # A one-element output axis still has the writeback's live prefix.
    # Treating its result as a broadcast singleton changes that prefix.
    width = I.literal(1) if singleton else extent
    typ = (
      I.VectorType(value.type.dtype, (width,), value.type.mask, reference.type.tag)
      if isinstance(reference.type, I.VectorType)
      else I.TileType(value.type.dtype, (width,), value.type.mask)
    )
    if row_window_source(value):
      source = value
      kept_axis = max(0, matrix_axis)
      if (matrix_axis >= 0 and I.constant(shape[kept_axis]) is None
          and not same_extent(shape[kept_axis], output_width)):
        # Broadcast before taking the window. A zero origin alone would still
        # load several lanes from a dynamically singleton source.
        shape = (*shape[:kept_axis], output_width, *shape[kept_axis + 1:])
        broadcast_type = I.TileType(value.type.dtype, shape, value.type.mask)
        source = I.Expr(broadcast_type, "value_transform", (value,), ("broadcast_to", None))
      starts = tuple(projected_coordinate(size, target, c)
                     for size, target, c in zip(shape, output_shape[-len(shape):], coordinates[-len(shape):]))
      result = I.Expr(typ, "value_transform", (source, *starts), ("slice", (kept_axis,)))
    elif value.op == "arange":
      # An index along the fixed axis becomes uniform within the vector.
      index_axis = value.data if value.data is not None else len(shape) - 1
      coordinate = coordinates[-len(shape):][index_axis]
      coordinate = projected_coordinate(shape[index_axis], output_shape[-len(shape):][index_axis], coordinate)
      start = I.binary("add", value.args[0], coordinate)
      uniform = I.Expr(typ, "fill", (start,))
      if index_axis != matrix_axis or I.constant(shape[index_axis]) == 1:
        result = uniform
      else:
        result = I.Expr(typ, "arange", (start,), 0)
        if I.constant(shape[index_axis]) is None and not same_extent(shape[index_axis], output_width):
          singleton = I.binary("eq", shape[index_axis], I.literal(1))
          result = I.Expr(typ, "where", (singleton, uniform, result))
    elif catalog.has(value, Trait.ELEMENTWISE):
      result = replace(value, type=typ, args=tuple(visit(a) for a in value.args))
    else:
      raise TypeError("non-pointwise projection boundary")
    memo[id(value)] = result
    return result

  return visit(value)


def pointwise_scalar_projection(value, boundary, reference, coordinates):
  """Project a scalar epilogue without inventing a new memory read.

  The caller proves the broadcast and output geometry. Return None for
  operations without an established scalar lowering at this boundary.
  """
  memo = {}

  def visit(value):
    if value is boundary:
      return reference
    if isinstance(value.type, I.ScalarType):
      return value
    if value in memo:
      return memo[value]
    shape = value.type.shape
    if not 1 <= len(shape) <= len(coordinates):
      return None
    typ = I.ScalarType(DT.bool_ if value.type.mask else value.type.dtype)
    if row_window_source(value) or value.op == "arange":
      own = coordinates[-len(shape):]
      indices = tuple(broadcast_coordinate(extent, coordinate) for extent, coordinate in zip(shape, own))
      result = I.Expr(typ, "element_at", (value, *indices))
    elif value.op in {"add", "sub", "mul", "div", "neg", "min", "max", "cast", *FUSED_SIGNS}:
      args = tuple(visit(arg) for arg in value.args)
      result = None if None in args else replace(value, type=typ, args=args)
    else:
      result = None
    memo[value] = result
    return result

  return visit(value)


def scalar_memory_projection(value, indices, *, blocked=()):
  """Return (original load, coordinates, inner-to-outer casts), or None.

  This is not scalarization of an elementwise algorithm: casts are explicit
  rounding boundaries and all other accepted nodes only change coordinates.
  """
  if id(value) in blocked or value.type.mask:
    return None
  coordinates = tuple(
    I.literal(0) if I.constant(extent) == 1 else index for extent, index in zip(value.type.shape, indices)
  )
  if value.op == "load" and not value.args:
    return value, coordinates, ()
  if value.op == "cast":
    projected = scalar_memory_projection(value.args[0], coordinates, blocked=blocked)
    if projected is None:
      return None
    load, coordinates, casts = projected
    return load, coordinates, (*casts, value.type.dtype)
  if value.op != "value_transform":
    return None
  source = value.args[0]
  kind, axes = value.data
  if kind == "slice":
    mapped = list(value.args[1:])
    for index, axis in zip(coordinates, axes):
      mapped[axis] = I.binary("add", mapped[axis], index)
  elif kind == "expand_dims":
    mapped = coordinates[:axes] + coordinates[axes + 1 :]
  elif kind == "squeeze":
    mapped = coordinates[:axes] + (I.literal(0),) + coordinates[axes:]
  elif kind == "transpose":
    mapped = [None] * len(axes)
    for index, axis in zip(coordinates, axes):
      mapped[axis] = index
  elif kind == "row":
    mapped = (axes, *coordinates)
  elif kind == "broadcast_to":
    mapped = coordinates[len(coordinates) - len(source.type.shape) :]
    mapped = tuple(broadcast_coordinate(extent, index) for extent, index in zip(source.type.shape, mapped))
  else:
    return None
  return scalar_memory_projection(source, tuple(mapped), blocked=blocked)
