# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Checks for numeric conversion and preferred memory implementations."""

from ... import _dtype as DT
from .. import ir as I
from ..analysis.affine import canonical_integer
from ..ir.conversion import ConversionPolicy, LaneConversion, MemoryHints


def numeric_conversion(frontend, source, target, kwargs, node):
  overflow = kwargs.get("overflow", "saturate")
  if overflow not in ("saturate", "wrap"):
    frontend.error(node, "conversion overflow must be 'saturate' or 'wrap'")
  fits = I.constant(frontend.value(kwargs.get("fits_destination", I.literal(False)), node))
  gradual = I.constant(frontend.value(kwargs.get("preserve_subnormals", I.literal(False)), node))
  if type(fits) is not bool or type(gradual) is not bool:
    frontend.error(node, "conversion policy switches must be compile-time booleans")
  if overflow == "wrap" and not (
    source.is_integer and target.is_integer
    and target.itemsize < source.itemsize
  ):
    frontend.error(node, "wrapping conversion requires a narrower integer destination")
  if fits and not (source.is_floating and target.is_integer):
    frontend.error(node, "fits_destination requires floating-point to integer conversion")
  if gradual and (source, target) != (DT.float32, DT.bfloat16):
    frontend.error(node, "preserve_subnormals requires float32 to bfloat16 conversion")
  if fits or gradual or overflow == "wrap":
    return ConversionPolicy(overflow == "wrap", fits, gradual)
  return None


def apply_conversion(value, dtype, policy):
  typ = (
    I.shaped_type(dtype, value.type.shape, value.type)
    if isinstance(value.type, I.TileType) else I.ScalarType(dtype)
  )
  return I.Expr(typ, "convert_policy" if policy is not None else "cast", (value,), policy)


def lane_conversion(frontend, value, dtype, lane, policy, node):
  if not isinstance(value.type, I.TileType) or len(value.type.shape) != 1 or value.type.mask:
    frontend.error(node, "lane conversion requires a numeric rank-one value")
  source = value.type.dtype
  before, after = source.itemsize, dtype.itemsize
  ratio = max(before, after) // min(before, after)
  phase = I.constant(frontend.value(lane, node))
  if (
    source == DT.bool_ or dtype == DT.bool_ or ratio == 1 or type(phase) is not int
    or (phase != 0 and (phase != 1 or ratio != 2))
  ):
    frontend.error(node, "lane conversion requires unequal element widths and phase 0, or phase 1 at ratio 2")
  if policy is not None and not policy.wrap:
    frontend.error(node, "lane conversion is incompatible with preserve_subnormals and fits_destination")
  extent = value.type.shape[0]
  narrowing = before > after
  factor = I.literal(ratio)
  if narrowing:
    valid = I.binary("le", extent, I.literal(((1 << 63) - 1) // ratio))
    if I.constant(valid) is False:
      frontend.error(node, "lane conversion output extent overflows int64")
    if I.constant(valid) is not True:
      frontend.block.statements.append(I.Assert(valid, "lane conversion output extent overflows int64"))
  else:
    divisible = I.binary("eq", I.binary("mod", extent, factor), I.literal(0))
    if I.constant(divisible) is False:
      frontend.error(node, "widening lane conversion requires complete input groups")
    if I.constant(divisible) is not True:
      frontend.block.statements.append(I.Assert(divisible, "widening lane conversion requires complete input groups"))
  converted_extent = I.binary("mul" if narrowing else "floordiv", extent, factor)
  lanes = I.constant(converted_extent)
  if type(lanes) is int and lanes > 0:
    typ = I.VectorType(dtype, (converted_extent,), tag=I.VectorTag(N=lanes, basis_dtype=dtype))
  else:
    typ = I.TileType(dtype, (converted_extent,))
  layout = LaneConversion(phase, ratio, narrowing, policy is not None)
  return I.Expr(typ, "convert_lane", (value,), layout)


def access_hints(frontend, source, target, kwargs, node):
  alignment = kwargs.get("alignment", "auto")
  temporality = kwargs.get("temporality", "temporal")
  packing = kwargs.get("packing", "packed")
  if alignment not in ("auto", "aligned", "unaligned"):
    frontend.error(node, "memory alignment must be 'auto', 'aligned' or 'unaligned'")
  if temporality not in ("temporal", "non_temporal"):
    frontend.error(node, "memory temporality must be 'temporal' or 'non_temporal'")
  if packing not in ("packed", "split"):
    frontend.error(node, "memory packing must be 'packed' or 'split'")
  if packing == "split" and (target == DT.bool_ or source == DT.bool_ or target.itemsize >= source.itemsize):
    frontend.error(node, "split packing requires a narrowing store")
  if alignment == "aligned" or temporality == "non_temporal" or packing == "split":
    return MemoryHints(alignment == "aligned", temporality == "non_temporal", packing == "split")
  return None


def widening_dot(frontend, args, kwargs, node):
  if len(args) not in {2, 3} or len(args) == 3 and "acc" in kwargs:
    frontend.error(node, "T.widening_dot expects two rank-one computation values and optional accumulator")
  a, b = (frontend.value(v, node) for v in args[:2])
  if any(not isinstance(v.type, I.TileType) or len(v.type.shape) != 1 for v in (a, b)):
    frontend.error(node, "T.widening_dot expects two rank-one computation values")
  extent = a.type.shape[0]
  if not I.same_expr(canonical_integer(extent), canonical_integer(b.type.shape[0])):
    if I.constant(extent) is not None and I.constant(b.type.shape[0]) is not None:
      frontend.error(node, "T.widening_dot inputs must have equal logical lengths")
    # Validation must execute even when the result is empty. A check
    # embedded only in its extent can disappear with the consumer loop.
    frontend.block.statements.append(
      I.Assert(I.binary("eq", extent, b.type.shape[0]), "widening_dot input length mismatch")
    )
  dtype = DT.DType(kwargs.get("dtype", DT.float32))
  dtypes = a.type.dtype, b.type.dtype, dtype
  same_category = all(t.is_floating for t in dtypes) or all(
    t.is_integer for t in dtypes
  )
  widths = tuple(t.itemsize for t in dtypes)
  identity = dtypes[0] == dtypes[1] == dtype and dtype != DT.bool_
  if any(v.type.mask for v in (a, b)) or not (
    identity or same_category and widths[0] == widths[1] < widths[2]
  ):
    frontend.error(node, "T.widening_dot supports equal numeric types or equal-width inputs widening in the same category")
  group = widths[2] // widths[0]
  if group != 1:
    extent = I.binary("ceildiv", extent, I.literal(group))
  typ = I.TileType(dtype, (extent,))
  preserve = kwargs.get("preserve_subnormals")
  if preserve is not None:
    preserve = I.constant(frontend.value(preserve, node))
    if type(preserve) is not bool:
      frontend.error(node, "widening_dot preserve_subnormals must be a compile-time boolean")
    if preserve and dtypes != (DT.bfloat16, DT.bfloat16, DT.float32):
      frontend.error(node, "widening_dot preserve_subnormals requires BF16 x BF16 -> FP32")
  acc = args[2] if len(args) == 3 else kwargs.get("acc")
  if acc is not None:
    acc = frontend.value(acc, node)
    if acc.type.dtype != dtype or getattr(acc.type, "mask", False):
      frontend.error(node, "widening_dot accumulator must have the output dtype")
    if isinstance(acc.type, I.TileType):
      if len(acc.type.shape) != 1:
        frontend.error(node, "widening_dot accumulator must be scalar or rank one")
      acc_extent = acc.type.shape[0]
      if not I.same_expr(canonical_integer(acc_extent), canonical_integer(extent)):
        if I.constant(acc_extent) is not None and I.constant(extent) is not None:
          frontend.error(node, "widening_dot accumulator must have the output length")
        frontend.block.statements.append(
          I.Assert(I.binary("eq", acc_extent, extent), "widening_dot accumulator length mismatch")
        )
  operands = (a, b) if acc is None else (a, b, acc)
  if group == 1:
    typ = I.shaped_type(dtype, (extent,), a.type if isinstance(a.type, I.VectorType) else b.type)
    return I.Expr(typ, "mul" if acc is None else "fma", operands)
  return I.Expr(typ, "widening_dot", operands, (group, preserve))
