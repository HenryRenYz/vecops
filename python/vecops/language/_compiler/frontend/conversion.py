# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Checks for numeric conversion and preferred memory implementations."""

from ... import _dtype as DT
from .. import ir as I
from ..analysis.affine import canonical_integer
from ..ir.conversion import ConversionPolicy, LaneConversion, MemoryHints
from ..ir.traversal import walk_unique
from .pointwise import pointwise_inactive, pointwise_population, pointwise_prefix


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
  order = kwargs.get("order", "ordered")
  if order not in ("ordered", "unordered"):
    frontend.error(node, "conversion order must be 'ordered' or 'unordered'")
  if order == "unordered" and (fits or gradual):
    frontend.error(node, "unordered conversion does not support fits_destination or preserve_subnormals")
  if fits or gradual or overflow == "wrap" or order == "unordered":
    return ConversionPolicy(overflow == "wrap", fits, gradual, order == "unordered")
  return None


def apply_conversion(value, dtype, policy):
  typ = (
    I.shaped_type(dtype, value.type.shape, value.type)
    if isinstance(value.type, I.TileType) else I.ScalarType(dtype)
  )
  return I.Expr(typ, "convert_policy" if policy is not None else "cast", (value,), policy)


def validate_population_shape(frontend, typ, operands, node):
  for operand in operands:
    if operand is None or not isinstance(operand.type, I.TileType):
      continue
    if not isinstance(typ, I.TileType) or len(operand.type.shape) > len(typ.shape):
      frontend.error(node, "conversion mask or merge cannot increase the output rank")
    for source, target in zip(reversed(operand.type.shape), reversed(typ.shape)):
      if not I.same_extent(source, target) and I.constant(source) != 1:
        check = I.binary("or", I.binary("eq", source, I.literal(1)), I.binary("eq", source, target))
        frontend.block.statements.append(I.Assert(check, "conversion mask or merge does not broadcast"))


def capture_unordered_operand(frontend, operand, word_bytes):
  # The complete CPO only needs the operand's final representation. Keep
  # wider virtual intermediates eligible for their own narrower traversal.
  if not isinstance(operand.type, I.TileType) or not any(
    isinstance(value.type, I.TileType) and (
      value.type.dtype.itemsize > word_bytes
      or value.op == "load" and value.data.dtype.itemsize > word_bytes
    )
    for value in walk_unique(operand)
  ):
    return operand
  if not operand.type.is_predicate:
    return frontend.declare_state(operand)
  typ = I.shaped_type(DT.uint8, operand.type.shape, operand.type)
  captured = frontend.declare_state(I.Expr(typ, "cast", (operand,)))
  return I.binary("ne", captured, I.literal(0, DT.uint8))


def cast_value(frontend, value, dtype, kwargs, node):
  policy = numeric_conversion(frontend, value.type.dtype, dtype, kwargs, node)
  mask, first, other, zero = pointwise_population(
    frontend, kwargs, node, intrinsic_inactive="lane" in kwargs,
  )
  other = pointwise_inactive(frontend, dtype, False, other, zero, node)
  if "lane" in kwargs:
    if mask is not None or first is not None or policy is not None and policy.unordered:
      frontend.error(node, "lane conversion does not take an execution mask or unordered layout")
    return lane_conversion(frontend, value, dtype, kwargs["lane"], policy, other, node)

  converted = apply_conversion(value, dtype, policy)
  unordered = policy is not None and policy.unordered
  if unordered:
    if not isinstance(value.type, I.VectorType) or value.type.is_predicate or dtype == DT.bool_:
      frontend.error(node, "unordered conversion requires a complete numeric Vector")
    tag = value.type.tag
    if tag.domain != "simd":
      frontend.error(node, "unordered conversion requires a SIMD Vector descriptor")
    if tag.N is not None and tag.N & (tag.N - 1):
      frontend.error(node, "unordered conversion requires a power-of-two lane count")
    extent = I.literal(tag.N) if tag.N is not None else I.Expr(
      I.ScalarType(DT.int64), "lanes", data=(tag.basis_dtype or value.type.dtype, tag.pow),
    )
    if not I.same_extent(value.type.shape[0], extent):
      test = I.binary("eq", value.type.shape[0], extent)
      message = "unordered conversion requires a complete Vector"
      if I.constant(test) is False:
        frontend.error(node, message)
      if I.constant(test) is not True:
        frontend.block.statements.append(I.Assert(test, message))
    converted = I.Expr(I.VectorType(dtype, (extent,), tag=tag), "convert_policy", (value,), policy)
  if mask is not None or first is not None:
    if dtype == DT.bool_ or value.type.dtype == DT.bool_ or getattr(value.type, "mask", False):
      frontend.error(node, "masked conversion requires numeric input and output")
    if first is not None:
      mask = pointwise_prefix(converted.type, dtype, first)
    validate_population_shape(frontend, converted.type, (mask, other), node)
    args = (value, mask) if other is None else (value, mask, other)
    converted = I.Expr(converted.type, "convert_policy", args, policy or ConversionPolicy())
  if not unordered:
    return converted
  width = max(value.type.dtype.itemsize, dtype.itemsize)
  operands = tuple(capture_unordered_operand(frontend, operand, width) for operand in converted.args)
  return frontend.declare_state(I.Expr(converted.type, converted.op, operands, converted.data))


def lane_conversion(frontend, value, dtype, lane, policy, other, node):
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
  if other is not None:
    if not narrowing:
      frontend.error(node, "widening lane conversion has no inactive output lanes")
    validate_population_shape(frontend, typ, (other,), node)
  layout = LaneConversion(phase, ratio, narrowing, policy is not None)
  return I.Expr(typ, "convert_lane", (value,) if other is None else (value, other), layout)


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
    return I.Expr(typ, "mul" if acc is None else "fmadd", operands)
  return I.Expr(typ, "widening_dot", operands, (group, preserve))
