# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Frontend typing shared by registered single-result pointwise operations."""

from ... import _dtype as DT, fp
from .. import ir as I
from ..ir.promotion import cast_operands, floating_dtype, weak_literal
from ..operations import Trait
from ..operations.pointwise import PointwiseCall, PointwiseOptions, normalize_assumptions


def _constant(value):
  if isinstance(value, tuple):
    return tuple(_constant(item) for item in value)
  if isinstance(value, I.Expr):
    if value.op != "literal":
      raise ValueError("pointwise options require compile-time values")
    return value.data
  return value


def assume_value(frontend, args, kwargs, node):
  if len(args) < 2 or kwargs:
    frontend.error(node, "T.assume expects a floating-point value followed by facts")
  value = frontend.value(args[0], node)
  if not value.type.dtype.is_floating or getattr(value.type, "mask", False):
    frontend.error(node, "T.assume expects a floating-point value")
  try:
    facts = normalize_assumptions(tuple(_constant(fact) for fact in args[1:]))
  except ValueError as error:
    frontend.error(node, str(error))
  if value.op == "assumed_value":
    facts = tuple(dict.fromkeys((*value.data, *facts)))
    value = value.args[0]
  return I.Expr(value.type, "assumed_value", (value,), facts)


def math_input(value, assumptions, *, infer_nonpositive=False):
  if value.op == "assumed_value":
    assumptions = tuple(dict.fromkeys((*value.data, *assumptions)))
    value = value.args[0]
  if infer_nonpositive and not assumptions and value.op == "neg" and value.args[0].op == "abs":
    # The masked form of abs could return a negative inactive value.
    if not isinstance(value.args[0].data, PointwiseOptions):
      assumptions = (fp.nonpositive_or_nan,)
  return value, assumptions


def _predicate(value):
  return value.type.dtype == DT.bool_ or getattr(value.type, "mask", False)


def _cast(value, dtype):
  if value.type.dtype == dtype:
    return value
  typ = value.type
  target = I.shaped_type(dtype, typ.shape, typ) if isinstance(typ, I.TileType) else I.ScalarType(dtype)
  return I.Expr(target, "cast", (value,))


def static_pointwise_options(frontend, name, dtype, subnormals, kwargs, node):
  accuracy = kwargs.get("accuracy", "strict")
  if accuracy not in {"strict", "fast", "estimate"}:
    frontend.error(node, "accuracy must be strict, fast or estimate")
  try:
    assumptions = normalize_assumptions(_constant(kwargs.get("assume")))
    preserve_default = name in {"exp", "exp2", "exp10"} and frontend.exp_preserve_subnormals
    preserve = _constant(kwargs.get("preserve_subnormals", preserve_default))
  except ValueError as error:
    frontend.error(node, str(error))
  if type(preserve) is not bool:
    frontend.error(node, "preserve_subnormals must be a compile-time bool")
  if preserve and (
    subnormals is None
    or subnormals == "strict"
    and accuracy != "strict"
    or isinstance(subnormals, DT.DType)
    and dtype is not subnormals
  ):
    frontend.error(node, f"T.{name} cannot preserve subnormals with this dtype or accuracy")
  return accuracy, assumptions, preserve


def pointwise_population(frontend, kwargs, node, *, intrinsic_inactive=False):
  mask = frontend.value(kwargs["mask"], node) if kwargs.get("mask") is not None else None
  first = frontend.value(kwargs["first"], node) if kwargs.get("first") is not None else None
  merge = frontend.value(kwargs["other"], node) if "other" in kwargs else None
  try:
    zero = _constant(kwargs.get("zero", False))
  except ValueError as error:
    frontend.error(node, str(error))
  if type(zero) is not bool:
    frontend.error(node, "zero must be a compile-time bool")
  if first is not None:
    if not isinstance(first.type, I.ScalarType) or not first.type.dtype.is_signed_integer:
      frontend.error(node, "first must be a signed scalar count")
    if mask is not None:
      frontend.error(node, "mask and first are mutually exclusive")
  if (merge is not None or zero) and mask is None and first is None and not intrinsic_inactive:
    frontend.error(node, "other and zero require mask or first")
  if merge is not None and zero:
    frontend.error(node, "other and zero are mutually exclusive")
  if mask is not None and not _predicate(mask):
    frontend.error(node, "mask must be a predicate")
  return mask, first, merge, zero


def pointwise_inactive(frontend, dtype, result_mask, merge, zero, node):
  if zero:
    return I.literal(False, DT.bool_) if result_mask else I.literal(0, dtype)
  if merge is not None and _predicate(merge) != result_mask:
    frontend.error(node, "other must match the operation's result kind")
  return _cast(merge, dtype) if merge is not None and not result_mask else merge


def pointwise_prefix(typ, dtype, first):
  if isinstance(typ, I.TileType):
    return I.Expr(I.shaped_type(dtype, typ.shape, typ, mask=True), "pointwise_prefix", (first,))
  return I.binary("gt", first, I.literal(0))


def lower_pointwise(frontend, definition, args, kwargs, node):
  name, contract = definition.name, definition.pointwise
  if len(args) != definition.arity:
    frontend.error(node, f"T.{name} expects {definition.arity} positional operands")
  values = [frontend.value(value, node) for value in args]
  mask, first, merge, zero = pointwise_population(frontend, kwargs, node)
  numeric = [v for i, v in enumerate(values) if i != contract.count_operand]
  if contract.domain == "predicate":
    if not all(_predicate(v) for v in numeric):
      frontend.error(node, f"T.{name} requires predicate operands")
  elif any(_predicate(v) for v in numeric):
    frontend.error(node, f"T.{name} requires numeric operands")
  seed = next((v for v in numeric if isinstance(v.type, I.TileType)), None)
  if seed is None:
    seed = next((v for v in numeric if not weak_literal(v)), numeric[0])
  dtype = seed.type.dtype
  # Weak scalar operands broadcast in the receiving lane type. Explicit
  # mismatches are diagnosed so signedness and rounding are never accidental.
  if contract.domain == "floating" and not dtype.is_floating:
    frontend.error(node, f"T.{name} requires floating-point operands")
  if contract.domain == "integer" and not dtype.is_integer:
    frontend.error(node, f"T.{name} requires integer operands")
  if contract.domain == "fused":
    floating = {DT.float32, DT.float64}
    narrow = {DT.float16, DT.bfloat16}
    shaped = any(isinstance(value.type, I.TileType) for value in values)
    dtype = floating_dtype(values, shaped=shaped)
    if (
      dtype not in floating
      or any(value.type.dtype not in floating | narrow and not weak_literal(value) for value in values)
      or any(value.type.dtype in narrow for value in values)
      and not any(value.type.dtype in floating and not weak_literal(value) for value in values)
    ):
      frontend.error(node, f"T.{name} requires float32 or float64 operands to select its floating computation dtype")
    values = cast_operands(values, dtype, I.Expr, I.shaped_type, shaped=shaped)
  elif contract.domain != "predicate":
    for idx, value in enumerate(values):
      if idx == contract.count_operand:
        if _predicate(value) or not value.type.dtype.is_integer:
          frontend.error(node, f"T.{name} requires an integer count")
        if isinstance(value.type, I.TileType) and value.type.dtype != dtype:
          frontend.error(node, f"T.{name} lane counts must have the value's dtype")
        constant = I.constant(value)
        if name in {"shl", "shr"} and type(constant) is int and constant < 0:
          frontend.error(node, f"T.{name} requires a non-negative count")
      elif value.type.dtype != dtype:
        if not weak_literal(value) or (dtype.is_integer and type(value.data) is not int):
          frontend.error(node, f"T.{name} numeric operands must have one computation dtype")
        if dtype.is_integer:
          if not dtype.integer_min <= value.data <= dtype.integer_max:
            frontend.error(node, f"T.{name} scalar operand is outside the range of {dtype}")
        values[idx] = _cast(value, dtype)

  result_mask = contract.predicate or contract.domain == "predicate"
  merge = pointwise_inactive(frontend, dtype, result_mask, merge, False, node)
  shaped = [v.type for v in (*values, mask, merge) if v is not None and isinstance(v.type, I.TileType)]
  if shaped:
    shape = ()
    for typ in shaped:
      shape = I.broadcast_shape(shape, typ.shape)
    prototype = next(
      (
        typ
        for typ in shaped
        if isinstance(typ, I.VectorType) and len(shape) == 1 and I.same_expr(typ.shape[0], shape[0])
      ),
      None,
    )
    if contract.domain == "predicate" and dtype == DT.bool_:
      dtype = next((typ.dtype for typ in shaped if typ.dtype != DT.bool_), DT.bool_)
    typ = I.shaped_type(dtype, shape, prototype, result_mask)
  else:
    typ = I.ScalarType(DT.bool_ if result_mask else dtype)
  if first is not None:
    mask = pointwise_prefix(typ, dtype, first)

  accuracy, assumptions, preserve = static_pointwise_options(frontend, name, dtype, contract.subnormals, kwargs, node)
  if contract.assumptions:
    values[0], assumptions = math_input(
      values[0], assumptions, infer_nonpositive=name in {"exp", "exp2", "exp10"},
    )
  data = accuracy if definition.traits & Trait.ACCURACY else None
  overflow = kwargs.get("overflow")
  if overflow is not None and (overflow not in ("wrap", "saturate") or not dtype.is_integer):
    frontend.error(node, "arithmetic overflow requires integer operands and 'wrap' or 'saturate'")
  if assumptions or preserve or mask is not None or overflow is not None:
    data = PointwiseOptions(
      accuracy, assumptions, preserve, mask is not None, merge is not None, overflow, zero,
    )
    if definition.fold is not None or name in {"neg", "bit_not"} or contract.domain == "fused":
      data = PointwiseCall(name, data)
      name = "pointwise_call"
  return I.Expr(typ, name, tuple(v for v in (*values, mask, merge) if v is not None), data)
