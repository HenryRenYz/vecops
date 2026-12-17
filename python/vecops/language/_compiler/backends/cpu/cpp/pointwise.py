# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Shared C++ operand and option spelling for registered vec CPOs."""

import math

from ..... import _dtype as DT, fp
from .... import ir as I
from ....operations.pointwise import FUSED_SIGNS, PointwiseOptions, interval_of
from ..capabilities import CPP_TYPES


def _bound(value):
  if isinstance(value, fp.Dyadic):
    return f"vecops::vec::fp::dyadic<{value.significand}, {value.exponent}>"
  if type(value) is int:
    spelling = str(value) if abs(value) < 1 << 53 else float(value).hex()
  elif math.isinf(value):
    prefix = "-" if value < 0 else ""
    spelling = prefix + "vecops_dsl::infinity<double>"
  else:
    spelling = value.hex()
  return f"vecops::vec::fp::Bound{{{spelling}}}"


def _fact(fact):
  prefix = "vecops::vec::fp::"
  if isinstance(fact, fp.Special):
    return prefix + fact.value
  if fact == fp.nonpositive_or_nan:
    return prefix + "nonpositive_or_nan"
  interval = interval_of(fact)
  ends = {
    (False, False): "Closed", (True, True): "Open",
    (True, False): "LeftOpen", (False, True): "RightOpen",
  }[interval.lower_open, interval.upper_open]
  bounds = f"{_bound(interval.lower)}, {_bound(interval.upper)}"
  if ends != "Closed":
    bounds += f", {prefix}Endpoints::{ends}"
  expression = f"{prefix}interval<{bounds}>"
  return f"{prefix}or_nan({expression})" if isinstance(fact, fp.OrNaN) else expression


def basic_options(implementation, data):
  static = []
  accuracy = data.accuracy if isinstance(data, PointwiseOptions) else data
  if implementation.wordwise_math:
    static.append(f"vecops::vec::opt::math::{accuracy or 'strict'}")
  assumptions = []
  if isinstance(data, PointwiseOptions):
    assumptions.extend(map(_fact, data.assumptions))
    if data.overflow is not None:
      static.append(f"vecops::vec::opt::{data.overflow}")
    if data.zero:
      static.append("vecops::vec::opt::zero")
    if data.preserve_subnormals:
      static.append("vecops::vec::opt::fp::preserve_subnormals")
  if assumptions:
    static.append(f"vecops::vec::opt::assume({', '.join(assumptions)})")
  return static


def count_argument(value, scalar, dtype, operation):
  bits = dtype.itemsize * 8
  count = I.constant(value)
  if operation in {"shl", "shr"}:
    if type(count) is int and count >= 0:
      return f"vecops::meta::Const<{min(count, bits)}>{{}}"
    cpp = CPP_TYPES[value.type.dtype]
    # Vec accepts an int count. Clamp before narrowing so a wide positive
    # count retains the specified zero or sign-fill behavior.
    return f"static_cast<int>(vecops_dsl::min_value<{cpp}>({scalar}, {bits}))"
  # Rotation counts are reduced modulo the lane width before narrowing.
  if type(count) is int:
    return f"vecops::meta::Const<{count % bits}>{{}}"
  return f"static_cast<int>(({scalar}) % {bits})"


def vector_mask(emitter, tag, mask, active, full):
  if not full:
    prefix = f"vecops::vec::mwhilelt({tag}{{}}, 0, {active})"
    mask = f"vecops::vec::mask_and({tag}{{}}, {prefix}, {mask})"
  name = emitter.unique("pointwise_mask")
  emitter.line(f"auto {name} = {mask};")
  return name


def fused_vector(emitter, operation, data, tag, arguments, active, full):
  emitter.uses_fused_vector = True
  signs = ", ".join(str(flag).lower() for flag in FUSED_SIGNS[operation])
  operands = [tag + "{}", f"vecops::vec::{operation}", *arguments[:3], str(active)]
  if isinstance(data, PointwiseOptions) and data.masked:
    mask = vector_mask(emitter, tag, arguments[3], active, full)
    inactive = arguments[4] if data.merge else f"vecops::vec::zeros({tag}{{}})" if data.zero else arguments[0]
    operands.extend((mask, inactive))
  return f"vecops_dsl::fused_vector<{signs}>({', '.join(operands)})"


def fused_scalar(operation, value, arguments, data):
  dtype = value.type.dtype
  cpp = CPP_TYPES[dtype]
  a, b, c = (
    text if operand.type.dtype == dtype else f"static_cast<{cpp}>({text})"
    for text, operand in zip(arguments[:3], value.args[:3])
  )
  negate_product, negate_addend = FUSED_SIGNS[operation]
  a = f"-({a})" if negate_product else a
  c = f"-({c})" if negate_addend else c
  call = f"std::fma({a}, {b}, {c})"
  if isinstance(data, PointwiseOptions) and data.masked:
    inactive = arguments[4] if data.merge else f"{cpp}{{}}" if data.zero else arguments[0]
    return f"({arguments[3]} ? {call} : {inactive})"
  return call


def vector_options(emitter, definition, implementation, data, tag, args, active, full):
  options = basic_options(implementation, data)
  if not isinstance(data, PointwiseOptions):
    return options
  if data.masked:
    mask_name = vector_mask(emitter, tag, args[definition.arity], active, full)
    options.append(f"vecops::vec::opt::masked({mask_name})")
    if data.merge:
      merge_name = emitter.unique("pointwise_inactive")
      emitter.line(f"auto {merge_name} = {args[definition.arity + 1]};")
      options.append(f"vecops::vec::opt::merge({merge_name})")
  elif data.assumptions and not full:
    options.append(f"vecops::vec::opt::first({active})")
  return options


def scalar_call(definition, implementation, value, arguments, data):
  contract = definition.pointwise
  dtype = value.args[0].type.dtype
  cpp = CPP_TYPES[DT.uint8 if dtype == DT.bool_ else dtype]
  tag = f"vecops::vec::ScalableTag<{cpp}, 0>"
  options = basic_options(implementation, data)

  def operand(index, expression, predicate=False):
    if index == contract.count_operand:
      return count_argument(value.args[index], expression, dtype, definition.name)
    if predicate:
      return f"vecops::vec::mfill({tag}{{}}, {expression})"
    return f"vecops::vec::fill({tag}{{}}, static_cast<{cpp}>({expression}))"

  operands = [operand(i, arg, contract.domain == "predicate") for i, arg in enumerate(arguments[: definition.arity])]
  if isinstance(data, PointwiseOptions) and data.masked:
    mask = arguments[definition.arity]
    options.append(f"vecops::vec::opt::masked(vecops::vec::opt::bcst(static_cast<bool>({mask})))")
    if data.merge:
      inactive = arguments[definition.arity + 1]
      inactive = (
        f"vecops::vec::opt::bcst(static_cast<bool>({inactive}))"
        if value.type.dtype == DT.bool_
        else f"static_cast<{cpp}>({inactive})"
      )
      options.append(f"vecops::vec::opt::merge({inactive})")
  call = f"vecops::vec::{implementation.vector_name}({', '.join([tag + '{}', *operands, *options])})"
  return f"vecops::vec::get({tag}{{}}, {call}, 0)"
