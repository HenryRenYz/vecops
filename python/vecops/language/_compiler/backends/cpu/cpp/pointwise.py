# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Shared C++ operand and option spelling for registered vec CPOs."""

import math

from ..... import _dtype as DT
from .... import ir as I
from ....operations.pointwise import PointwiseOptions
from ..capabilities import CPP_TYPES


def _bound(value):
  if type(value) is int:
    spelling = str(value)
  elif math.isinf(value):
    prefix = "-" if value < 0 else ""
    spelling = prefix + "std::numeric_limits<double>::infinity()"
  else:
    spelling = value.hex()
  return f"vecops::vec::fp::Bound{{{spelling}}}"


def _fact(fact):
  prefix = "vecops::vec::fp::"
  if isinstance(fact, str):
    return prefix + fact
  return f"{prefix}interval<{_bound(fact[0])}, {_bound(fact[1])}>"


def basic_options(implementation, data):
  static = [f"vecops::vec::opt::{option}" for option in implementation.static_options]
  accuracy = data.accuracy if isinstance(data, PointwiseOptions) else data
  if implementation.wordwise_math:
    static.append(f"vecops::vec::opt::math::{accuracy or 'strict'}")
  assumptions = ["vecops::vec::fp::nonpositive_or_nan"] if implementation.nonpositive_or_nan else []
  if isinstance(data, PointwiseOptions):
    assumptions.extend(map(_fact, data.assumptions))
    if data.preserve_subnormals:
      static.append("vecops::vec::opt::fp::preserve_subnormals")
  if assumptions:
    static.append(f"vecops::vec::opt::assume({', '.join(assumptions)})")
  return static


def count_argument(value, scalar, dtype):
  # Reduce to the lane width before narrowing. This also preserves arbitrary
  # signed and unsigned runtime counts and lets a literal use an immediate.
  bits = dtype.itemsize * 8
  count = I.constant(value)
  if type(count) is int:
    return f"vecops::meta::Const<{count % bits}>{{}}"
  return f"static_cast<int>(({scalar}) % {bits})"


def vector_options(emitter, definition, implementation, data, tag, args, active, full):
  options = basic_options(implementation, data)
  if not isinstance(data, PointwiseOptions):
    return options
  if data.masked:
    mask = args[definition.arity]
    if not full:
      prefix = f"vecops::vec::mwhilelt({tag}{{}}, 0, {active})"
      mask = f"vecops::vec::mask_and({tag}{{}}, {prefix}, {mask})"
    mask_name = emitter.unique("pointwise_mask")
    emitter.line(f"auto {mask_name} = {mask};")
    options.append(f"vecops::vec::opt::masked({mask_name})")
    if data.merge:
      merge_name = emitter.unique("pointwise_inactive")
      emitter.line(f"auto {merge_name} = {args[definition.arity + 1]};")
      options.append(f"vecops::vec::opt::merge({merge_name})")
  elif data.assumptions and not full:
    options.append(f"vecops::vec::opt::first({active})")
  return options


def scalar_call(definition, implementation, value, arguments):
  contract = definition.pointwise
  dtype = value.args[0].type.dtype
  cpp = CPP_TYPES[DT.uint8 if dtype == DT.bool_ else dtype]
  tag = f"vecops::vec::ScalableTag<{cpp}, 0>"
  options = basic_options(implementation, value.data)

  def operand(index, expression, predicate=False):
    if index == contract.count_operand:
      return count_argument(value.args[index], expression, dtype)
    if predicate:
      return f"vecops::vec::mfill({tag}{{}}, {expression})"
    return f"vecops::vec::fill({tag}{{}}, static_cast<{cpp}>({expression}))"

  operands = [operand(i, arg, contract.domain == "predicate") for i, arg in enumerate(arguments[: definition.arity])]
  if isinstance(value.data, PointwiseOptions) and value.data.masked:
    mask = arguments[definition.arity]
    options.append(f"vecops::vec::opt::masked(vecops::vec::opt::bcst(static_cast<bool>({mask})))")
    if value.data.merge:
      inactive = arguments[definition.arity + 1]
      inactive = (
        f"vecops::vec::opt::bcst(static_cast<bool>({inactive}))"
        if value.type.dtype == DT.bool_
        else f"static_cast<{cpp}>({inactive})"
      )
      options.append(f"vecops::vec::opt::merge({inactive})")
  call = f"vecops::vec::{implementation.vector_name}({', '.join([tag + '{}', *operands, *options])})"
  return f"vecops::vec::get({tag}{{}}, {call}, 0)"
