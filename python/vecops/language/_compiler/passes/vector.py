# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Target-independent vector unrolling, coalescing and type legalization."""

import math
from dataclasses import replace

from ... import _dtype as DT, fp
from .. import ir as I
from ..ir import vector as V
from ..operations import register_intrinsics
from ..operations.pointwise import PointwiseOptions
from ..operations.register_intrinsics import RegisterCall, RegisterResult
from .manager import register_pass


_TRIG_PAIRS = {"sin": ("sincos", 0), "cos": ("sincos", 1), "sinpi": ("sincospi", 0), "cospi": ("sincospi", 1)}


def _trig_operand(value):
  if isinstance(value.type, I.ScalarType):
    if value.op == "cast" and value.args[0].op == "literal":
      return (value.type, _trig_operand(value.args[0]))
    if value.op == "literal":
      literal = value.data
      if not isinstance(literal, float):
        return (value.type, literal)
      if not math.isnan(literal):
        return (value.type, literal.hex())
  return id(value)


@register_pass("pair-vector-trig", stage="vector", before=("unroll-vector-operations",))
def pair_vector_trig(region, context):
  """Share the native principal-interval reducer for exactly matching operands."""
  pending = {}
  pairs = {}
  for operation in region.operations:
    value = operation.expression
    spec = _TRIG_PAIRS.get(value.op)
    if operation.opaque or spec is None or value.type.dtype not in {DT.float32, DT.float64}:
      continue
    options = value.data
    if not isinstance(options, PointwiseOptions):
      continue
    name, result = spec
    # The native general-range repair and some single-fold policies can
    # select a different polynomial or round the other component differently.
    # All native backends share the principal case over these closed ranges.
    bound = 0.25 if name == "sincospi" else math.pi / 4
    if not any(
      isinstance(fact, fp.Interval) and -bound <= fact.lower_value <= fact.upper_value <= bound
      for fact in options.assumptions
    ):
      continue
    operands = tuple(map(_trig_operand, value.args))
    key = (name, value.type.dtype, operands, options)
    pending.setdefault(key, {}).setdefault(result, []).append(operation)
  for (name, _, _, options), results in pending.items():
    if len(results) != 2:
      continue
    first = min((op for group in results.values() for op in group), key=lambda op: op.index)
    call = RegisterCall(register_intrinsics.REGISTER_INTRINSICS[name], f"paired_trig_{first.index}", options)
    for index, group in results.items():
      for operation in group:
        value = operation.expression
        replacement = I.Expr(value.type, "intrinsic_result", first.expression.args, RegisterResult(call, index))
        pairs[operation.index] = replace(operation, expression=replacement)
  if pairs:
    region.operations = [pairs.get(op.index, op) for op in region.operations]
  return region


@register_pass("unroll-vector-operations", stage="vector")
def unroll_operations(region, context):
  region.copies = tuple(
    V.OperationCopy(
      operation.index, slot, tuple((operand, slot) if operand is not None else None for operand in operation.operands)
    )
    for operation in region.operations
    for slot in range(region.unroll)
  )
  return region


@register_pass("coalesce-vector-groups", stage="vector", after=("unroll-vector-operations",))
def coalesce_groups(region, context):
  if region.iteration_axis is not None:
    region.groupings = {0: V.group_vectors(region.unroll, region.base_power, region.base_power)}
    return region
  region.groupings = {
    power: V.group_vectors(region.unroll, region.base_power, region.base_power + power)
    for power in range(region.unroll.bit_length())
  }
  return region


@register_pass("legalize-vector-types", stage="vector", after=("coalesce-vector-groups",))
def legalize_types(region, context):
  base = region.dtype.itemsize

  # Lane-changing primitives evaluate their producers at a different width.
  # A U8 grouped dot has four input lanes per I32 result: an FP32 producer
  # behind that U8 cast needs four times the result register bytes. Merely
  # taking the largest dtype in the DAG misses this intermediate geometry.
  # A scalar root fills a vector with its result dtype before the store.
  # Reserve that rebind in a fused traversal. Intermediate scalar arithmetic
  # still executes on scalars and does not consume vector register words.
  root_bytes = max((value.type.dtype.itemsize for value in region.roots), default=base)
  maximum = int(math.log2(max(base, root_bytes)))
  pending = [(root, 0) for root in region.roots]
  seen = set()
  while pending:
    value, lane_shift = pending.pop()
    if (id(value), lane_shift) in seen:
      continue
    seen.add((id(value), lane_shift))
    if isinstance(value.type, I.TileType):
      maximum = max(maximum, int(math.log2(value.type.dtype.itemsize)) + lane_shift)
      if value.op == "load":
        maximum = max(maximum, int(math.log2(value.data.dtype.itemsize)) + lane_shift)
    for index, argument in enumerate(value.args):
      shift = lane_shift
      if value.op == "widening_dot" and index < 2:
        shift += int(math.log2(value.data[0]))
      elif value.op in {"even", "odd", "concat_even", "concat_odd"}:
        shift += 1
      elif value.op == "convert_lane" and index == 0:
        shift += int(math.log2(value.type.dtype.itemsize)) - int(math.log2(argument.type.dtype.itemsize))
      elif value.op == "bitreinterpret":
        shift += int(math.log2(value.type.dtype.itemsize)) - int(math.log2(argument.type.dtype.itemsize))
      pending.append((argument, shift))
  region.rebind_headroom = max(0, maximum - int(math.log2(base)))
  region.operations = [
    replace(op, type=replace(op.type, tag=I.VectorTag(pow=region.base_power, basis_dtype=region.dtype)))
    for op in region.operations
  ]
  return region
