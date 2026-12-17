# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Prove aligned logical windows of the public native packing ABI.

Retain the original panel pitch, including its original K padding. Origins
can be dynamic when their alignment holds at the consuming instruction. Only
complete instruction K groups are borrowed: arbitrary external padding is
never promoted to trusted zero padding. Capacity, density and output nonalias
validation must precede these physical views.
"""

from dataclasses import replace

from .... import _dtype as DT
from ... import ir as I


def _nonnegative(value, fact, scope):
  if fact.lower >= 0:
    return True
  predicate = scope.predicate(I.binary("ge", value, I.literal(0)))
  return predicate is not None and scope.constraints.predicate(predicate) is True


def _aligned_units(origin, unit, facts, scope):
  proof = facts.infer(origin)
  if proof is None or not proof.multiple_of(unit) or not _nonnegative(origin, proof, scope):
    return None
  if proof.constant is not None:
    return I.literal(proof.constant // unit)
  return I.binary("floordiv", origin, I.literal(unit))


def aligned_packed_view(operand, family, acc_dtype, streaming_bytes, *, facts, scope, bound_shape):
  value = operand
  origins = [I.literal(0), I.literal(0)]
  sliced = False
  while value.op == "value_transform" and value.data == ("slice", (0, 1)):
    offsets = value.args[1:]
    if len(offsets) != 2:
      return None
    origins = [I.binary("add", a, b) for a, b in zip(origins, offsets)]
    value = value.args[0]
    sliced = True
  if not sliced or value.op != "packed_load" or value.data.format not in {family, "auto"}:
    return None
  packed = value.data
  if packed.origins or acc_dtype == DT.int64:
    return None
  width = operand.type.dtype.itemsize
  if family == "amx":
    span, quantum = 16, 64 // width
  elif family == "sme" and streaming_bytes:
    span, quantum = 2 * streaming_bytes // acc_dtype.itemsize, acc_dtype.itemsize // width
  else:
    return None
  spatial_axis, k_axis = (0, 1) if packed.side == "A" else (1, 0)
  shape_k = operand.type.shape[k_axis]
  extent = facts.infer(shape_k)
  panel_origin = _aligned_units(origins[spatial_axis], span, facts, scope)
  reduction_origin = _aligned_units(origins[k_axis], quantum, facts, scope)
  if (extent is None or not extent.multiple_of(quantum) or not _nonnegative(shape_k, extent, scope)
      or panel_origin is None or reduction_origin is None):
    return None
  spatial, k = bound_shape[spatial_axis], bound_shape[k_axis]
  root_k = packed.shape[k_axis]
  lit = I.literal
  mul = lambda a, b: I.binary("mul", a, b)
  groups = I.binary("ceildiv", root_k, lit(quantum))
  panels = I.binary("ceildiv", spatial, lit(span))
  reduction_groups = I.binary("floordiv", k, lit(quantum))
  unit = span * quantum
  panel_stride = mul(groups, lit(unit))
  offset = I.binary(
    "add",
    packed.view.offset,
    I.binary("add", mul(panel_origin, panel_stride), mul(reduction_origin, lit(unit))),
  )
  if family == "amx":
    group = 4 // width
    shape = (panels, reduction_groups, lit(16), lit(quantum if packed.side == "A" else 16 * group))
    strides = (panel_stride, lit(unit), shape[3], lit(1))
  else:
    shape = (panels, reduction_groups, lit(unit))
    strides = (panel_stride, lit(unit), lit(1))
  # A checked physical window becomes a new indexing root. Its absolute
  # offset/strides remain those of the caller's allocation; owned stays false.
  backing = packed.view.region
  indices = () if backing is None else tuple((None, index, extent) for _, index, extent in backing.indices)
  region = I.ViewRegion(
    shape,
    strides,
    (lit(0),) * len(shape),
    shape,
    (1,) * len(shape),
    tuple(range(len(shape))),
    (False,) * len(shape),
    root_offset=offset,
    indices=indices,
  )
  return replace(packed.view, shape=shape, strides=strides, offset=offset, region=region)
