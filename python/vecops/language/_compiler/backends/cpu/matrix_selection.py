# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Resolve matrix instruction legality and profitability before recipe expansion."""

from .... import _dtype as DT
from ... import ir as I
from ...analysis.affine import interval_endpoint

_INTEGER_BYTE = {DT.int8, DT.uint8}
_INTEGER_HALF = {DT.int16, DT.uint16}
_NARROW_FLOAT = {DT.bfloat16, DT.float16}


def native_matrix_family(target, a, b, accumulator, hint):
  """Return the legal native family for this exact arithmetic contract."""
  if hint == "vector":
    return None
  floats = a == b and a in _NARROW_FLOAT and accumulator == DT.float32
  bytes_ = a in _INTEGER_BYTE and b in _INTEGER_BYTE and accumulator == DT.int32
  halves = a in _INTEGER_HALF and b in _INTEGER_HALF and (
    accumulator == DT.int64 or accumulator == DT.int32 and a == b
  )
  wide_float = a == b == accumulator and a in {DT.float32, DT.float64}

  family = "amx" if target.architecture == "x86" else "sme" if target.architecture == "arm" else None
  if hint != "auto" and hint != family:
    raise TypeError(f"{hint} dot requires a matching compilation target")
  if family == "amx":
    operand_feature = ("HAS_AMX_INT8" if bytes_ else None if not floats else
                       "HAS_AMX_BF16" if a == DT.bfloat16 else "HAS_AMX_FP16")
    legal_dtype = operand_feature is not None
    features = {"HAS_AMX_TILE", operand_feature}
  elif family == "sme":
    legal_dtype = floats or bytes_ or halves or wide_float
    features = {"HAS_SME_FA64"}
    if halves:
      features.add("HAS_SME_I16I64" if accumulator == DT.int64 else "HAS_SME2")
    if wide_float and a == DT.float64:
      features.add("HAS_SME_F64F64")
  else:
    return None
  if not legal_dtype:
    if hint != "auto":
      raise TypeError(f"unsupported {hint} dot dtype combination")
    return None
  if not features.issubset(target.matrix_features):
    if hint != "auto":
      missing = ", ".join(sorted(features.difference(target.matrix_features)))
      raise TypeError(f"{hint} dot instruction family is not enabled for this target ({missing})")
    return None
  return family


def extent_upper_bound(extent, scope, facts):
  if scope.immutable(extent):
    extent = scope.normalized(extent)
    if scope.bounds:
      bound = interval_endpoint(extent, scope.bounds, upper=True)
      if bound is not None and type(I.constant(bound)) is int:
        return I.constant(bound)
  constant = I.constant(extent)
  if type(constant) is int:
    return constant
  fact = facts.infer(extent)
  return fact.upper if fact is not None and 0 <= fact.upper < (1 << 63) - 1 else None


def prefer_native_matrix(product, family, scope, facts, packed, *, vector_state):
  """Select one recipe for the entire lexical tile domain.

  A clipped last tile uses the same recipe as the interior. A shape-specialized
  caller can provide smaller ABI extents at elaboration to select another recipe.
  """
  m, n, k = (
    extent_upper_bound(value, scope, facts)
    for value in (*product.type.shape, product.args[0].type.shape[1])
  )
  if m == 0 or n == 0:
    return False
  if (m is None or m >= 16) and (n is None or n >= 16):
    return True

  a, b = (operand.type.dtype for operand in product.args[:2])
  narrow = a == b and a in _NARROW_FLOAT and product.type.dtype == DT.float32
  byte = a in _INTEGER_BYTE and b in _INTEGER_BYTE and product.type.dtype == DT.int32
  if k is not None and k < 32:
    return False
  if packed and (narrow or byte):
    return None in (m, n, k) or m * n * k >= 512
  if narrow and None not in (m, n, k):
    # The vector path widens raw elements and repeats that work along K.
    # A half-occupied matrix tile can amortize preparation on a long
    # reduction, even with one narrow spatial axis. Keep short reductions
    # and smaller fringes on the existing vector path. Both orientations
    # have the same decision before layout-specific recipe selection.
    spatial_tile = (vector_state.sme_bytes or 0) // product.type.dtype.itemsize if family == "sme" else 16
    return (
      spatial_tile > 0
      and min(m, n) >= max(1, spatial_tile // 2)
      and max(m, n) >= 2 * spatial_tile
      and k >= 8 * spatial_tile
    )
  if family == "amx" and byte and all(v is None or v >= 4 for v in (m, n)):
    return (m is None or n is None or max(m, n) >= 16) and (
      None in (m, n, k) or m * n * k >= 16384
    )
  return False
