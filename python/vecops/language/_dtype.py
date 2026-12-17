# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Canonical scalar element types used throughout the DSL."""

from dataclasses import dataclass
from enum import Enum, auto
from math import inf, ldexp
from types import MappingProxyType

from .. import _dtype as native


class DTypeKind(Enum):
  BOOLEAN = auto()
  SIGNED_INTEGER = auto()
  UNSIGNED_INTEGER = auto()
  FLOATING = auto()


@dataclass(frozen=True, slots=True, init=False, eq=False, repr=False)
class DType:
  """An immutable, canonical element type. Construction normalizes a dtype input."""

  name: str
  abi: native._C.DType
  itemsize: int
  bits: int
  kind: DTypeKind
  is_bool: bool
  is_integer: bool
  is_signed_integer: bool
  is_unsigned_integer: bool
  is_floating: bool
  integer_min: int | None
  integer_max: int | None
  epsilon: float | None
  min_finite: float | None
  max_finite: float | None
  inf: float | None

  def __new__(cls, value):
    if isinstance(value, cls):
      return value
    dtype = native.scalar_dtype(value)
    try:
      return _BY_ABI[dtype]
    except KeyError:
      raise TypeError(f"unsupported DSL dtype {value!r}") from None

  def __vecops_dtype__(self):
    return self.abi

  def canonical(self):
    return ("dtype", int(self.abi))

  def __reduce__(self):
    return DType, (self.name,)

  def __repr__(self):
    return "T.bool_" if self.is_bool else f"T.{self.name}"

  def __str__(self):
    return self.name


def _builtin(abi, kind, *, fraction_bits=None, max_exponent=None):
  dtype = object.__new__(DType)
  itemsize = native.dtype_itemsize(abi)
  bits = itemsize * 8
  signed = kind is DTypeKind.SIGNED_INTEGER
  unsigned = kind is DTypeKind.UNSIGNED_INTEGER
  epsilon = ldexp(1.0, -fraction_bits) if fraction_bits is not None else None
  maximum = ldexp(2.0 - epsilon, max_exponent) if epsilon is not None else None
  fields = {
    "name": native.dtype_name(abi),
    "abi": abi,
    "itemsize": itemsize,
    "bits": bits,
    "kind": kind,
    "is_bool": kind is DTypeKind.BOOLEAN,
    "is_integer": signed or unsigned,
    "is_signed_integer": signed,
    "is_unsigned_integer": unsigned,
    "is_floating": kind is DTypeKind.FLOATING,
    "integer_min": -(1 << (bits - 1)) if signed else 0 if unsigned else None,
    "integer_max": (1 << (bits - signed)) - 1 if signed or unsigned else None,
    "epsilon": epsilon,
    "min_finite": -maximum if maximum is not None else None,
    "max_finite": maximum,
    "inf": inf if maximum is not None else None,
  }
  for name, value in fields.items():
    object.__setattr__(dtype, name, value)
  return dtype


bool_ = _builtin(native.bool_, DTypeKind.BOOLEAN)
int8 = _builtin(native.int8, DTypeKind.SIGNED_INTEGER)
uint8 = _builtin(native.uint8, DTypeKind.UNSIGNED_INTEGER)
int16 = _builtin(native.int16, DTypeKind.SIGNED_INTEGER)
uint16 = _builtin(native.uint16, DTypeKind.UNSIGNED_INTEGER)
int32 = _builtin(native.int32, DTypeKind.SIGNED_INTEGER)
uint32 = _builtin(native.uint32, DTypeKind.UNSIGNED_INTEGER)
int64 = _builtin(native.int64, DTypeKind.SIGNED_INTEGER)
uint64 = _builtin(native.uint64, DTypeKind.UNSIGNED_INTEGER)
float16 = _builtin(native.float16, DTypeKind.FLOATING, fraction_bits=10, max_exponent=15)
bfloat16 = _builtin(native.bfloat16, DTypeKind.FLOATING, fraction_bits=7, max_exponent=127)
float32 = _builtin(native.float32, DTypeKind.FLOATING, fraction_bits=23, max_exponent=127)
float64 = _builtin(native.float64, DTypeKind.FLOATING, fraction_bits=52, max_exponent=1023)

_BY_ABI = {abi: globals()[name] for name, abi in native.DTYPE_CONSTANTS.items()}
DTYPE_CONSTANTS = MappingProxyType({name: _BY_ABI[abi] for name, abi in native.DTYPE_CONSTANTS.items()})
