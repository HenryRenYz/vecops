# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Kernel-language vocabulary; these operations are interpreted by the AST frontend.

They deliberately cannot execute tensor computation in the host interpreter.
Source-backed templates remain declarations and never execute this vocabulary.
"""

from __future__ import annotations

import functools
import operator
from dataclasses import dataclass

from . import fp
from ._compiler.operations import Trait
from ._compiler.operations import snapshot as operation_snapshot
from ._compiler.operations.register_intrinsics import REGISTER_INTRINSICS
from ._dtype import DType, DTYPE_CONSTANTS, float32


@dataclass(frozen=True)
class Vector:
  """Virtual vector extent, legalized independently of C++ Vec representation.

  N is a positive fixed logical lane count; otherwise pow specifies a
  target-relative scalable extent. Large extents are strip-mined, not spilled
  merely because the C++ tag cannot represent them as one value.
  """

  dtype: DType = float32
  N: int | None = None
  pow: int = 0

  def __post_init__(self):
    from .expr import Const

    object.__setattr__(self, "dtype", DType(self.dtype))

    if isinstance(self.N, Const):
      object.__setattr__(self, "N", self.N.value)
    if isinstance(self.pow, Const):
      object.__setattr__(self, "pow", self.pow.value)
    if self.N is not None and (not isinstance(self.N, int) or isinstance(self.N, bool) or self.N <= 0):
      raise ValueError("Vector N must be a positive integer")
    if not isinstance(self.pow, int) or isinstance(self.pow, bool):
      raise TypeError("Vector pow must be an integer")
    if self.N is not None and self.pow != 0:
      raise ValueError("Vector N and nonzero pow are alternative extents")

  def canonical(self):
    return ("vector", self.dtype.canonical(), self.N, self.pow)


@dataclass(frozen=True)
class Intrinsic:
  name: str

  def __call__(self, *args, **kwargs):
    raise TypeError(f"T.{self.name} is only available inside a source-less T.template or T.func")


class _CeilDiv(Intrinsic):
  def __call__(self, a, b):
    """Compute integer ceiling division when called from a host factory."""
    from .expr import Const, Dynamic, IntExpr, SymbolicInt

    if isinstance(a, (Dynamic, IntExpr)) or isinstance(b, (Dynamic, IntExpr)):
      left = a if isinstance(a, SymbolicInt) else Const(operator.index(a))
      right = b if isinstance(b, SymbolicInt) else Const(operator.index(b))
      return IntExpr("ceildiv", left, right)
    from .._shape_trace import ShapeScalar
    if isinstance(a, ShapeScalar) or isinstance(b, ShapeScalar):
      return -(-a // b)
    return -(-operator.index(a) // operator.index(b))


def register_elementwise(name, *, arity, cpo=None, domain="numeric", predicate=False, mask=False, cse=False, version="1"):
  """Define a pure same-shape DSL call bound to a public vec C++ operation.

  Call from host Python and capture the returned token in a kernel. The CPO
  must be available from the vec headers on all targets used by that kernel,
  operate independently on each lane, and accept padding lanes. Enable CSE
  only when separate evaluations have no observable effects.
  """
  from ._compiler.backends.cpu.implementations import register_vec_intrinsic

  if name in _OPERATIONS or name in _REGISTER_INTRINSICS:
    raise ValueError(f"DSL operation {name!r} is already defined")
  register_vec_intrinsic(name, cpo=name if cpo is None else cpo, arity=arity,
                         domain=domain, predicate=predicate, mask=mask, cse=cse, version=version)
  return Intrinsic(name)


@dataclass(frozen=True)
class ExecutionLayout:
  """Logical iteration order and optional vector axis, not a memory layout.

  order lists outer-to-inner axes. A vector axis must be the innermost axis;
  its induction value is a vector of logical indices, including clipped tails.
  Backend workers/warps are deliberately not encoded in this descriptor.
  """

  order: tuple[int, ...] = ()
  vector_axis: int | None = None
  vector: Vector = Vector()

  def __post_init__(self):
    if not isinstance(self.order, tuple) or any(type(i) is not int for i in self.order):
      raise TypeError("execution order must be an immutable tuple of axes")
    if self.vector_axis is not None and type(self.vector_axis) is not int:
      raise TypeError("vector_axis must be an integer or None")
    if not isinstance(self.vector, Vector):
      raise TypeError("execution vector must be a Vector descriptor")

  def canonical(self):
    return ("execution-layout", self.order, self.vector_axis, self.vector.canonical())


class DSLFunction:
  def __init__(self, function, *, inline=True):
    if type(inline) is not bool:
      raise TypeError("T.func inline must be a bool")
    functools.update_wrapper(self, function)
    self.function = function
    self.inline = inline

  def __call__(self, *args, **kwargs):
    raise TypeError("T.func helpers are called by the DSL compiler, not the Python interpreter")


def func(function=None, *, inline=True):
  """Declare a source-parsed, specialized kernel helper.

  Helpers inline by default. ``inline=False`` preserves a private call at
  each specialized call site. Its implementation belongs to that kernel;
  separate kernels never share a public helper or a global specialization.
  Scalar/tile results cross the call through caller-owned result slots.
  Hardware instruction regions must be entered inside, not across, a call.
  """
  if type(inline) is not bool:
    raise TypeError("T.func inline must be a bool")
  def decorate(target):
    return DSLFunction(target, inline=inline)
  return decorate if function is None else decorate(function)


@dataclass(frozen=True)
class Reducer:
  """A source-parsed binary combiner and immutable scalar/tuple identity.

  associative is an explicit reassociation promise, not inferred for floats.
  Generic combiners preserve left-fold order on the current CPU backend.
  """

  function: object
  identity: object
  associative: bool = False


def reducer(*, identity, associative=False):
  """Declare a pure binary scalar/tuple reduction helper."""

  def immutable(value):
    return isinstance(value, (bool, int, float)) or isinstance(value, tuple) and all(immutable(v) for v in value)

  if not immutable(identity) or type(associative) is not bool:
    raise TypeError("reducer requires an immutable numeric identity and boolean associative flag")
  return lambda function: Reducer(function, identity, associative)


_OPERATIONS = (
  "print",
  "static_print",
  "serial",
  "grid",
  "unroll",
  "tile",
  "transpose",
  "reshape",
  "load",
  "store",
  "copy",
  "dot",
  "matmul",
  "pack",
  "pack_into",
  "packed_size",
  "packed_view",
  "packed_panel_width",
  "cache_bytes",
  "alloc",
  "zeros",
  "full",
  "cast",
  "canonical_nan",
  "assume",
  "bitcast",
  "lower_half",
  "upper_half",
  "even",
  "odd",
  "concat",
  "concat_even",
  "concat_odd",
  "interleave",
  "interleave_even",
  "interleave_odd",
  "set",
  "view_disjoint",
  "local_interleave_lower",
  "local_interleave_upper",
  "block_shuffle",
  "static_log2",
  "where",
  "as_predicate",
  "exp_options",
  "as_value",
  "as_vector",
  "as_mask",
  "map_rows",
  "max",
  "min",
  "widening_dot",
  "ceildiv",
  "arange",
  "iota",
  "mfill",
  "mtrue",
  "mfalse",
  "mwhilelt",
  "mwhilele",
  "mwhilege",
  "mwhilegt",
  "lanes",
  "static_assert",
  "compiler_fence",
  "broadcast_to",
  "gather",
  "scatter",
  "shuf",
  "local_shuf",
  "element_at",
  "expand_dims",
  "shape_product",
  "squeeze",
  "indices",
  "worker_capacity",
  "parallel",
  "simd",
  "reduce",
  "scan",
  "team",
  "worker_id",
  "worker_count",
  "barrier",
  "team_reduce",
  "shared",
  "atomic_add",
  "atomic_min",
  "atomic_max",
  "atomic_exchange",
  "atomic_compare_exchange",
  "prefetch",
  "pipelined",
  "double_buffer",
)
_OPERATIONS += tuple(
  sorted(operation_snapshot().names(Trait.UNARY_MATH | Trait.SCALAR_REDUCTION | Trait.MASK_REDUCTION))
)
_OPERATIONS += tuple(
  name for name, op in operation_snapshot().definitions.items() if op.pointwise is not None and name not in _OPERATIONS
)
globals().update({name: Intrinsic(name) for name in _OPERATIONS})
_attention_schedule = Intrinsic("_attention_schedule")
_attention_blocks = Intrinsic("_attention_blocks")
_validate_attention_blocks = Intrinsic("_validate_attention_blocks")
_packing_offset = Intrinsic("_packing_offset")
ceildiv = _CeilDiv("ceildiv")
_REGISTER_INTRINSICS = tuple(name for name in REGISTER_INTRINSICS if "." not in name)
globals().update({name: Intrinsic(name) for name in _REGISTER_INTRINSICS})
__all__ = ["Vector", "ExecutionLayout", "Reducer", "reducer", "func", "register_elementwise", *_OPERATIONS, *_REGISTER_INTRINSICS]  # noqa: PLE0604

globals().update(DTYPE_CONSTANTS)
__all__.extend(DTYPE_CONSTANTS)
