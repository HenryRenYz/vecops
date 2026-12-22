# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Structured kernel IR and target-independent expression construction."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ... import _dtype as DT
from ..operations import Trait
from ..operations import current as operation_snapshot
from .conversion import MemoryHints
from .promotion import cast_operands, floating_dtype, rounded_float, weak_literal
from .types import Node, ScalarType, TileType, VectorTag, VectorType


def shaped_type(dtype, shape, prototype=None, mask=False, keep_tag=False):
  if (
    isinstance(prototype, VectorType)
    and len(shape) == 1
    and (keep_tag or all(same_expr(a, b) for a, b in zip(shape, prototype.shape)))
  ):
    return VectorType(dtype, shape, mask, prototype.tag)
  return TileType(dtype, shape, mask)


@dataclass(frozen=True, eq=False)
class Expr(Node):
  type: ScalarType | TileType
  op: str
  args: tuple[Expr, ...] = ()
  data: Any = None


@dataclass(frozen=True)
class ViewRegion(Node):
  """Logical coordinates and physical provenance of a bounded view.

  Address generation still uses offset/strides. Losing this provenance is
  legal, but requires conservative scheduling rather than assumed no-alias.
  Physical span proofs require an explicit root origin and immutable metadata.
  A bounded reindexing has its own logical root and may retain an enclosing
  span in the original coordinates for scheduling and alias analysis.
  """

  root_shape: tuple[Expr, ...]
  root_strides: tuple[Expr, ...]
  starts: tuple[Expr, ...]
  widths: tuple[Expr, ...]
  steps: tuple[int, ...]
  axes: tuple[int, ...]
  clipped: tuple[bool, ...]
  # Exact clamped coordinates coexist with the requested affine partition
  # used by grid ownership. Nested slices must not invent affine coordinates
  # from a previously clamped origin or discard all bounds provenance.
  exact_starts: tuple[Expr, ...] | None = None
  affine_partition: bool = True
  # A checked reindexing (e.g. dense reshape or a packed prefix) retains its
  # enclosing source. Subviews need a containment proof in their local root
  # before borrowing its source footprint.
  span_source: View | None = None
  # Physical origin of this logical root. None means provenance is unavailable.
  # It is independent of offsets captured later by a tile load.
  root_offset: Expr | None = None
  # The root is the caller's ABI mapping and uses admitted tensor metadata.
  abi_root: bool = False
  # A scalar index into a previously clipped axis must fit that immediate
  # view. Its projected root coordinate alone cannot establish containment.
  # Reindexing retains these obligations with no axis in the new root.
  indices: tuple[tuple[int | None, Expr, Expr], ...] = ()


@dataclass(frozen=True)
class View(Node):
  storage: str
  dtype: DT.DType
  shape: tuple[Expr, ...]
  strides: tuple[Expr, ...]
  offset: Expr
  writable: bool = True
  owned: bool = False
  region: ViewRegion | None = None
  memory_hints: MemoryHints | None = None


@dataclass
class Block(Node):
  statements: list[Any] = field(default_factory=list)


@dataclass(frozen=True)
class Assign(Node):
  target: str
  value: Expr
  declare: bool = True


@dataclass(frozen=True)
class BindTile(Node):
  value: Expr


@dataclass(frozen=True, eq=False)
class RowMap(Node):
  """A pure source-parsed row program, not a named operator algorithm.

  ``argument`` is a lexical tile parameter. The body and result are ordinary
  IR and are instantiated hygienically at each selected execution site.
  """

  argument: Expr
  body: Block
  result: Expr


@dataclass(frozen=True)
class ReductionGroup(Node):
  assignments: tuple[Assign, ...]
  stores: tuple[Store, ...] = ()


@dataclass(frozen=True)
class ElementwiseGroup(Node):
  stores: tuple[Store, ...]


@dataclass(frozen=True)
class For(Node):
  target: str
  start: Expr
  stop: Expr
  step: Expr
  body: Block
  unroll: int = 2
  kind: str = "serial"
  associative: bool = False
  # Reduction/scan legality metadata; the combiner remains executable body IR.
  reducers: tuple = ()
  explicit_unroll: bool = False


@dataclass(frozen=True)
class Grid(Node):
  targets: tuple[str, ...]
  extents: tuple[Expr, ...]
  body: Block
  schedule: str = "static"
  chunk: int = 1
  workers: Expr = field(default_factory=lambda: literal(0))


@dataclass(frozen=True)
class UnrolledFor(Node):
  loop: For
  # Operation-major copies; cross-iteration dependencies are checked by a pass.
  copies: Block
  full_vectors: bool = False


@dataclass(frozen=True)
class If(Node):
  condition: Expr
  body: Block
  otherwise: Block


@dataclass(frozen=True)
class While(Node):
  condition: Expr
  body: Block


@dataclass(frozen=True)
class Store(Node):
  destination: View
  value: Expr
  mask: Expr | None = None
  implementation: str = "auto"
  # Proven clipped local-SIMD extent; not a promise about memory layout.
  vector_extent: VectorTag | None = None


@dataclass(frozen=True)
class IndexedStore(Node):
  destination: View
  indices: tuple[Expr, ...]
  shape: tuple[Expr, ...]
  value: Expr
  mask: Expr | None = None
  unique: bool = False


@dataclass(frozen=True)
class Allocate(Node):
  view: View


@dataclass(frozen=True)
class Assert(Node):
  condition: Expr
  message: str


@dataclass(frozen=True)
class Control(Node):
  kind: str


@dataclass(frozen=True)
class HardwareRegion(Node):
  kind: str
  body: Block
  configuration: tuple[tuple[int, int], ...] = ()


@dataclass(frozen=True)
class ArchitectureCall(Node):
  operation: str
  tile: int = 0
  view: View | None = None
  operands: tuple = ()
  slice_index: Expr | None = None
  vector: SMEVector | SMEMask | None = None


@dataclass(frozen=True)
class AMXTile(Node):
  index: int
  dtype: DT.DType
  region: int


@dataclass(frozen=True)
class SMEVector(Node):
  name: str
  dtype: DT.DType
  extent: Expr
  region: int
  word_power: int = 0


@dataclass(frozen=True)
class SMEMask(Node):
  name: str
  dtype: DT.DType
  extent: Expr
  region: int


@dataclass
class KernelIR(Node):
  body: Block
  parameters: dict[str, Any]
  bindings: dict[str, Expr]
  diagnostics: list[str] = field(default_factory=list)
  materializations: dict[int, View] = field(default_factory=dict)
  pass_trace: list[str] = field(default_factory=list)
  vector_regions: list[Any] = field(default_factory=list)
  origins: dict[int, tuple] = field(default_factory=dict)
  name: str = ""


def literal(value, dtype=None):
  weak = dtype is None
  dtype = dtype or (DT.bool_ if isinstance(value, bool) else DT.int64 if isinstance(value, int) else DT.float64)
  if not weak and dtype.is_floating:
    value = rounded_float(value, dtype)
  return Expr(ScalarType(dtype, weak=weak), "literal", data=value)


def constant(expr):
  return expr.data if isinstance(expr, Expr) and expr.op == "literal" else None


def binary(op, left, right):
  divisor = constant(right)
  if (
    op in {"mod", "floordiv"}
    and isinstance(left.type, TileType)
    and left.type.dtype.is_integer
    and isinstance(divisor, int)
    and divisor > 0
    and divisor & (divisor - 1) == 0
  ):
    return binary(
      "bit_and" if op == "mod" else "shr", left, literal(divisor - 1 if op == "mod" else divisor.bit_length() - 1)
    )
  if op == "and" and left.op == "literal" and left.data is True:
    return right
  if op == "and" and left.op == "literal" and left.data is False and isinstance(right.type, ScalarType):
    return left
  if op == "or" and left.op == "literal" and left.data is False:
    return right
  if op == "or" and left.op == "literal" and left.data is True and isinstance(right.type, ScalarType):
    return left
  if op in {"min", "max"} and same_expr(left, right):
    return left
  if (
    isinstance(left.type, ScalarType)
    and isinstance(right.type, ScalarType)
    and left.type.dtype.is_signed_integer
    and right.type.dtype.is_signed_integer
  ):
    if op in {"add", "sub"} and constant(right) == 0:
      return left
    if op == "add" and constant(left) == 0:
      return right
    if op in {"mul", "floordiv"} and constant(right) == 1:
      return left
    if op == "mul" and constant(left) == 1:
      return right
  if left.op == right.op == "literal":
    definition = operation_snapshot().get(op)
    fold = definition.fold
    if fold is not None and definition.fold_guard is not None and not definition.fold_guard((left, right)):
      fold = None
    if fold is not None:
      if weak_literal(left) and weak_literal(right):
        return literal(fold(left.data, right.data))
      dtype = floating_dtype((left, right), shaped=False)
      if dtype is not None:
        result = fold(rounded_float(left.data, dtype), rounded_float(right.data, dtype))
        comparison = operation_snapshot().has(op, Trait.COMPARISON)
        return literal(result if comparison else rounded_float(result, dtype), dtype=DT.bool_ if comparison else dtype)
      # Integer-only folding retains its pre-existing Python-result width.
      # Preserve strong provenance without adding signed/width promotion here.
      result = literal(fold(left.data, right.data))
      return Expr(ScalarType(result.type.dtype), "literal", data=result.data)
  comparison = operation_snapshot().has(op, Trait.COMPARISON)
  if (type(left.type) is ScalarType and type(right.type) is ScalarType
      and left.type.dtype == right.type.dtype == DT.int64):
    # Scalar geometry never needs broadcast, predicate conversion or
    # floating promotion. Literal folds and catalog comparisons still apply.
    dtype = DT.bool_ if comparison else DT.float64 if op == "div" else DT.int64
    return Expr(ScalarType(dtype), op, (left, right))
  if op in {"eq", "ne", "lt", "le", "gt", "ge"} and (left.type.is_predicate or right.type.is_predicate):
    if op in {"eq", "ne"}:
      for decision, other in ((left, right), (right, left)):
        if decision.type.is_predicate and other.op == "literal" and other.data in (0, 1):
          negate = (op == "eq") != bool(other.data)
          return Expr(decision.type, "not", (decision,)) if negate else decision
    # Comparisons of two predicates can use mask algebra. A mixed or ordered
    # comparison instead observes the numeric representation of the predicate.
    if op not in {"eq", "ne"} or left.type.is_predicate != right.type.is_predicate:
      numeric_dtype = next((v.type.dtype for v in (left, right) if not v.type.is_predicate), DT.uint8)

      def numeric(value):
        if not value.type.is_predicate:
          return value
        typ = (shaped_type(numeric_dtype, value.type.shape, value.type)
               if isinstance(value.type, TileType) else ScalarType(numeric_dtype))
        return Expr(typ, "cast", (value,))

      left, right = numeric(left), numeric(right)
  tiles = [v for v in (left, right) if isinstance(v.type, TileType)]
  promoted = floating_dtype((left, right), shaped=bool(tiles))
  if promoted is not None and operation_snapshot().get(op).family != "logical":
    left, right = cast_operands((left, right), promoted, Expr, shaped_type, shaped=bool(tiles))
  else:
    promoted = None
  if tiles:
    typ = tiles[0].type
    shape = typ.shape
    for tile in tiles[1:]:
      shape = broadcast_shape(shape, tile.type.shape)
    # Explicit geometry is not lost merely because a Tile appeared first
    # (including scalar * Tile + Vector when constructing FMA's result type).
    # Keep it only when the result extent is exactly that vector's extent;
    # broadcasting a size-one vector to a larger tile must remain a Tile.
    typ = next(
      (
        tile.type
        for tile in tiles
        if isinstance(tile.type, VectorType) and all(same_expr(a, b) for a, b in zip(shape, tile.type.shape))
      ),
      typ,
    )
    dtype = promoted or (DT.float64 if op == "div" else typ.dtype)
    typ = shaped_type(dtype, shape, typ, comparison)
  else:
    dtype = promoted or (DT.float64 if op == "div" else left.type.dtype)
    typ = ScalarType(DT.bool_ if comparison else dtype)
  return Expr(typ, op, (left, right))


def same_expr(a, b):
  if (
    a.type.dtype != b.type.dtype
    or getattr(a.type, "weak", False) != getattr(b.type, "weak", False)
    or isinstance(a.type, TileType) != isinstance(b.type, TileType)
    or getattr(a.type, "mask", False) != getattr(b.type, "mask", False)
  ):
    return False
  if (
    isinstance(a.type, ScalarType)
    and a.type.dtype.is_integer
    and a.op == b.op
    and a.op in {"min", "max"}
    and len(a.args) == len(b.args) == 2
    and same_expr(a.args[0], b.args[1])
    and same_expr(a.args[1], b.args[0])
  ):
    return True
  return a is b or (
    a.op == b.op
    and a.data == b.data
    and len(a.args) == len(b.args)
    and all(same_expr(x, y) for x, y in zip(a.args, b.args))
  )


def same_extent(a, b):
  """Compare integer shape values without changing scalar promotion rules.

  Weak literals and explicit integer literals can denote the same extent.
  Their scalar expression identities remain distinct; this query is only for
  shape compatibility, whose runtime contract compares numerical dimensions.
  """
  for value in (a, b):
    if (
      type(value) is not Expr
      or type(value.type) is not ScalarType
      or not value.type.dtype.is_integer
    ):
      return False
    if value.op == "literal":
      unsigned = value.type.dtype.is_unsigned_integer
      bits = value.type.dtype.bits
      lower, upper = (0, (1 << bits) - 1) if unsigned else (-(1 << (bits - 1)), (1 << (bits - 1)) - 1)
      if value.args or type(value.data) is not int or not lower <= value.data <= upper:
        return False
  return same_expr(a, b) or (
    a.op == b.op == "literal" and type(a.data) is int and type(b.data) is int and a.data == b.data
  )


def broadcast_shape(a, b):
  result = []
  for i in range(1, max(len(a), len(b)) + 1):
    x = a[-i] if i <= len(a) else literal(1)
    y = b[-i] if i <= len(b) else literal(1)
    if constant(x) == 1:
      result.append(y)
    elif constant(y) == 1 or same_extent(x, y):
      result.append(x)
    else:
      if x.op == y.op == "literal":
        raise TypeError("tile shapes are not broadcast-compatible")
      result.append(Expr(ScalarType(DT.int64), "broadcast_dim", (x, y)))
  return tuple(reversed(result))


def boolean_literal(expr):
  """An exact effect-free boolean leaf, or None when evaluation is required."""
  if (
    type(expr) is Expr
    and type(expr.type) is ScalarType
    and expr.type.dtype == DT.bool_
    and expr.op == "literal"
    and not expr.args
    and type(expr.data) is bool
  ):
    return expr.data
  return None


def loads(expr):
  """Memory-read occurrences, preserving repeated incoming argument edges."""
  if operation_snapshot().has(expr, Trait.MEMORY_READ):
    yield expr
  for argument in expr.args:
    yield from loads(argument)


def loads_unique(expr):
  """Memory-read identities for dependency/alias membership, not use counts."""
  from .traversal import walk_unique

  catalog = operation_snapshot()
  for value in walk_unique(expr):
    if catalog.has(value, Trait.MEMORY_READ):
      yield value
