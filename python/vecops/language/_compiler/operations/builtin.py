# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Single source of truth for built-in IR semantics and ordinary intrinsics."""

import math
import operator

from ... import _dtype as DT
from .pointwise import FUSED_SIGNS, Pointwise
from .register_intrinsics import REGISTER_INTRINSICS
from .registry import OpDef, register_operation
from .registry import Trait as T

ELEMENTWISE = T.ELEMENTWISE | T.CSE | T.TRANSPOSE_STREAMABLE


def define(names, family, traits=ELEMENTWISE, **kwargs):
  for name in names.split():
    own_traits = traits | T.HARDWARE_SCALAR if name in _HARDWARE_SCALARS else traits
    safe = name in _TOTAL_OPERATIONS
    register_operation(OpDef(name, family, own_traits, may_trap=not safe, speculatable=safe, **kwargs))


# Integer/boolean metadata operations that need no allocation, exceptions or
# ordinary vector state. Backends still own their forced-inline spelling;
# integer divide/remainder additionally require a positive constant divisor.
_HARDWARE_SCALARS = frozenset(
  (
    "add",
    "sub",
    "mul",
    "min",
    "max",
    "lt",
    "le",
    "gt",
    "ge",
    "eq",
    "ne",
    "and",
    "or",
    "not",
    "neg",
    "identity",
    "cast",
    "literal",
    "local",
    "frozen",
    "raw",
    "symbol",
    "streaming_lanes",
  )
)

# Semantic promises used by motion/DCE, distinct from CSE eligibility. Memory,
# shape validation, shifts/division and unknown plugin operations remain
# conservative. Expression analysis additionally excludes floating speculation
# and mutable/hardware references, and validates raw ABI metadata leaves.
_TOTAL_OPERATIONS = frozenset(
  {
    "add",
    "sub",
    "mul",
    "min",
    "max",
    "lt",
    "le",
    "gt",
    "ge",
    "eq",
    "ne",
    "and",
    "or",
    "not",
    "neg",
    "identity",
    "bit_and",
    "bit_or",
    "bit_xor",
    "bit_not",
    "literal",
    "fill",
    "local",
    "frozen",
    "symbol",
    "raw",
    "region_argument",
    "register_input",
    "assumed_value",
  }
)


_BINARY_FOLDS = {
  "add": operator.add,
  "sub": operator.sub,
  "mul": operator.mul,
  "div": operator.truediv,
  "floordiv": operator.floordiv,
  "mod": operator.mod,
  "lt": operator.lt,
  "le": operator.le,
  "gt": operator.gt,
  "ge": operator.ge,
  "eq": operator.eq,
  "ne": operator.ne,
  "and": lambda a, b: a and b,
  "or": lambda a, b: a or b,
  "min": min,
  "max": max,
  "bit_and": operator.and_,
  "bit_or": operator.or_,
  "bit_xor": operator.xor,
  "shl": operator.lshift,
  "shr": operator.rshift,
}


def _fold_ceildiv(a, b):
  # The generated signed helper executes in int64, with division traps.
  # Decline noninteger or unmodeled widths instead of changing conversions.
  if type(a) is not int or type(b) is not int:
    raise ValueError("ceildiv folding requires integers")
  lower, upper = -(1 << 63), (1 << 63) - 1
  if not lower <= a <= upper or not lower <= b <= upper or a == lower and b == -1:
    raise OverflowError("ceildiv folding requires representable signed division")
  return a // b + (a % b != 0)


def _signed_ceildiv_literals(arguments):
  # Host arithmetic models this signed64 helper, not narrowing or unsigned
  # conversions. Reject traps before invoking the host folding callback.
  from ..ir import ScalarType

  if not all(type(arg.type) is ScalarType and arg.type.dtype == DT.int64 and type(arg.data) is int for arg in arguments):
    return False
  a, b = (arg.data for arg in arguments)
  lower, upper = -(1 << 63), (1 << 63) - 1
  return lower <= a <= upper and lower <= b <= upper and b != 0 and not (a == lower and b == -1)


_BINARY_FOLDS["ceildiv"] = _fold_ceildiv


def _broadcast_dim(a, b):
  """Fold integer dimensions with the runtime helper's compatibility rules."""
  if type(a) is not int or type(b) is not int:
    raise ValueError("broadcast dimensions must be integers")
  if a == 1:
    return b
  if b == 1 or a == b:
    return a
  raise ValueError("incompatible DSL broadcast extents")


_MASKED_POINTWISE = Pointwise(masked=True)


def pointwise(names, arity, signature=_MASKED_POINTWISE, *, family="arithmetic", traits=ELEMENTWISE, **options):
  keywords = ("mask", "first", "other", "zero") if signature.masked else ()
  if traits & T.ACCURACY:
    keywords += ("accuracy",)
  if signature.assumptions:
    keywords += ("assume",)
  if signature.subnormals is not None:
    keywords += ("preserve_subnormals",)
  if signature.integer_overflow:
    keywords += ("overflow",)
  define(names, family, traits, arity=arity, keywords=keywords, pointwise=signature, **options)


def _fold_extrema(arguments):
  """The active backend owns NaN selection and signed-zero ties."""
  a, b = (arg.data for arg in arguments)
  return not (math.isnan(a) or math.isnan(b) or a == b == 0 and math.copysign(1, a) != math.copysign(1, b))


def builtin_integer_arithmetic(catalog):
  """Range proofs require the built-in pure folds, including extrema guards."""
  return all(
    (definition := catalog.get(name)).fold is _BINARY_FOLDS[name]
    and definition.effects == "none"
    and definition.fold_guard is (_fold_extrema if name in {"min", "max"} else None)
    for name in ("min", "max", "add", "sub", "mul")
  )


for name in ("add", "sub", "mul", "div", "min", "max", "bit_and", "bit_or", "bit_xor", "shl", "shr"):
  domain = "floating" if name == "div" else "integer" if name in {"bit_and", "bit_or", "bit_xor", "shl", "shr"} else "numeric"
  pointwise(
    name, 2,
    Pointwise(domain, count_operand=1 if name in {"shl", "shr"} else None, masked=True,
              integer_overflow=name in {"add", "sub"}),
    fold=_BINARY_FOLDS.get(name),
    fold_guard=_fold_extrema if name in {"min", "max"} else None,
  )
for name in ("floordiv", "mod", "ceildiv"):
  define(name, "arithmetic", arity=2, fold=_BINARY_FOLDS[name],
         fold_guard=_signed_ceildiv_literals if name == "ceildiv" else None)
for name in ("lt", "le", "gt", "ge", "eq", "ne"):
  pointwise(name, 2, Pointwise(predicate=True, masked=True),
            family="comparison", traits=ELEMENTWISE | T.COMPARISON, fold=_BINARY_FOLDS[name])
define("mask_xor", "comparison", ELEMENTWISE | T.COMPARISON, arity=2)
for name in ("and", "or"):
  define(name, "logical", ELEMENTWISE | T.COMPARISON | T.CONDITIONAL, arity=2, fold=_BINARY_FOLDS[name])
define("not", "logical", ELEMENTWISE | T.COMPARISON, arity=1)
define("identity", "arithmetic", arity=1)
pointwise("neg", 1)
pointwise("bit_not", 1, Pointwise("integer", masked=True))
pointwise(" ".join(FUSED_SIGNS), 3, Pointwise("fused", masked=True))
# Equal-width sources contract into wider outputs. Absent final-group lanes
# are zero. Floating grouped adds may fuse/reassociate; integer results wrap.
define(
  "widening_dot", "grouped_arithmetic", T.CSE | T.VECTOR_BOUNDARY,
  keywords=("dtype", "acc", "preserve_subnormals"),
)
define("where", "select", ELEMENTWISE | T.CONDITIONAL, arity=3)
define("as_predicate canonical_nan shape_product", "metadata", T.NONE)
math_traits = ELEMENTWISE | T.UNARY_MATH | T.ACCURACY
pointwise("exp exp2 exp10", 1, Pointwise("floating", masked=True, assumptions=True, subnormals="strict"),
          family="math", traits=math_traits)
pointwise("rcp rsqrt", 1, Pointwise("floating", masked=True, subnormals="strict"),
          family="math", traits=math_traits)
pointwise("log log2 log10 log1p expm1 erf erfc erfinv erfcinv ndtr ndtri", 1, Pointwise("floating", masked=True),
          family="math", traits=math_traits)
pointwise("sin cos tan sinpi cospi tanpi", 1, Pointwise("floating", masked=True, assumptions=True, subnormals=DT.bfloat16),
          family="math", traits=math_traits)
pointwise("sqrt", 1, Pointwise("floating", masked=True), family="math", traits=ELEMENTWISE | T.UNARY_MATH)
pointwise("abs", 1, family="math", traits=ELEMENTWISE | T.UNARY_MATH)
pointwise("copysign", 2, Pointwise("floating", masked=True))
pointwise("clamp", 3)
pointwise("mul_hi bit_andnot", 2, Pointwise("integer", masked=True))
pointwise("popcount countl_zero countl_one countr_zero countr_one", 1, Pointwise("integer", masked=True))
pointwise("rotl rotr", 2, Pointwise("integer", count_operand=1, masked=True))
pointwise("mask_andnot", 2, Pointwise("predicate"), traits=ELEMENTWISE | T.COMPARISON)
pointwise(
  "isnan isposinf isneginf isinf isfinite isnormal signbit", 1, Pointwise("floating", predicate=True, masked=True),
  family="comparison", traits=ELEMENTWISE | T.COMPARISON,
)
pointwise("floor ceil trunc round round_even", 1, Pointwise("floating", masked=True), family="rounding")
# These operations observe the live rounding mode; rint may also raise
# FE_INEXACT. Keep both outside unconditional CSE and speculation.
pointwise("nearbyint rint", 1, Pointwise("floating", masked=True), family="rounding",
          traits=T.ELEMENTWISE, effects="state")
# Cast interning remains conservative until dtype/tag/rounding contracts are
# represented completely. A memory read is not pure across writes/aliasing.
define("cast", "conversion", T.ELEMENTWISE | T.TRANSPOSE_STREAMABLE, arity=1, keywords=("dtype",))
define("convert_policy", "conversion", T.ELEMENTWISE, arity=1)
define("convert_lane", "register_geometry", T.REGISTER_TRANSFORM | T.VECTOR_BOUNDARY, arity=1)
define("bitreinterpret", "register_geometry", ELEMENTWISE, arity=1)
define(
  "load",
  "memory",
  T.MEMORY_READ | T.RUNTIME_SHAPE | T.CAPTURE_SCALAR | T.UNSTABLE_EXTENT | T.TRANSPOSE_STREAMABLE,
  effects="read",
)
define("packed_load", "memory", T.VECTOR_BOUNDARY, effects="read")
define("local", "reference", T.REFERENCE | T.RUNTIME_SHAPE | T.CAPTURE_SCALAR | T.UNSTABLE_EXTENT)
define("frozen", "reference", T.REFERENCE | T.RUNTIME_SHAPE | T.UNSTABLE_EXTENT)
define("raw symbol", "reference", T.RUNTIME_SHAPE)
define("literal fill", "structural", ELEMENTWISE)
define("arange", "index", T.ELEMENTWISE | T.CSE)
define("pointwise_prefix", "index", T.VECTOR_BOUNDARY | T.CSE, arity=1)
define("packing_size packing_panel_width checked_shape", "shape", T.CSE)
define("scratch_arithmetic_fits scratch_packing_fits", "metadata", T.NONE, arity=2)
# A successful literal fold proves only that invocation valid. Runtime and
# incompatible literal checks remain trapping, nonspeculatable operations.
define("broadcast_dim", "shape", T.CSE, arity=2, fold=_broadcast_dim, version="2")
define("packing_offset", "shape", T.CSE)
define("_packing_offset", "metadata", T.NONE)
define("lanes", "shape", T.CSE | T.POSITIVE_EXTENT)
define("streaming_lanes", "shape", T.CSE | T.POSITIVE_EXTENT)
define("vector_ref streaming_vector_ref", "reference", T.REFERENCE | T.TRANSPOSE_STREAMABLE)
define("state_ref", "reference", T.STATE_REFERENCE | T.VECTOR_BOUNDARY, effects="read")
define("cached_value", "reference", T.REFERENCE | T.VECTOR_BOUNDARY)
define("grid", "control", T.NONE, effects="state", keywords=("schedule", "chunk", "workers"))
define("wordwise_math", "math", ELEMENTWISE)
define("assumed_value", "contract", ELEMENTWISE, arity=1)
define("pointwise_call", "arithmetic", ELEMENTWISE)
for name in ("add", "min", "max"):
  define(
    "reduce_" + name,
    "reduction",
    T.SCALAR_REDUCTION | T.REDUCTION | T.RUNTIME_SHAPE | T.CAPTURE_SCALAR | T.UNSTABLE_EXTENT,
    arity=1,
    keywords=("axis", "unroll", "mask", "keepdim"),
    reduction=name,
  )
define(
  "reduce_sum_squares", "reduction",
  T.SCALAR_REDUCTION | T.REDUCTION | T.RUNTIME_SHAPE | T.CAPTURE_SCALAR | T.UNSTABLE_EXTENT,
  arity=1, keywords=("axis", "unroll", "mask", "keepdim"), reduction="sum_squares",
)
define("axis_reduce map_rows", "reduction", T.REDUCTION | T.VECTOR_BOUNDARY)
define("region_argument", "structural", T.NONE)
define("register_input", "structural", T.VECTOR_BOUNDARY)
define("static_log2", "metadata", T.NONE)
define("cache_bytes", "metadata", T.CSE)
define("dot", "matrix", T.VECTOR_BOUNDARY)
define(
  "gather",
  "indexed_memory",
  T.MEMORY_READ | T.CAPTURE_SCALAR | T.UNSTABLE_EXTENT,
  effects="read",
  keywords=("dtype", "mask", "other", "overflow"),
)
define("scatter", "indexed_memory", T.NONE, effects="write", keywords=("mask", "unique", "overflow"))
define("value_transform", "transform", T.VECTOR_BOUNDARY)
define("shuf local_shuf", "register", T.REGISTER_TRANSFORM, keywords=())
define("sve.iota", "sve_register", T.VECTOR_BOUNDARY, keywords=())
define(
  "sve.join_k_groups sve.broadcast_segment sve.row_pair sve.mmla",
  "sve_register",
  T.REGISTER_TRANSFORM | T.VECTOR_BOUNDARY,
  keywords=(),
)
define(
  "bitcast lower upper lower_half upper_half even odd concat concat_even concat_odd "
  "interleave interleave_even interleave_odd local_interleave_lower local_interleave_upper block_shuffle",
  "register_geometry",
  T.REGISTER_TRANSFORM | T.VECTOR_BOUNDARY,
)
define("set", "register_update", T.REGISTER_TRANSFORM | T.VECTOR_BOUNDARY)
define("local_shuf_indexed", "register_shuffle", T.REGISTER_TRANSFORM | T.VECTOR_BOUNDARY)
define("iota", "lane_sequence", T.CSE | T.VECTOR_BOUNDARY, keywords=("start", "step"))
define("mfill mtrue mfalse", "lane_sequence", T.NONE)
define("mwhilelt mwhilele mwhilege mwhilegt", "lane_sequence", T.CSE | T.VECTOR_BOUNDARY)
define("element_at", "index", T.VECTOR_BOUNDARY | T.CAPTURE_SCALAR)
define("expand_dims squeeze", "transform", T.NONE, keywords=("axis",))
define("indices", "index", T.NONE, keywords=("axis",))
define("worker_capacity", "execution", T.CSE)
define("view_nonoverlap packed_storage_valid", "memory_proof", T.NONE)
define(
  "mask_all mask_any mask_none mask_count mask_first mask_last",
  "mask_query",
  T.MASK_REDUCTION | T.REDUCTION,
  keywords=("unroll",),
)
define("parallel", "local_control", T.NONE, keywords=("layout", "unroll"))
define("simd", "local_control", T.NONE, keywords=("vector", "unroll"))
define("reduce", "generic_reduction", T.NONE, keywords=("reducer", "axis", "unroll", "mask", "keepdim"))
define("scan", "generic_reduction", T.NONE, keywords=("reducer", "axis", "exclusive", "reverse"))
define("team", "team", T.NONE, keywords=("workers",))
define("worker_id worker_count barrier", "team", T.NONE)
define("team_reduce", "team", T.NONE, keywords=("op",))
define("shared", "allocation", T.NONE, keywords=("dtype",))
define(
  "atomic_add atomic_min atomic_max atomic_exchange atomic_compare_exchange",
  "atomic",
  T.NONE,
  effects="state",
  keywords=("order",),
)
define("prefetch", "pipeline", T.NONE, effects="read", keywords=("level", "intent", "temporal"))
define("pipelined", "pipeline", T.NONE, keywords=("stages", "distance", "unroll", "buffering"))
define("view_disjoint", "metadata", T.NONE)
define("double_buffer", "allocation", T.NONE, keywords=("dtype",))
define("amx.zero", "architecture", T.NONE, effects="state", keywords=("dtype",))
define("sme.load", "architecture", T.NONE, effects="state", keywords=("dtype", "strided", "prefix"))
define("sme.load_bits sme.read_hor sme.read_ver", "architecture", T.NONE, effects="state", keywords=("dtype",))
define("sme.mask", "architecture", T.NONE, effects="none", keywords=("dtype",))
define("sme.apply", "architecture", T.NONE, effects="state")
define("sme.mopa", "architecture", T.NONE, effects="state", keywords=("acc_dtype",))
define("sme.addha sme.store sme.store_bits sme.write_hor sme.write_ver sme.zero_za", "architecture", T.NONE, effects="state")
define(
  "sme.load_hor sme.load_ver sme.store_hor sme.store_ver",
  "architecture",
  T.NONE,
  effects="state",
  keywords=("word_dtype",),
)

for signature in REGISTER_INTRINSICS.values():
  traits = T.ACCURACY if "accuracy" in signature.keywords else T.NONE
  define(signature.name, "register_intrinsic", traits, arity=signature.arity, keywords=signature.keywords)
define("intrinsic_result", "register_result", ELEMENTWISE)
define("block_intrinsic_result", "register_result", T.CSE | T.VECTOR_BOUNDARY | T.REGISTER_TRANSFORM)
define("aes_key_schedule", "register_result", T.VECTOR_BOUNDARY)
