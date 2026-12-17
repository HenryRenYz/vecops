# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Small canonical-IR reference interpreter with checked scalar-memory access.

This is a debugging reference, not an ISA emulator. Unsupported intrinsics,
hardware state, atomics and collectives fail explicitly instead of pretending
to reproduce native ordering/approximation behavior.
"""

import ctypes
import math
import operator
from dataclasses import replace
from functools import cache

from .. import _dtype as DT
from ..._dtype import bfloat16, framework_dtype, normalize_dtype
from .._compiler import ir as I
from .._compiler.ir.conversion import unordered_conversion_geometry
from .._compiler.operations import Trait, current
from .._compiler.operations.pointwise import FUSED_SIGNS, PointwiseOptions


class UnsupportedInterpretation(NotImplementedError):
  pass


@cache
def _libm_fma(compute_itemsize):
  # Use the compute-width entry. F64 followed by conversion to F32 can
  # double-round an exact midpoint.
  ctype, symbol = (ctypes.c_float, "fmaf") if compute_itemsize == 4 else (ctypes.c_double, "fma")
  try:
    intrinsic = getattr(ctypes.CDLL(None), symbol)
  except AttributeError as error:
    raise UnsupportedInterpretation(f"platform libm does not expose {symbol}") from error
  intrinsic.argtypes = (ctype, ctype, ctype)
  intrinsic.restype = ctype
  return np.frompyfunc(intrinsic, 3, 1)


def _shift(operation, value, count, dtype):
  # NumPy cannot safely promote signed values and an unsigned 64-bit count
  # together. Match the native lane-width limit before converting the count.
  limited = np.asarray(np.minimum(count, dtype.itemsize * 8), dtype=dtype)
  return operation(np.asarray(value, dtype=dtype), limited)


def _integer_pointwise(op, dtype, args, *, saturate=False):
  bits = dtype.itemsize * 8
  mask = (1 << bits) - 1
  limits = np.iinfo(dtype)

  def trailing(x):
    return (x & -x).bit_length() - 1 if x else bits

  def rotate(x, n):
    n = n % bits if op == "rotl" else -n % bits
    x &= mask
    value = ((x << n) | (x >> (bits - n))) & mask
    return value - (mask + 1) if limits.min < 0 and value > limits.max else value

  implementations = {
    "mul_hi": lambda a, b: (a * b) >> bits,
    "popcount": lambda a: (a & mask).bit_count(),
    "countl_zero": lambda a: bits - (a & mask).bit_length(),
    "countl_one": lambda a: bits - ((~a) & mask).bit_length(),
    "countr_zero": lambda a: trailing(a & mask),
    "countr_one": lambda a: trailing((~a) & mask),
    "rotl": rotate,
    "rotr": rotate,
  }
  if saturate:
    operation = operator.add if op == "add" else operator.sub
    def function(a, b):
      return min(max(operation(a, b), limits.min), limits.max)
  else:
    function = implementations.get(op)
  if function is None:
    return NotImplemented
  result = np.frompyfunc(function, len(args), 1)(*args)
  return np.asarray(result, dtype=dtype)


def _pi_trig(op, value):
  x = np.asarray(value, dtype=np.longdouble)
  with np.errstate(invalid="ignore", divide="ignore"):
    lower = np.floor(x)
    frac = x - lower
    odd = np.remainder(lower, 2) != 0
    near = frac > 0.5
    phase = x - (lower + near)
    parity = np.where(odd ^ near, -1, 1)
    pi = np.arccos(np.longdouble(-1))
    d = 0.5 - np.abs(phase)
    if op == "sinpi":
      result = np.where(frac == 0, np.copysign(0, x), parity * np.sin(pi * phase))
    elif op == "cospi":
      result = np.where(frac == 0.5, 0, parity * np.sin(pi * d))
    else:
      zero = np.where(np.signbit(x) ^ odd, -0.0, 0.0)
      pole = np.where(odd, -np.inf, np.inf)
      tan = np.where(np.abs(phase) > 0.25, np.copysign(1 / np.tan(pi * d), phase), np.tan(pi * phase))
      result = np.where(frac == 0, zero, np.where(frac == 0.5, pole, tan))
  return np.where(np.isfinite(x), result, np.nan)


def _inverse_special(op, value):
  if op == "ndtri":
    from statistics import NormalDist

    if 0.0 < value < 1.0:
      return NormalDist().inv_cdf(value)
    return -math.inf if value == 0 else math.inf if value == 1 else math.nan
  sign, target = 1, value
  function = math.erf
  if op == "erfcinv":
    if not 0 <= value <= 2:
      return math.nan
    target, sign = min(value, 2 - value), -1 if value > 1 else 1
    function = math.erfc
  else:
    if not -1 <= value <= 1:
      return math.nan
    target, sign = abs(value), math.copysign(1, value)
    if target < 2.0**-27:
      return value * (math.sqrt(math.pi) / 2)
    if target > 0.5:
      target, function = 1 - target, math.erfc
  if function is math.erfc and target == 0:
    return sign * math.inf
  if function is math.erf and target == 0 or function is math.erfc and target == 1:
    return sign * 0.0
  lower, upper = 0.0, 32.0
  for _ in range(80):
    mid = (lower + upper) / 2
    if (function(mid) < target) == (function is math.erf):
      lower = mid
    else:
      upper = mid
  return sign * (lower + upper) / 2


class _HelperExit(Exception):
  def __init__(self, region):
    self.region = region


class _LoopControl(Exception):
  def __init__(self, kind):
    self.kind = kind


class Interpreter:
  def __init__(self, kernel, arguments, *, vector_lanes=16, max_steps=1000000):
    global np
    import numpy as np

    self.kernel, self.arguments = kernel, arguments
    self.environment = dict(arguments)
    self.states = {}
    self.vector_lanes, self.max_steps, self.steps = vector_lanes, max_steps, 0
    for name, expression in kernel.bindings.items():
      self.environment[name] = self.value(expression)

  def step(self):
    self.steps += 1
    if self.steps > self.max_steps:
      raise RuntimeError("interpreter step budget exceeded (possible nonterminating loop)")

  def view(self, view):
    root = self.arguments.get(view.storage, self.states.get(view.storage))
    if root is None:
      raise UnsupportedInterpretation(f"unbound memory storage: {view.storage}")
    root = np.asarray(root)
    shape = tuple(int(self.value(n)) for n in view.shape)
    strides = tuple(int(self.value(n)) * root.itemsize for n in view.strides)
    offset = int(self.value(view.offset)) * root.itemsize
    if any(n < 0 for n in shape):
      raise ValueError("negative interpreted view shape")
    if not math.prod(shape):
      return np.empty(shape, dtype=root.dtype)
    origin = root.__array_interface__["data"][0]
    low = sum(min(0, (n - 1) * s) for n, s in zip(root.shape, root.strides))
    high = sum(max(0, (n - 1) * s) for n, s in zip(root.shape, root.strides)) + root.itemsize
    view_low = offset + sum(min(0, (n - 1) * s) for n, s in zip(shape, strides))
    view_high = offset + sum(max(0, (n - 1) * s) for n, s in zip(shape, strides)) + root.itemsize
    if not low <= view_low <= view_high <= high:
      raise IndexError(f"out-of-bounds interpreted access to {view.storage}")
    storage = (ctypes.c_ubyte * (high - low)).from_address(origin + low)
    return np.ndarray(shape, dtype=root.dtype, buffer=storage, offset=offset - low, strides=strides)

  def dtype(self, name):
    try:
      return framework_dtype(name, "numpy")
    except TypeError as error:
      if name == DT.bfloat16:
        raise UnsupportedInterpretation("NumPy BF16 interpretation requires a registered BF16 dtype") from error
      raise

  def numeric_cast(self, value, source_dtype, destination_dtype, *, wrap=False):
    source, destination = (np.dtype(self.dtype(t)) for t in (source_dtype, destination_dtype))
    array = np.asarray(value)
    float_source = source_dtype.is_floating
    saturating = not wrap and destination_dtype.is_integer and (
      float_source or source_dtype.is_integer and (
        source.itemsize > destination.itemsize
        or source.itemsize == destination.itemsize and source.kind != destination.kind
      )
    )
    if not saturating:
      return array.astype(destination)
    limits = np.iinfo(destination)

    def sat(item):
      if float_source:
        if math.isnan(item):
          return 0
        if math.isinf(item):
          return limits.max if item > 0 else limits.min
      return min(limits.max, max(limits.min, int(item)))

    return np.fromiter((sat(x) for x in array.flat), dtype=destination, count=array.size).reshape(array.shape)

  def value(self, expression):
    if not isinstance(expression, I.Expr):
      return expression
    if expression.op == "pointwise_call":
      call = expression.data
      expression = replace(expression, op=call.operation, data=call.options)
    op = expression.op
    if op == "view_disjoint":

      def span(view):
        array = self.view(view)
        if not array.size:
          return None
        pointer = array.__array_interface__["data"][0]
        low = sum(min(0, (n - 1) * s) for n, s in zip(array.shape, array.strides))
        high = sum(max(0, (n - 1) * s) for n, s in zip(array.shape, array.strides)) + array.itemsize
        return pointer + low, pointer + high

      a, b = map(span, expression.data)
      return a is None or b is None or a[1] <= b[0] or b[1] <= a[0]
    if op == "load":
      view = expression.data
      if expression.args and isinstance(expression.type, I.ScalarType):
        mask, inactive = expression.args
        if not self.value(mask):
          return self.value(inactive)
        return self.numeric_cast(self.view(view), view.dtype, expression.type.dtype)
      result = self.numeric_cast(self.view(view), view.dtype, expression.type.dtype)
      if expression.args:
        mask, inactive = expression.args
        return np.where(self.value(mask), result, self.value(inactive))
      return result
    if op in ("symbol", "local", "frozen", "raw"):
      if expression.data in self.environment:
        return self.environment[expression.data]
      import re

      match = re.fullmatch(r"(\w+)\.(size|stride)\((\d+)\)", expression.data)
      if match:
        root = self.arguments[match[1]]
        axis = int(match[3])
        return root.shape[axis] if match[2] == "size" else root.strides[axis] // root.itemsize
      raise UnsupportedInterpretation(f"raw expression: {expression.data}")
    if op == "literal":
      return expression.data
    if op == "register_input":
      return self.environment["__register_inputs"][expression.data]
    if op == "state_ref":
      return self.states[expression.data.name].copy()
    if op == "native_lanes":
      return self.vector_lanes
    if op == "lanes":
      dtype, power = expression.data
      lanes = self.vector_lanes * 4 // self.dtype(dtype).itemsize
      if power < 0:
        divisor = 1 << -power
        if lanes < divisor or lanes % divisor:
          raise ValueError("nonintegral virtual subword extent")
        return lanes // divisor
      return lanes << power
    if isinstance(expression.type, I.ScalarType):
      if op in {"and", "or"}:
        left, right = expression.args
        selected = bool(self.value(left))
        return bool(self.value(right)) if selected == (op == "and") else selected
      if op in {"where", "select"}:
        condition, a, b = expression.args
        return self.value(a if self.value(condition) else b)
    args = tuple(self.value(a) for a in expression.args)
    if op == "checked_shape":
      count = 1
      for dim in args:
        extent = int(dim)
        count *= extent
        if not 0 <= extent < (1 << 63) or count >= (1 << 63):
          raise OverflowError("DSL scratch shape overflow")
      return count
    if op == "intrinsic_result":
      call, index = expression.data.call, expression.data.index
      name = call.signature.name
      dtype = self.dtype(expression.type.dtype)
      if name == "mul_lohi":
        bits = dtype.itemsize * 8
        limits = np.iinfo(dtype)

        def half(a, b):
          if index:
            return (a * b) >> bits
          lane = (a * b) & ((1 << bits) - 1)
          return lane - (1 << bits) if lane > limits.max else lane

        result = np.frompyfunc(half, 2, 1)(*args[:2])
      elif name in {"sincos", "sincospi"}:
        trig = "cos" if index else "sin"
        result = _pi_trig(trig + "pi", args[0]) if name == "sincospi" else getattr(np, trig)(args[0])
      else:
        raise UnsupportedInterpretation(f"unsupported interpreter operation: {name}")
      if call.options is not None and call.options.masked:
        mask = args[call.signature.arity]
        inactive = args[call.signature.arity + 1] if call.options.merge else args[0]
        result = np.where(mask, result, inactive)
      return np.asarray(result, dtype=dtype)
    if op == "ceildiv":
      return -(-args[0] // args[1])
    contract = current().get(expression)
    if contract.traits & Trait.SCALAR_REDUCTION:
      operation = contract.reduction
      function = {"add": np.sum, "min": np.min, "max": np.max}.get(operation)
      if function is None:
        raise UnsupportedInterpretation(op)
      if operation == "add":
        return function(args[0], dtype=self.dtype(expression.type.dtype))
      return function(args[0])
    if op == "axis_reduce":
      axis, operation, _ = expression.data
      return {"add": np.sum, "min": np.min, "max": np.max}[operation](args[0], axis=axis)
    if op in ("cast", "convert"):
      return self.numeric_cast(args[0], expression.args[0].type.dtype, expression.type.dtype)
    if op == "assumed_value":
      return args[0]
    if op == "convert_policy":
      source_width = expression.args[0].type.dtype.itemsize
      output_width = expression.type.dtype.itemsize
      if expression.data.unordered and source_width != output_width:
        scalable, extent = unordered_conversion_geometry(expression)
        # Native unordered phases need at least one multiword operand. A
        # larger fixed descriptor can use one under VLS with a short VL.
        multiword = (
          max(extent, extent + source_width.bit_length() - output_width.bit_length()) > 0
          if scalable else extent * max(source_width, output_width) > 16
        )
        if multiword:
          raise UnsupportedInterpretation("unordered conversion depends on the native register layout")
      output = self.dtype(expression.type.dtype)
      mask = args[1] if len(args) > 1 else True
      if expression.data.fits_destination:
        value = np.trunc(np.asarray(args[0]).astype(np.float64))
        limits = np.iinfo(output)
        if not np.all(~np.asarray(mask, dtype=bool) | ((value >= limits.min) & (value < limits.max + 1))):
          raise ValueError("floating-point input does not fit the conversion destination")
      result = self.numeric_cast(
        args[0], expression.args[0].type.dtype, expression.type.dtype, wrap=expression.data.wrap
      )
      return np.where(mask, result, args[2] if len(args) == 3 else 0).astype(output) if len(args) > 1 else result
    if op == "convert_lane":
      output = self.dtype(expression.type.dtype)
      layout = expression.data
      source = np.asarray(args[0])
      if not layout.narrowing and source.size % layout.ratio:
        raise ValueError("widening lane conversion requires complete input groups")
      if not layout.narrowing:
        source = source[layout.phase::layout.ratio]
      converted = self.numeric_cast(source, expression.args[0].type.dtype, expression.type.dtype, wrap=layout.wrap)
      if not layout.narrowing:
        return converted
      result = np.full(converted.size * layout.ratio, args[1] if len(args) == 2 else 0, dtype=output)
      result[layout.phase::layout.ratio] = converted
      return result
    if op == "widening_dot":
      # Wide integer temporaries preserve each input's signedness. A final
      # unsigned cast specifies the destination-width modulo arithmetic.
      group, _ = expression.data
      output_dtype = self.dtype(expression.type.dtype)
      integer = expression.type.dtype.is_integer
      dtype = np.uint64 if integer else output_dtype
      a, b = (np.asarray(v).astype(dtype) for v in args[:2])
      if a.shape != b.shape:
        raise ValueError("widening_dot input length mismatch")
      padding = (-a.size) % group
      product = np.pad(a * b, (0, padding)).reshape(-1, group).sum(axis=1, dtype=dtype)
      if len(args) == 3:
        product += np.asarray(args[2]).astype(dtype)
      return product.astype(output_dtype)
    if op.startswith("sve."):
      operation = op.removeprefix("sve.")
      dtype = self.dtype(expression.type.dtype)
      if operation == "iota":
        return np.arange(self.vector_lanes * 4 // np.dtype(dtype).itemsize, dtype=dtype)
      if operation == "join_k_groups":
        a, b = (np.ascontiguousarray(v).view(np.uint32) for v in args)
        if a.shape != b.shape or a.size % 4:
          raise ValueError("SVE inputs must be matching complete 128-bit segments")
        joined = np.empty_like(a)
        joined[0::2], joined[1::2] = a[:a.size // 2], b[:b.size // 2]
        return joined.view(dtype)
      if operation == "broadcast_segment":
        source = np.ascontiguousarray(args[0]).view(np.uint8)
        start = expression.data * 16
        if source.size % 16 or start + 16 > source.size:
          raise ValueError("SVE segment index exceeds ordinary VL")
        return np.tile(source[start:start + 16], source.size // 16).view(dtype)
      if operation == "row_pair":
        source = np.ascontiguousarray(args[0]).view(np.uint64)
        selected = source[expression.data::2]
        return np.concatenate((selected, selected)).view(dtype)
      a, b, acc = args
      group = 4 if expression.args[0].type.dtype == DT.bfloat16 else 8
      if a.size != b.size or a.size != acc.size * group // 2 or acc.size % 4:
        raise ValueError("SVE MMLA operands must occupy matching complete registers")
      integer = expression.type.dtype == DT.int32
      wide = np.int64 if integer else np.float32
      a = np.asarray(a, dtype=wide).reshape(-1, 2, group)
      b = np.asarray(b, dtype=wide).reshape(-1, 2, group)
      products = np.matmul(a, np.transpose(b, (0, 2, 1)))
      result = products.reshape(-1) + np.asarray(acc, dtype=wide)
      if integer:
        return (result.astype(np.int64) & 0xFFFFFFFF).astype(np.uint32).view(np.int32)
      return result.astype(dtype)
    if op == "bitreinterpret":
      source = expression.args[0]
      return np.asarray(self.value(source), dtype=self.dtype(source.type.dtype)).view(self.dtype(expression.type.dtype))
    if op == "bitcast":
      return np.asarray(args[0]).view(self.dtype(expression.type.dtype))
    if op in ("lower", "upper"):
      half = len(args[0]) // 2
      return args[0][:half] if op == "lower" else args[0][half:]
    if op in ("even", "odd"):
      return args[0][int(op == "odd")::2]
    if op in ("concat", "concat_even", "concat_odd"):
      values = args if op == "concat" else tuple(a[int(op == "concat_odd")::2] for a in args)
      return np.concatenate(values)
    if op in ("interleave", "interleave_even", "interleave_odd"):
      values = args if op == "interleave" else tuple(a[int(op == "interleave_odd")::2] for a in args)
      return np.stack(values, axis=-1).reshape(-1)
    if op == "set":
      result = np.array(args[0], copy=True)
      index = int(args[1])
      if not 0 <= index < len(result):
        raise IndexError("set index out of bounds")
      result[index] = args[2]
      return result
    if op in ("local_shuf", "local_shuf_indexed"):
      source = np.asarray(args[0])
      extent = source.shape[-1]
      width = 16 // source.dtype.itemsize
      order = (
        np.asarray(args[1]) if op == "local_shuf_indexed"
        else np.take(
          expression.data if expression.data is not None else args[1:],
          np.arange(extent, dtype=np.int64) % width,
        )
      )
      if np.any(order < 0) or np.any(order >= width):
        raise IndexError("local_shuf index out of range")
      absolute = np.arange(extent, dtype=np.int64) // width * width + order
      padded = np.pad(source, [(0, 0)] * (source.ndim - 1) + [(0, -extent % width)])
      return np.take_along_axis(padded, np.broadcast_to(absolute, source.shape), axis=-1)
    if op == "iota":
      extent = int(self.value(expression.type.shape[0]))
      dtype = self.dtype(expression.type.dtype)
      unsigned = np.dtype(f"uint{dtype.itemsize * 8}")
      mask = (1 << (unsigned.itemsize * 8)) - 1
      start, step = (int(v) for v in args)
      sequence = ((start + step * i) & mask for i in range(extent))
      return np.fromiter(sequence, dtype=unsigned, count=extent).view(dtype)
    if op in ("mwhilelt", "mwhilele", "mwhilege", "mwhilegt"):

      extent = int(self.value(expression.type.shape[0]))
      a, b = (int(v) for v in args)
      compare = {"mwhilelt": operator.lt, "mwhilele": operator.le, "mwhilege": operator.ge, "mwhilegt": operator.gt}
      return np.fromiter((compare[op](a + i, b) for i in range(extent)), dtype=np.bool_, count=extent)
    if op in ("local_interleave_lower", "local_interleave_upper"):
      width = 16 // np.asarray(args[0]).dtype.itemsize
      half = slice(0, width // 2) if op.endswith("lower") else slice(width // 2, width)
      a, b = (np.asarray(v).reshape(-1, width)[:, half] for v in args)
      return np.stack((a, b), axis=-1).reshape(-1)
    if op == "block_shuffle":
      width = 16 // np.asarray(args[0]).dtype.itemsize
      blocks = np.concatenate([np.asarray(v).reshape(-1, width) for v in args])
      return blocks[list(expression.data)].reshape(-1)
    if op in ("where", "select"):
      return np.where(*args)
    if op == "pointwise_prefix":
      shape = tuple(int(self.value(n)) for n in expression.type.shape)
      return np.broadcast_to(np.arange(shape[-1]) < args[0], shape)
    if op == "element_at":
      return args[0][tuple(int(a) for a in args[1:])]
    if op == "value_transform" and expression.data[0] == "slice":
      kept = expression.data[1]
      shape = tuple(int(self.value(n)) for n in expression.type.shape)
      indices = tuple(
        slice(int(start), int(start) + shape[kept.index(axis)]) if axis in kept else int(start)
        for axis, start in enumerate(args[1:])
      )
      return args[0][indices]
    if op == "value_transform" and expression.data[0] in {"expand_dims", "squeeze"}:
      transform, axis = expression.data
      return getattr(np, transform)(args[0], axis=axis)
    if op == "reshape":
      return np.reshape(args[0], tuple(int(self.value(n)) for n in expression.type.shape))
    if op == "broadcast" or op == "value_transform" and expression.data[0] == "broadcast_to":
      return np.broadcast_to(args[0], tuple(int(self.value(n)) for n in expression.type.shape))
    if op == "dot":
      result = args[0].astype(self.dtype(expression.type.dtype)) @ args[1].astype(self.dtype(expression.type.dtype))
      return result + args[2] if len(args) > 2 else result
    functions = {
      "exp": np.exp,
      "exp2": np.exp2,
      "exp10": lambda x: np.power(10.0, x),
      "log": np.log,
      "log2": np.log2,
      "log10": np.log10,
      "expm1": np.expm1,
      "log1p": np.log1p,
      "erf": np.vectorize(math.erf, otypes=[float]),
      "erfc": np.vectorize(math.erfc, otypes=[float]),
      "ndtr": np.vectorize(lambda x: 0.5 * math.erfc(-x / math.sqrt(2.0)), otypes=[float]),
      "sin": np.sin,
      "cos": np.cos,
      "tan": np.tan,
      "sinpi": lambda x: _pi_trig("sinpi", x),
      "cospi": lambda x: _pi_trig("cospi", x),
      "tanpi": lambda x: _pi_trig("tanpi", x),
      "erfinv": np.vectorize(lambda x: _inverse_special("erfinv", x), otypes=[float]),
      "erfcinv": np.vectorize(lambda x: _inverse_special("erfcinv", x), otypes=[float]),
      "ndtri": np.vectorize(lambda x: _inverse_special("ndtri", x), otypes=[float]),
      "abs": np.abs,
      "sqrt": np.sqrt,
      "rsqrt": lambda x: 1 / np.sqrt(x),
      "rcp": lambda x: 1 / x,
      "identity": lambda x: x,
      "neg": np.negative,
      "add": np.add,
      "sub": np.subtract,
      "mul": np.multiply,
      "div": np.divide,
      "floordiv": np.floor_divide,
      "mod": np.mod,
      "min": np.minimum,
      "max": np.maximum,
      "lt": np.less,
      "le": np.less_equal,
      "gt": np.greater,
      "ge": np.greater_equal,
      "eq": np.equal,
      "ne": np.not_equal,
      "and": np.logical_and,
      "or": np.logical_or,
      "not": np.logical_not,
      "bit_and": np.bitwise_and,
      "bit_or": np.bitwise_or,
      "bit_xor": np.bitwise_xor,
      "bit_andnot": lambda a, b: np.bitwise_and(np.bitwise_not(a), b),
      "mask_andnot": lambda a, b: np.logical_and(np.logical_not(a), b),
      "mask_xor": np.logical_xor,
      "copysign": np.copysign,
      "clamp": lambda a, lo, hi: np.minimum(np.maximum(a, lo), hi),
      "isnan": np.isnan,
      "isposinf": np.isposinf,
      "isneginf": np.isneginf,
      "isinf": np.isinf,
      "isfinite": np.isfinite,
      "isnormal": lambda x: np.isfinite(x) & (np.abs(x) >= np.finfo(
        DT.float32 if expression.args[0].type.dtype == DT.bfloat16 else expression.args[0].type.dtype
      ).tiny),
      "signbit": np.signbit,
      "floor": np.floor,
      "ceil": np.ceil,
      "trunc": np.trunc,
      "round": lambda x: np.copysign(np.floor(np.abs(x)) + (np.abs(x) % 1 >= 0.5), x),
      "round_even": np.rint,
      "shl": lambda value, count: _shift(np.left_shift, value, count, self.dtype(expression.type.dtype)),
      "shr": lambda value, count: _shift(np.right_shift, value, count, self.dtype(expression.type.dtype)),
    }
    if op in FUSED_SIGNS:
      functions[op] = lambda *values: self.fused_multiply_add(op, expression.type.dtype, values)
    if contract.pointwise is not None:
      core = args[:contract.arity]
      dtype = self.dtype(expression.type.dtype)
      if isinstance(expression.data, PointwiseOptions) and expression.data.overflow == "saturate":
        result = _integer_pointwise(op, dtype, core, saturate=True)
      else:
        result = (
          functions[op](*core) if op in functions else
          _integer_pointwise(op, dtype, core) if dtype.kind in "iu" else NotImplemented
        )
      if result is not NotImplemented:
        is_mask = expression.type.dtype == DT.bool_ or getattr(expression.type, "mask", False)
        if isinstance(expression.data, PointwiseOptions) and expression.data.masked:
          mask = args[contract.arity]
          inactive = (
            args[contract.arity + 1] if expression.data.merge else
            False if is_mask else 0 if expression.data.zero else core[0]
          )
          result = np.where(mask, result, inactive)
        return np.asarray(result, dtype=np.bool_ if is_mask else dtype)
    elif op in functions:
      return functions[op](*args)
    if contract.fold is not None:
      return contract.fold(*args)
    if op == "fill":
      return np.full(
        tuple(int(self.value(n)) for n in expression.type.shape), args[0], dtype=self.dtype(expression.type.dtype)
      )
    raise UnsupportedInterpretation(f"unsupported interpreter operation: {op}")

  def fused_multiply_add(self, operation, dtype, operands):
    narrow_float = dtype in {DT.bfloat16, DT.float16}
    dtype = self.dtype(dtype)
    compute = np.dtype("float32") if narrow_float else dtype
    a, b, c = (np.asarray(x, dtype=compute) for x in operands)
    negate_product, negate_addend = FUSED_SIGNS[operation]
    if negate_product:
      a = np.negative(a)
    if negate_addend:
      c = np.negative(c)
    if np.issubdtype(compute, np.integer):
      return np.add(np.multiply(a, b, dtype=compute), c, dtype=compute)
    return np.asarray(_libm_fma(compute.itemsize)(a, b, c), dtype=dtype)

  def loop_iteration(self, body):
    try:
      self.block(body)
    except _LoopControl as control:
      return control.kind != "break"
    return True

  def block(self, block):
    from .._compiler.ir.pipeline import PipelineFor

    for statement in block.statements:
      self.step()
      if isinstance(statement, I.Assign):
        self.environment[statement.target] = self.value(statement.value)
      elif isinstance(statement, (I.BindTile, I.Print)):
        # Printing diagnostics are not part of numerical reference results.
        continue
      elif isinstance(statement, I.Store):
        destination = self.view(statement.destination)
        result = self.numeric_cast(
          self.value(statement.value), statement.value.type.dtype, statement.destination.dtype
        )
        if statement.mask is None:
          destination[...] = result
        else:
          np.copyto(destination, result, where=self.value(statement.mask))
      elif isinstance(statement, I.DeclareState):
        self.states[statement.state.name] = np.asarray(self.value(statement.value)).copy()
      elif isinstance(statement, I.UpdateState):
        self.states[statement.state.name][...] = self.value(statement.value)
      elif isinstance(statement, I.ExitRegion):
        try:
          self.block(statement.body)
        except _HelperExit as result:
          if result.region != statement.name:
            raise
      elif isinstance(statement, I.Exit):
        raise _HelperExit(statement.region)
      elif isinstance(statement, I.Allocate):
        self.states[statement.view.storage] = np.empty(
          tuple(int(self.value(n)) for n in statement.view.shape), dtype=self.dtype(statement.view.dtype)
        )
      elif isinstance(statement, I.If):
        self.block(statement.body if self.value(statement.condition) else statement.otherwise)
      elif isinstance(statement, I.Assert):
        if not self.value(statement.condition):
          raise AssertionError(statement.message)
      elif isinstance(statement, I.While):
        while self.value(statement.condition):
          self.step()
          if not self.loop_iteration(statement.body):
            break
      elif isinstance(statement, (I.For, I.UnrolledFor, PipelineFor)):
        loop = statement if isinstance(statement, I.For) else statement.loop
        for index in range(int(self.value(loop.start)), int(self.value(loop.stop)), int(self.value(loop.step))):
          self.environment[loop.target] = index
          if not self.loop_iteration(loop.body):
            break
      elif isinstance(statement, I.Control) and statement.kind in {"break", "continue"}:
        raise _LoopControl(statement.kind)
      elif isinstance(statement, I.Grid):
        import itertools

        for coordinate in itertools.product(*(range(int(self.value(n))) for n in statement.extents)):
          self.environment.update(zip(statement.targets, coordinate))
          self.block(statement.body)
      elif isinstance(statement, (I.ReductionGroup, I.ElementwiseGroup)):
        self.block(I.Block([*getattr(statement, "assignments", ()), *statement.stores]))
      else:
        raise UnsupportedInterpretation(f"unsupported interpreter statement: {type(statement).__name__}")


def interpret(owner, args=(), kwargs=None):
  from .._compiler.frontend.parser import lower
  from .._runtime.kernel import CompiledKernel

  if not isinstance(owner, CompiledKernel):
    raise TypeError("interpret requires a compiled kernel for output binding; compilation itself remains lazy")
  if owner.template.ir.source is not None:
    raise UnsupportedInterpretation("source-backed C++ kernels cannot be interpreted as DSL")
  ordered = owner._materialize_outputs(owner._arguments(args, kwargs or {}))
  values = {}
  for name, value in zip(owner.template.ir.signature.parameters, ordered):
    if hasattr(value, "detach"):
      if normalize_dtype(value.dtype) == bfloat16:
        raise UnsupportedInterpretation("Pass a registered NumPy BF16 array to interpret a Torch BF16 argument")
      value = value.detach().numpy()
    values[name] = value
  kernel = lower(owner.template.ir)
  Interpreter(kernel, values).block(kernel.body)
  outputs = tuple(ordered[i] for i in owner.out_idx)
  return outputs[0] if len(outputs) == 1 else outputs or None
