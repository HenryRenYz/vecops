# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Type checking for shape-preserving native register calls."""

from dataclasses import replace

from ... import _dtype as DT
from .. import ir as I
from ..operations.pointwise import PointwiseOptions
from ..operations.register_intrinsics import REGISTER_INTRINSICS, RegisterCall, RegisterResult
from .pointwise import math_input, pointwise_inactive, pointwise_population, pointwise_prefix, static_pointwise_options


class RegisterIntrinsicsFrontend:
  def register_intrinsic(self, operation, args, kwargs, node):
    signature = REGISTER_INTRINSICS[operation]
    if self.hardware_regions:
      self.error(node, f"{operation} requires ordinary SIMD execution")
    if operation == "aes.expand_key":
      if len(args) != 1:
        self.error(node, "aes.expand_key expects one byte key")
      return self.expand_aes_key(self.value(args[0], node), node)
    rounds = 0
    if operation == "aes_counter":
      if len(args) != 2 or not isinstance(args[1], tuple) or len(args[1]) not in (11, 13, 15):
        self.error(node, "aes_counter expects counter and a tuple of 11, 13 or 15 expanded round keys")
      rounds = len(args[1]) - 1
      args = (args[0], *args[1])
    elif len(args) != signature.arity:
      self.error(node, f"{operation} expects {signature.arity} positional arguments")
    values = tuple(self.value(arg, node) for arg in args)
    shaped = tuple(value for value in values if isinstance(value.type, I.TileType))
    if not shaped and signature.block_lanes > 1:
      self.error(node, f"{operation} requires a tile or explicit vector operand")
    seed = shaped[0] if shaped else next((value for value in values if not value.type.weak), values[0])
    dtype = seed.type.dtype
    domain = signature.domain
    valid = {
      "integer": dtype.is_integer,
      "float": dtype.is_floating,
      "counter": dtype in {DT.uint32, DT.uint64},
      "unsigned": dtype.is_unsigned_integer,
      "byte": dtype == DT.uint8,
    }
    if not valid[domain] or any(value.type.mask for value in shaped):
      self.error(node, f"{operation} requires numeric operands in the {domain} dtype domain")
    arguments = []
    for value in values:
      if value.type.dtype == dtype:
        arguments.append(value)
      elif isinstance(value.type, I.ScalarType) and value.type.weak and domain != "byte":
        constant = I.constant(value)
        if domain != "float":
          bits = 8 * dtype.itemsize
          signed = dtype.is_signed_integer
          if type(constant) is not int or not -(1 << (bits - 1)) * signed <= constant < 1 << (bits - signed):
            self.error(node, f"{operation} scalar operand is outside {dtype} range")
        arguments.append(I.Expr(I.ScalarType(dtype), "cast", (value,)))
      else:
        self.error(node, f"{operation} operands must have the same dtype")
    shape = shaped[0].type.shape if shaped else ()
    if signature.block_lanes > 1:
      if len(shaped) != len(values):
        self.error(node, f"{operation} requires byte tiles or explicit byte vectors")
      for value in shaped[1:]:
        if len(value.type.shape) != len(shape):
          self.error(node, f"{operation} operands must have matching shapes")
        for first, second in zip(shape, value.type.shape):
          if not I.same_extent(first, second):
            if I.constant(first) is not None and I.constant(second) is not None:
              self.error(node, f"{operation} operands must have matching shapes")
            self.block.statements.append(I.Assert(I.binary("eq", first, second), f"{operation} shape mismatch"))
      extent = shape[-1]
      size = I.constant(extent)
      if size is not None and size % signature.block_lanes:
        self.error(node, f"{operation} requires complete {signature.block_lanes}-byte blocks")
      if size is None:
        remainder = I.binary("mod", extent, I.literal(signature.block_lanes))
        self.block.statements.append(
          I.Assert(I.binary("eq", remainder, I.literal(0)), f"{operation} requires complete byte blocks")
        )
    else:
      for value in shaped[1:]:
        shape = I.broadcast_shape(shape, value.type.shape)
    result_dtype = dtype
    if "dtype" in signature.keywords:
      result_dtype = DT.DType(kwargs.get("dtype", DT.float32))
      if not result_dtype.is_floating:
        self.error(node, f"{operation} result dtype must be floating-point")
    mask, first, merge, zero = pointwise_population(self, kwargs, node)
    merge = pointwise_inactive(self, result_dtype, False, merge, False, node)
    for operand in (mask, merge):
      if operand is not None and isinstance(operand.type, I.TileType):
        shape = I.broadcast_shape(shape, operand.type.shape)
    flags = []
    for key in ("before_key", "shared_key"):
      flag = I.constant(self.value(kwargs[key], node)) if key in kwargs else False
      if type(flag) is not bool:
        self.error(node, f"{key} must be a compile-time bool")
      flags.append(flag)
    before_key, shared_key = flags
    if shared_key and not (before_key or rounds):
      self.error(node, "shared_key requires before_key for AES round calls")
    prototype = next(
      (
        value.type
        for value in shaped
        if isinstance(value.type, I.VectorType)
        and len(shape) == len(value.type.shape)
        and all(I.same_extent(a, b) for a, b in zip(shape, value.type.shape))
      ),
      None,
    )
    typ = I.shaped_type(result_dtype, shape, prototype, keep_tag=True) if shape else I.ScalarType(result_dtype)
    if first is not None:
      mask = pointwise_prefix(typ, result_dtype, first)
    options = None
    if "accuracy" in signature.keywords or mask is not None:
      accuracy, assumptions, preserve = static_pointwise_options(
        self, operation, result_dtype, signature.subnormals, kwargs, node
      )
      if operation in {"sincos", "sincospi"}:
        arguments[0], assumptions = math_input(arguments[0], assumptions)
      options = PointwiseOptions(accuracy, assumptions, preserve, mask is not None, merge is not None, zero=zero)
    arguments.extend(arg for arg in (mask, merge) if arg is not None)
    call = RegisterCall(signature, self.unique("register_call"), options, before_key, shared_key, rounds)
    op = "block_intrinsic_result" if signature.block_lanes > 1 else "intrinsic_result"
    results = tuple(I.Expr(typ, op, tuple(arguments), RegisterResult(call, i)) for i in range(signature.outputs))
    if isinstance(typ, I.ScalarType) and len(results) > 1:
      # Bind the result tuple at the call site. All projections see the same
      # input values, even if the caller changes a local before using one.
      names = tuple(self.unique("register_result") for result in results)
      self.block.statements.extend(I.Assign(name, result) for name, result in zip(names, results, strict=True))
      return tuple(I.Expr(typ, "local", data=name) for name in names)
    return results[0] if len(results) == 1 else results

  def expand_aes_key(self, key, node):
    if not isinstance(key.type, I.TileType) or len(key.type.shape) != 1 or key.type.mask or key.type.dtype != DT.uint8:
      self.error(node, "aes.expand_key expects a rank-one uint8 key")
    key_bytes = I.constant(key.type.shape[0])
    if key_bytes not in {16, 24, 32}:
      self.error(node, "aes.expand_key requires a fixed extent of 16, 24 or 32 bytes")
    rounds = key_bytes // 4 + 7
    shape = I.literal(rounds), I.literal(16)
    storage = self.call_allocation([shape], {"dtype": DT.uint8}, node)
    schedule = I.Expr(I.TileType(DT.uint8, shape), "aes_key_schedule", (key,), key_bytes)
    self.block.statements.append(I.Store(storage, self.freeze_tile(schedule)))
    tag = I.VectorTag(N=16, basis_dtype=DT.uint8)
    typ = I.VectorType(DT.uint8, shape[1:], tag=tag)
    return tuple(
      I.Expr(
        typ,
        "load",
        data=replace(storage, shape=shape[1:], strides=(I.literal(1),), offset=I.literal(16 * index), region=None),
      )
      for index in range(rounds)
    )
