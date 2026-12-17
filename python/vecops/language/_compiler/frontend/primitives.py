# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Value transforms and explicit indexed memory, independent of CPU tags."""

from dataclasses import replace

from ... import _dtype as DT
from ...dsl import Vector
from .. import ir as I
from ..analysis.view_footprints import disjoint_by_ownership, reindex_bounded_view
from ..ir.attention import AttentionBlocks
from ..ir.traversal import walk, walk_unique
from ..operations import Trait
from .conversion import apply_conversion, numeric_conversion


class PrimitivesFrontend:
  def retain_register_transform(self, value):
    if any(self.operations.has(e, Trait.REGISTER_TRANSFORM) for e in walk(value)):
      # Word-local semantics must not change when a later consumer extracts
      # one lane or traverses a different axis. Evaluate once in its own layout.
      return self.declare_state(value)
    return value

  def primitive(self, operation, args, kwargs, node):
    if operation == "_attention_schedule":
      if args or kwargs:
        self.error(node, "attention schedule takes no arguments")
      return self.attention_schedule
    if operation in {"_attention_blocks", "_validate_attention_blocks"}:
      owners = (*self.grid_owners, *(id(team) for team in self.teams))
      if operation == "_attention_blocks":
        key, value, packed_key, packed_value, ready, block_k, format_ = args
        if not all(isinstance(view, I.View) for view in (key, value, packed_key, packed_value)):
          self.error(node, "attention block packing requires addressable K/V and owned backing")
        if not packed_key.owned or not packed_value.owned or (ready is not None and not ready.owned):
          self.error(node, "attention block packing requires invocation-local storage")
        return AttentionBlocks(key, value, packed_key, packed_value, ready,
                               I.constant(self.value(block_k, node)), format_, owners)
      packed, key, value, block_k, format_ = args
      if not isinstance(packed, AttentionBlocks):
        self.error(node, "packed_blocks must come from pack_attention_blocks")
      if packed.ready is not None and packed.owners != owners:
        self.error(node, "lazy attention blocks cannot be shared by concurrent workers")
      if packed.block_k != I.constant(self.value(block_k, node)) or packed.format != format_:
        self.error(node, "attention block packing does not match block_k or format")
      for original, supplied in ((packed.key, key), (packed.value, value)):
        if (
          not isinstance(supplied, I.View) or supplied.storage != original.storage or supplied.dtype != original.dtype
          or len(supplied.shape) != len(original.shape) or not I.same_expr(supplied.offset, original.offset)
          or any(not I.same_extent(a, b) for a, b in zip(supplied.shape, original.shape))
          or any(not I.same_extent(a, b) for a, b in zip(supplied.strides, original.strides))
        ):
          self.error(node, "attention packed blocks are bound to their original K/V views")
      return None
    family = self.operations.get(operation).family
    if family == "sve_register":
      if self.hardware_regions:
        self.error(node, "ordinary SVE segment operations cannot run in a hardware region")
      if operation == "sve.iota":
        if len(args) != 1 or kwargs:
          self.error(node, "sve.iota expects one unsigned integer dtype")
        dtype = DT.DType(args[0])
        if dtype not in {DT.uint8, DT.uint16, DT.uint32, DT.uint64}:
          self.error(node, "sve.iota expects an unsigned integer dtype")
        typ = I.VectorType(dtype, (I.Expr(I.ScalarType(DT.int64), "lanes", data=(dtype, 0)),), tag=I.VectorTag(basis_dtype=dtype))
        return I.Expr(typ, operation)
      arity = 3 if operation == "sve.mmla" else 2
      if len(args) != arity or kwargs:
        self.error(node, f"{operation} expects {arity} positional arguments")
      values = [self.value(v, node) for v in args[:1 if operation in {"sve.broadcast_segment", "sve.row_pair"} else arity]]
      for value in values:
        typ = value.type
        if (not isinstance(typ, I.VectorType) or typ.mask or typ.tag.N is not None or
            typ.tag.pow != 0 or typ.tag.domain != "simd" or typ.tag.basis_dtype != typ.dtype):
          self.error(node, "SVE segment operations require complete ordinary scalable vectors with pow=0")
        self.block.statements.append(I.Assert(I.binary("eq", typ.shape[0], I.Expr(I.ScalarType(DT.int64), "lanes", data=(typ.dtype, 0))), "SVE segment operation requires a complete register"))
      dtype = values[0].type.dtype
      data = None
      if operation == "sve.join_k_groups":
        if dtype != values[1].type.dtype or dtype.itemsize not in {1, 2, 4, 8}:
          self.error(node, "join_k_groups requires matching numeric element types")
      elif operation in {"sve.broadcast_segment", "sve.row_pair"}:
        data = I.constant(self.value(args[1], node))
        if type(data) is not int or not 0 <= data < (16 if operation == "sve.broadcast_segment" else 2):
          self.error(node, "SVE segment/row selector must be a bounded compile-time integer")
        if operation == "sve.row_pair" and dtype.itemsize != 4:
          self.error(node, "row_pair requires four-byte elements")
        if operation == "sve.broadcast_segment":
          self.block.statements.append(I.Assert(I.binary("ge", I.binary("mul", values[0].type.shape[0], I.literal(dtype.itemsize)), I.literal((data + 1) * 16)), "SVE segment index exceeds ordinary VL"))
      else:
        a, b, accumulator = values
        dtype = accumulator.type.dtype
        if not (a.type.dtype == b.type.dtype == DT.bfloat16 and dtype == DT.float32 or
                a.type.dtype == b.type.dtype and a.type.dtype in {DT.int8, DT.uint8} and dtype == DT.int32):
          self.error(node, "mmla supports BF16/BF16/FP32 and same-sign byte/byte/I32")
      typ = I.VectorType(dtype, (I.Expr(I.ScalarType(DT.int64), "lanes", data=(dtype, 0)),), tag=I.VectorTag(basis_dtype=dtype))
      return self.declare_state(I.Expr(typ, operation, tuple(values), data))
    if operation == "_packing_offset":
      if len(args) != 7 or kwargs:
        self.error(node, "_packing_offset expects s, k, spatial, reduction, dtype, format, side")
      s, k, spatial, reduction = (self.value(v, node) for v in args[:4])
      dtype, format_, side = DT.DType(args[4]), args[5], args[6]
      if format_ not in {"auto", "dense", "amx", "sme"} or side not in {"A", "B"}:
        self.error(node, "invalid packing ABI")
      return I.Expr(I.ScalarType(DT.int64), "packing_offset", (s, k, spatial, reduction), (dtype, format_, side))
    if operation == "cache_bytes":
      if len(args) != 1 or kwargs or args[0] not in {"L1", "L2", "L3", "LLC"}:
        self.error(node, "cache_bytes expects one cache level: L1, L2, L3 or LLC")
      return I.Expr(I.ScalarType(DT.int64), "cache_bytes", data=args[0])
    if operation == "view_disjoint":
      if len(args) != 2 or kwargs:
        self.error(node, "view_disjoint expects two views or captured values")

      def memory_views(value):
        if isinstance(value, I.View):
          return (value,)
        if not isinstance(value, I.Expr):
          self.error(node, "view_disjoint expects memory views or captured values")
        views = {}
        for expression in walk_unique(value):
          definition = self.operations.get(expression)
          if expression.op == "packed_load":
            views[id(expression.data.view)] = expression.data.view
          elif self.operations.has(expression, Trait.MEMORY_READ):
            if not isinstance(expression.data, I.View):
              self.error(node, "view_disjoint cannot prove an opaque memory access")
            views[id(expression.data)] = expression.data
          elif definition.effects != "none" and not self.operations.has(expression, Trait.STATE_REFERENCE):
            self.error(node, "view_disjoint cannot prove an opaque/effectful producer")
        return tuple(views.values())

      result = I.literal(True)
      for first in memory_views(args[0]):
        for second in memory_views(args[1]):
          if not disjoint_by_ownership(first, second):
            result = I.binary("and", result, I.Expr(I.ScalarType(DT.bool_), operation, data=(first, second)))
      return result
    if family == "register_geometry":
      return self.register_geometry(operation, args, node)
    if family == "lane_sequence":
      return self.lane_sequence(operation, args, kwargs, node)
    if family == "register_update":
      return self.register_update(operation, args, node)
    if family == "mask_query":
      if len(args) != 1:
        self.error(node, "mask queries expect one predicate")
      value = self.value(args[0], node)
      if not isinstance(value.type, I.TileType) or not value.type.is_predicate:
        self.error(node, "mask queries require a tile/vector predicate")
      dtype = DT.bool_ if operation in {"mask_all", "mask_any", "mask_none"} else DT.int64
      return I.Expr(
        I.ScalarType(dtype), operation, (value,), self.unroll_count(kwargs.get("unroll", I.literal(2)), node)
      )
    if operation == "element_at":
      if len(args) != 2:
        self.error(node, "element_at expects a value and logical coordinates")
      value = self.value(args[0], node)
      coords = self.shape(args[1], node)
      if not isinstance(value.type, I.TileType) or len(coords) != len(value.type.shape):
        self.error(node, "element_at requires one scalar index per tile axis")
      if any(not isinstance(c.type, I.ScalarType) or not c.type.dtype.is_integer for c in coords):
        self.error(node, "element_at indices must be scalar integers")
      value = self.retain_register_transform(value)
      return I.Expr(I.ScalarType(DT.bool_ if value.type.mask else value.type.dtype), "element_at", (value, *coords))
    if operation in {"shuf", "local_shuf"}:
      if len(args) != 2:
        self.error(node, "register shuffles expect a value and indices/order")
      value = self.value(args[0], node)
      if not isinstance(value.type, I.TileType) or value.type.mask or value.type.dtype == DT.bool_:
        self.error(node, "register shuffles require a numeric tile/vector")
      if operation == "local_shuf" and isinstance(args[1], tuple):
        indices = tuple(self.value(v, node) for v in args[1])
        lanes = 16 // value.type.dtype.itemsize
        if len(indices) != lanes or any(
          not isinstance(v.type, I.ScalarType) or not v.type.dtype.is_integer for v in indices
        ):
          self.error(node, "local_shuf order must select one integer index per lane in a 16-byte block")
        order = tuple(I.constant(v) for v in indices)
        if any(v is not None and not 0 <= v < lanes for v in order):
          self.error(node, "local_shuf index out of range")
        if all(v is not None for v in order):
          return I.Expr(value.type, operation, (value,), order)
        indices = tuple(self.freeze_tile(index) for index in indices)
        for index in indices:
          valid = I.binary("and", I.binary("ge", index, I.literal(0)), I.binary("lt", index, I.literal(lanes)))
          self.block.statements.append(I.Assert(valid, "local_shuf index out of range"))
        return I.Expr(value.type, operation, (value, *indices))
      index = self.value(args[1], node)
      if (
        not isinstance(index.type, I.TileType)
        or index.type.mask
        or not index.type.dtype.is_integer
        or len(index.type.shape) != len(value.type.shape)
      ):
        self.error(node, f"{operation} indices must be an integer tile of the same shape")
      for a, b in zip(index.type.shape, value.type.shape):
        self.block.statements.append(I.Assert(I.binary("eq", a, b), f"{operation} shape mismatch"))
      if operation == "local_shuf":
        if len(value.type.shape) != 1:
          self.error(node, "indexed local_shuf currently requires rank-one operands")
        # The checked overload needs the original indices and logical input
        # block even when a later consumer takes only a prefix.
        return I.Expr(value.type, "local_shuf_indexed", (value, index))
      return I.Expr(value.type, operation, (value, index))
    if operation in {"gather", "scatter"}:
      expected = 2 if operation == "gather" else 3
      if len(args) != expected or not isinstance(args[0], I.View) or not args[0].shape:
        self.error(node, "indexed memory requires a memory view and logical indices")
      view = args[0]
      coordinates = args[1] if isinstance(args[1], tuple) else (args[1],)
      if len(coordinates) != len(view.shape):
        self.error(node, f"{operation} needs one logical index per memory axis")
      coordinates = tuple(self.value(v, node) for v in coordinates)
      if any(v.type.dtype not in {DT.int32, DT.int64} for v in coordinates):
        self.error(node, "indexed memory indices must be int32/int64 values")
      tiles = [v for v in coordinates if isinstance(v.type, I.TileType)]
      if not tiles:
        self.error(node, "indexed memory needs an index tile; use a scalar view for scalar loads")
      indices = tiles[0]
      shape = indices.type.shape
      for tile in tiles[1:]:
        shape = I.broadcast_shape(shape, tile.type.shape)
      mask = self.value(kwargs["mask"], node) if kwargs.get("mask") is not None else None
      other = self.value(kwargs.get("other", I.literal(0)), node) if operation == "gather" else None
      if mask is not None and not (mask.type.dtype == DT.bool_ or isinstance(mask.type, I.TileType) and mask.type.mask):
        self.error(node, "indexed memory mask must be a predicate")
      # Shape checks precede writes, including the ordered scatter path.
      for operand in (mask, self.value(args[2], node) if operation == "scatter" else other):
        if operand is not None and isinstance(operand.type, I.TileType):
          if len(operand.type.shape) > len(shape):
            self.error(node, "indexed operands cannot exceed the index rank")
          for a, b in zip(reversed(operand.type.shape), reversed(shape)):
            self.block.statements.append(
              I.Assert(
                I.binary("or", I.binary("eq", a, I.literal(1)), I.binary("eq", a, b)), "indexed operand shape mismatch"
              )
            )
      self.materialize(view.storage)
      if operation == "gather":
        dtype = DT.DType(kwargs.get("dtype") or view.dtype)
        policy = numeric_conversion(self, view.dtype, dtype, kwargs, node) if "overflow" in kwargs else None
        if policy is not None:
          predicate = mask if mask is not None else I.literal(True)
          raw = I.Expr(
            I.shaped_type(view.dtype, shape, indices.type),
            "gather",
            (*coordinates, predicate, I.literal(0, view.dtype)),
            view,
          )
          converted = apply_conversion(raw, dtype, policy)
          return converted if mask is None else I.Expr(
            converted.type, "where", (predicate, converted, apply_conversion(other, dtype, None))
          )
        return I.Expr(
          I.shaped_type(dtype, shape, indices.type),
          "gather",
          (*coordinates, mask or I.literal(True), other),
          view,
        )
      if not view.writable:
        self.error(node, "scatter destination is input-only")
      unique = I.constant(self.value(kwargs.get("unique", I.literal(False)), node))
      if type(unique) is not bool:
        self.error(node, "scatter unique must be a compile-time bool")
      stored = self.value(args[2], node)
      if "overflow" in kwargs:
        policy = numeric_conversion(self, stored.type.dtype, view.dtype, kwargs, node)
        if policy is not None:
          stored = apply_conversion(stored, view.dtype, policy)
      self.block.statements.append(
        I.IndexedStore(
          view,
          tuple(self.freeze_tile(index) for index in coordinates),
          shape,
          self.freeze_tile(stored),
          self.freeze_tile(mask) if mask is not None else None,
          unique,
        )
      )
      return None
    if operation in {"transpose", "reshape", "broadcast_to"}:
      if operation == "transpose":
        if not 1 <= len(args) <= 2 or len(args) == 2 and "axes" in kwargs:
          self.error(node, "transpose expects a value and optional axes")
      elif len(args) != 2:
        self.error(node, "reshape/broadcast_to expects a value and shape")
      value = args[0]
      if operation == "broadcast_to" and isinstance(value, I.View):
        return self.broadcast_view(value, self.shape(args[1], node), node)
      if operation == "broadcast_to" and isinstance(value, I.Expr) and isinstance(value.type, I.ScalarType):
        shape = self.shape(args[1], node)
        for extent in shape:
          self.block.statements.append(I.Assert(I.binary("ge", extent, I.literal(0)), "negative value extent"))
        return I.Expr(I.TileType(value.type.dtype, shape), "fill", (value,))
      if not isinstance(value, I.Expr) or not isinstance(value.type, I.TileType):
        if operation == "broadcast_to":
          self.error(node, "broadcast_to expects a tile value")
        return NotImplemented
      value = self.retain_register_transform(value)
      shape = value.type.shape
      if operation == "transpose":
        requested = kwargs.get("axes", args[1] if len(args) > 1 else None)
        axes = (
          tuple(I.constant(v) for v in self.shape(requested, node))
          if requested is not None
          else tuple(reversed(range(len(shape))))
        )
        if sorted(axes) != list(range(len(shape))):
          self.error(node, "transpose axes must be a permutation")
        shape = tuple(shape[a] for a in axes)
        data = (operation, axes)
      else:
        shape = self.shape(args[1], node)
        if operation == "reshape":

          def size(extents):
            result = I.literal(1)
            for extent in extents:
              result = I.binary("mul", result, extent)
            return result

          self.block.statements.append(
            I.Assert(I.binary("eq", size(shape), size(value.type.shape)), "reshape changes element count")
          )
        else:
          if len(shape) < len(value.type.shape):
            self.error(node, "broadcast_to cannot reduce rank")
          for a, b in zip(reversed(value.type.shape), reversed(shape)):
            self.block.statements.append(
              I.Assert(
                I.binary("or", I.binary("eq", a, I.literal(1)), I.binary("eq", a, b)), "broadcast_to shape mismatch"
              )
            )
        for extent in shape:
          self.block.statements.append(I.Assert(I.binary("ge", extent, I.literal(0)), "negative value extent"))
        data = (operation, ())
      # Preserve the read edge here: this may be an outer helper's historical
      # capture, whose BindTile is not visible in this isolated frontend.
      # The full-kernel fold-value-transforms pass can recover the same memory
      # fast path once it can prove the source read was not captured.
      return I.Expr(I.TileType(value.type.dtype, shape, value.type.mask), "value_transform", (value,), data)
    return NotImplemented

  def broadcast_view(self, view, shape, node):
    extra = len(shape) - len(view.shape)
    if extra < 0:
      self.error(node, "broadcast_to cannot reduce rank")
    for extent in shape:
      self.block.statements.append(I.Assert(I.binary("ge", extent, I.literal(0)), "negative broadcast extent"))
    zero = I.literal(0)
    strides = [zero] * extra
    for source, target, stride in zip(view.shape, shape[extra:], view.strides):
      singleton = I.binary("eq", source, I.literal(1))
      same_extent = I.binary("eq", source, target)
      self.block.statements.append(I.Assert(I.binary("or", singleton, same_extent), "broadcast_to shape mismatch"))
      if I.same_expr(source, target) or I.constant(singleton) is False:
        strides.append(stride)
      elif I.constant(singleton) is True:
        strides.append(zero)
      else:
        strides.append(self.select(singleton, zero, stride))
    return replace(reindex_bounded_view(view, shape, tuple(strides)), writable=False)

  def lane_sequence(self, operation, args, kwargs, node):
    if not args or not isinstance(args[0], Vector):
      self.error(node, f"{operation} expects a Vector descriptor")
    descriptor = args[0]
    dtype = descriptor.dtype
    if dtype == DT.bool_:
      self.error(node, f"{operation} requires a numeric Vector descriptor")
    extent = (
      I.literal(descriptor.N)
      if descriptor.N is not None
      else I.Expr(I.ScalarType(DT.int64), "lanes", data=(dtype, descriptor.pow))
    )
    tag = I.VectorTag(descriptor.N, descriptor.pow, basis_dtype=dtype)
    if operation in {"mfill", "mtrue", "mfalse"}:
      arity = 2 if operation == "mfill" else 1
      if len(args) != arity:
        self.error(node, f"{operation} expects {arity} arguments")
      value = self.value(args[1], node) if operation == "mfill" else I.literal(operation == "mtrue")
      if not isinstance(value.type, I.ScalarType) or value.type.dtype != DT.bool_:
        self.error(node, "mfill requires a scalar bool")
      return I.Expr(I.VectorType(DT.bool_, (extent,), True, tag), "fill", (value,))
    if operation == "iota":
      if len(args) > 3 or (len(args) > 1 and "start" in kwargs) or (len(args) > 2 and "step" in kwargs):
        self.error(node, "iota expects Vector, optional start and optional step")
      defaults = (("start", 0), ("step", 1))
      arguments = args[1:] + [kwargs.get(name, default) for name, default in defaults[len(args) - 1 :]]
      values = tuple(self.value(x, node) for x in arguments)
      if any(not isinstance(v.type, I.ScalarType) for v in values):
        self.error(node, "iota start and step must be scalar")
      # Convert to the requested element type before computing in its
      # arithmetic domain. Use the same widened floating computation for all
      # physical chunks so a tail never resets the logical ordinal.
      values = tuple(I.Expr(I.ScalarType(dtype), "cast", (v,)) for v in values)
      if dtype.is_floating:
        compute = DT.float32 if dtype in {DT.float16, DT.bfloat16} else dtype
        start, step = (
          v if dtype == compute else I.Expr(I.ScalarType(compute), "cast", (v,))
          for v in values
        )
        index_dtype = (
          DT.int32 if compute == DT.float32 and descriptor.N is not None and descriptor.N <= 1 << 31 else DT.int64
        )
        indices = I.Expr(
          I.VectorType(index_dtype, (extent,), tag=tag),
          operation,
          (I.literal(0, index_dtype), I.literal(1, index_dtype)),
        )
        typ = I.VectorType(compute, (extent,), tag=tag)
        lanes = I.Expr(typ, "cast", (indices,))
        result = I.Expr(typ, "fmadd", (lanes, step, start))
        if dtype == compute:
          return result
        return I.Expr(I.VectorType(dtype, (extent,), tag=tag), "cast", (result,))
      return I.Expr(I.VectorType(dtype, (extent,), tag=tag), operation, values)
    if len(args) != 3:
      self.error(node, f"{operation} expects Vector, start and limit")
    values = tuple(self.value(x, node) for x in args[1:])
    for value in values:
      constant = I.constant(value)
      if (
        not isinstance(value.type, I.ScalarType)
        or not value.type.dtype.is_integer
        or value.type.dtype == DT.uint64
        or constant is not None and not -(1 << 63) <= constant < 1 << 63
      ):
        self.error(node, f"{operation} bounds must be scalar integers representable as int64")
    return I.Expr(I.VectorType(DT.bool_, (extent,), True, tag), operation, values)

  def register_update(self, operation, args, node):
    if len(args) != 3:
      self.error(node, "set expects a rank-one value, a scalar index and a replacement")
    value, index, replacement = (self.value(x, node) for x in args)
    if not isinstance(value.type, I.TileType) or len(value.type.shape) != 1:
      self.error(node, "set requires a rank-one tile or vector")
    if not isinstance(index.type, I.ScalarType) or not index.type.dtype.is_integer:
      self.error(node, "set requires a scalar integer index")
    if not isinstance(replacement.type, I.ScalarType):
      self.error(node, "set requires a scalar replacement")
    index = self.freeze_tile(index)
    replacement = self.freeze_tile(replacement)
    bound = I.binary("and", I.binary("ge", index, I.literal(0)), I.binary("lt", index, value.type.shape[0]))
    if I.constant(bound) is False:
      self.error(node, "set index out of bounds")
    self.block.statements.append(I.Assert(bound, "set index out of bounds"))
    dtype = DT.bool_ if value.type.mask else value.type.dtype
    replacement = I.Expr(I.ScalarType(dtype), "cast", (replacement,))
    return I.Expr(value.type, operation, (value, index, replacement))

  def register_geometry(self, operation, args, node):
    """Complete rank-one geometry, independent of physical Vec limits."""
    operation = {"lower_half": "lower", "upper_half": "upper"}.get(operation, operation)
    half = operation in {"lower", "upper", "even", "odd"}
    arity = 1 if half else 3 if operation == "block_shuffle" else 2
    if len(args) != arity:
      self.error(node, f"{operation} expects {arity} arguments")
    value = self.value(args[0], node)
    if operation == "bitcast":
      dtype = DT.DType(args[1])
      if value.type.dtype != DT.bool_ and dtype != DT.bool_ and value.type.dtype.itemsize == dtype.itemsize:
        typ = (
          I.shaped_type(dtype, value.type.shape, value.type, keep_tag=True)
          if isinstance(value.type, I.TileType)
          else I.ScalarType(dtype)
        )
        return I.Expr(typ, "bitreinterpret", (value,))
    if not isinstance(value.type, I.TileType) or len(value.type.shape) != 1:
      self.error(node, "register geometry requires a rank-one value")
    mask = value.type.mask or value.type.dtype == DT.bool_
    if mask and operation not in {"lower", "upper", "concat"}:
      self.error(node, f"{operation} requires numeric register operands")
    extent = value.type.shape[0]
    lanes = I.constant(extent)
    dtype = value.type.dtype
    descriptor = value.type.tag if isinstance(value.type, I.VectorType) else None
    basis = descriptor.basis_dtype if descriptor is not None else (DT.uint8 if mask else dtype)
    basis = basis or (DT.uint8 if mask else dtype)
    element = basis if dtype == DT.bool_ else dtype

    def scalable_extent(tag, element):
      count = I.Expr(I.ScalarType(DT.int64), "lanes", data=(tag.basis_dtype, tag.pow))
      if element != tag.basis_dtype:
        count = I.binary(
          "floordiv", I.binary("mul", count, I.literal(tag.basis_dtype.itemsize)), I.literal(element.itemsize)
        )
      return count

    scalable = (
      lanes is None
      and descriptor is not None
      and descriptor.N is None
      and I.same_expr(extent, scalable_extent(descriptor, element))
    )
    if not scalable and (type(lanes) is not int or lanes <= 0):
      self.error(node, "register geometry currently requires a complete fixed extent")
    tag = descriptor if scalable else I.VectorTag(N=lanes, basis_dtype=element)
    minimum_bytes = (16 << tag.pow) if tag.pow >= 0 else (16 >> -tag.pow)
    minimum_lanes = minimum_bytes // element.itemsize if scalable else lanes
    if minimum_lanes < 1:
      self.error(node, "register geometry requires at least one guaranteed lane")
    operands, data = (value,), None
    if operation == "bitcast":
      dtype = DT.DType(args[1])
      size = minimum_lanes * value.type.dtype.itemsize
      if dtype == DT.bool_ or size % dtype.itemsize:
        self.error(node, "bitcast requires equal logical bytes and a numeric dtype")
      extent = I.binary(
        "floordiv", I.binary("mul", extent, I.literal(value.type.dtype.itemsize)), I.literal(dtype.itemsize)
      )
    elif half:
      if minimum_lanes < 2 or minimum_lanes % 2:
        self.error(node, f"{operation} requires an even logical lane count")
      extent = I.binary("floordiv", extent, I.literal(2))
      tag = replace(tag, pow=tag.pow - 1)
    else:
      right = self.value(args[1], node)
      if not isinstance(right.type, I.TileType):
        self.error(node, "register operands must have the same dtype")
      right_mask = right.type.mask or right.type.dtype == DT.bool_
      if right_mask != mask or (not mask and right.type.dtype != dtype):
        self.error(node, "register operands must have the same numeric dtype or both be masks")
      if len(right.type.shape) != 1 or not I.same_expr(right.type.shape[0], extent):
        self.error(node, "register operands must have the same complete extent")
      operands = (value, right)
      if operation in {"concat", "interleave"}:
        extent = I.binary("mul", extent, I.literal(2))
        tag = replace(tag, pow=tag.pow + 1)
      elif operation in {"concat_even", "concat_odd", "interleave_even", "interleave_odd"}:
        if minimum_lanes < 2 or minimum_lanes % 2:
          self.error(node, f"{operation} requires an even logical lane count")
      elif operation == "block_shuffle":
        if scalable:
          self.error(node, "block_shuffle currently requires a complete fixed extent")
        blocks = lanes * dtype.itemsize // 16
        if lanes * dtype.itemsize < 16 or lanes * dtype.itemsize % 16:
          self.error(node, "block_shuffle requires complete 16-byte blocks")
        order = tuple(I.constant(v) for v in self.shape(args[2], node))
        if len(order) != blocks or any(type(i) is not int or not 0 <= i < 2 * blocks for i in order):
          self.error(node, "block_shuffle order must select one source block per output block")
        data = order
      elif minimum_lanes * dtype.itemsize % 16:
        self.error(node, "local interleave requires complete 16-byte blocks")
    if not scalable:
      tag = I.VectorTag(N=I.constant(extent), basis_dtype=element if mask else dtype)
    else:
      extent = scalable_extent(tag, element if mask else dtype)
    # Keep a word-local shuffle in the layout where it was defined before a
    # later transform projects unrelated source lanes.
    operands = tuple(
      self.declare_state(arg) if any(self.operations.get(item).family == "register" for item in walk(arg)) else arg
      for arg in operands
    )
    typ = I.VectorType(dtype, (extent,), mask, tag)
    return I.Expr(typ, operation, operands, data)
