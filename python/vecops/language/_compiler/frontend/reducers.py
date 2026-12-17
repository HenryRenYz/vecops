# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""General scalar/tuple folds expand into typed structured control IR.

Native add/min/max reductions retain the existing vector fast paths. Arbitrary
pure combiners have an ordered fallback, including coupled argmax-like state.
"""

from ... import _dtype as DT
from .. import ir as I
from ..ir.iteration import ReductionSpec
from ..ir.traversal import children, walk
from ..operations import Trait
from .capture import CapturedReducer, symbol


def reduction_identity(operation, dtype):
  if operation in {"add", "sum_squares"}:
    return 0
  if dtype.is_floating:
    return float("inf") if operation == "min" else float("-inf")
  return dtype.integer_max if operation == "min" else dtype.integer_min


class ReducersFrontend:
  def reduction_axis(self, axis, shape, node):
    if axis is None:
      return None
    axis = I.constant(self.value(axis, node))
    if type(axis) is not int or not -len(shape) <= axis < len(shape):
      self.error(node, "reduction axis must be an in-range compile-time integer")
    return axis % len(shape)

  def reduction_keepdim(self, kwargs, node):
    keepdim = I.constant(self.value(kwargs.get("keepdim", False), node))
    if type(keepdim) is not bool:
      self.error(node, "reduction keepdim must be a compile-time boolean")
    return keepdim

  def keep_reduction_dims(self, value, shape, axis):
    if isinstance(value, tuple):
      return tuple(self.keep_reduction_dims(item, shape, axis) for item in value)
    if isinstance(value.type, I.TileType):
      output = shape[:axis] + (I.literal(1),) + shape[axis + 1 :]
      return I.Expr(I.TileType(value.type.dtype, output, value.type.mask),
                    "value_transform", (value,), ("expand_dims", axis))
    return I.Expr(I.TileType(value.type.dtype, (I.literal(1),) * len(shape)), "fill", (value,))

  def native_reduction(self, value, axis, operation, unroll, keepdim):
    dtype, shape = value.type.dtype, value.type.shape
    collapsed = () if axis is None else shape[:axis] + shape[axis + 1 :]
    if collapsed:
      reduced = I.Expr(I.TileType(dtype, collapsed), "axis_reduce", (value,), (axis, operation, unroll))
    else:
      reduced = I.Expr(I.ScalarType(dtype), "reduce_" + operation, (value,), unroll)
    return self.keep_reduction_dims(reduced, shape, axis) if keepdim else reduced

  def reduction_mask(self, shape, predicate, node):
    if predicate is None:
      return None
    mask = self.value(predicate, node)
    if not mask.type.is_predicate:
      self.error(node, "reduction mask must be a predicate")
    if isinstance(mask.type, I.TileType):
      if len(mask.type.shape) > len(shape):
        self.error(node, "reduction mask cannot increase the input rank")
      for dim, extent in zip(reversed(mask.type.shape), reversed(shape)):
        self.block.statements.append(I.Assert(
          I.binary("or", I.binary("eq", dim, I.literal(1)), I.binary("eq", dim, extent)),
          "reduction mask shape mismatch",
        ))
    return mask

  def masked_reduction_input(self, value, predicate, operation, node):
    if predicate is None:
      return value
    if value.type.is_predicate:
      self.error(node, "masked numeric reductions require numeric input")
    shape = value.type.shape if isinstance(value.type, I.TileType) else ()
    mask = self.reduction_mask(shape, predicate, node)
    neutral = I.literal(reduction_identity(operation, value.type.dtype), value.type.dtype)
    return I.Expr(value.type, "where", (mask, value, neutral))

  def fold(self, operation, args, kwargs, node):
    unroll = self.unroll_count(kwargs.get("unroll", I.literal(2)), node) if operation == "reduce" else 1
    if not args or len(args) > 2:
      self.error(node, "reduce/scan expects a value and a reducer")
    reducer = kwargs.get("reducer", args[1] if len(args) == 2 else "add")
    values = args[0]
    leaves = []

    def gather(value):
      if isinstance(value, tuple):
        return tuple(gather(v) for v in value)
      value = self.value(value, node)
      if not isinstance(value.type, I.TileType):
        self.error(node, "generic folds require tile values")
      value = self.retain_register_transform(value)
      leaves.append(value)
      return value

    values = gather(values)
    if not leaves:
      self.error(node, "fold input tuple cannot be empty")
    shape = leaves[0].type.shape
    for value in leaves[1:]:
      if len(value.type.shape) != len(shape):
        self.error(node, "tuple reduction inputs must have equal ranks")
      for a, b in zip(shape, value.type.shape):
        self.block.statements.append(I.Assert(I.binary("eq", a, b), "tuple reduction shape mismatch"))
    axis = self.reduction_axis(kwargs.get("axis", -1 if operation == "scan" else None), shape, node)
    keepdim = self.reduction_keepdim(kwargs, node)
    mask = None
    if isinstance(reducer, str):
      if reducer not in {"add", "min", "max"} or isinstance(values, tuple):
        self.error(node, "built-in reducer is add/min/max and requires one value")
      dtype = leaves[0].type.dtype
      if leaves[0].type.mask or dtype == DT.bool_:
        self.error(node, "built-in numeric folds require numeric values; use mask queries for predicates")
      identity = reduction_identity(reducer, dtype)
      if operation == "reduce":
        values = self.masked_reduction_input(values, kwargs.get("mask"), reducer, node)
        return self.native_reduction(values, axis, reducer, unroll, keepdim)
    elif isinstance(reducer, CapturedReducer):
      mask = self.reduction_mask(shape, kwargs.get("mask"), node)
      identity = reducer.identity
    else:
      self.error(node, "reducer must be add/min/max or a T.reducer helper")
    exclusive = I.constant(self.value(kwargs.get("exclusive", False), node))
    reverse = I.constant(self.value(kwargs.get("reverse", False), node))
    if type(exclusive) is not bool or type(reverse) is not bool:
      self.error(node, "scan exclusive/reverse must be compile-time booleans")
    output_shape = shape if operation == "scan" else shape[:axis] + shape[axis + 1 :] if axis is not None else ()
    parent = self.block
    self.block = I.Block()
    outer_axes = tuple(i for i in range(len(shape)) if i != axis) if axis is not None else ()
    coords = [None] * len(shape)
    outer_loops = []
    for a in outer_axes:
      name = self.unique("fold_axis")
      coords[a] = I.Expr(I.ScalarType(DT.int64), "local", data=name)
      outer_loops.append((name, shape[a]))

    def slots(value, initial):
      if isinstance(value, tuple):
        if not isinstance(initial, tuple) or len(initial) != len(value):
          self.error(node, "reducer identity tuple arity mismatch")
        return tuple(slots(v, init) for v, init in zip(value, initial))
      name = self.unique("fold_acc")
      dtype = DT.bool_ if value.type.mask else value.type.dtype
      self.block.statements.append(I.Assign(name, I.Expr(I.ScalarType(dtype), "cast", (symbol(initial),))))
      return I.Expr(I.ScalarType(dtype), "local", data=name)

    accumulators = slots(values, identity)
    name = self.unique("fold_index")
    index = I.Expr(I.ScalarType(DT.int64), "local", data=name)
    extent = shape[axis] if axis is not None else I.literal(1)
    if axis is None:
      for n in shape:
        extent = I.binary("mul", extent, n)
      remainder = index
      for a in reversed(range(len(shape))):
        coords[a] = I.binary("mod", remainder, shape[a])
        remainder = I.binary("floordiv", remainder, shape[a])
    else:
      coords[axis] = index

    def output(value):
      if isinstance(value, tuple):
        return tuple(output(v) for v in value)
      strides, size = [None] * len(output_shape), I.literal(1)
      for a in reversed(range(len(output_shape))):
        strides[a], size = size, I.binary("mul", size, output_shape[a])
      view = I.View(
        self.unique("fold_output"), value.type.dtype, output_shape, tuple(strides), I.literal(0), owned=True
      )
      parent.statements.append(I.Allocate(view))
      return view

    allocation_start = len(parent.statements)
    outputs = output(accumulators) if output_shape else None
    prefix = self.block
    self.block = I.Block()

    def point(value):
      return (
        tuple(point(v) for v in value)
        if isinstance(value, tuple)
        else I.Expr(I.ScalarType(DT.bool_ if value.type.mask else value.type.dtype), "element_at", (value, *coords))
      )

    def store_outputs(view, value):
      if isinstance(view, tuple):
        for v, x in zip(view, value):
          store_outputs(v, x)
      else:
        c = coords if operation == "scan" else [coords[a] for a in outer_axes]
        offset = I.literal(0)
        for index_, stride in zip(c, view.strides):
          offset = I.binary("add", offset, I.binary("mul", index_, stride))
        self.block.statements.append(I.Store(I.View(view.storage, view.dtype, (), (), offset, owned=True), value))

    if operation == "scan" and exclusive:
      store_outputs(outputs, accumulators)
    if mask is not None:
      active = mask
      if isinstance(mask.type, I.TileType):
        axes = coords[-len(mask.type.shape):]
        own = tuple(I.binary("eq", extent, I.literal(1)) for extent in mask.type.shape)
        indices = tuple(self.select(singleton, I.literal(0), index) for singleton, index in zip(own, axes))
        active = I.Expr(I.ScalarType(DT.bool_), "element_at", (mask, *indices))
      masked_body = I.Block()
      enclosing = self.block
      enclosing.statements.append(I.If(active, masked_body, I.Block()))
      self.block = masked_body
    if isinstance(reducer, str):
      value = I.binary("add" if reducer == "add" else reducer, accumulators, point(values))
    else:
      start = len(self.block.statements)
      value = self.helper(reducer.body, node, arguments=(accumulators, point(values)))

      def pure(block):
        for s in block.statements:
          if not isinstance(s, (I.Assign, I.If, I.Assert)):
            self.error(node, "reducer helpers must be pure scalar combiners")
          for root in (getattr(s, "value", None), getattr(s, "condition", None)):
            if isinstance(root, I.Expr) and any(
              self.operations.get(e).effects not in {"none", "read"} for e in walk(root)
            ):
              self.error(node, "reducer helper has side effects")
          for child in children(s):
            pure(child)

      pure(I.Block(self.block.statements[start:]))

      if operation == "reduce" and reducer.associative and mask is None:
        native = self.native_combiner(value, accumulators, point(values), values, identity, axis, unroll)
        if native is not None:
          # Drop the ordered fallback's unused output sites. The recognized
          # fold stays logical until common loop fusion and SIMD legalization.
          del parent.statements[allocation_start:]
          self.block = parent
          if isinstance(native, tuple) and axis is None:
            from ..ir.iteration import FoldLoop

            assignments = []

            def bind(value):
              if isinstance(value, tuple):
                return tuple(bind(v) for v in value)
              name = self.unique("tuple_fold")
              assignments.append(I.Assign(name, value))
              return I.Expr(value.type, "local", data=name)

            bound = bind(native)
            parent.statements.append(FoldLoop(tuple(assignments), explicit_tuple=True))
            return self.keep_reduction_dims(bound, shape, axis) if keepdim else bound
          return self.keep_reduction_dims(native, shape, axis) if keepdim else native

    def update(target, source):
      if isinstance(target, tuple):
        if not isinstance(source, tuple) or len(target) != len(source):
          self.error(node, "reducer result tuple arity mismatch")

        def freeze(v):
          return tuple(freeze(x) for x in v) if isinstance(v, tuple) else self.freeze_tile(self.value(v, node))

        frozen = tuple(freeze(v) for v in source)
        for a, b in zip(target, frozen):
          update(a, b)
      else:
        source = self.value(source, node)
        if not isinstance(source.type, I.ScalarType):
          self.error(node, "reducer result must be scalar or tuple of scalars")
        self.block.statements.append(I.Assign(target.data, I.Expr(target.type, "cast", (source,)), False))

    update(accumulators, value)
    if mask is not None:
      self.block = enclosing
    if operation == "scan" and not exclusive:
      store_outputs(outputs, accumulators)
    body = self.block
    self.block = prefix
    loop_start = I.binary("sub", extent, I.literal(1)) if reverse else I.literal(0)
    loop_stop = I.literal(-1) if reverse else extent
    self.block.statements.append(
      I.For(
        name,
        loop_start,
        loop_stop,
        I.literal(-1 if reverse else 1),
        body,
        unroll,
        operation,
        isinstance(reducer, CapturedReducer) and reducer.associative,
        tuple(
          ReductionSpec(
            reducer if isinstance(reducer, str) else "custom",
            DT.bool_ if leaf.type.mask else leaf.type.dtype,
            ordering="sequential",
            associative=isinstance(reducer, str) or reducer.associative,
          )
          for leaf in leaves
        ),
      )
    )
    if operation == "reduce" and output_shape:
      store_outputs(outputs, accumulators)
    result_block = self.block
    for target, stop in reversed(outer_loops):
      result_block = I.Block([I.For(target, I.literal(0), stop, I.literal(1), result_block, 1)])
    self.block = parent
    parent.statements.extend(result_block.statements)

    def result(v):
      return (
        tuple(result(x) for x in v) if isinstance(v, tuple) else I.Expr(I.TileType(v.dtype, v.shape), "load", data=v)
      )

    reduced = result(outputs) if outputs is not None else accumulators
    return self.keep_reduction_dims(reduced, shape, axis) if keepdim else reduced

  def native_combiner(self, result, left, right, inputs, identity, axis, unroll):
    """Recognize pure independent builtin folds without trusting op names alone.

    An associative promise authorizes the established builtin SIMD order.
    Coupled tuple state, non-neutral initial values, assertions and branches
    retain their ordered implementation instead of silently changing meaning.
    """
    statements = self.block.statements
    if any(not isinstance(s, I.Assign) or not s.declare for s in statements):
      return None
    definitions = {s.target: s.value for s in statements}

    def expand(e, seen=frozenset()):
      if e.op in {"local", "frozen"} and e.data in definitions and e.data not in seen:
        return expand(definitions[e.data], seen | {e.data})
      if e.op == "cast" and e.type.dtype == e.args[0].type.dtype:
        return expand(e.args[0], seen)
      from dataclasses import replace

      return replace(e, args=tuple(expand(a, seen) for a in e.args))

    def recognize(value, a, b, source, initial):
      if isinstance(a, tuple):
        if not isinstance(value, tuple) or len(value) != len(a):
          return None
        outputs = tuple(recognize(v, x, y, z, init) for v, x, y, z, init in zip(value, a, b, source, initial))
        return None if any(v is None for v in outputs) else outputs
      value = expand(value)
      native = next(
        (
          name
          for name in self.operations.names(Trait.SCALAR_REDUCTION)
          if self.operations.get(name).reduction == value.op
        ),
        None,
      )
      if source.type.mask or source.type.dtype == DT.bool_:
        return None
      if (
        native is None
        or len(value.args) != 2
        or not (
          I.same_expr(value.args[0], a)
          and I.same_expr(value.args[1], b)
          or I.same_expr(value.args[1], a)
          and I.same_expr(value.args[0], b)
        )
      ):
        return None
      neutral = 0 if value.op == "add" else float("inf") if value.op == "min" else float("-inf")
      if not source.type.dtype.is_floating and value.op != "add":
        return None
      if I.constant(symbol(initial)) != neutral:
        return None
      shape = source.type.shape
      output = shape[:axis] + shape[axis + 1 :] if axis is not None else ()
      if output:
        return I.Expr(I.TileType(source.type.dtype, output), "axis_reduce", (source,), (axis, value.op, unroll))
      return I.Expr(I.ScalarType(source.type.dtype), native, (source,), unroll)

    return recognize(result, left, right, inputs, identity)
