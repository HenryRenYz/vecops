# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Python AST partial evaluation into structured kernel IR."""

from __future__ import annotations

import ast
from contextlib import contextmanager
from dataclasses import replace
from types import ModuleType

from ... import _dtype as DT
from ... import fp
from ...dsl import DSLFunction, ExecutionLayout, Intrinsic, Vector
from ...expr import Dynamic
from ...types import TensorType
from .. import ir as I
from ..analysis.view_footprints import permute_view, reindex_bounded_view
from ..ir.attention import AttentionBlocks, AttentionSchedule
from ..ir.promotion import cast_operands, floating_dtype
from ..operations import Trait, use_catalog
from ..operations import current as operation_snapshot
from .allocation import AllocationFrontend
from .capture import DSL_MODULES, Body, SelfCall, capture, symbol
from .collectives import CollectiveFrontend
from .conversion import access_hints, apply_conversion, cast_value, numeric_conversion, widening_dot
from .diagnostics import DSLError
from .hardware import HardwareFrontend
from .helpers import HelperFrontend
from .indexing import IndexingFrontend
from .loops import LoopsFrontend
from .pipeline import PipelineFrontend
from .pointwise import lower_pointwise
from .primitives import PrimitivesFrontend
from .printing import PrintFrontend
from .reducers import ReducersFrontend
from .register_intrinsics import RegisterIntrinsicsFrontend
from .shapes import ShapesFrontend
from .state import StateFrontend


class Frontend(
  HelperFrontend,
  IndexingFrontend,
  StateFrontend,
  PrimitivesFrontend,
  RegisterIntrinsicsFrontend,
  LoopsFrontend,
  ReducersFrontend,
  CollectiveFrontend,
  PipelineFrontend,
  HardwareFrontend,
  ShapesFrontend,
  AllocationFrontend,
  PrintFrontend,
):
  def __init__(self, ir, *, catalog=None, attention_schedule=None, streaming_bytes=None):
    self.operations = catalog or operation_snapshot()
    self.attention_schedule = attention_schedule or AttentionSchedule()
    self.streaming_bytes = streaming_bytes
    self.body = ir.body
    self.name = ir.name
    self.parameters = {}
    self.bindings = {}
    self.env = dict(self.body.environment)
    self.block = I.Block()
    self.counter = 0
    self.loop_depth = 0
    self.helper_depth = 0
    self.helper_scopes = []
    self.control_depth = 0
    self.expression_scopes = []
    self.static_loop_body = None
    self.mutable_names = set()
    self.promoted = {}
    self.diagnostics = []
    self.hardware_regions = []
    self.exp_preserve_subnormals = False
    self.positive_scalars = set()
    self.loop_abi_facts = None
    self.helper_exits = []
    self.teams = []
    self.grid_owners = []
    self.origins = {}
    for name, parameter in ir.signature.parameters.items():
      annotation = ir.annotations[name]
      self.parameters[name] = annotation
      if isinstance(annotation, TensorType):
        if annotation.dtype is None:
          raise DSLError("DSL tensor annotations require an explicit dtype")
        if annotation.optional or parameter.default is None:
          raise DSLError("optional DSL tensors are not implemented; select a template in the outer factory")
        shape = tuple(symbol(v) for v in annotation.shape)
        strides = tuple(symbol(v) for v in annotation.concrete_strides)
        self.env[name] = I.View(
          name,
          annotation.dtype,
          shape,
          strides,
          I.literal(0),
          annotation.access != "input",
          region=I.ViewRegion(
            shape,
            strides,
            tuple(I.literal(0) for _ in shape),
            shape,
            (1,) * len(shape),
            tuple(range(len(shape))),
            (False,) * len(shape),
            root_offset=I.literal(0),
            abi_root=True,
          ),
        )
        for axis, value in enumerate(annotation.shape):
          if isinstance(value, Dynamic):
            self.bindings.setdefault(value.name, I.Expr(I.ScalarType(DT.int64), "raw", data=f"{name}.size({axis})"))
        for axis, value in enumerate(annotation.concrete_strides):
          if isinstance(value, Dynamic):
            self.bindings.setdefault(value.name, I.Expr(I.ScalarType(DT.int64), "raw", data=f"{name}.stride({axis})"))
      else:
        self.env[name] = I.Expr(I.ScalarType(annotation), "raw", data=name)

  def unique(self, name="v"):
    self.counter += 1
    return f"dsl_f_{name}_{self.counter}"

  def error(self, node, message):
    raise DSLError(f"{self.body.filename}:{self.body.first_line + getattr(node, 'lineno', 1) - 1}: {message}")

  def compile(self):
    with use_catalog(self.operations):
      self.statements(self.body.tree.body)
    from ..._debug.session import current_session

    session = current_session.get()
    if session is not None:
      session.origins.update({f"node{index}": location for index, location in enumerate(self.origins.values())})
    return I.KernelIR(
      self.block, self.parameters, self.bindings, self.diagnostics, origins=self.origins, name=self.name
    )

  def value(self, obj, node):
    obj = symbol(obj)
    if not isinstance(obj, I.Expr):
      self.error(node, "expected a scalar or tile computation value")
    return obj

  def shape(self, obj, node):
    return tuple(self.value(v, node) for v in (obj if isinstance(obj, tuple) else (obj,)))

  def expression(self, node, *, scalar_condition=False):
    # Every scalar expression has the same IR representation, whether it came
    # from an AST literal, a captured Python value, tuple indexing, or a helper
    # default. Keep immutable host captures intact for their capture identity;
    # normalize them at the single expression-consumption boundary instead.
    value = symbol(self._expression(node, scalar_condition=scalar_condition))
    if isinstance(value, I.Node):
      self.origins.setdefault(id(value), (self.body.filename, self.body.first_line + node.lineno - 1, node.col_offset))
    return value

  @contextmanager
  def expression_prelude(self, *, conditional):
    """Capture statements in the scope which evaluates the expression."""
    parent = self.block
    self.block = I.Block()
    self.expression_scopes.append((parent, self.promoted.copy()))
    self.control_depth += conditional
    try:
      yield self.block
    finally:
      self.control_depth -= conditional
      self.expression_scopes.pop()
      self.block = parent

  @staticmethod
  def scalar_predicate(value):
    if value.type.dtype == DT.bool_:
      return value
    if value.op == "literal":
      return I.literal(bool(value.data))
    return I.Expr(I.ScalarType(DT.bool_), "cast", (value,))

  def logical_rhs(self, operation, left, evaluate, *, scalar_condition):
    conjunction = operation == "and"
    left_scalar = isinstance(left.type, I.ScalarType)
    if left_scalar:
      left = self.scalar_predicate(left)
    known = I.boolean_literal(left)
    if scalar_condition and known is not None and known != conjunction:
      return left
    before_positive = self.positive_scalars.copy() if left_scalar else None
    with self.expression_prelude(conditional=left_scalar and known is not conjunction) as rhs:
      right = evaluate()
    if isinstance(right.type, I.ScalarType):
      right = self.scalar_predicate(right)
    if not rhs.statements or not left_scalar or isinstance(right.type, I.TileType) or known is conjunction:
      self.block.statements.extend(rhs.statements)
      return I.binary(operation, left, right)
    if known is not None:
      self.positive_scalars = before_positive
      return left
    self.positive_scalars.intersection_update(before_positive)
    slot = self.unique(operation)
    self.block.statements.append(I.Assign(slot, left))
    result = I.Expr(I.ScalarType(DT.bool_), "local", data=slot)
    rhs.statements.append(I.Assign(slot, right, False))
    condition = result if conjunction else I.Expr(result.type, "not", (result,))
    self.block.statements.append(I.If(condition, rhs, I.Block()))
    return result

  def boolean_expression(self, node, *, scalar_condition):
    operation = "and" if isinstance(node.op, ast.And) else "or"
    result = self.value(self.expression(node.values[0], scalar_condition=scalar_condition), node.values[0])
    for operand in node.values[1:]:
      result = self.logical_rhs(
        operation, result, lambda operand=operand: self.value(self.expression(operand, scalar_condition=scalar_condition), operand),
        scalar_condition=scalar_condition,
      )
    return result

  def comparison(self, left, right, operation, node):
    if isinstance(operation, (ast.Is, ast.IsNot)):
      if right is not None and left is not None:
        self.error(node, "identity comparisons are only supported for None")
      return I.literal((left is right) == isinstance(operation, ast.Is))
    if (isinstance(left, DT.DType) or isinstance(right, DT.DType)) and not (
      isinstance(left, DT.DType) and isinstance(right, DT.DType)
    ):
      self.error(node, "dtype comparisons require two dtype objects")
    if isinstance(left, (str, DT.DType, DT.DTypeKind)) and type(right) is type(left):
      if not isinstance(operation, (ast.Eq, ast.NotEq)):
        self.error(node, "compile-time strings and dtypes only support equality")
      return I.literal((left == right) == isinstance(operation, ast.Eq))
    name = {ast.Lt: "lt", ast.LtE: "le", ast.Gt: "gt", ast.GtE: "ge", ast.Eq: "eq", ast.NotEq: "ne"}.get(type(operation))
    if name is None:
      self.error(node, "unsupported comparison")
    return I.binary(name, self.value(left, node), self.value(right, node))

  def chained_comparison(self, node, left, index, *, scalar_condition):
    first_statement = len(self.block.statements)
    right = self.expression(node.comparators[index])
    if (
      len(self.block.statements) > first_statement and isinstance(left, I.Expr)
      and isinstance(left.type, I.ScalarType) and left.op not in {"literal", "frozen"}
    ):
      left = self.capture_comparator(left, first_statement)
    last = index == len(node.ops) - 1
    if not last and isinstance(right, I.Expr) and isinstance(right.type, I.ScalarType):
      from ..ir.traversal import walk_unique

      if any(self.operations.get(value).effects != "none" for value in walk_unique(right)):
        # A shared comparator denotes one evaluated scalar, including loads
        # or floating-environment-sensitive CPOs.
        right = self.capture_comparator(right, len(self.block.statements))
    result = self.comparison(left, right, node.ops[index], node)
    if last:
      return result
    return self.logical_rhs(
      "and", result, lambda: self.chained_comparison(node, right, index + 1, scalar_condition=scalar_condition),
      scalar_condition=scalar_condition,
    )

  def capture_comparator(self, value, index):
    name = self.unique("comparison")
    self.block.statements.insert(index, I.Assign(name, value))
    return I.Expr(I.ScalarType(value.type.dtype), "frozen", data=name)

  def _expression(self, node, *, scalar_condition=False):
    if isinstance(node, ast.JoinedStr):
      return self.joined_string(node)
    if isinstance(node, ast.Constant):
      return symbol(node.value)
    if isinstance(node, ast.Name):
      if node.id in self.env:
        return self.env[node.id]
      if node.id in {"float", "int", "bool"}:
        return {"float": float, "int": int, "bool": bool}[node.id]
      if node.id == "print":
        return Intrinsic("print")
      self.error(node, f"unbound kernel name {node.id!r}")
    if isinstance(node, (ast.Tuple, ast.List)):
      if isinstance(node, ast.List):
        self.error(node, "use immutable tuples in kernel code")
      values = []
      for item in node.elts:
        if isinstance(item, ast.Starred):
          expanded = self.expression(item.value)
          if not isinstance(expanded, tuple):
            self.error(item, "tuple expansion requires an immutable tuple")
          values.extend(expanded)
        else:
          values.append(self.expression(item))
      return tuple(values)
    if isinstance(node, ast.Attribute):
      path = ast.unparse(node)
      if path in self.env:
        return self.env[path]
      obj = self.expression(node.value)
      from .helpers import ValueFunction

      if isinstance(obj, (ValueFunction, Body)) and node.attr == "row_destination":
        return obj.row_destination if isinstance(obj, ValueFunction) else None
      if isinstance(obj, (ValueFunction, Body)) and node.attr == "streaming_rows":
        return obj.streaming_rows if isinstance(obj, ValueFunction) else ()
      if isinstance(obj, (ValueFunction, Body)) and node.attr in {"streaming_pointwise", "streaming_destination"}:
        return getattr(obj, node.attr) if isinstance(obj, ValueFunction) else False
      if node.attr == "T" and isinstance(obj, I.Expr) and isinstance(obj.type, I.TileType):
        return self.primitive("transpose", [obj], {}, node)
      if isinstance(obj, ModuleType):
        value = getattr(obj, node.attr, None)
        if obj is fp and node.attr in fp.__all__:
          return value
        if isinstance(value, ModuleType) and value.__name__ in DSL_MODULES:
          return value
        if isinstance(value, DSLFunction):
          return capture(value.function, inline=value.inline)
        from ...._dtype import is_native_dtype
        from ..._debug.options import PrintTarget

        if is_native_dtype(value):
          return DT.DType(value)
        if isinstance(value, (Intrinsic, PrintTarget, DT.DType, type)):
          return value
        self.error(node, f"unsupported DSL attribute {node.attr!r}")
      if obj is DT.DTypeKind and node.attr in DT.DTypeKind.__members__:
        return DT.DTypeKind[node.attr]
      if isinstance(obj, DT.DType) and node.attr in DT.DType.__dataclass_fields__ and node.attr != "abi":
        return getattr(obj, node.attr)
      if isinstance(obj, (AttentionBlocks, AttentionSchedule)) and node.attr in type(obj).__dataclass_fields__:
        return getattr(obj, node.attr)
      if node.attr in {"shape", "strides"} and isinstance(obj, I.View):
        return getattr(obj, node.attr)
      if node.attr == "shape" and isinstance(obj, I.Expr):
        return obj.type.shape if isinstance(obj.type, I.TileType) else ()
      if node.attr == "dtype" and isinstance(obj, (Vector, I.View, I.Expr, I.SMEVector, I.SMEMask)):
        return obj.type.dtype if isinstance(obj, I.Expr) else obj.dtype
      if node.attr == "T" and isinstance(obj, I.View):
        return permute_view(obj, tuple(reversed(range(len(obj.shape)))))
      self.error(node, f"unsupported attribute {node.attr!r}")
    if isinstance(node, ast.BinOp):
      operators = {
        ast.Add: "add",
        ast.Sub: "sub",
        ast.Mult: "mul",
        ast.Div: "div",
        ast.FloorDiv: "floordiv",
        ast.Mod: "mod",
        ast.BitAnd: "and",
        ast.BitOr: "or",
        ast.BitXor: "xor",
        ast.LShift: "shl",
        ast.RShift: "shr",
      }
      if isinstance(node.op, ast.Pow):
        exponent = self.expression(node.right)
        if isinstance(exponent, I.Expr) and I.constant(exponent) == 2:
          value = self.value(self.expression(node.left), node)
          return I.binary("mul", value, value)
        self.error(node, "only squared expressions are supported by **; use explicit DSL math")
      if type(node.op) not in operators:
        self.error(node, "unsupported binary operation")
      raw_left, raw_right = self.expression(node.left), self.expression(node.right)
      if isinstance(node.op, ast.Mult):
        if isinstance(raw_left, (str, tuple)) and isinstance(I.constant(raw_right), int):
          return raw_left * I.constant(raw_right)
        if isinstance(raw_right, (str, tuple)) and isinstance(I.constant(raw_left), int):
          return raw_right * I.constant(raw_left)
      if isinstance(node.op, ast.Add) and isinstance(raw_left, (str, tuple)) and type(raw_right) is type(raw_left):
        return raw_left + raw_right
      left, right = self.value(raw_left, node), self.value(raw_right, node)
      op = operators[type(node.op)]
      if isinstance(node.op, (ast.BitAnd, ast.BitOr, ast.BitXor)):
        predicate = lambda v: v.type.dtype == DT.bool_ or isinstance(v.type, I.TileType) and v.type.mask
        if predicate(left) and predicate(right):
          op = {ast.BitAnd: "and", ast.BitOr: "or", ast.BitXor: "mask_xor"}[type(node.op)]
        else:
          op = {ast.BitAnd: "bit_and", ast.BitOr: "bit_or", ast.BitXor: "bit_xor"}[type(node.op)]
      return I.binary(op, left, right)
    if isinstance(node, ast.UnaryOp):
      operand_condition = scalar_condition and isinstance(node.op, ast.Not)
      value = self.value(self.expression(node.operand, scalar_condition=operand_condition), node)
      op = {ast.USub: "neg", ast.UAdd: "identity", ast.Not: "not", ast.Invert: "not"}.get(type(node.op))
      if op is None:
        self.error(node, "unsupported unary operation")
      if value.op == "literal":
        result = (
          ~value.data
          if isinstance(node.op, ast.Invert) and value.type.dtype != DT.bool_
          else -value.data
          if op == "neg"
          else not value.data
          if op == "not"
          else value.data
        )
        dtype = (
          None
          if value.type.weak
          else DT.bool_
          if op == "not" and not isinstance(node.op, ast.Invert)
          else value.type.dtype
        )
        return I.literal(result, dtype=dtype)
      predicate = value.type.dtype == DT.bool_ or isinstance(value.type, I.TileType) and value.type.mask
      if isinstance(node.op, ast.Invert) and not predicate:
        op = "bit_not"
      if isinstance(node.op, ast.Not) and isinstance(value.type, I.TileType) and not predicate:
        self.error(node, "not requires a scalar or tile predicate; compare tile values explicitly")
      typ = I.ScalarType(DT.bool_) if op == "not" and isinstance(value.type, I.ScalarType) else value.type
      return I.Expr(typ, op, (value,))
    if isinstance(node, ast.Compare):
      return self.chained_comparison(node, self.expression(node.left), 0, scalar_condition=scalar_condition)
    if isinstance(node, ast.BoolOp):
      return self.boolean_expression(node, scalar_condition=scalar_condition)
    if isinstance(node, ast.IfExp):
      condition = self.value(self.expression(node.test), node)
      if condition.op == "literal":
        return self.expression(node.body if condition.data else node.orelse)
      before_positive = self.positive_scalars.copy()
      with self.expression_prelude(conditional=True) as body:
        a = self.value(self.expression(node.body), node)
      after_body = self.positive_scalars
      self.positive_scalars = before_positive & after_body
      with self.expression_prelude(conditional=True) as otherwise:
        b = self.value(self.expression(node.orelse), node)
      self.positive_scalars.intersection_update(after_body)
      selected = self.select(condition, a, b)
      if isinstance(selected.type, I.ScalarType) and (body.statements or otherwise.statements):
        condition, first, second = selected.args
        first, second = (
          value if value.type.dtype == selected.type.dtype else I.Expr(selected.type, "cast", (value,))
          for value in (first, second)
        )
        result = self.join_branch_values(first, second, body, otherwise, self.env, node)
        self.block.statements.append(I.If(condition, body, otherwise))
        return result
      self.block.statements.extend(body.statements)
      self.block.statements.extend(otherwise.statements)
      return selected
    if isinstance(node, ast.Subscript):
      return self.index(node)
    if isinstance(node, ast.Call):
      return self.call(node)
    self.error(node, f"unsupported expression {type(node).__name__}")

  def call(self, node):
    if isinstance(node.func, ast.Name) and node.func.id in {
      "range",
      "float",
      "int",
      "bool",
      "len",
      "min",
      "max",
      "abs",
    }:
      operation = node.func.id
    else:
      function = self.expression(node.func)
      if isinstance(function, SelfCall):
        scope = next(
          (
            (body, depth)
            for body, depth in reversed(self.helper_scopes)
            if any(v is function for v in body.environment.values())
          ),
          None,
        )
        if scope is None or self.control_depth > scope[1]:
          self.error(node, "recursive T.func calls require compile-time control and specialization")
        return self.helper(scope[0], node)
      if isinstance(function, Body):
        return self.helper(function, node)
      from .helpers import ValueFunction

      if isinstance(function, ValueFunction):
        if node.keywords:
          self.error(node, "staged value helpers require positional arguments")
        return function.bind(tuple(self.value(self.expression(a), node) for a in node.args))
      if function is DT.DType:
        if len(node.args) != 1 or node.keywords:
          self.error(node, "DType expects one compile-time dtype argument")
        try:
          return DT.DType(self.expression(node.args[0]))
        except TypeError as error:
          self.error(node, str(error))
      if function in (Vector, ExecutionLayout, fp.Interval, fp.Dyadic, fp.OrNaN):

        def descriptor_value(value):
          if isinstance(value, I.Expr) and value.op == "literal":
            return value.data
          if isinstance(value, tuple):
            return tuple(descriptor_value(v) for v in value)
          return value

        args = [self.expression(a) for a in node.args]
        kwargs = {k.arg: self.expression(k.value) for k in node.keywords}
        args = [descriptor_value(v) for v in args]
        kwargs = {k: descriptor_value(v) for k, v in kwargs.items()}
        try:
          return function(*args, **kwargs)
        except (TypeError, ValueError) as error:
          self.error(node, str(error))
      if not isinstance(function, Intrinsic):
        self.error(node, "arbitrary Python calls are not allowed; use T.func or a DSL intrinsic")
      operation = function.name
    if operation == "static_assert":
      if len(node.args) not in {1, 2} or node.keywords:
        self.error(node, "T.static_assert expects a condition and an optional message")
      with self.expression_prelude(conditional=True) as prelude:
        value = self.expression(node.args[0], scalar_condition=True)
        message = self.expression(node.args[1]) if len(node.args) == 2 else ""
      if not isinstance(message, str):
        self.error(node, "T.static_assert message must be a compile-time string")
      if not isinstance(value, I.Expr) or not isinstance(value.type, I.ScalarType) or value.type.dtype != DT.bool_:
        self.error(node, "T.static_assert condition must be a scalar boolean")
      if I.boolean_literal(value) is not True or prelude.statements:
        detail = f": {message}" if message else ""
        self.error(node, f"static_assert condition is not proven true{detail}")
      return None
    args = [self.expression(a) for a in node.args]
    kwargs = {k.arg: self.expression(k.value) for k in node.keywords}
    if any(k.arg is None for k in node.keywords):
      self.error(node, "runtime keyword unpacking is not supported")
    if operation in {"print", "static_print"}:
      return self.print_call(operation, args, kwargs, node)
    if operation == "assume":
      from .pointwise import assume_value

      return assume_value(self, args, kwargs, node)
    if operation == "map_rows":
      return self.map_rows(args, kwargs, node)
    if operation == "static_log2":
      if len(args) != 1 or kwargs:
        self.error(node, "static_log2 expects one compile-time argument")
      value = I.constant(self.value(args[0], node))
      if type(value) is not int or value <= 0 or value & (value - 1):
        self.error(node, "static_log2 requires a positive compile-time power of two")
      return I.literal(value.bit_length() - 1)
    if operation == "exp_options":
      if args or set(kwargs) != {"preserve_subnormals"}:
        self.error(node, "exp_options expects preserve_subnormals as a keyword")
      preserve = I.constant(self.value(kwargs["preserve_subnormals"], node))
      if type(preserve) is not bool:
        self.error(node, "exp_options requires a compile-time boolean")
      return ("exp-options", preserve)
    allowed = {
      "load": {"dtype", "vector", "mask", "other", "overflow", "alignment", "temporality"},
      "store": {"mask", "implementation", "overflow", "preserve_subnormals", "alignment", "packing", "temporality"},
      "copy": {"mask", "implementation", "overflow", "preserve_subnormals", "alignment", "packing", "temporality"},
      "alloc": {"dtype"},
      "zeros": {"dtype", "active"},
      "full": {"dtype", "active"},
      "as_vector": set(),
      "as_mask": set(),
      "cast": {"dtype", "overflow", "fits_destination", "preserve_subnormals", "lane", "order",
               "mask", "first", "other", "zero"},
      "transpose": {"axes"},
      "serial": {"unroll"},
      "dot": {"acc", "acc_dtype", "implementation"},
      "matmul": {"acc", "acc_dtype", "implementation", "packing", "BM", "BN", "BK"},
      "pack": {"side", "format", "dtype"},
      "pack_into": {"side", "format", "dtype"},
      "packed_size": {"side", "format", "dtype"},
      "packed_view": {"side", "format", "streaming_bytes"},
      "packed_panel_width": {"format"},
    }.get(operation, set(self.operations.get(operation).keywords))
    if set(kwargs) - allowed:
      self.error(node, f"unsupported {operation} keyword(s): {', '.join(sorted(set(kwargs) - allowed))}")
    if self.operations.get(operation).family == "register_intrinsic":
      return self.register_intrinsic(operation, args, kwargs, node)
    if operation in {"sme.region", "amx.region"}:
      configuration = ()
      if operation == "amx.region":
        if len(args) != 1 or not isinstance(args[0], tuple) or not 1 <= len(args[0]) <= 8:
          self.error(node, "amx.region expects 1..8 (rows, column_bytes) descriptors")
        if any(not isinstance(pair, tuple) or len(pair) != 2 for pair in args[0]):
          self.error(node, "AMX configuration entries must be (rows, column_bytes) tuples")
        configuration = tuple(tuple(I.constant(self.value(v, node)) for v in pair) for pair in args[0])
        if any(
          len(pair) != 2
          or any(isinstance(v, bool) or not isinstance(v, int) for v in pair)
          or not 1 <= pair[0] <= 16
          or not 1 <= pair[1] <= 64
          for pair in configuration
        ):
          self.error(node, "AMX descriptors require rows in 1..16 and column_bytes in 1..64")
      elif args:
        self.error(node, "sme.region takes no arguments")
      return ("hardware-region", operation[:3], configuration)
    if operation == "sme.streaming_lanes":
      if len(args) != 1:
        self.error(node, "sme.streaming_lanes expects one dtype")
      dtype = DT.DType(args[0])
      if self.streaming_bytes is not None:
        return I.literal(self.streaming_bytes // dtype.itemsize)
      return I.Expr(I.ScalarType(DT.int64), "streaming_lanes", data=dtype)
    if operation.startswith(("sme.", "amx.")):
      kind = operation[:3]
      if not self.hardware_regions or self.hardware_regions[-1][0] != kind:
        self.error(node, f"{operation} requires a matching lexical hardware region")
      if kind == "sme":
        result = self.sme_operation(operation, args, kwargs, node)
        if result is not NotImplemented:
          return result
      if operation == "amx.tdp":
        if len(args) != 3 or any(
          not isinstance(v, I.AMXTile) or v.region != id(self.hardware_regions[-1]) for v in args
        ):
          self.error(node, "amx.tdp expects accumulator, A, B tile handles from this region")
        acc, a, b = args
        integer = a.dtype in {DT.int8, DT.uint8} and b.dtype in {DT.int8, DT.uint8}
        floating = a.dtype == b.dtype and a.dtype in {DT.float16, DT.bfloat16}
        if not (integer and acc.dtype == DT.int32 or floating and acc.dtype == DT.float32):
          self.error(node, "unsupported AMX tdp operand/accumulator dtype combination")
        if len({v.index for v in args}) != 3:
          self.error(node, "AMX tdp requires three distinct tile registers")
        cfg = self.hardware_regions[-1][1]
        m, nbytes = cfg[acc.index]
        am, kbytes = cfg[a.index]
        bk, bnbytes = cfg[b.index]
        if am != m or bnbytes != nbytes or kbytes != bk * 4 or nbytes % 4:
          self.error(node, "AMX tdp configuration dimensions are incompatible")
        self.block.statements.append(I.ArchitectureCall(operation, operands=args))
        return acc
      if operation == "sme.zero_za":
        if args:
          self.error(node, "zero_za takes no arguments")
        self.block.statements.append(I.ArchitectureCall(operation))
      else:
        if operation not in {"amx.zero", "amx.load", "amx.stream_load", "amx.store"}:
          self.error(node, "unsupported architecture instruction")
        count = 1 if operation == "amx.zero" else 2
        if len(args) != count:
          self.error(node, f"{operation} expects {count} arguments")
        tile = args[0].index if isinstance(args[0], I.AMXTile) else I.constant(self.value(args[0], node))
        if isinstance(tile, bool) or not isinstance(tile, int) or not 0 <= tile < len(self.hardware_regions[-1][1]):
          self.error(node, "AMX tile index must be a configured compile-time constant")
        view = args[1] if count == 2 else None
        if view is not None and (not isinstance(view, I.View) or len(view.shape) != 2):
          self.error(node, "AMX memory instructions require a rank-two view")
        if operation == "amx.store" and not view.writable:
          self.error(node, "AMX store destination is input-only")
        self.block.statements.append(I.ArchitectureCall(operation, tile, view))
        if operation in {"amx.zero", "amx.load", "amx.stream_load"}:
          dtype = DT.DType(kwargs.get("dtype", DT.float32)) if view is None else view.dtype
          return I.AMXTile(tile, dtype, id(self.hardware_regions[-1]))
      return None
    if operation == "worker_capacity":
      if args or kwargs:
        self.error(node, "worker_capacity takes no arguments")
      return I.Expr(I.ScalarType(DT.int64), "worker_capacity")
    shaped = self.shape_operation(operation, args, kwargs, node)
    if shaped is not NotImplemented:
      return shaped
    primitive = self.primitive(operation, args, kwargs, node)
    if primitive is not NotImplemented:
      return primitive
    collective = self.collective(operation, args, kwargs, node)
    if collective is not NotImplemented:
      return collective
    pipeline = self.pipeline_operation(operation, args, kwargs, node)
    if pipeline is not NotImplemented:
      return pipeline
    if operation in {"reduce", "scan"}:
      return self.fold(operation, args, kwargs, node)
    if operation in {"parallel", "simd"}:
      return (operation, args, kwargs)
    if operation in {"range", "serial", "grid", "unroll"}:
      if operation == "grid":
        if set(kwargs) - {"schedule", "chunk", "workers"}:
          self.error(node, "unknown grid option")
        schedule = kwargs.get("schedule", "static")
        chunk = I.constant(self.value(kwargs.get("chunk", I.literal(1)), node))
        if schedule not in {"static", "dynamic"}:
          self.error(node, "grid schedule must be static or dynamic")
        if type(chunk) is not int or not 1 <= chunk <= 1048576:
          self.error(node, "grid chunk must be a positive compile-time integer <= 1048576")
        workers = self.value(kwargs.get("workers", I.literal(0)), node)
        if not isinstance(workers.type, I.ScalarType) or not workers.type.dtype.is_integer:
          self.error(node, "grid workers must be a nonnegative integer")
        cap = I.constant(workers)
        if cap is not None and not 0 <= cap <= (1 << 32) - 1:
          self.error(node, "grid workers must fit in an unsigned 32-bit worker count")
        return (operation, args, (schedule, chunk, workers))
      if operation == "serial":
        return (operation, args, (self.unroll_count(kwargs.get("unroll", I.literal(2)), node), "unroll" in kwargs))
      return (operation, args)
    if operation == "len":
      return args[0].shape[0] if isinstance(args[0], I.View) else I.literal(len(args[0]))
    if operation == "as_value":
      if len(args) != 1:
        self.error(node, "as_value expects one operand")
      value = self.matrix_operand(args[0], node, allow_scalar=True)
      if isinstance(args[0], I.View):
        value = self.freeze_tile(value)
        if isinstance(value.type, I.TileType):
          self.block.statements.append(I.BindTile(value))
      return value
    if operation == "as_predicate":
      if len(args) != 1:
        self.error(node, "as_predicate expects one boolean or numeric operand")
      return self.as_predicate(self.matrix_operand(args[0], node, allow_scalar=True))
    if operation == "canonical_nan":
      if len(args) != 1:
        self.error(node, "canonical_nan expects one floating-point dtype")
      dtype = DT.DType(args[0])
      if not dtype.is_floating:
        self.error(node, "canonical_nan expects one floating-point dtype")
      return I.literal(float("nan"), dtype)
    if operation in {"dot", "matmul"}:
      if len(args) != 2 or any(isinstance(argument, tuple) for argument in args):
        self.error(node, f"T.{operation} expects two matrix operands followed by keyword options")
      a, b = (self.matrix_operand(v, node) for v in args)
      if a.op == "packed_load" and a.data.side != "A" or b.op == "packed_load" and b.data.side != "B":
        self.error(node, "packed operand side does not match its dot slot")
      acc = kwargs.get("acc")
      dtype = kwargs.get("acc_dtype")
      if dtype is None:
        dtype = (
          DT.int32
          if a.type.dtype in {DT.int8, DT.uint8} and b.type.dtype in {DT.int8, DT.uint8}
          else DT.int64
          if a.type.dtype in {DT.int16, DT.uint16} and b.type.dtype in {DT.int16, DT.uint16}
          else DT.float64
          if DT.float64 in (a.type.dtype, b.type.dtype)
          else DT.float32
        )
      dtype = DT.DType(dtype)
      if dtype not in {DT.float32, DT.float64, DT.int32, DT.int64}:
        self.error(node, "dot accumulator must be float32, float64, int32 or int64")
      self.block.statements.append(
        I.Assert(I.binary("eq", a.type.shape[1], b.type.shape[0]), "incompatible dot matrix extents")
      )
      options = {}
      for key in ("BM", "BN", "BK"):
        value = kwargs.get(key)
        count = I.constant(value) if value is not None else None
        if value is not None and (isinstance(count, bool) or not isinstance(count, int) or count <= 0):
          self.error(node, f"{key} must be None or a positive constant")
        options[{"BM": "block_m", "BN": "block_n", "BK": "block_k"}[key]] = count
      implementation = kwargs.get("implementation", "auto")
      packing = kwargs.get("packing", "auto")
      if implementation not in {"auto", "vector", "amx", "sme"} or packing not in {"auto", "none", "A", "B", "AB"}:
        self.error(node, "invalid matmul implementation or packing policy")
      shape = a.type.shape[0], b.type.shape[1]
      operands = (a, b) + ((self.matrix_operand(acc, node, allow_scalar=True),) if acc is not None else ())
      return self.freeze_tile(
        I.Expr(
          I.TileType(dtype, shape),
          "dot",
          operands,
          I.DotOptions(tiled=operation == "matmul", packing=packing, implementation=implementation, **options),
        )
      )
    if operation in {"pack", "pack_into", "packed_size", "packed_view", "packed_panel_width"}:
      side, format_ = kwargs.get("side", "A"), kwargs.get("format", "auto")
      streaming_bytes = None
      if side not in {"A", "B"} or format_ not in {"auto", "amx", "sme", "dense"}:
        self.error(node, "packing requires side A/B and format auto/amx/sme/dense")
      if operation == "packed_panel_width":
        if len(args) != 1:
          self.error(node, "packed_panel_width expects the storage dtype and optional format keyword")
        return I.Expr(I.ScalarType(DT.int64), "packing_panel_width", data=(DT.DType(args[0]), format_))
      if operation == "packed_size":
        if len(args) != 1 or "dtype" not in kwargs:
          self.error(node, "packed_size expects a logical shape and dtype")
        shape = self.shape(args[0], node)
        if len(shape) != 2:
          self.error(node, "packed_size logical shape must have rank two")
        physical_order = shape if side == "A" else shape[::-1]
        return I.Expr(
          I.ScalarType(DT.int64), "packing_size", physical_order, (DT.DType(kwargs["dtype"]), format_),
        )
      if operation == "packed_view":
        if len(args) != 2 or not isinstance(args[0], I.View):
          self.error(node, "packed_view expects (physical_buffer, logical_shape)")
        shape = self.shape(args[1], node)
        if len(shape) != 2:
          self.error(node, "packed_view logical shape must have rank two")
        view = args[0]
        length = kwargs.get("streaming_bytes")
        if length is not None:
          streaming_bytes = self.value(length, node)
          if not isinstance(streaming_bytes.type, I.ScalarType) or not streaming_bytes.type.dtype.is_integer:
            self.error(node, "packed_view streaming_bytes must be an integer")
      else:
        into = operation == "pack_into"
        if len(args) != 1 + into:
          self.error(node, "pack expects one source; pack_into expects a source and a writable buffer")
        source = self.matrix_operand(args[0], node)
        if source.op == "packed_load":
          self.error(node, "pack source must be an unpacked logical matrix")
        dtype = DT.DType(kwargs.get("dtype", source.type.dtype))
        if dtype != source.type.dtype:
          source = I.Expr(I.TileType(dtype, source.type.shape), "cast", (source,))
        shape = source.type.shape
        spatial, k = shape if side == "A" else shape[::-1]
        count = I.Expr(I.ScalarType(DT.int64), "packing_size", (spatial, k), (dtype, format_))
        if into:
          view = args[1]
          if not isinstance(view, I.View) or not view.writable or view.dtype != dtype:
            self.error(node, "pack output requires a writable buffer of the packed dtype")
        else:
          view = I.View(self.unique("packed"), dtype, (count,), (I.literal(1),), I.literal(0), owned=True)
          self.block.statements.append(I.Allocate(view))
        self.block.statements.append(I.Pack(self.freeze_tile(source), I.PackedView(view, shape, side, format_)))
        if into:
          return None
      # Give the physical bytes the same historical-read tracking as other
      # values, including captures made before a resident team writes them.
      if not view.shape:
        view = replace(view, shape=(I.literal(1),), strides=(I.literal(1),), region=None)
      backing = I.Expr(I.TileType(view.dtype, view.shape), "load", data=view)
      packed = I.PackedView(view, shape, side, format_, streaming_bytes=streaming_bytes)
      return I.Expr(I.TileType(view.dtype, shape), "packed_load", (backing,), packed)
    if operation in {"float", "int", "bool", "cast"}:
      if operation == "cast" and (
        len(args) not in {1, 2} or (len(args) == 2) == ("dtype" in kwargs)
      ):
        self.error(node, "T.cast expects a value and one destination dtype")
      dtype = {"float": DT.float64, "int": DT.int64, "bool": DT.bool_}.get(operation)
      if dtype is None:
        dtype = DT.DType(args[1] if len(args) > 1 else kwargs["dtype"])
      value = self.value(args[0], node)
      typ = (
        I.shaped_type(dtype, value.type.shape, value.type)
        if isinstance(value.type, I.TileType)
        else I.ScalarType(dtype)
      )
      if operation == "cast" and set(kwargs) - {"dtype"}:
        return cast_value(self, value, dtype, kwargs, node)
      if value.op == "arange" and value.type.dtype == DT.int64 and dtype.is_unsigned_integer:
        # Unsigned conversion commutes with the sequence's unit increment:
        # generate modulo-width indices directly instead of building wide
        # int64 vectors and narrowing them. Do not apply this to float casts
        # (rounding) or signed sequences (signed overflow semantics).
        return I.Expr(typ, "arange", value.args, value.data)
      return I.Expr(typ, "cast", (value,))
    if operation == "tile":
      view = args[0]
      if not isinstance(view, I.View):
        self.error(node, "T.tile expects a tensor region")
      if len(args) != 1 or kwargs:
        self.error(node, "use tensor slices to specify T.tile's region")
      return view
    if operation == "transpose":
      view = args[0]
      if not isinstance(view, I.View):
        self.error(node, "T.transpose expects a view")
      axes = (
        args[1] if len(args) > 1 else kwargs.get("axes", tuple(I.literal(i) for i in reversed(range(len(view.shape)))))
      )
      axes = tuple(I.constant(v) for v in self.shape(axes, node))
      if sorted(axes) != list(range(len(view.shape))):
        self.error(node, "transpose axes must be a permutation")
      self.diagnostics.append(
        "transpose view: CPU lowering selects register/ZA tiles or gather/scatter by access legality"
      )
      return permute_view(view, axes)
    if operation == "reshape":
      view = args[0]
      if not isinstance(view, I.View):
        self.error(node, "reshape expects a memory view")
      shape = self.shape(args[1], node)
      # Each unchanged outer coordinate keeps its original stride. Only the
      # suffix being reindexed must form a contiguous run of elements.
      prefix = 0
      for before, after in zip(view.shape, shape):
        if not I.same_expr(before, after):
          break
        prefix += 1
      previous_size, new_size, stride = I.literal(1), I.literal(1), I.literal(1)
      for extent, actual in reversed(list(zip(view.shape[prefix:], view.strides[prefix:]))):
        self.block.statements.append(I.Assert(I.binary("eq", actual, stride), "reshape requires a dense view"))
        stride = I.binary("mul", stride, extent)
        previous_size = I.binary("mul", previous_size, extent)
      strides = list(view.strides[:prefix]) + [I.literal(1)] * (len(shape) - prefix)
      for axis in reversed(range(len(shape))):
        self.block.statements.append(I.Assert(I.binary("ge", shape[axis], I.literal(0)), "negative reshape extent"))
        if axis >= prefix:
          new_size = I.binary("mul", new_size, shape[axis])
          if axis + 1 < len(shape):
            strides[axis] = I.binary("mul", strides[axis + 1], shape[axis + 1])
      same_size = I.binary("eq", previous_size, new_size)
      for outer in shape[:prefix]:
        same_size = I.binary("or", same_size, I.binary("eq", outer, I.literal(0)))
      self.block.statements.append(I.Assert(same_size, "reshape changes element count"))
      return reindex_bounded_view(view, shape, tuple(strides))
    if operation == "load":
      view = args[0]
      if not isinstance(view, I.View):
        self.error(node, "T.load expects a tensor/tile region")
      dtype = DT.DType(kwargs.get("dtype", args[1] if len(args) > 1 else view.dtype))
      vector = kwargs.get("vector")
      if vector is not None:
        if not isinstance(vector, Vector) or len(view.shape) != 1:
          self.error(node, "vector loads require a Vector descriptor and a one-dimensional region")
        dtype = vector.dtype
      hints = access_hints(self, view.dtype, dtype, kwargs, node)
      policy = numeric_conversion(self, view.dtype, dtype, kwargs, node) if "overflow" in kwargs else None
      if view.storage in self.promoted:
        original, value = self.promoted[view.storage]
        if (
          "mask" not in kwargs
          and vector is None
          and hints is None
          and policy is None
          and I.same_expr(view.offset, original.offset)
          and len(view.shape) == len(original.shape)
          and all(I.same_expr(a, b) for a, b in zip(view.shape, original.shape))
          and all(I.same_expr(a, b) for a, b in zip(view.strides, original.strides))
        ):
          if dtype != value.type.dtype:
            return I.Expr(I.shaped_type(dtype, value.type.shape, value.type), "cast", (value,))
          return value
        self.materialize(view.storage)
      shape = view.shape
      if vector is not None:
        requested = (
          I.literal(vector.N)
          if vector.N is not None
          else I.Expr(I.ScalarType(DT.int64), "lanes", data=(dtype, vector.pow))
        )
        shape = (I.binary("min", shape[0], requested),)
        view = I.View(view.storage, view.dtype, shape, view.strides, view.offset, view.writable, view.owned)
      if hints is not None:
        view = replace(view, memory_hints=hints)
      typ = (
        I.VectorType(dtype, shape, tag=I.VectorTag(vector.N, vector.pow, basis_dtype=dtype))
        if vector is not None
        else I.TileType(dtype, shape)
        if shape
        else I.ScalarType(dtype)
      )
      memory_args = ()
      if "mask" in kwargs:
        mask = self.value(kwargs["mask"], node)
        if not (mask.type.dtype == DT.bool_ or isinstance(mask.type, I.TileType) and mask.type.mask):
          self.error(node, "memory mask must be a predicate")
        if isinstance(mask.type, I.TileType):
          if len(mask.type.shape) > len(shape):
            self.error(node, "load mask cannot have a higher rank than the loaded region")
          for a, b in zip(reversed(mask.type.shape), reversed(shape)):
            if a.op == b.op == "literal" and a.data not in (1, b.data):
              self.error(node, "load mask does not broadcast to the loaded region")
        other = self.value(kwargs.get("other", I.literal(0)), node)
        memory_args = (
          mask,
          I.Expr(I.shaped_type(dtype, other.type.shape, other.type), "cast", (other,))
          if isinstance(other.type, I.TileType)
          else I.Expr(I.ScalarType(dtype), "cast", (other,)),
        )
      elif "other" in kwargs:
        self.error(node, "load other requires a mask")
      if policy is not None:
        raw_type = I.shaped_type(view.dtype, shape, typ) if shape else I.ScalarType(view.dtype)
        raw_args = (mask, I.literal(0, view.dtype)) if memory_args else ()
        converted = I.Expr(typ, "convert_policy", (I.Expr(raw_type, "load", raw_args, view),), policy)
        return I.Expr(typ, "where", (mask, converted, memory_args[1])) if memory_args else converted
      return I.Expr(typ, "load", memory_args, view)
    if operation in {"alloc", "zeros", "full"}:
      if operation == "alloc":
        return self.call_allocation(args, kwargs, node)
      return self.fill_value(operation, args, kwargs, node)
    if operation in {"store", "copy"}:
      destination = args[0] if operation == "store" else args[1]
      if operation == "copy":
        source = args[0]
        if not isinstance(source, I.View):
          self.error(node, "copy source must be a memory view")
        value = None
        if source.storage in self.promoted:
          original, promoted = self.promoted[source.storage]
          if (
            I.same_expr(source.offset, original.offset)
            and len(source.shape) == len(original.shape)
            and all(I.same_expr(a, b) for a, b in zip(source.shape, original.shape))
            and all(I.same_expr(a, b) for a, b in zip(source.strides, original.strides))
          ):
            value = promoted
          else:
            self.materialize(source.storage)
        if value is None:
          typ = I.TileType(source.dtype, source.shape) if source.shape else I.ScalarType(source.dtype)
          value = I.Expr(typ, "load", data=source)
      else:
        value = args[1]
      if not isinstance(destination, I.View):
        self.error(node, "store/copy destination must be a view")
      if not destination.writable:
        source = self.parameters.get(destination.storage)
        if isinstance(source, TensorType) and source.access == "input":
          self.error(node, f"tensor {destination.storage!r} is input-only; annotate access='output' or 'inout'")
        self.error(node, f"view of {destination.storage!r} is read-only")
      value = self.freeze_tile(self.value(value, node))
      hints = access_hints(self, value.type.dtype, destination.dtype, kwargs, node)
      policy = (
        numeric_conversion(self, value.type.dtype, destination.dtype, kwargs, node)
        if {"overflow", "preserve_subnormals"} & kwargs.keys() else None
      )
      if hints is not None:
        destination = replace(destination, memory_hints=hints)
      if policy is not None:
        if hints is not None and hints.split:
          self.error(node, "split packing cannot be combined with explicit store conversion policy")
        value = apply_conversion(value, destination.dtype, policy)
      mask = self.freeze_tile(self.value(kwargs["mask"], node)) if "mask" in kwargs else None
      if mask is not None and not (mask.type.dtype == DT.bool_ or isinstance(mask.type, I.TileType) and mask.type.mask):
        self.error(node, "memory mask must be a predicate")
      previous = self.promoted.get(destination.storage)
      same_forwarded_view = previous is None or (
        I.same_expr(destination.offset, previous[0].offset)
        and len(destination.shape) == len(previous[0].shape)
        and all(I.same_expr(a, b) for a, b in zip(destination.shape, previous[0].shape))
        and all(I.same_expr(a, b) for a, b in zip(destination.strides, previous[0].strides))
      )
      if (
        destination.owned
        and hints is None
        # Replacing a forwarded whole buffer with a partial view would drop
        # its still-live padding/other elements. Materialize that old view
        # before the partial store, even when both views start at offset zero.
        and same_forwarded_view
        and mask is None
        and not self.control_depth
        and destination.offset.op == "literal"
        and destination.offset.data == 0
        and isinstance(value.type, I.TileType)
        and len(value.type.shape) == len(destination.shape)
        and all(I.same_expr(a, b) for a, b in zip(destination.shape, value.type.shape))
      ):
        # Keep storage-rounding even when forwarding an owned temporary.
        rounded = I.Expr(I.TileType(destination.dtype, destination.shape), "cast", (value,))
        self.promoted[destination.storage] = (destination, rounded)
        self.block.statements.append(I.BindTile(rounded))
        return None
      self.materialize(destination.storage)
      implementation = kwargs.get("implementation", "auto")
      if implementation not in {"auto", "vector", "sme", "gather"}:
        self.error(node, "transpose implementation must be auto, vector, sme or gather")
      self.block.statements.append(I.Store(destination, value, mask, implementation))
      return None
    if self.operations.has(operation, Trait.SCALAR_REDUCTION):
      if len(args) != 1:
        self.error(node, f"T.{operation} expects one computation value")
      value = self.value(args[0], node)
      reduction = self.operations.get(operation).reduction
      if reduction == "sum_squares" and value.type.dtype not in {DT.float32, DT.float64}:
        self.error(node, "sum of squares requires float32 or float64 computation")
      value = self.masked_reduction_input(value, kwargs.get("mask"), reduction, node)
      unroll = self.unroll_count(kwargs.get("unroll", I.literal(2)), node)
      keepdim = self.reduction_keepdim(kwargs, node)
      axis = kwargs.get("axis")
      if not isinstance(value.type, I.TileType):
        if axis is not None:
          self.error(node, "reduction axis must be an in-range compile-time integer")
        return I.binary("mul", value, value) if reduction == "sum_squares" else value
      axis = self.reduction_axis(axis, value.type.shape, node)
      return self.native_reduction(value, axis, reduction, unroll, keepdim)
    if operation == "ceildiv" or operation in {"min", "max"} and not kwargs:
      if len(args) != 2:
        self.error(node, f"T.{operation} expects two elementwise operands; use T.reduce_{operation} for a reduction")
      a, b = self.value(args[0], node), self.value(args[1], node)
      if operation == "ceildiv":
        return I.Expr(a.type, "ceildiv", (a, b))
      return I.binary(operation, a, b)
    if operation == "widening_dot":
      return widening_dot(self, args, kwargs, node)
    definition = self.operations.get(operation)
    if definition.pointwise is not None:
      return lower_pointwise(self, definition, args, kwargs, node)
    if operation == "where":
      condition, a, b = (self.value(v, node) for v in args)
      return self.select(condition, a, b)
    if operation == "lanes":
      vector = args[0] if args else Vector()
      if not isinstance(vector, Vector):
        self.error(node, "T.lanes expects a Vector descriptor")
      return (
        I.literal(vector.N)
        if vector.N is not None
        else I.Expr(I.ScalarType(DT.int64), "lanes", data=(vector.dtype, vector.pow))
      )
    if operation == "arange":
      start, stop = (I.literal(0), args[0]) if len(args) == 1 else args[:2]
      return I.Expr(I.TileType(DT.int64, (I.binary("sub", stop, start),)), "arange", (start,))
    if operation == "compiler_fence":
      if args or kwargs:
        self.error(node, "compiler_fence takes no arguments")
      self.block.statements.append(I.Control('asm volatile("" ::: "memory")'))
      return None
    self.error(node, f"unsupported DSL operation {operation!r}")

  def matrix_operand(self, value, node, *, allow_scalar=False):
    if isinstance(value, I.View):
      if value.storage in self.promoted:
        original, promoted = self.promoted[value.storage]
        if (
          I.same_expr(value.offset, original.offset)
          and len(value.shape) == len(original.shape)
          and all(I.same_expr(a, b) for a, b in zip(value.shape, original.shape))
        ):
          value = promoted
        else:
          self.materialize(value.storage)
      if isinstance(value, I.View):
        value = I.Expr(
          I.TileType(value.dtype, value.shape) if value.shape else I.ScalarType(value.dtype), "load", data=value
        )
    value = self.value(value, node)
    if not allow_scalar and (not isinstance(value.type, I.TileType) or len(value.type.shape) != 2):
      self.error(node, "dot/pack inputs must be rank-two views or tile expressions")
    return value

  def as_predicate(self, value):
    if value.type.is_predicate:
      return value
    return I.binary("ne", value, I.literal(0, value.type.dtype))

  def select(self, condition, a, b):
    condition = self.as_predicate(condition)
    shaped = any(isinstance(value.type, I.TileType) for value in (condition, a, b))
    dtype = floating_dtype((a, b), shaped=shaped)
    if dtype is not None:
      a, b = cast_operands((a, b), dtype, I.Expr, I.shaped_type, shaped=shaped)
    typ = I.binary("add", a, b).type
    if dtype is not None and dtype != typ.dtype:
      typ = I.shaped_type(dtype, typ.shape, typ) if isinstance(typ, I.TileType) else I.ScalarType(dtype)
    if isinstance(condition.type, I.TileType):
      shape = I.broadcast_shape(typ.shape if isinstance(typ, I.TileType) else (), condition.type.shape)
      typ = I.shaped_type(typ.dtype, shape, typ if isinstance(typ, I.TileType) else condition.type)
    return I.Expr(typ, "where", (condition, a, b))

  def unroll_count(self, value, node):
    count = I.constant(self.value(value, node))
    if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
      self.error(node, "unroll must be a positive compile-time integer")
    if count > 1024:
      self.error(node, "unroll exceeds the 1024-copy code-size budget")
    return count

  def positive_extent(self, value):
    from ..analysis.affine import positive_extent

    return positive_extent(value, self.operations, self.positive_scalars)

  def bounded_abi_step(self, start, stop, step):
    from ..analysis.facts import ValueFacts, induction_facts

    if self.loop_abi_facts is None:
      self.loop_abi_facts = ValueFacts.from_kernel(I.KernelIR(I.Block([]), self.parameters, self.bindings))
    loop = I.For("", start, stop, step, I.Block([]))
    return induction_facts(loop, self.loop_abi_facts) is not None

  def assign(self, target, value, node):
    if isinstance(target, ast.Tuple):
      if not isinstance(value, tuple) or len(value) != len(target.elts):
        self.error(node, "tuple assignment arity mismatch")
      value = self.capture_assignment(value)
      for item, val in zip(target.elts, value):
        self.assign(item, val, node)
      return
    if isinstance(target, ast.Subscript):
      destination = self.expression(target)
      if not isinstance(destination, I.View) or not destination.writable:
        self.error(node, "assignment requires a writable view")
      self.materialize(destination.storage)
      self.block.statements.append(I.Store(destination, self.freeze_tile(self.value(value, node))))
      return
    if not isinstance(target, ast.Name):
      self.error(node, "only names, tuples and writable views can be assigned")
    existing = self.env.get(target.id)
    from .state import CarriedTuple

    if isinstance(existing, CarriedTuple):
      self.update_tuple(existing, self.capture_assignment(value), node)
      return
    if isinstance(existing, I.Expr) and existing.op == "state_ref" and target.id in self.mutable_names:
      self.check_state_type(existing.type, value, node)
      self.block.statements.append(I.UpdateState(existing.data, self.freeze_tile(value)))
      return
    if isinstance(value, I.Expr) and isinstance(value.type, I.ScalarType):
      existing = self.env.get(target.id)
      if value is existing:
        return  # A helper's as_value(parameter) is not a scalar mutation.
      if value.op == "literal" and not (isinstance(existing, I.Expr) and existing.op == "local"):
        # Preserve compile-time helper results/locals. Structured control
        # promotes an assigned constant to a runtime slot before entering it.
        self.env[target.id] = value
        return
      # Expanded straight-line updates can retain their definition at each
      # use. Locals carried by structured control still use the shared slot.
      if isinstance(existing, I.Expr) and existing.op == "local":
        if existing.type.dtype != value.type.dtype:
          self.error(node, "loop-carried scalar dtype changes; use an explicit cast")
        if self.block is self.static_loop_body and target.id not in self.mutable_names:
          name, declare = self.unique(target.id), True
        else:
          name, declare = existing.data, False
      else:
        name, declare = self.unique(target.id), True
      self.block.statements.append(I.Assign(name, value, declare))
      if self.positive_extent(value):
        self.positive_scalars.add(name)
      else:
        self.positive_scalars.discard(name)
      self.env[target.id] = I.Expr(value.type, "local", data=name)
    else:
      if isinstance(value, I.Expr) and isinstance(value.type, I.TileType):
        value = self.freeze_tile(value)
        value = self.snapshot_state(value)
        if not self.block.statements or not isinstance(self.block.statements[-1], I.BindTile) or (
          self.block.statements[-1].value is not value
        ):
          self.block.statements.append(I.BindTile(value))
      self.env[target.id] = value

  def materialize(self, storage):
    if storage in self.promoted:
      forwarded = self.promoted.pop(storage)
      # Forwarded values from before a conditional already represent a
      # logically completed store. Materialize them on every path.
      owner = next(
        (parent for parent, incoming in self.expression_scopes if incoming.get(storage) is forwarded), self.block
      )
      owner.statements.append(I.Store(*forwarded))

  def freeze_tile(self, value):
    """Capture mutable coordinates once per assignment, preserving DAG sharing.

    Memoization is local to this capture boundary: sharing a captured value
    between two assignments would incorrectly freeze a later scalar update.
    The expression graph itself is immutable during this traversal.
    """
    memo, capture_required = {}, {}

    def needs_freeze(expr):
      identity = id(expr)
      if identity not in capture_required:
        capture_required[identity] = self.operations.has(expr, Trait.CAPTURE_SCALAR) or any(
          needs_freeze(argument) for argument in expr.args
        )
      return capture_required[identity]

    def freeze(expr):
      identity = id(expr)
      if identity in memo:
        return memo[identity]
      if isinstance(expr.type, I.ScalarType) and expr.op != "frozen" and needs_freeze(expr):
        name = self.unique("captured")
        self.block.statements.append(I.Assign(name, expr))
        # The snapshot keeps the facts at capture time even if the source
        # scalar changes before a later use.
        if self.positive_extent(expr):
          self.positive_scalars.add(name)
        memo[identity] = I.Expr(expr.type, "frozen", data=name)
        return memo[identity]
      arguments = tuple(freeze(a) for a in expr.args)
      data = expr.data
      if expr.op == "packed_load" and arguments and arguments[0].data is not data.view:
        data = replace(data, view=arguments[0].data)
      if self.operations.has(expr, Trait.MEMORY_READ):
        view = expr.data
        shape, strides, offset = (
          tuple(freeze(v) for v in view.shape),
          tuple(freeze(v) for v in view.strides),
          freeze(view.offset),
        )
        if (
          any(a is not b for a, b in zip(shape, view.shape))
          or any(a is not b for a, b in zip(strides, view.strides))
          or offset is not view.offset
        ):
          data = replace(view, shape=shape, strides=strides, offset=offset)
      typ = expr.type
      if isinstance(typ, I.TileType):
        shape = tuple(freeze(v) for v in typ.shape)
        if any(a is not b for a, b in zip(shape, typ.shape)):
          typ = I.shaped_type(typ.dtype, shape, typ, typ.mask, keep_tag=True)
      memo[identity] = (
        expr
        if all(a is b for a, b in zip(arguments, expr.args)) and data is expr.data and typ is expr.type
        else I.Expr(typ, expr.op, arguments, data)
      )
      return memo[identity]

    result = freeze(value)
    freeze = needs_freeze = None  # noqa: F811 -- release recursive closures and their IR
    return result

  def statements(self, nodes):
    for node in nodes:
      self.statement(node)
      if isinstance(node, ast.Return):
        break

  def nested(self, nodes):
    previous = self.block
    self.block = I.Block()
    self.control_depth += 1
    try:
      self.statements(nodes)
      return self.block
    finally:
      self.control_depth -= 1
      self.block = previous

  def verify_loop_environment(self, before, node, ignore=()):
    for name, value in before.items():
      if (
        name not in ignore
        and self.env.get(name) is not value
        and not (isinstance(value, I.Expr) and value.op in {"local", "state_ref"})
      ):
        self.error(node, "loop-carried view rebinding requires explicit storage; tile/vector values may carry state")

  def statement(self, node):
    block = self.block
    count = len(block.statements)
    result = self._statement(node)
    for statement in block.statements[count:]:
      self.origins.setdefault(
        id(statement), (self.body.filename, self.body.first_line + node.lineno - 1, node.col_offset)
      )
    return result

  def _statement(self, node):
    if isinstance(node, ast.With):
      if len(node.items) != 1:
        self.error(node, "hardware regions cannot bind host context-manager values")
      region = self.expression(node.items[0].context_expr)
      if isinstance(region, tuple) and region[0] == "exp-options":
        if node.items[0].optional_vars is not None:
          self.error(node, "exp_options does not bind a value")
        previous = self.exp_preserve_subnormals
        self.exp_preserve_subnormals = region[1]
        try:
          self.statements(node.body)
        finally:
          self.exp_preserve_subnormals = previous
        return
      if isinstance(region, tuple) and region[0] == "team-region":
        self.team_region(node, region)
        return
      if node.items[0].optional_vars is not None:
        self.error(node, "hardware regions cannot bind host context-manager values")
      if not isinstance(region, tuple) or len(region) != 3 or region[0] != "hardware-region":
        self.error(node, "with requires T.exp_options, T.sme.region or T.amx.region")
      _, kind, configuration = region
      if self.hardware_regions:
        self.error(node, "explicit nested hardware regions are not supported; use one encompassing region")
      # Raw tile memory instructions are an opaque memory-effect boundary.
      # Flush forwarded owned values before entry, never allocate/materialize
      # them inside a manual SME or AMX interval.
      for storage in tuple(self.promoted):
        self.materialize(storage)
      before = dict(self.env)
      self.hardware_regions.append((kind, configuration))
      try:
        body = self.nested(node.body)
      finally:
        self.hardware_regions.pop()
      self.validate_hardware_body(body, kind, node)
      self.env = before
      self.block.statements.append(I.HardwareRegion(kind, body, configuration))
    elif isinstance(node, ast.Assign):
      value = self.expression(node.value)
      for target in node.targets:
        self.assign(target, value, node)
    elif isinstance(node, ast.AnnAssign):
      if node.value:
        self.assign(node.target, self.expression(node.value), node)
    elif isinstance(node, ast.AugAssign):
      operator = {ast.Add: "add", ast.Sub: "sub", ast.Mult: "mul", ast.Div: "div"}.get(type(node.op))
      if operator is None:
        self.error(node, "unsupported augmented assignment")
      self.assign(
        node.target,
        I.binary(
          operator, self.value(self.expression(node.target), node), self.value(self.expression(node.value), node)
        ),
        node,
      )
    elif isinstance(node, ast.Expr):
      self.expression(node.value)
    elif isinstance(node, ast.For):
      for storage in tuple(self.promoted):
        self.materialize(storage)
      if node.orelse:
        self.error(node, "for ... else is not supported")
      loop = self.expression(node.iter)
      if isinstance(loop, tuple) and loop[0] in {"parallel", "simd"}:
        self.local_loop(node, loop)
        return
      if (
        not isinstance(loop, tuple)
        or len(loop) not in (2, 3)
        or loop[0] not in {"range", "serial", "unroll", "grid", "pipelined"}
      ):
        self.error(node, "kernel loops require range/T.serial/T.grid/T.unroll")
      kind, values = loop[:2]
      unroll = loop[2] if len(loop) == 3 else 2
      if kind == "grid":
        targets = node.target.elts if isinstance(node.target, ast.Tuple) else [node.target]
        if len(targets) != len(values):
          self.error(node, "grid dimension/target mismatch")
        for target in targets:
          if not isinstance(target, ast.Name):
            self.error(node, "grid targets must be names")
        self.promote_control_state(node.body, node, ignore=tuple(t.id for t in targets))
        before = dict(self.env)

        names, extents = [], []
        for target, value in zip(targets, values):
          stop = self.value(value, node)
          if not isinstance(stop.type, I.ScalarType) or not stop.type.dtype.is_integer:
            self.error(node, "grid bounds must be scalar integers")
          name = self.unique(target.id)
          self.env[target.id] = I.Expr(I.ScalarType(DT.int64), "local", data=name)
          names.append(name)
          extents.append(stop)

        self.loop_depth += 1
        self.grid_owners.append(tuple(names))
        try:
          body = self.nested(node.body)
        finally:
          self.grid_owners.pop()
          self.loop_depth -= 1
        self.block.statements.append(I.Grid(tuple(names), tuple(extents), body, *unroll))
        self.verify_loop_environment(before, node, tuple(t.id for t in targets))
        self.env = before
        return
      if not isinstance(node.target, ast.Name):
        self.error(node, "loop target must be a scalar name")
      values = [self.value(v, node) for v in values]
      if any(not isinstance(v.type, I.ScalarType) or not v.type.dtype.is_integer for v in values):
        self.error(node, "loop bounds must be scalar integers")
      if not 1 <= len(values) <= 3:
        self.error(node, "range expects one to three arguments")
      start, stop, step = (
        (I.literal(0), values[0], I.literal(1))
        if len(values) == 1
        else (values[0], values[1], values[2] if len(values) == 3 else I.literal(1))
      )
      valid_step = (step.data != 0 if step.op == "literal" else
                    self.positive_extent(step) or self.bounded_abi_step(start, stop, step))
      if not valid_step:
        self.error(node, "loop step must be a nonzero constant or provably positive with a safe increment")
      if kind == "unroll":
        if any(isinstance(n, (ast.Break, ast.Continue)) for s in node.body for n in ast.walk(s)):
          self.error(node, "break/continue in an unrolled region is not supported; use T.serial")
        if any(v.op != "literal" for v in (start, stop, step)):
          self.error(node, "unroll bounds must be compile-time constants")
        if len(range(start.data, stop.data, step.data)) > 1024:
          self.error(node, "unroll exceeds the 1024-iteration code-size budget")
        outer_body, self.static_loop_body = self.static_loop_body, self.block
        self.loop_depth += 1
        try:
          for value in range(start.data, stop.data, step.data):
            self.env[node.target.id] = I.literal(value)
            self.statements(node.body)
        finally:
          self.loop_depth -= 1
          self.static_loop_body = outer_body
      else:
        self.promote_control_state(node.body, node, ignore=(node.target.id,))
        name = self.unique(node.target.id)
        before = dict(self.env)
        self.env[node.target.id] = I.Expr(I.ScalarType(DT.int64), "local", data=name)
        self.loop_depth += 1
        body = self.nested(node.body)
        self.loop_depth -= 1
        self.verify_loop_environment(before, node, (node.target.id,))
        self.env = before
        if kind == "pipelined":
          self.block.statements.append(
            I.PipelineFor(I.For(name, start, stop, step, body, unroll[2]), *unroll[:2], unroll[3])
          )
        elif kind == "serial":
          count, explicit = unroll
          self.block.statements.append(I.For(name, start, stop, step, body, count, explicit_unroll=explicit))
        else:
          self.block.statements.append(I.For(name, start, stop, step, body, unroll))
    elif isinstance(node, ast.If):
      condition = self.value(self.expression(node.test, scalar_condition=True), node)
      if not isinstance(condition.type, I.ScalarType):
        self.error(node, "tile predicates require T.where, not Python if")
      if condition.op == "literal":
        self.statements(node.body if condition.data else node.orelse)
      else:
        for storage in tuple(self.promoted):
          self.materialize(storage)
        self.promote_control_state(node.body + node.orelse, node)
        before = dict(self.env)
        body = self.nested(node.body)
        body_env = dict(self.env)
        self.env = dict(before)
        otherwise = self.nested(node.orelse)
        otherwise_env = dict(self.env)
        merged = {}
        for name in sorted(set(body_env) | set(otherwise_env)):
          if name not in before:
            a, b = body_env.get(name), otherwise_env.get(name)
            if name not in body_env or name not in otherwise_env:
              # A name defined on only one path is not exported from the
              # branch. It remains usable locally, but a later read diagnoses
              # an unbound name rather than emitting an uninitialized local.
              continue
            merged[name] = self.join_branch_values(a, b, body, otherwise, before, node)
          elif body_env.get(name) is not before.get(name) or otherwise_env.get(name) is not before.get(name):
            value = before.get(name)
            if not isinstance(value, I.Expr) or value.op not in {"local", "state_ref"}:
              self.error(node, "dynamic branches cannot rebind tile/view values; use T.where or explicit storage")
        self.env = before
        self.env.update(merged)
        self.block.statements.append(I.If(condition, body, otherwise))
    elif isinstance(node, ast.While):
      for storage in tuple(self.promoted):
        self.materialize(storage)
      if node.orelse:
        self.error(node, "while ... else is not supported")
      self.promote_control_state(node.body, node)
      with self.expression_prelude(conditional=True) as prelude:
        condition = self.value(self.expression(node.test, scalar_condition=True), node)
      if not isinstance(condition.type, I.ScalarType):
        self.error(node, "while condition must be scalar")
      self.loop_depth += 1
      before = dict(self.env)
      body = self.nested(node.body)
      self.loop_depth -= 1
      self.verify_loop_environment(before, node)
      self.env = before
      if prelude.statements:
        predicate = self.scalar_predicate(condition)
        stop = I.Expr(predicate.type, "not", (predicate,))
        body = I.Block([*prelude.statements, I.If(stop, I.Block([I.Control("break")]), I.Block()), *body.statements])
        condition = I.literal(True)
      self.block.statements.append(I.While(condition, body))
    elif isinstance(node, ast.Assert):
      if node.msg is not None and (not isinstance(node.msg, ast.Constant) or not isinstance(node.msg.value, str)):
        self.error(node, "DSL assertion messages must be constant strings")
      condition = self.value(self.expression(node.test, scalar_condition=True), node)
      if not isinstance(condition.type, I.ScalarType):
        self.error(node, "assert requires a scalar condition; reduce tile predicates explicitly")
      self.block.statements.append(
        I.Assert(condition, node.msg.value if isinstance(node.msg, ast.Constant) else "DSL assertion failed")
      )
    elif isinstance(node, (ast.Break, ast.Continue)):
      if not self.loop_depth:
        self.error(node, "break/continue outside loop")
      self.block.statements.append(I.Control("break" if isinstance(node, ast.Break) else "continue"))
    elif isinstance(node, ast.Return):
      if self.helper_exits:
        self.helper_return(self.expression(node.value) if node.value is not None else None, node)
        return
      if node.value is not None:
        self.error(node, "kernels return through output tensors; only T.func helpers return values")
      self.block.statements.append(I.Control("return"))
    elif not isinstance(node, ast.Pass):
      self.error(node, f"unsupported statement {type(node).__name__}")


def lower(ir, *, catalog=None, attention_schedule=None):
  return Frontend(ir, catalog=catalog, attention_schedule=attention_schedule).compile()
