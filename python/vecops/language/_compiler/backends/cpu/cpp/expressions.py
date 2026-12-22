# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""C++ emission: expressions."""

from __future__ import annotations

import math

from ..... import _dtype as DT
from .... import ir as I
from ....analysis.view_footprints import tile_length
from ....operations import Trait
from ....operations.pointwise import FUSED_SIGNS, PointwiseOptions
from ..capabilities import CPP_TYPES
from .pointwise import fused_scalar, scalar_call


class ExpressionsEmitter:
  def checked_shape(self, dimensions):
    """Use value-based rank checks where outlined list iteration was measured.

    Keep the x86 form: changing checks/constant division in its already
    specialized AMX kernels changed code generation and regressed small fused dots.
    Select the actual codegen architecture, never the cost-profile override.
    """
    if self.environment.codegen_target.architecture == "arm":
      return f"vecops_dsl::checked_shape({dimensions})"
    return f"vecops_dsl::checked_shape({{{dimensions}}})"

  def scalar_convert(self, dtype, expression, source_dtype=None):
    """Use the public scalar counterpart of vector conversion semantics."""
    metadata = (
      getattr(self, "hardware_scope", None) is not None
      and not getattr(self, "streaming_selection_scope", False)
      and dtype.is_integer
      and source_dtype is not None
      and source_dtype.is_integer
    )
    # Instruction indices use native integer casts. Numeric scalar casts
    # inside selection helpers retain public saturation/rounding semantics,
    # just like their ordinary vector counterparts.
    if dtype == source_dtype or dtype == DT.bool_ or metadata:
      return f"static_cast<{CPP_TYPES[dtype]}>({expression})"
    return f"vecops::convert<{CPP_TYPES[dtype]}>({expression})"

  def scalar_has_statements(self, value):
    """Whether a scalar expression needs structured statements, not just text."""
    if (
      self.environment.operations.has(value, Trait.SCALAR_REDUCTION | Trait.MASK_REDUCTION)
      or value.op in {"element_at", "intrinsic_result"}
    ):
      return True
    if value.op == "load":
      view = value.data
      if any(self.scalar_has_statements(v) for v in (view.offset, *view.shape, *view.strides)):
        return True
    return any(self.scalar_has_statements(a) for a in value.args)

  def scalar_inline(self, value):
    """Preserve repeated evaluation in a C++ for-condition expression.

    Most consumers emit scalar statements directly. A for condition must run
    again after every increment (including continue); its exceptional closure
    is always forced inline through CoreDefs.h.
    """
    if not self.scalar_has_statements(value):
      return self.scalar(value)
    previous_lines, previous_indent = self.lines, self.indent
    self.lines, self.indent = [], previous_indent + 1
    expression = self.scalar(value)
    self.line(f"return {expression};")
    body = "\n".join(self.lines)
    self.lines, self.indent = previous_lines, previous_indent
    return "([&]() VECOPS_INLINE_LAMBDA {\n" + body + "\n" + "  " * self.indent + "}())"

  def scalar_select(self, condition, when_true, when_false, dtype):
    """Lower lazy scalar arms in their own scopes without capturing a closure."""
    predicate = self.scalar(condition)
    result = self.unique("scalar_select")
    self.line(f"{CPP_TYPES[dtype]} {result}{{}};")
    previous_materialized = dict(self.reduction_materialized)
    self.opening(f"if ({predicate})")
    self.line(f"{result} = {when_true()};")
    self.close()
    self.reduction_materialized = dict(previous_materialized)
    self.opening("else")
    self.line(f"{result} = {when_false()};")
    self.close()
    # A cache computed in only one arm is not unconditionally available.
    self.reduction_materialized = previous_materialized
    return result

  def scalar(self, value):
    if value.op in {"raw", "symbol", "local", "frozen"}:
      owned = self.hardware_scalar_bindings.get((value.op, value.data))
      if owned is not None:
        return owned
    alias = getattr(self, "active_scalar_aliases", {}).get(id(value))
    if alias is not None and alias[0] is value and getattr(self, "hardware_scope", None) is None:
      return self.scalar(alias[1])
    if value.op == "cache_bytes":
      field = {"L1": "l1d_bytes", "L2": "l2_bytes", "L3": "l3_bytes", "LLC": "llc_bytes"}[value.data]
      text = f"vecops::platform::cache_info().{field}"
      return f"(vecops::platform::cache_info().l3_present ? {text} : 0)" if value.data == "L3" else text
    if value.op == "bitreinterpret":
      source = value.args[0]
      return f"vecops::bitcast<{CPP_TYPES[value.type.dtype]}>(static_cast<{CPP_TYPES[source.type.dtype]}>({self.scalar(source)}))"
    if value.op == "checked_shape":
      count = self.checked_shape(", ".join(self.scalar(v) for v in value.args))
      return f"static_cast<std::int64_t>({count})" if value.type.dtype == DT.int64 else count
    if value.op == "worker_capacity":
      return "dsl_entry_worker_capacity"
    if value.op == "view_disjoint":
      return f"!({self.overlap(*value.data)})"
    if value.op == "view_nonoverlap":
      view = value.data
      shape = ", ".join(self.scalar(n) for n in view.shape)
      strides = ", ".join(self.scalar(s) for s in view.strides)
      return f"vecops_dsl::grid_layout_safe<{len(view.shape)}>({{{shape}}}, {{{strides}}})"
    if value.op == "packed_storage_valid":
      return self.packed_storage_valid(value)
    if self.environment.operations.get(value).family == "atomic":
      return self.atomic_scalar(value)
    if self.environment.operations.has(value, Trait.MASK_REDUCTION):
      return self.mask_query(value)
    if value.op == "element_at":
      return self.element_at(value)
    if value.op == "scratch_arithmetic_fits":
      operands = ', '.join(self.scalar(arg) for arg in value.args)
      return f"vecops_dsl::scratch_{value.data}_fits({operands})"
    if value.op == "scratch_packing_fits":
      from .packed_memory import FORMATS

      dtype, format_ = value.data
      operands = ', '.join(self.scalar(arg) for arg in value.args)
      return f"vecops_dsl::pack_size_fits<{CPP_TYPES[dtype]}, {FORMATS[format_]}>({operands})"
    if value.op == "packing_size":
      from .packed_memory import FORMATS

      dtype, format_ = value.data
      return f"vecops_dsl::pack_size<{CPP_TYPES[dtype]}, {FORMATS[format_]}>({', '.join(self.scalar(v) for v in value.args)})"
    if value.op == "packing_offset":
      from .packed_memory import FORMATS

      dtype, format_, side = value.data
      return f"vecops_dsl::pack_offset<{CPP_TYPES[dtype]}, {FORMATS[format_]}, {'true' if side == 'B' else 'false'}>({', '.join(self.scalar(v) for v in value.args)})"
    if value.op == "streaming_lanes":
      return f"vecops_dsl::streaming_lanes<{CPP_TYPES[value.data]}>()"
    if value.op == "literal":
      if isinstance(value.data, bool):
        return "true" if value.data else "false"
      if isinstance(value.data, float):
        if math.isinf(value.data):
          return ("-" if value.data < 0 else "") + f"vecops_dsl::infinity<{CPP_TYPES[value.type.dtype]}>"
        if math.isnan(value.data):
          return f"vecops_dsl::quiet_nan<{CPP_TYPES[value.type.dtype]}>"
        text = repr(value.data)
        # C++ unsuffixed literals are double even when the IR literal is
        # explicitly F32. Make strong scalar computation execute in the
        # promised type; weak shaped fills retain their existing spelling.
        if not value.type.weak:
          return f"static_cast<{CPP_TYPES[value.type.dtype]}>({text})"
        return text
      if value.data == -(1 << 63):
        return "vecops_dsl::lowest<std::int64_t>"
      if (1 << 63) <= value.data < (1 << 64):
        return f"std::uint64_t{{{value.data}ULL}}"
      return f"std::int64_t{{{value.data}}}"
    if value.op == "raw":
      # Exact entry-descriptor reads only. Do not pattern-match arbitrary raw
      # C++ or hoist a local/state expression that can change in a loop.
      return self.parameter_metadata.get(value.data, value.data)
    if value.op in {"local", "frozen"}:
      return value.data
    if value.op == "symbol":
      if value.data not in self.ir.bindings:
        raise TypeError(f"dynamic symbol {value.data!r} has no direct tensor shape/stride binding")
      return self.scalar(self.ir.bindings[value.data])
    if value.op == "lanes":
      dtype, power = value.data
      base = self.vector_size(f"vecops::vec::ScalableTag<{CPP_TYPES[dtype]}, 0>")
      if not -62 <= power <= 62:
        raise TypeError("virtual vector extent exceeds the signed 64-bit extent domain")
      return f"vecops_dsl::lanes({base}, {power})"
    if self.environment.operations.has(value, Trait.SCALAR_REDUCTION):
      return self.reduction(value)
    if value.op == "load":
      view = value.data

      def loaded():
        return self.scalar_convert(value.type.dtype, f"{self.pointer(view)}[0]", view.dtype)

      if value.args:
        condition, other = value.args
        address_values = (view.offset, *view.shape, *view.strides)
        if any(self.scalar_has_statements(v) for v in (*address_values, other)):
          return self.scalar_select(condition, loaded, lambda: self.scalar(other), value.type.dtype)
        predicate = self.scalar(condition)
        return f"({predicate} ? {loaded()} : {self.scalar(other)})"
      return loaded()
    if value.op == "where" and any(self.scalar_has_statements(a) for a in value.args[1:]):
      condition, a, b = value.args
      return self.scalar_select(condition, lambda: self.scalar(a), lambda: self.scalar(b), value.type.dtype)
    if value.op in {"and", "or"} and self.scalar_has_statements(value.args[1]):
      left, right = value.args
      selected = lambda: f"static_cast<bool>({self.scalar(right)})"
      return (
        self.scalar_select(left, selected, lambda: "false", value.type.dtype)
        if value.op == "and"
        else self.scalar_select(left, lambda: "true", selected, value.type.dtype)
      )
    if value.op == "intrinsic_result":
      return self.scalar_register_result(value)
    if value.op == "min" and not getattr(self, "describing_scratch", False):
      tile = tile_length(value, getattr(self, "coordinate_extents", None))
      if tile is not None:
        return (f"(({self.scalar(tile.coordinate)} == std::int64_t{{{tile.last}}})"
                f" ? std::int64_t{{{tile.tail}}} : std::int64_t{{{tile.full}}})")
    # Clamping a proven in-bounds offset to a literal allocation end
    # otherwise makes a tile program depend on the outer buffer capacity.
    if (value.op in {"min", "max"} and value.type.dtype == DT.int64
        and not getattr(self, "describing_scratch", False)
        and (facts := getattr(self, "coordinate_facts", None)) is not None):
      selected = facts.ordered_operand(value)
      if (selected is not None and value.args[1 - selected].op == "literal"
          and value.args[selected].type.dtype == DT.int64):
        return self.scalar(value.args[selected])
    arguments = [self.scalar(a) for a in value.args]
    if (
      getattr(self, "describing_scratch", False)
      and value.op in {"add", "sub", "mul"}
      and value.type.dtype == DT.int64
      and all(argument.type.dtype.is_signed_integer for argument in value.args)
    ):
      return f"vecops_dsl::scratch_{value.op}({', '.join(arguments)})"
    if getattr(self, "hardware_scope", None) is not None:
      # Instruction-region validation proves these strictly positive divisors.
      # Keep signed rounding semantics without a potentially throwing call
      # inside the architectural owner.
      if value.op == "ceildiv":
        numerator, divisor = arguments
        return f"((({numerator}) / ({divisor})) + ((({numerator}) % ({divisor})) > 0))"
      if value.op in {"floordiv", "mod"}:
        operator = "/" if value.op == "floordiv" else "%"
        quotient = f"({arguments[0]} {operator} {arguments[1]})"
        if value.op == "floordiv":
          return f"({quotient} - (({arguments[0]}) % ({arguments[1]}) < 0))"
        return f"({quotient} + ({quotient} < 0 ? ({arguments[1]}) : 0))"
      if value.op in {"min", "max"} and self.hardware_scope[0] == "sme":
        return f"vecops::vec::sme::{value.op}_value<{CPP_TYPES[value.type.dtype]}>({', '.join(arguments)})"
    operation, data = (value.data.operation, value.data.options) if value.op == "pointwise_call" else (value.op, value.data)
    implementation = self.environment.implementations.get(operation)
    definition = self.environment.operations.get(operation)
    if operation in FUSED_SIGNS and value.type.dtype in {DT.float32, DT.float64}:
      return fused_scalar(operation, value, arguments, data)
    if definition.pointwise is not None and (
      isinstance(data, PointwiseOptions)
      or implementation.scalar_kind in {"std_math", "reciprocal"}
      or implementation.scalar_kind == "vec_cpo"
      or value.op in {"min", "max"} and value.type.dtype.is_floating
    ):
      if implementation.vector_name is None:
        raise TypeError(f"no CPU scalar implementation registered for {value.op}")
      return scalar_call(definition, implementation, value, arguments, data)
    if self.environment.operations.has(value, Trait.ELEMENTWISE) and value.op != "cast":
      # Small-float scalar operators have competing conversion overloads.
      # Computation uses float, matching the IR scalar promotion; explicit
      # casts/stores are the rounding boundaries, not accidental C++ overloads.
      arguments = [
        f"static_cast<float>({text})" if arg.type.dtype in {DT.float16, DT.bfloat16} else text
        for arg, text in zip(value.args, arguments)
      ]
    if implementation.scalar_kind == "infix":
      expr = f"({arguments[0]} {implementation.scalar_spelling} {arguments[1]})"
      if value.op == "div" and (value.type.dtype.is_floating and value.type.dtype is not DT.bfloat16):
        expr = f"(static_cast<{CPP_TYPES[value.type.dtype]}>({arguments[0]}) / {arguments[1]})"
      return expr
    if implementation.scalar_kind == "std_binary":
      if value.op in {"min", "max"} and (
        value.type.dtype.is_integer or self.environment.codegen_target.architecture == "arm"
      ):
        return f"vecops_dsl::{value.op}_value<{CPP_TYPES[value.type.dtype]}>({', '.join(arguments)})"
      return f"std::{value.op}<{CPP_TYPES[value.type.dtype]}>({', '.join(arguments)})"
    if value.op == "broadcast_dim":
      return f"vecops_dsl::broadcast_dim({', '.join(arguments)})"
    if implementation.lane_fallback:
      cpp = CPP_TYPES[value.type.dtype]
      arm = self.environment.codegen_target.architecture == "arm"
      # Stay literal-only: specializing SVL-derived aliases regressed the
      # smallest packed SME dot by about 2% in repeated 920f-4 measurements.
      divisor = I.constant(value.args[1])
      if (
        value.op in {"floordiv", "mod", "ceildiv"}
        and arm
        and value.type.dtype in {DT.int32, DT.int64}
        and type(divisor) is int
        and 0 < divisor <= value.type.dtype.integer_max
      ):
        return f"static_cast<{cpp}>(vecops_dsl::{value.op}_positive<{divisor}>(static_cast<{cpp}>({arguments[0]})))"
      return f"static_cast<{cpp}>(vecops_dsl::{value.op}({', '.join(f'static_cast<{cpp}>({a})' for a in arguments)}))"
    if value.op == "assumed_value":
      return arguments[0]
    if value.op == "convert_policy":
      if value.data.unordered:
        raise TypeError("unordered conversion must execute as one complete Vec")
      source = CPP_TYPES[value.args[0].type.dtype]
      target = CPP_TYPES[value.type.dtype]
      if value.data.wrap and len(arguments) == 1:
        return f"vecops::wrap_convert<{target}>({arguments[0]})"
      to, from_ = f"vecops::vec::FixedTag<{target}, 1>", f"vecops::vec::FixedTag<{source}, 1>"
      options = self.conversion_options(value.data)
      converted = (
        f"vecops::vec::get({to}{{}}, vecops::vec::convert({to}{{}}, {from_}{{}}, "
        f"vecops::vec::fill({from_}{{}}, static_cast<{source}>({arguments[0]})){options}), 0)"
      )
      if len(arguments) > 1:
        inactive = arguments[2] if len(arguments) == 3 else f"{target}{{}}"
        return f"({arguments[1]} ? {converted} : {inactive})"
      return converted
    if value.op == "cast":
      return self.scalar_convert(value.type.dtype, arguments[0], value.args[0].type.dtype)
    if implementation.scalar_kind == "prefix":
      operator = implementation.scalar_spelling
      return f"({operator}({arguments[0]}))"
    if value.op == "where":
      return f"({arguments[0]} ? {arguments[1]} : {arguments[2]})"
    raise TypeError(f"no scalar lowering for {value.op}")
