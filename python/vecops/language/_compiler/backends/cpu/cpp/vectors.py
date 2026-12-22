# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""C++ emission: vectors."""

from __future__ import annotations

from contextlib import contextmanager

from ..... import _dtype as DT
from .... import ir as I
from ....analysis.facts import IntegerFacts
from ....ir.vector import VectorGroup
from ....operations.pointwise import FUSED_SIGNS, PointwiseOptions, admits_zero
from ..capabilities import CPP_TYPES
from .memory import scoped_stream_stores
from .packed_memory import validate_vector_region
from .pointwise import count_argument, fused_vector, vector_options


class VectorsEmitter:
  def vector_reference(self, typ, name, base):
    # Boolean IR types do not carry the element width of a scheduled mask.
    return I.Expr(typ, "vector_ref", data=(name, self.rebound_tag(typ.dtype, base)))

  def conditional_vector(self, typ, tag, condition, true_value, false_value):
    """Bind a lazy scalar choice without evaluating the inactive read/DAG."""
    name = self.unique("reused")
    previous_cache = self.chunk_cache
    representation = "Mask" if typ.is_predicate else "Vec"
    self.line(f"vecops::vec::{representation}<{tag}> {name};")
    self.chunk_cache = dict(previous_cache)
    self.opening(f"if ({condition})")
    self.line(f"{name} = {true_value()};")
    self.close()
    self.chunk_cache = dict(previous_cache)
    self.opening("else")
    self.line(f"{name} = {false_value()};")
    self.close()
    self.chunk_cache = previous_cache
    return name

  @contextmanager
  def pointwise_layout(self, region, groups, *, full):
    """Keep a private memory permutation within exactly one complete body."""
    previous = getattr(self, "pointwise_register_layout", None)
    proof = self.prepared.register_layouts.get(id(region))
    self.pointwise_register_layout = (
      proof
      if full
      and proof is not None
      and self.hardware_scope is None
      and all(group.power >= 1 for group in groups)
      and not any(
        identity in mapping
        for identity in proof.expressions
        for mapping in (self.snapshots, self.materialized, self.reduction_materialized)
      )
      else None
    )
    try:
      if self.pointwise_register_layout is not None:
        self.line("/* private pointwise register layout: paired native 16->32 conversions */")
      yield
    finally:
      self.pointwise_register_layout = previous

  def predicate_value(self, tag, predicate):
    return f"vecops::vec::blend({tag}{{}}, vecops::vec::zeros({tag}{{}}), {predicate}, vecops::vec::fill({tag}{{}}, 1))"

  def value_predicate(self, tag, value, source_tag=None):
    source_tag = source_tag or tag
    predicate = f"vecops::vec::cmpne({source_tag}{{}}, {value}, vecops::vec::zeros({source_tag}{{}}))"
    if source_tag == tag:
      return predicate
    converted = f"vecops::vec::convert({tag}{{}}, {source_tag}{{}}, {self.predicate_value(source_tag, predicate)})"
    return f"vecops::vec::cmpne({tag}{{}}, {converted}, vecops::vec::zeros({tag}{{}}))"

  def vector(self, value, tag, root_shape, coords, active, axis=-1, *, grid_tag=None):
    self.retain_expression(value)
    axis %= len(root_shape)
    key = (id(value), tag, tuple(coords), axis)
    if key in self.chunk_cache:
      return self.chunk_cache[key]
    cached = self.materialized.pop(id(value), None)
    if cached is not None:
      view, condition = cached
      # Keep recomputation inside the false arm, not eagerly before selection.
      load = I.Expr(I.TileType(view.dtype, view.shape), "load", data=view)
      name = self.conditional_vector(
        value.type,
        tag,
        condition,
        lambda: self.vector(load, tag, root_shape, coords, active, axis),
        lambda: self.vector(value, tag, root_shape, coords, active, axis),
      )
      self.materialized[id(value)] = cached
      self.chunk_cache[key] = name
      return name
    if value.op == "cached_value":
      view, condition = value.data
      # An exact boolean leaf has no executable condition effects. Do not
      # print an unreachable cache arm: cleanup may have removed its owner.
      choice = I.boolean_literal(condition)
      if choice is not None:
        selected = I.Expr(value.type, "load", data=view) if choice else value.args[0]
        name = self.vector(selected, tag, root_shape, coords, active, axis)
        self.chunk_cache[key] = name
        return name
      load = I.Expr(value.type, "load", data=view)
      name = self.conditional_vector(
        value.type,
        tag,
        self.scalar(condition),
        lambda: self.vector(load, tag, root_shape, coords, active, axis),
        lambda: self.vector(value.args[0], tag, root_shape, coords, active, axis),
      )
      self.chunk_cache[key] = name
      return name
    dtype = value.type.dtype
    if value.op == "state_ref":
      result = self.state_vector(value, tag, root_shape, coords, active, axis)
      self.chunk_cache[key] = result
      return result
    if isinstance(value.type, I.ScalarType):
      if dtype == DT.bool_:
        return f"vecops::vec::mfill({tag}{{}}, {self.scalar(value)})"
      return f"vecops::vec::fill({tag}{{}}, static_cast<vecops::vec::ElementOf<{tag}>>({self.scalar(value)}))"
    if value.op == "streaming_vector_ref":
      # The SME owner admits one streaming geometry and binds the named
      # register before projecting its validated expression.
      return value.data
    if value.op == "vector_ref":
      original, source_tag = value.data
      if self.same_register_tag(source_tag, tag):
        return original
      return f"vecops::vec::convert({tag}{{}}, {source_tag}{{}}, {original})"
    if dtype != DT.bool_ and dtype != self.tag_dtypes[tag]:
      own_tag = self.rebound_tag(dtype, tag)
      original = self.vector(value, own_tag, root_shape, coords, active, axis)
      name = self.unique("convert")
      self.line(f"auto {name} = vecops::vec::convert({tag}{{}}, {own_tag}{{}}, {original});")
      self.chunk_cache[key] = name
      return name
    if value.op == "intrinsic_result":
      return self.vector_register_result(value, tag, root_shape, coords, active, axis)
    if value.op == "block_intrinsic_result":
      lookup = (*key, active, tuple(root_shape), grid_tag)
      if lookup not in self.chunk_cache:
        self.chunk_cache[lookup] = self.vector_block_result(value, tag, root_shape, coords, active, axis, grid_tag=grid_tag)
      return self.chunk_cache[lookup]
    if value.op == "aes_key_schedule":
      return self.vector_aes_key_schedule(value, tag, root_shape, coords, active, axis)
    if (
      dtype == DT.bool_ and value.op in {"load", "gather"}
      and value.data.dtype == DT.bool_ and self.tag_dtypes[tag].is_floating
    ):
      # A bool byte belongs to the predicate domain. Widen it directly into
      # integer lanes of the consumer's width, then rebind the mask.
      integer_tag = self.rebound_tag(DT.DType(f"uint{self.tag_dtypes[tag].itemsize * 8}"), tag)
      predicate = self.vector(value, integer_tag, root_shape, coords, active, axis)
      result = self.unique("bool_memory_mask")
      self.line(f"auto {result} = vecops::vec::convert({tag}{{}}, {integer_tag}{{}}, {predicate});")
      self.chunk_cache[key] = result
      return result
    if dtype == DT.bool_ and value.op in {"load", "gather"} and value.data.dtype != DT.bool_:
      native = value.data.dtype
      source_tag = self.rebound_tag(native, tag)
      arguments = value.args
      if arguments:
        other = arguments[-1]
        if isinstance(other.type, I.TileType):
          other_type = I.shaped_type(native, other.type.shape, other.type)
        else:
          other_type = I.ScalarType(native)
        arguments = (*arguments[:-1], I.Expr(other_type, "cast", (other,)))
      proxy = I.Expr(I.shaped_type(native, value.type.shape, value.type), value.op, arguments, value.data)
      if id(value) in self.snapshots:
        self.snapshots[id(proxy)] = self.snapshots[id(value)]
      original = self.vector(proxy, source_tag, root_shape, coords, active, axis)
      name = self.unique("value_predicate")
      self.line(f"auto {name} = {self.value_predicate(tag, original, source_tag)};")
      self.chunk_cache[key] = name
      return name
    vcoords = self.coordinates(value.type.shape, root_shape, coords)
    primitive = self.primitive_vector(value, tag, root_shape, coords, active, axis)
    if primitive is not NotImplemented:
      name = self.unique("primitive")
      self.line(f"auto {name} = {primitive};")
      self.chunk_cache[key] = name
      return name
    if value.op == "packed_load":
      result = self.packed_vector(value, tag, root_shape, coords, active, axis)
      self.chunk_cache[key] = result
      return result
    if value.op == "dot":
      register = getattr(self, "dot_registers", {}).get(id(value))
      if register is None:
        raise TypeError("matrix result requires a fused rank-two store")
      self.chunk_cache[key] = register[1]
      return register[1]
    if value.op == "load":
      view = value.data
      own_coords = self.coordinates(view.shape, root_shape, coords)
      pointer = self.pointer(view, own_coords)
      if view.dtype == DT.bool_:
        # unsigned char aliases a bool object representation. The native
        # bool ABI uses bytes 0 and 1, so load_convert may use byte lanes.
        pointer = f"reinterpret_cast<const unsigned char*>({pointer})"
      view_axis = axis - (len(root_shape) - len(view.shape))
      for operand in value.args:
        if isinstance(operand.type, I.TileType):
          if len(operand.type.shape) > len(value.type.shape):
            raise TypeError("load mask/inactive value cannot exceed the loaded region's rank")
          for a, b in zip(reversed(operand.type.shape), reversed(value.type.shape)):
            if I.constant(a) != 1 and not self.same_geometry(a, b):
              self.line(f"vecops_dsl::check_broadcast({self.scalar(a)}, {self.scalar(b)});")
      broadcast = (
        view_axis < 0
        or I.constant(view.strides[view_axis]) == 0
        or self.fixed_tag_lanes.get(tag) == 1
        and str(active) == "1"
        and self.environment.target.architecture != "x86"
        or I.constant(view.shape[view_axis]) == 1
        and not self.same_geometry(view.shape[view_axis], root_shape[axis])
      )
      options, mask = self.memory_options(value.args[0] if value.args else None, tag, root_shape, coords, active, axis)
      options += self.conversion_layout_option()
      other = None
      if value.args:
        other = self.unique("inactive")
        inactive = self.vector(value.args[1], tag, root_shape, coords, active, axis)
        if dtype == DT.bool_:
          inactive = self.predicate_value(tag, inactive)
        self.line(f"auto {other} = {inactive};")
        options += f", vecops::vec::opt::merge({other})"
      if broadcast:
        expression = f"vecops::vec::fill({tag}{{}}, static_cast<vecops::vec::ElementOf<{tag}>>(*{pointer}))"
        if mask is not None:
          expression = f"vecops::vec::blend({tag}{{}}, {other}, {mask}, (vecops::vec::mask_any({tag}{{}}, {mask}) ? {expression} : {other}))"
      else:
        known_stride = I.constant(view.strides[view_axis])
        if known_stride == 1:
          expression = self.contiguous_load(view, tag, pointer, active, options)
        else:
          stride = self.scalar(view.strides[view_axis])
          strided = f"vecops::vec::load_convert({tag}{{}}, {pointer}, {options}, vecops::vec::opt::strided({stride}))"
          expression = strided
          if known_stride is None:
            contiguous = self.contiguous_load(view, tag, pointer, active, options)
            expression = f"(({stride}) == 1 ? {contiguous} : {strided})"
        if I.constant(view.shape[view_axis]) is None and not self.same_geometry(
          view.shape[view_axis], root_shape[axis]
        ):
          filled = f"vecops::vec::fill({tag}{{}}, static_cast<vecops::vec::ElementOf<{tag}>>(*{pointer}))"
          if mask is not None:
            filled = f"vecops::vec::blend({tag}{{}}, {other}, {mask}, (vecops::vec::mask_any({tag}{{}}, {mask}) ? {filled} : {other}))"
          expression = f"(({self.scalar(view.shape[view_axis])}) == 1 ? {filled} : {expression})"
      snapshot = self.snapshots.get(id(value))
      if snapshot is not None:
        saved, condition = snapshot
        saved_pointer = self.pointer(saved, own_coords)
        if saved.dtype == DT.bool_:
          saved_pointer = f"reinterpret_cast<const unsigned char*>({saved_pointer})"
        if not value.args and saved.dtype == view.dtype:
          # Select the address/layout, not between two complete load DAGs.
          # Identical snapshot/source strides keep contiguous loads contiguous
          # and let the C++ optimizer hoist invariant alias selection.
          base = self.snapshot_base_pointers.get((id(view), condition))
          if base is None:
            selected_pointer = f"({condition} ? {saved_pointer} : {pointer})"
          else:
            selected_pointer = self.pointer(view, own_coords, base=base)
            if view.dtype == DT.bool_:
              selected_pointer = f"reinterpret_cast<const unsigned char*>({selected_pointer})"
          if broadcast:
            expression = (
              f"vecops::vec::fill({tag}{{}}, static_cast<vecops::vec::ElementOf<{tag}>>(*{selected_pointer}))"
            )
          else:
            source_stride, saved_stride = view.strides[view_axis], saved.strides[view_axis]
            same_stride = I.same_expr(source_stride, saved_stride)
            selected_stride = (
              self.scalar(source_stride)
              if same_stride
              else f"({condition} ? {self.scalar(saved_stride)} : {self.scalar(source_stride)})"
            )
            extra = (
              ""
              if I.constant(source_stride) == I.constant(saved_stride) == 1
              else f", vecops::vec::opt::strided({selected_stride})"
            )
            expression = (
              f"vecops::vec::load_convert({tag}{{}}, {selected_pointer}, {options}{extra})"
              if extra else self.contiguous_load(view, tag, selected_pointer, active, options)
            )
            if I.constant(view.shape[view_axis]) is None and not self.same_geometry(
              view.shape[view_axis], root_shape[axis]
            ):
              filled = f"vecops::vec::fill({tag}{{}}, static_cast<vecops::vec::ElementOf<{tag}>>(*{selected_pointer}))"
              expression = f"(({self.scalar(view.shape[view_axis])}) == 1 ? {filled} : {expression})"
          if dtype == DT.bool_:
            expression = self.value_predicate(tag, expression)
          name = self.unique("v")
          self.line(f"auto {name} = {expression};")
          self.chunk_cache[key] = name
          return name
        # Snapshot already includes the original mask and inactive population.
        saved_options = (
          "vecops::vec::opt::unmasked" if getattr(self, "full_vector", False) else f"vecops::vec::opt::first({active})"
        )
        if broadcast:
          saved_value = f"vecops::vec::fill({tag}{{}}, *{saved_pointer})"
        elif I.constant(saved.strides[view_axis]) == 1:
          saved_value = self.contiguous_load(saved, tag, saved_pointer, active, saved_options)
        else:
          snapshot_stride = self.scalar(saved.strides[view_axis])
          saved_value = (
            f"vecops::vec::load_convert({tag}{{}}, {saved_pointer}, {saved_options}, vecops::vec::opt::strided({snapshot_stride}))"
          )
        expression = f"({condition} ? {saved_value} : {expression})"
      if dtype == DT.bool_:
        expression = self.value_predicate(tag, expression)
    elif value.op == "fill":
      expression = (
        f"vecops::vec::mfill({tag}{{}}, {self.scalar(value.args[0])})"
        if value.type.mask
        else (f"vecops::vec::fill({tag}{{}}, static_cast<vecops::vec::ElementOf<{tag}>>({self.scalar(value.args[0])}))")
      )
    elif value.op == "pointwise_prefix":
      end = self.scalar(value.args[0])
      start = vcoords[-1]
      uniform = f"vecops::vec::mfill({tag}{{}}, ({start}) < ({end}))"
      extent = value.type.shape[-1]
      if axis != len(root_shape) - 1 or I.constant(extent) == 1:
        expression = uniform
      else:
        expression = f"vecops::vec::mwhilelt({tag}{{}}, {start}, {end})"
        if I.constant(extent) is None and not self.same_geometry(extent, root_shape[-1]):
          expression = f"(({self.scalar(extent)}) == 1 ? {uniform} : {expression})"
    elif value.op == "arange":
      start = self.scalar(value.args[0])
      own_axis = value.data if value.data is not None else len(value.type.shape) - 1
      vector_axis = axis - (len(root_shape) - len(value.type.shape))
      operation = "iota" if own_axis == vector_axis else "fill"
      expression = f"vecops::vec::{operation}({tag}{{}}, static_cast<vecops::vec::ElementOf<{tag}>>(({start}) + ({vcoords[own_axis]})))"
    elif value.op == "bitreinterpret":
      if id(value) in self.prepared.register_programs:
        expression = self.geometry_vector(value, tag, root_shape, coords, active, axis)
      else:
        source = value.args[0]
        own_tag = self.rebound_tag(source.type.dtype, tag)
        original = self.vector(source, own_tag, root_shape, coords, active, axis)
        expression = f"vecops::vec::bitcast({tag}{{}}, {own_tag}{{}}, {original})"
    elif value.op == "assumed_value":
      return self.vector(value.args[0], tag, root_shape, coords, active, axis)
    elif value.op == "convert_policy":
      source = value.args[0]
      if value.data.unordered:
        self.validate_unordered_conversion(value, tag, coords, active)
      source_tag = self.rebound_tag(source.type.dtype, tag)
      original = self.vector(source, source_tag, root_shape, coords, active, axis)
      options = self.conversion_options(value.data)
      full = value.data.unordered or getattr(self, "full_vector", False) or self.full_fixed_access(tag, active)
      mask = None
      if len(value.args) > 1:
        mask = self.vector(value.args[1], tag, root_shape, coords, active, axis)
      if not full and (mask is not None or value.data.fits_destination):
        prefix = f"vecops::vec::mwhilelt({tag}{{}}, 0, {active})"
        mask = prefix if mask is None else f"vecops::vec::mask_and({tag}{{}}, {prefix}, {mask})"
      if mask is not None:
        mask_name = self.unique("convert_active")
        self.line(f"const auto {mask_name} = {mask};")
        options += f", vecops::vec::opt::masked({mask_name})"
      if len(value.args) == 3:
        merge = self.vector(value.args[2], tag, root_shape, coords, active, axis)
        merge_name = self.unique("convert_inactive")
        self.line(f"const auto {merge_name} = {merge};")
        options += f", vecops::vec::opt::merge({merge_name})"
      expression = f"vecops::vec::convert({tag}{{}}, {source_tag}{{}}, {original}{options})"
    elif value.op == "cast":
      source = value.args[0]
      if source.op == "load" and source.type.dtype == source.data.dtype and dtype != DT.bool_ and (not source.args or source.type.dtype != DT.bool_):
        # load_convert preserves lane count and avoids a memory-side temporary.
        proxy = I.Expr(I.TileType(dtype, value.type.shape), "load", source.args, source.data)
        if id(source) in self.snapshots:
          self.snapshots[id(proxy)] = self.snapshots[id(source)]
        expression = self.vector(proxy, tag, root_shape, coords, active, axis)
      elif source.type.dtype == dtype and (dtype == DT.bool_ or not source.type.mask):
        return self.vector(source, tag, root_shape, coords, active, axis)
      elif source.type.dtype == DT.bool_ or source.type.mask:
        source_tag = self.rebound_tag(source.type.dtype, tag)
        decision = self.vector(source, source_tag, root_shape, coords, active, axis)
        numeric = self.predicate_value(source_tag, decision)
        if dtype == DT.bool_:
          expression = self.value_predicate(tag, numeric, source_tag)
        elif source_tag == tag:
          expression = numeric
        else:
          expression = f"vecops::vec::convert({tag}{{}}, {source_tag}{{}}, {numeric})"
      elif dtype == DT.bool_:
        source_tag = self.rebound_tag(source.type.dtype, tag)
        original = self.vector(source, source_tag, root_shape, coords, active, axis)
        expression = self.value_predicate(tag, original, source_tag)
      else:
        source_tag = self.rebound_tag(source.type.dtype, tag)
        original = self.vector(source, source_tag, root_shape, coords, active, axis)
        expression = f"vecops::vec::convert({tag}{{}}, {source_tag}{{}}, {original})"
    elif value.op == "where":
      condition, a, b = value.args
      mask = self.vector(condition, tag, root_shape, coords, active, axis)
      x = self.vector(a, tag, root_shape, coords, active, axis)
      y = self.vector(b, tag, root_shape, coords, active, axis)
      expression = f"vecops::vec::blend({tag}{{}}, {y}, {mask}, {x})"
    elif value.op in {"eq", "ne"} and all(arg.type.is_predicate for arg in value.args):
      a, b = (self.vector(arg, tag, root_shape, coords, active, axis) for arg in value.args)
      difference = f"vecops::vec::mask_xor({tag}{{}}, {a}, {b})"
      expression = difference if value.op == "ne" else f"vecops::vec::mask_not({tag}{{}}, {difference})"
    elif value.op == "axis_reduce":
      from ....ir.iteration import AxisResult

      if isinstance(value.data, AxisResult):
        return self.axis_fold(value, tag, vcoords, active, axis, root_shape)
      reduction_axis, operation, unroll = value.data
      source = value.args[0]
      own_axis = axis - (len(root_shape) - len(value.type.shape))
      if own_axis < 0:
        raise TypeError("broadcast axis reductions require an explicit row loop")
      source_axis = own_axis + (reduction_axis <= own_axis)
      reduction_index = self.unique("reduction_axis")
      identity = self.identity(dtype, operation)
      banks = [self.unique("axis_acc") for _ in range(unroll)]
      for accumulator in banks:
        self.line(f"auto {accumulator} = vecops::vec::fill({tag}{{}}, {identity});")
      plan = self.prepared.axis(value, unroll)
      self.emitted_regions.append(plan)
      extent = self.scalar(source.type.shape[reduction_axis])
      self.line(f"vecops::nint_t {reduction_index} = 0;")
      self.opening(
        f"for (; vecops_dsl::full_group({reduction_index}, {extent}, 1, {unroll}); {reduction_index} += {unroll})"
      )
      coords = [
        vcoords[:reduction_axis] + (f"({reduction_index} + {slot})",) + vcoords[reduction_axis:]
        for slot in range(unroll)
      ]
      roots = self.emit_operations(plan, [tag] * unroll, coords, [active] * unroll, axis=source_axis)
      for slot, accumulator in enumerate(banks):
        self.line(f"{accumulator} = {self.reduction_step(tag, operation, accumulator, roots[0][slot])};")
      self.close()
      self.opening(f"for (; {reduction_index} < ({extent}); ++{reduction_index})")
      single = self.prepared.axis(value, 1)
      source_coords = vcoords[:reduction_axis] + (reduction_index,) + vcoords[reduction_axis:]
      roots = self.emit_operations(single, [tag], [source_coords], [active], axis=source_axis)
      self.line(f"{banks[0]} = {self.reduction_step(tag, operation, banks[0], roots[0][0])};")
      self.close()
      accumulator = banks[0]
      operation = self.reduction_merge(operation)
      for other in banks[1:]:
        self.line(f"{accumulator} = vecops::vec::{operation}({tag}{{}}, {accumulator}, {other});")
      self.chunk_cache[key] = accumulator
      return accumulator
    elif self.environment.implementations.get(value.op).lane_fallback:
      args = [self.vector(a, tag, root_shape, coords, active, axis) for a in value.args]
      name, lane = self.unique("lane_fallback"), self.unique("scalar_lane")
      self.line(f"auto {name} = vecops::vec::zeros({tag}{{}});")
      self.opening(f"for (vecops::nint_t {lane} = 0; {lane} < {active}; ++{lane})")
      arguments = ", ".join(f"vecops::vec::get({tag}{{}}, {a}, {lane})" for a in args)
      self.line(
        f"{name} = vecops::vec::set({tag}{{}}, {name}, {lane}, static_cast<vecops::vec::ElementOf<{tag}>>(vecops_dsl::{value.op}({arguments})));"
      )
      self.close()
      self.chunk_cache[key] = name
      return name
    else:
      wordwise = value.op == "wordwise_math"
      if value.op == "pointwise_call":
        operation, data = value.data.operation, value.data.options
      else:
        operation, data = value.data if wordwise else (value.op, value.data)
      definition = self.environment.operations.get(operation)
      implementation = self.environment.implementations.get(operation)
      op = implementation.vector_name
      if op is None:
        raise TypeError(f"no CPU vector implementation registered for {operation}")
      full = getattr(self, "full_vector", False)
      count_index = definition.pointwise.count_operand if definition.pointwise is not None else None
      args = [
        count_argument(a, self.scalar(a), value.args[0].type.dtype, operation)
        if i == count_index and isinstance(a.type, I.ScalarType)
        else self.vector(a, tag, root_shape, coords, active, axis)
        for i, a in enumerate(value.args)
      ]
      if operation in FUSED_SIGNS and value.type.dtype in {DT.float32, DT.float64}:
        expression = fused_vector(self, operation, data, tag, args, active, full)
        name = self.unique()
        self.line(f"auto {name} = {expression};")
        self.chunk_cache[key] = name
        return name
      if (
        not full and isinstance(data, PointwiseOptions) and data.assumptions
        and not data.masked and admits_zero(data.assumptions)
      ):
        # Keep a wordwise call when padding can be replaced with a legal input.
        args[0] = f"vecops_dsl::math_zero_inactive_lanes({tag}{{}}, {args[0]}, {active})"
        full = True
      options = vector_options(self, definition, implementation, data, tag, args, active, full)
      if isinstance(data, PointwiseOptions):
        # A masked or sliced call owns the entire tag's activation. The
        # wordwise helper only accepts compile-time/tag-independent options.
        wordwise &= not data.masked and (not data.assumptions or full)
        args = args[:definition.arity]
      if wordwise:
        operands = ", ".join([args[0], f"vecops::vec::{op}", *options])
        expression = f"vecops_dsl::math_words({tag}{{}}, {operands})"
        name = self.unique()
        self.line(f"auto {name} = {expression};")
        self.chunk_cache[key] = name
        return name
      if op == "identity":
        return args[0]
      expression = f"vecops::vec::{op}({tag}{{}}, {', '.join([*args, *options])})"
    name = self.unique()
    self.line(f"auto {name} = {expression};")
    self.chunk_cache[key] = name
    return name

  def rebound_tag(self, dtype, base):
    if dtype == DT.bool_ or dtype == self.tag_dtypes[base]:
      return base
    # Register and generic traversal aliases share physical geometry. Keep
    # casts canonical so an equivalent tag spelling never requires a scalar
    # get/set reconstruction or a different virtual register width.
    geometry = self.tag_geometry.get(base)
    if geometry is not None:
      scalable, extent = geometry
      if scalable:
        extent += dtype.itemsize.bit_length() - self.tag_dtypes[base].itemsize.bit_length()
      return self.state_tag(dtype, scalable, extent)
    tag = f"vecops::vec::Rebind<{CPP_TYPES[dtype]}, {base}>"
    self.tag_dtypes[tag] = dtype
    if base in self.fixed_tag_lanes:
      self.fixed_tag_lanes[tag] = self.fixed_tag_lanes[base]
    return tag

  def view_as_tag(self, dtype, base):
    """Keep physical bytes, scaling fixed-lane metadata with element width."""
    tag = f"vecops::vec::ViewAs<{CPP_TYPES[dtype]}, {base}>"
    self.tag_dtypes[tag] = dtype
    before, after = self.tag_dtypes[base].itemsize, dtype.itemsize
    if base in self.tag_geometry:
      scalable, extent = self.tag_geometry[base]
      self.tag_geometry[tag] = scalable, extent if scalable else extent * before // after
    if base in self.fixed_tag_lanes:
      self.fixed_tag_lanes[tag] = self.fixed_tag_lanes[base] * before // after
    return tag

  def emit_operations(self, region, tags, coords, active, *, axis=-1, full=False, reuse_projected=False, grid_tag=None):
    previous_cache, references = self.chunk_cache, {}
    grouped_caches = {}
    register_results = {}
    uses = {operation.index: 0 for operation in region.operations}
    for operation in region.operations:
      for index in operation.operands:
        if index is not None:
          uses[index] += 1
    for index in region.root_indices:
      if index is not None:
        uses[index] += 1
    # A single-use load fused into its cast has no separate vector result.
    # Decide this before printing the schedule: emitting both operations can
    # retain two gathers (and their mask effects) even when the first C++
    # local is unused. Masks/inactive operands keep their own scheduled uses.
    converting_loads = {}
    for operation in region.operations:
      if operation.opaque or operation.expression.op != "cast":
        continue
      source = operation.expression.args[0]
      source_index = operation.operands[0]
      if (
        source.op == "load"
        and source.type.dtype == source.data.dtype
        and source_index is not None
        and uses[source_index] == 1
        and id(source) not in self.materialized
        and id(source) not in self.reduction_materialized
      ):
        converting_loads[operation.index] = source_index
    fused_sources = frozenset(converting_loads.values())
    for operation in region.operations:
      if operation.index in fused_sources:
        continue
      shared = {}
      for slot, (base, c, count) in enumerate(zip(tags, coords, active)):
        tag = self.rebound_tag(operation.expression.type.dtype, base)
        if operation.expression.op == "intrinsic_result" and not operation.opaque:
          selected = operation.expression
          projection = selected.data
          group_key = projection.call, selected.args, slot
          if group_key not in register_results:
            arguments = tuple(
              self.vector_reference(region.operations[index].type, references[(index, slot)], base)
              if index is not None else argument
              for argument, index in zip(selected.args, operation.operands)
            )
            self.chunk_cache = {}
            invocation = I.Expr(operation.type, selected.op, arguments, projection)
            register_results[group_key] = self.emit_register_results(
              invocation, tag, region.shape, c, count, axis, guard=not full,
            )
          references[(operation.index, slot)] = register_results[group_key][projection.index]
          continue
        reuse_key = None
        if (
          reuse_projected
          and full
          and isinstance(operation.expression.type, I.TileType)
          and self.environment.operations.get(operation.expression).effects in {"none", "read"}
        ):
          projected = self.coordinates(operation.expression.type.shape, region.shape, c)
          reuse_key = tag, projected, count, axis
          if reuse_key in shared:
            references[(operation.index, slot)] = shared[reuse_key]
            continue
        name = self.unique("vector_value")
        if not full:
          is_mask = operation.type.is_predicate
          representation = "Mask" if is_mask else "Vec"
          self.line(f"vecops::vec::{representation}<{tag}> {name};")
          self.opening(f"if ({count} == 0)")
          zero = f"vecops::vec::mfill({tag}{{}}, false)" if is_mask else f"vecops::vec::zeros({tag}{{}})"
          self.line(f"{name} = {zero};")
          self.close()
          self.opening("else")
        # Grouped dot is opaque to the ordinary elementwise DAG scheduler.
        # Independent outputs may nevertheless share the exact captured
        # input expression in one full-vector lexical iteration. Keep this
        # cache per slot/geometry; conditional tail scopes cannot share it.
        if full and operation.opaque and operation.expression.op == "widening_dot":
          self.chunk_cache = grouped_caches.setdefault((slot, base, tuple(c), count, axis), {})
        else:
          self.chunk_cache = {}
        if operation.opaque:
          expression = operation.expression
        else:
          if operation.index in converting_loads:
            source = operation.expression.args[0]
            source_operation = region.operations[converting_loads[operation.index]]
            source_args = tuple(
              self.vector_reference(region.operations[index].type, references[(index, slot)], base)
              if index is not None
              else arg
              for arg, index in zip(source.args, source_operation.operands)
            )
            # Preserve the original lexical read's snapshot selection while
            # consuming the already scheduled mask and inactive registers.
            proxy = I.Expr(source.type, "load", source_args, source.data)
            if id(source) in self.snapshots:
              self.snapshots[id(proxy)] = self.snapshots[id(source)]
            args = (proxy,)
          else:
            args = tuple(
              self.vector_reference(region.operations[index].type, references[(index, slot)], base)
              if index is not None
              else arg
              for arg, index in zip(operation.expression.args, operation.operands)
            )
          expression = I.Expr(operation.type, operation.expression.op, args, operation.expression.data)
          if operation.native_math_words:
            expression = I.Expr(
              operation.type, "wordwise_math", args, (operation.expression.op, operation.expression.data)
            )
          if id(operation.expression) in self.snapshots:
            self.snapshots[id(expression)] = self.snapshots[id(operation.expression)]
        if expression.op == "block_intrinsic_result":
          value = self.vector(expression, tag, region.shape, c, count, axis, grid_tag=grid_tag)
        else:
          value = self.vector(expression, tag, region.shape, c, count, axis)
        if full:
          self.line(f"auto {name} = {value};")
        else:
          self.line(f"{name} = {value};")
          self.close()
        references[(operation.index, slot)] = name
        if reuse_key is not None:
          shared[reuse_key] = name
    roots = []
    for expression, index in zip(region.roots, region.root_indices):
      roots.append(
        [
          references[(index, slot)]
          if index is not None
          else self.vector(expression, self.rebound_tag(expression.type.dtype, tag), region.shape, c, a, axis)
          for slot, (tag, c, a) in enumerate(zip(tags, coords, active))
        ]
      )
    self.chunk_cache = previous_cache
    return roots

  def exact_vector_group(self, region, base, base_power, native_bytes, *, peel):
    if not native_bytes or peel or self.hardware_scope is not None or not region.full_chunks:
      return None
    fact = region.extent_fact
    extent = region.shape[-1]
    if extent.op == "literal" and type(extent.data) is int and 0 <= extent.data <= DT.int64.integer_max:
      fact = IntegerFacts(extent.data, extent.data)
    if fact is None or fact.lower < 0:
      return None
    native = native_bytes // region.dtype.itemsize
    lanes = native << base_power if base_power >= 0 else native >> -base_power
    if not lanes or not fact.multiple_of(lanes * region.unroll):
      return None

    # Also verify the compiled width. A standalone source consumer may build
    # the same lowering with a different width or scalable SVE.
    name = self.unique("exact_vector_groups")
    modulo = fact.constant if fact.constant is not None else fact.divisor
    residue = 0 if fact.constant is not None else fact.residue
    width = f"({self.vector_size(base)} * {region.unroll})"
    self.line("#if !defined(CPU_CAPABILITY_SVE) || defined(VECOPS_KERNEL_SVE_BYTES)")
    self.line(f"constexpr bool {name} = ({modulo}ULL % {width} == 0 && {residue}ULL % {width} == 0);")
    self.line("#else")
    self.line(f"constexpr bool {name} = false;")
    self.line("#endif")
    return name

  @validate_vector_region
  @scoped_stream_stores
  def traverse_region(self, region, callback, *, setup=None, finish=None, project_tail=None, restore_tail=None):
    """Print explicit Vector IR schedules, not recursively lowered tile bodies."""
    state_plan = self.state_region(region)
    if state_plan is not None:
      self.traverse_state_region(state_plan, region, callback, setup, finish)
      return
    alignment_plans = getattr(self.prepared, "aligned_stores", None)
    alignment = alignment_plans.get(id(region)) if alignment_plans else None
    peel_stores = (
      tuple(proof.destination for proof in alignment.proofs)
      if alignment is not None and setup is None and finish is None else ()
    )
    peel_store = peel_stores[0] if peel_stores else None
    target = self.environment.codegen_target
    native_bytes = (self.environment.vector_state.sve_bytes if target.isa in {"sve", "sme"}
                    else (target.vector_bits or 0) // 8 if target.isa in {"avx", "avx2", "avx512"} else 0)
    extent = I.constant(region.shape[0]) if len(region.shape) == 1 else None
    words = 0
    if (native_bytes and type(extent) is int and extent > 0 and region.rebind_headroom == 0
        and peel_store is None and self.hardware_scope is None):
      count, remainder = divmod(extent * region.dtype.itemsize, native_bytes)
      if remainder == 0 and (count == 1 and region.base_power == 0 or region.initializations and 0 < count <= 4):
        words = count
    variants = ([(0, 0, tuple(VectorGroup(i, 1, 0) for i in range(words)))] if words else
                [(power, region.base_power, region.groupings[power]) for power in sorted(region.groupings, reverse=True)])
    # The least permissive CPU backend allows four native words (pow=2).
    # A grouped byte dot with an FP64 producer needs additional input lanes,
    # so even a pow=0 result may require a fractional-word fallback.
    fallback_power = min(0, 2 - region.rebind_headroom)
    if not words and region.base_power > fallback_power:
      from ....ir.vector import group_vectors

      variants.append((None, fallback_power, group_vectors(region.unroll, fallback_power, fallback_power)))
    for variant, (power, base_power, groups) in enumerate(variants):
      conditional = not words and power is not None and (power > 0 or region.base_power > fallback_power)
      if conditional:
        self.line(f"#{'if' if variant == 0 else 'elif'} VEC_MAX_POW >= {base_power + power + region.rebind_headroom}")
      elif variant:
        self.line("#else")
      base = self.unique("base_tag")
      self.tag_dtypes[base] = region.dtype
      self.tag_geometry[base] = True, base_power
      self.line(f"using {base} = vecops::vec::ScalableTag<{CPP_TYPES[region.dtype]}, {base_power}>;")
      tags = []
      for group in groups:
        tag = self.unique("group_tag")
        self.tag_dtypes[tag] = region.dtype
        self.tag_geometry[tag] = True, group.power
        self.line(f"using {tag} = vecops::vec::ScalableTag<{CPP_TYPES[region.dtype]}, {group.power}>;")
        tags.append(tag)
      state = setup(tags) if setup else None
      exact_groups = None if words else self.exact_vector_group(
        region, base, base_power, native_bytes, peel=peel_store is not None
      )
      full_end = None
      if (
        self.environment.codegen_target.architecture == "x86"
        and region.full_chunks
        and peel_store is None
        and not words
        and not (region.single_chunk and base_power == region.base_power and len(groups) == 1)
      ):
        # x86 has an invariant physical width. Compute the complete-vector
        # endpoint once, instead of repeating widened arithmetic in the loop.
        # Widen before multiplying: an oversized step executes no full body,
        # and every executed induction update remains at most this endpoint.
        # Keep VLA targets on the comparison form, avoiding runtime division.
        full_end = self.unique("full_end")
        bound = self.scalar(region.shape[-1])
        step = f"(static_cast<__int128>({self.vector_size(base)}) * {region.unroll})"
        self.line(
          f"const vecops::nint_t {full_end} = ({bound}) > 0 ? static_cast<vecops::nint_t>(static_cast<__int128>({bound}) - static_cast<__int128>({bound}) % {step}) : 0; /* invariant complete-vector bound */"
        )
      coordinates = []
      for extent in region.shape[:-1]:
        coordinate = self.unique("axis")
        if region.outer_unroll == 1:
          self.line("#if defined(__clang__)")
          self.line("#pragma clang loop unroll(disable)")
          self.line("#elif defined(__GNUC__)")
          self.line("#pragma GCC unroll 1")
          self.line("#endif")
        self.opening(f"for (vecops::nint_t {coordinate} = 0; {coordinate} < ({self.scalar(extent)}); ++{coordinate})")
        coordinates.append(coordinate)
      coordinate = self.unique("lane")
      stop = self.scalar(region.shape[-1])

      def body(
        full,
        groups=groups,
        tags=tags,
        coordinate=coordinate,
        base=base,
        coordinates=coordinates,
        stop=stop,
        state=state,
      ):
        old_full = getattr(self, "full_vector", False)
        self.full_vector = full
        coords, active = [], []
        for group, tag in zip(groups, tags):
          chunk = coordinate if group.first == 0 else f"({coordinate} + {group.first} * {self.vector_size(base)})"
          coords.append(tuple(coordinates) + (chunk,))
          count = self.unique("active")
          value = (
            self.vector_size(tag)
            if full
            else f"vecops_dsl::clamp_value<vecops::nint_t>(({stop}) - {chunk}, 0, {self.vector_size(tag)})"
          )
          self.line(f"const auto {count} = {value};")
          active.append(count)
        previous_cache = self.chunk_cache
        try:
          with self.pointwise_layout(region, groups, full=full):
            # A regular (unpeeled) traversal starts at zero and advances in
            # multiples of the base Tag. Block operations can use that proof
            # to omit the projection/alignment fallback from the hot body.
            roots = self.emit_operations(
              region, tags, coords, active, full=full, grid_tag=base if peel_store is None else None
            )
            self.chunk_cache = {}
            callback(tags, coords, active, roots, state)
        finally:
          self.chunk_cache = previous_cache
          self.full_vector = old_full

      if words:
        self.line(f"const vecops::nint_t {coordinate}=0; /* exact native-word extent */")
        body(True)
      elif region.single_chunk and base_power == region.base_power and len(groups) == 1:
        # The surrounding SIMD loop already strip-mined this exact vector.
        # Legal oversize fallbacks still use the ordinary streaming traversal.
        self.line(f"const vecops::nint_t {coordinate}=0; /* proven local SIMD chunk */")
        extent = region.shape[-1]
        full = (
          extent.op == "lanes"
          and extent.data[1] + region.dtype.itemsize.bit_length() - extent.data[0].itemsize.bit_length()
          == base_power
        )
        body(full)
      elif region.full_chunks:
        self.line(f"vecops::nint_t {coordinate} = 0;")
        if peel_store is not None:
          alignment_tag = self.unique("alignment_tag")
          self.tag_dtypes[alignment_tag] = region.dtype
          self.tag_geometry[alignment_tag] = True, 0
          self.line(f"using {alignment_tag} = vecops::vec::ScalableTag<{CPP_TYPES[region.dtype]}, 0>;")
          address = self.unique("row_address")
          prefix = self.unique("aligned_prefix")
          pointer = self.pointer(peel_store, tuple(coordinates) + ("0",))
          element_bytes = f"sizeof({CPP_TYPES[region.dtype]})"
          alignment_bytes = f"({self.vector_size(alignment_tag)} * {element_bytes})"
          self.line(f"const auto {address} = reinterpret_cast<std::uintptr_t>({pointer});")
          compatible = [f"{address} % {element_bytes} == 0"]
          for destination in peel_stores[1:]:
            other = self.unique("row_address")
            pointer = self.pointer(destination, tuple(coordinates) + ("0",))
            self.line(f"const auto {other} = reinterpret_cast<std::uintptr_t>({pointer});")
            compatible.append(f"{other} % {alignment_bytes} == {address} % {alignment_bytes}")
          self.line(f"const vecops::nint_t {prefix} = {' && '.join(compatible)} ? std::min<vecops::nint_t>(({stop}), (({alignment_bytes} - {address} % {alignment_bytes}) % {alignment_bytes}) / {element_bytes}) : 0;")
          self.opening(f"if ({prefix} > 0) /* alignment prologue */")
          body(False, stop=prefix)
          self.close()
          self.line(f"{coordinate} = {prefix};")
          full_end = self.unique("aligned_full_end")
          self.line(f"const vecops::nint_t {full_end} = static_cast<vecops::nint_t>(static_cast<__int128>({stop}) - (static_cast<__int128>({stop}) - {prefix}) % (static_cast<__int128>({self.vector_size(base)}) * {region.unroll}));")
        condition = (
          f"{coordinate} < {full_end}"
          if full_end is not None
          else f"vecops_dsl::full_vectors({coordinate}, {stop}, {self.vector_size(base)}, {region.unroll})"
        )
        self.opening(
          f"for (; {condition}; {coordinate} += {region.unroll} * {self.vector_size(base)}) /* full vector groups */"
        )
        body(True)
        self.close()
        if exact_groups is not None:
          self.opening(f"if constexpr (!{exact_groups})")
        self.opening(f"if ({coordinate} < ({stop})) /* masked vector tail */")
        fragments = region.native_tails.get(power)
        if fragments and (setup is None or project_tail is not None and restore_tail is not None):
          tail_tag = self.unique("tail_tag")
          self.tag_dtypes[tail_tag] = region.dtype
          self.tag_geometry[tail_tag] = True, fragments[0].power
          self.line(
            f"using {tail_tag} = vecops::vec::ScalableTag<{CPP_TYPES[region.dtype]}, {fragments[0].power}>; /* native-word masked remainder */"
          )
          tail_tags = tuple(tail_tag for _ in fragments)
          tail_groups = tuple(VectorGroup(fragment.first, 1, fragment.power) for fragment in fragments)
          tail_state = project_tail(tags, state, tail_tags, fragments) if project_tail else None
          body(False, groups=tail_groups, tags=tail_tags, base=tail_tag, state=tail_state)
          if restore_tail:
            restore_tail(tags, state, tail_tags, fragments, tail_state)
        else:
          body(False)
        self.close()
        if exact_groups is not None:
          self.close()
      else:
        self.opening(
          f"for (vecops::nint_t {coordinate} = 0; {coordinate} < ({stop}); {coordinate} += {region.unroll} * {self.vector_size(base)})"
        )
        body(False)
        self.close()
      for _ in region.shape[:-1]:
        self.close()
      if finish:
        finish(tags, state)
    if len(variants) > 1:
      self.line("#endif")

  def reduction(self, expression):
    result, = self.reductions((expression,), plan=self.vector_ir.plans.get(id(expression)))
    return result

  @staticmethod
  def reduction_merge(operation):
    return "add" if operation == "sum_squares" else operation

  @staticmethod
  def reduction_step(tag, operation, accumulator, value):
    if operation == "sum_squares":
      return f"vecops::vec::fmadd({tag}{{}}, {value}, {value}, {accumulator})"
    return f"vecops::vec::{operation}({tag}{{}}, {accumulator}, {value})"

  def axis_fold(self, value, tag, vcoords, active, axis, root_shape):
    fold = value.data.fold
    key = ("axis_fold", id(fold), tag, tuple(vcoords), active, axis)
    if key in self.chunk_cache:
      return self.chunk_cache[key][value.data.index]
    own_axis = axis - (len(root_shape) - len(value.type.shape))
    if own_axis < 0:
      raise TypeError("broadcast axis folds require an explicit row loop")
    source_axis = own_axis + (fold.axis <= own_axis)
    index = self.unique("fold_axis")
    banks = [[self.unique("axis_acc") for _ in range(fold.unroll)] for _ in fold.sources]
    for op, accumulators in zip(fold.operations, banks):
      for accumulator in accumulators:
        self.line(f"auto {accumulator}=vecops::vec::fill({tag}{{}}, {self.identity(value.type.dtype, op)});")
    extent = self.scalar(fold.sources[0].type.shape[fold.axis])
    self.line(f"vecops::nint_t {index}=0;")
    self.opening(
      f"for (;vecops_dsl::full_group({index},{extent},1,{fold.unroll});{index}+={fold.unroll}) /* fused axis fold */"
    )
    coords = [vcoords[: fold.axis] + (f"({index}+{slot})",) + vcoords[fold.axis :] for slot in range(fold.unroll)]
    plan = self.prepared.axis(value, fold.unroll)
    self.emitted_regions.append(plan)
    roots = self.emit_operations(plan, [tag] * fold.unroll, coords, [active] * fold.unroll, axis=source_axis)
    for r, op in enumerate(fold.operations):
      for slot, accumulator in enumerate(banks[r]):
        self.line(f"{accumulator}={self.reduction_step(tag, op, accumulator, roots[r][slot])};")
    self.close()
    self.opening(f"for (;{index}<({extent});++{index})")
    coords = vcoords[: fold.axis] + (index,) + vcoords[fold.axis :]
    single = self.prepared.axis(value, 1)
    roots = self.emit_operations(single, [tag], [coords], [active], axis=source_axis)
    for r, op in enumerate(fold.operations):
      self.line(f"{banks[r][0]}={self.reduction_step(tag, op, banks[r][0], roots[r][0])};")
    self.close()
    for op, accumulators in zip(fold.operations, banks):
      op = self.reduction_merge(op)
      for other in accumulators[1:]:
        self.line(f"{accumulators[0]}=vecops::vec::{op}({tag}{{}},{accumulators[0]},{other});")
    results = tuple(a[0] for a in banks)
    self.chunk_cache[key] = results
    return results[value.data.index]

  def reductions(self, expressions, *, plan=None, stores=()):
    """Emit reductions in ordinary lexical scopes, preserving local invariants.

    A by-reference IIFE can be outlined by the C++ compiler and hide immutable
    tensor metadata/scalars behind aliasable capture memory. Explicit result
    locals avoid that boundary and permit loop-invariant code motion.
    """
    sources = [expression.args[0] for expression in expressions]
    dtype = sources[0].type.dtype
    results = tuple(self.unique("reduction_result") for _ in expressions)
    for result, expression in zip(results, expressions, strict=True):
      self.line(f"{CPP_TYPES[expression.type.dtype]} {result}{{}};")
    materializing = {}
    for source in sources:
      cached = self.ir.materializations.get(id(source))
      if cached is not None and id(source) not in self.materialized and id(source) not in materializing:
        condition = self.unique(f"{cached.storage}_enabled")
        count = ", ".join(self.scalar(v) for v in cached.shape)
        lanes = self.vector_size(f"vecops::vec::ScalableTag<{CPP_TYPES[cached.dtype]}, 0>")
        self.line(f"const bool {condition} = {self.checked_shape(count)} >= 4 * {lanes};")
        self.opening(f"if ({condition})")
        self.allocate_buffer(cached.dtype, cached.storage, cached.shape)
        self.close()
        materializing[id(source)] = (cached, condition)
    self.opening("/* reduction region: no capture boundary */")
    plan = plan or self.prepared.reduction(expressions, stores)
    operations = [effect.operation for effect in plan.initializations]
    for store in stores:
      self.check_store(store)

    def setup(tags):
      banks = [[self.unique("acc") for _ in tags] for _ in expressions]
      for accumulators, op in zip(banks, operations):
        for accumulator, tag in zip(accumulators, tags):
          self.line(f"auto {accumulator} = vecops::vec::fill({tag}{{}}, {self.identity(dtype, op)});")
      return banks

    def update(tags, coordinates, active, roots, banks):
      for effect in plan.effects:
        if effect.kind != "accumulate":
          continue
        source_index = effect.value_root
        source, accumulators, op = sources[source_index], banks[effect.index], effect.operation
        for slot, (tag, coords, count) in enumerate(zip(tags, coordinates, active)):
          value = roots[source_index][slot]
          cached_plan = materializing.get(id(source))
          if cached_plan is not None:
            cached, condition = cached_plan
            full = getattr(self, "full_vector", False)
            # Full traversal groups already prove a positive, in-bounds
            # physical extent. A first(count) option unnecessarily constructs
            # a multiword SVE predicate, whose tuple accessors may require
            # out-of-line calls across an ISA target boundary.
            self.opening(f"if ({condition})" if full else f"if ({condition} && {count} > 0)")
            memory_option = "vecops::vec::opt::unmasked" if full else f"vecops::vec::opt::first({count})"
            self.line(
              f"vecops::vec::store_convert({tag}{{}}, {self.pointer(cached, coords)}, {value}, {memory_option});"
            )
            self.close()
            self.reduction_materialized[id(source)] = (cached, condition)
          # A full vector group has no inactive lane. Besides an unnecessary
          # select, constructing a multiword SVE predicate can introduce ABI
          # helper calls and spills on otherwise call-free reduction sweeps.
          # Tail vectors still need the operation's identity, even when a
          # load happens to zero-fill its own inactive lanes: e.g. max/min
          # identities are not zero, and later elementwise ops may change it.
          masked = value
          if not getattr(self, "full_vector", False):
            masked = self.unique("masked")
            self.line(
              f"auto {masked} = vecops::vec::blend({tag}{{}}, vecops::vec::fill({tag}{{}}, {self.identity(dtype, op)}), vecops::vec::mwhilelt({tag}{{}}, 0, {count}), {value});"
            )
          accumulator = accumulators[slot]
          self.line(f"{accumulator} = {self.reduction_step(tag, op, accumulator, masked)};")
      self.write_effects(plan, tags, coordinates, active, roots)

    def finish(tags, banks):
      for effect in plan.finalizations:
        accumulators, op = banks[effect.index], self.reduction_merge(effect.operation)
        if (op == "add" and len(tags) > 1 and all(self.tag_geometry[tag] == (True, 0) for tag in tags)
            and len(plan.shape) == 1 and I.constant(plan.shape[0]) is not None):
          merged = accumulators[0]
          for part in accumulators[1:]:
            name = self.unique("acc_merge")
            self.line(f"auto {name} = vecops::vec::add({tags[0]}{{}}, {merged}, {part});")
            merged = name
          self.line(f"{results[effect.index]} = vecops::vec::reduce_add({tags[0]}{{}}, {merged});")
          continue
        parts = [f"vecops::vec::reduce_{op}({tag}{{}}, {acc})" for tag, acc in zip(tags, accumulators)]
        combined = parts[0]
        for part in parts[1:]:
          if op == "add":
            combined = f"({combined} + {part})"
          elif self.environment.codegen_target.architecture == "arm":
            combined = f"vecops_dsl::{op}_value({combined}, {part})"
          else:
            combined = f"std::{op}({combined}, {part})"
        self.line(f"{results[effect.index]} = {combined};")

    def project_tail(tags, banks, tail_tags, fragments):
      projected = []
      for accumulators in banks:
        parts = []
        for fragment in fragments:
          tag, value = tags[fragment.parent], accumulators[fragment.parent]
          for upper in fragment.path:
            value = f"vecops::vec::{'upper' if upper else 'lower'}({tag}{{}}, {value})"
            tag = f"vecops::vec::Half<{tag}>"
          name = self.unique("tail_acc")
          self.line(f"auto {name} = {value};")
          parts.append(name)
        projected.append(parts)
      return projected

    def restore_tail(tags, banks, tail_tags, fragments, projected):
      for accumulators, parts in zip(banks, projected):
        for parent, (tag, accumulator) in enumerate(zip(tags, accumulators)):
          leaves = {fragment.path: part for fragment, part in zip(fragments, parts) if fragment.parent == parent}

          def join(tag, path=(), leaves=leaves):
            if path in leaves:
              return leaves[path]
            half = f"vecops::vec::Half<{tag}>"
            low, high = join(half, (*path, False)), join(half, (*path, True))
            name = self.unique("tail_join")
            self.line(f"auto {name} = vecops::vec::concat({tag}{{}}, {low}, {high});")
            return name

          self.line(f"{accumulator} = {join(tag)};")

    self.traverse_region(plan, update, setup=setup, finish=finish, project_tail=project_tail, restore_tail=restore_tail)
    self.close()
    return results

  def identity(self, dtype, op):
    cpp = CPP_TYPES[dtype]
    if self.reduction_merge(op) == "add":
      return f"{cpp}{{}}"
    if dtype.is_floating:
      return ("-" if op == "max" else "") + f"vecops_dsl::infinity<{cpp}>"
    return f"vecops_dsl::{'lowest' if op == 'max' else 'highest'}<{cpp}>"
