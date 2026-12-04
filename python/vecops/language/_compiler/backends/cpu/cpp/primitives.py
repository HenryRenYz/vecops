# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Register and indexed-memory terminal lowering; never arrays of Vec/Mask."""

from ..... import _dtype as DT
from .... import ir as I
from ....analysis.projection import complete_grouped_prefix, scalar_memory_projection
from ....ir.traversal import walk_unique
from ..capabilities import CPP_TYPES


class PrimitivesEmitter:
  def prefetch(self, statement):
    view = statement.view
    condition = " && ".join(f"({self.scalar(n)})>0" for n in view.shape) or "true"
    self.opening(f"if ({condition})")
    self.line(
      f"vecops::vec::prefetch(vecops::vec::FixedTag<{CPP_TYPES[view.dtype]}, 1>{{}}, {self.pointer(view)}, vecops::vec::mem::prefetch_{statement.level.lower()}, vecops::vec::mem::prefetch_{'read' if statement.intent == 'read' else 'write'}, vecops::vec::mem::prefetch_{'keep' if statement.temporal else 'stream'});"
    )
    self.close()

  def element_at(self, value):
    source, *indices = value.args
    projected = scalar_memory_projection(
      source, indices, blocked=self.materialized.keys() | self.reduction_materialized.keys()
    )
    if projected is not None:
      load, coordinates, casts = projected
      coords = tuple(self.scalar(v) for v in coordinates)
      pointer = self.pointer(load.data, coords)
      snapshot = self.snapshots.get(id(load))
      if snapshot is not None and snapshot[0].dtype == load.data.dtype:
        saved, condition = snapshot
        pointer = f"({condition} ? {self.pointer(saved, coords)} : {pointer})"
      scalar = self.scalar_convert(load.type.dtype, f"*{pointer}", load.data.dtype)
      if snapshot is not None and snapshot[0].dtype != load.data.dtype:
        # A captured converting load stores compute elements. Its source
        # still has the memory dtype: select converted values, since these
        # pointers have different types (and different element widths).
        saved, condition = snapshot
        captured = self.scalar_convert(load.type.dtype, f"*{self.pointer(saved, coords)}", saved.dtype)
        scalar = f"({condition} ? {captured} : {scalar})"
      source_dtype = load.type.dtype
      for dtype in casts:
        scalar = self.scalar_convert(dtype, scalar, source_dtype)
        source_dtype = dtype
      return scalar
    coords = tuple(self.scalar(v) for v in indices)
    dtype = DT.uint8 if source.type.dtype == DT.bool_ else source.type.dtype
    tag = self.state_tag(dtype, False, 1)
    result = self.vector(source, tag, source.type.shape, coords, "1")
    return f"vecops::vec::get({tag}{{}}, {result}, 0)"

  def widening_dot_vector(self, value, tag, own_coords, active, traversal_extent=None):
    # The operation changes lane geometry: each output consumes a complete
    # byte-span group, with absent source lanes contributing zero. Retain
    # a full-vector proof only when each output has a complete source group.
    group, preserve = value.data
    source_coords = (f"(({own_coords[0]}) * {group})",)
    previous_full = getattr(self, "full_vector", False)
    # Scalable SIMD widths are multiples of 16 bytes, including SVE's
    # minimum VL. Do not derive this fact from a cost-only target override.
    lane_multiple = self.fixed_tag_lanes.get(tag, 1)
    geometry = self.tag_geometry.get(tag)
    target = self.environment.codegen_target
    if (
      geometry
      and geometry[0]
      and (
        target.architecture == "x86"
        and target.isa in {"avx", "avx2", "avx512"}
        or target.architecture == "arm"
        and target.isa in {"neon", "sve", "sme"}
      )
    ):
      minimum_bytes = 16
      power = geometry[1]
      lane_multiple = max(1, (minimum_bytes << max(0, power)) // (value.type.dtype.itemsize << max(0, -power)))
    operands, tags = [], []
    try:
      self.full_vector = False
      for source in value.args[:2]:
        source_extent = I.constant(source.type.shape[0])
        # The typed operation has ceildiv(K, group) output elements.
        # With K divisible by group, a complete output traversal cannot
        # reach a partial source group. Do not require ceildiv to have
        # been folded to a literal in the scalar metadata IR.
        exact_domain = traversal_extent is not None and (
          I.same_expr(traversal_extent, value.type.shape[0])
          or type(source_extent) is int
          and I.constant(traversal_extent) == (source_extent + group - 1) // group
        )
        full_source = (
          previous_full
          and type(source_extent) is int
          and (
            source_extent % group == 0 or exact_domain and complete_grouped_prefix(source_extent, group, lane_multiple)
          )
        )
        self.full_vector = full_source
        source_tag = self.view_as_tag(source.type.dtype, tag)
        count = f"vecops_dsl::clamp_value<vecops::nint_t>(({self.scalar(source.type.shape[0])}) - ({source_coords[0]}), 0, ({active}) * {group})"
        # VLA SVE FixedTag supports at most 16 bytes. A one-result byte
        # contraction can still evaluate four FP64 producer lanes (32 B).
        # Materialize only those exceptional fixed-tag inputs lane by lane;
        # scalable full groups retain their legalized vector traversal.
        fixed_lanes = self.fixed_tag_lanes.get(source_tag)
        wide_fixed_producer = (
          self.environment.target.architecture == "arm"
          and fixed_lanes is not None
          and any(
            isinstance(node.type, I.TileType) and fixed_lanes * node.type.dtype.itemsize > 16
            for node in walk_unique(source)
          )
        )
        if wide_fixed_producer:
          operand, lane = self.unique("dot_fixed_input"), self.unique("dot_fixed_lane")
          self.line(f"auto {operand} = vecops::vec::zeros({source_tag}{{}});")
          self.opening(f"for (vecops::nint_t {lane}=0; {lane}<({count}); ++{lane})")
          index = I.Expr(I.ScalarType(DT.int64), "raw", data=f"(({source_coords[0]}) + {lane})")
          scalar = self.element_at(I.Expr(I.ScalarType(source.type.dtype), "element_at", (source, index)))
          self.line(f"{operand} = vecops::vec::set({source_tag}{{}}, {operand}, {lane}, {scalar});")
          self.close()
        else:
          operand = self.vector(source, source_tag, source.type.shape, source_coords, count, 0)
        # A transformed producer can turn masked-load zeros into nonzeros.
        # Sanitize its final value, rather than just the underlying load.
        if full_source:
          operands.append(operand)
          tags.append(source_tag)
          continue
        sanitized = self.unique("dot_input")
        self.line(
          f"auto {sanitized} = vecops::vec::blend({source_tag}{{}}, vecops::vec::zeros({source_tag}{{}}), vecops::vec::mwhilelt({source_tag}{{}}, 0, {count}), {operand});"
        )
        operands.append(sanitized)
        tags.append(source_tag)
    finally:
      self.full_vector = previous_full
    if len(value.args) == 3:
      acc = value.args[2]
      operands.append(self.vector(acc, tag, value.type.shape, own_coords, active, 0))
    if (preserve if preserve is not None else self.preserve_bf16_dot_subnormals) and value.type.dtype == DT.float32 and all(
      source.type.dtype == DT.bfloat16 for source in value.args[:2]
    ):
      operands.append("vecops::vec::opt::fp::preserve_subnormals")
    return f"vecops::vec::widening_dot({tag}{{}}, {tags[0]}{{}}, {tags[1]}{{}}, {', '.join(operands)})"

  def primitive_vector(self, value, tag, shape, coords, active, axis):
    family = self.environment.operations.get(value).family
    if family == "lane_sequence":
      return self.lane_sequence_vector(value, tag, shape, coords, axis)
    if family == "register_update":
      return self.register_update_vector(value, tag, shape, coords, active, axis)
    if family == "register_shuffle":
      return self.indexed_local_shuffle(value, tag, shape, coords, active, axis)
    if family == "sve_register":
      if self.environment.codegen_target.isa not in {"sve", "sme"}:
        raise TypeError("ordinary SVE register operations require an SVE compilation target")
      if value.op == "sve.iota":
        own_coords = self.coordinates(value.type.shape, shape, coords)
        own_axis = axis - (len(shape) - len(value.type.shape))
        start = f"static_cast<{CPP_TYPES[value.type.dtype]}>({own_coords[0]})"
        if own_axis < 0:
          return f"vecops::vec::fill({tag}{{}}, {start})"
        return f"vecops::vec::iota({tag}{{}}, {start})"
      operands, tags = [], []
      for source in value.args:
        own_tag = f"vecops::vec::ScalableTag<{CPP_TYPES[source.type.dtype]}, 0>"
        self.tag_dtypes[own_tag] = source.type.dtype
        tags.append(own_tag)
        operands.append(self.vector(source, own_tag, source.type.shape, ("0",), f"vecops::vec::size({own_tag}{{}})", 0))
      operation = value.op.removeprefix("sve.")
      own_tag = f"vecops::vec::ScalableTag<{CPP_TYPES[value.type.dtype]}, 0>"
      self.tag_dtypes[own_tag] = value.type.dtype
      self.tag_geometry[own_tag] = True, 0
      if operation == "mmla":
        call = f"vecops::vec::sve::mmla({own_tag}{{}}, {tags[0]}{{}}, {tags[1]}{{}}, {', '.join(operands)})"
      else:
        template = f"<{value.data}>" if value.data is not None else ""
        call = f"vecops::vec::sve::{operation}{template}({tags[0]}{{}}, {', '.join(operands)})"
      own_coords = self.coordinates(value.type.shape, shape, coords)
      if self.same_register_tag(tag, own_tag) and own_coords == ("0",):
        return call
      # Scratch placement or a differently shaped consumer may request a
      # prefix/multiword/broadcast traversal. Compute the ISA word once, then
      # project its real lanes; never disguise one native word as many words.
      word, result, lane = self.unique("sve_word"), self.unique("sve_projected"), self.unique("sve_lane")
      self.line(f"auto {word} = {call};")
      self.line(f"auto {result} = vecops::vec::zeros({tag}{{}});")
      self.opening(f"for (vecops::nint_t {lane}=0; {lane}<({active}); ++{lane})")
      own_axis = axis - (len(shape) - len(value.type.shape))
      index = own_coords[0] if own_axis < 0 else f"(({own_coords[0]}) + {lane})"
      self.opening(f"if (({index}) >= 0 && ({index}) < vecops::vec::size({own_tag}{{}}))")
      self.line(
        f"{result} = vecops::vec::set({tag}{{}}, {result}, {lane}, vecops::vec::get({own_tag}{{}}, {word}, {index}));"
      )
      self.close()
      self.close()
      return result
    if value.op == "convert_lane":
      return self.lane_conversion_vector(value, tag, shape, coords, active, axis)
    if value.op == "widening_dot":
      own_coords = self.coordinates(value.type.shape, shape, coords)
      own_axis = axis - (len(shape) - len(value.type.shape))

      def broadcast():
        # Grouping happens before broadcasting. Repeat the selected grouped
        # scalar when the consumer vectorizes another axis or a singleton.
        index = I.Expr(I.ScalarType(DT.int64), "raw", data=own_coords[0])
        scalar = self.element_at(I.Expr(I.ScalarType(value.type.dtype), "element_at", (value, index)))
        return f"vecops::vec::fill({tag}{{}}, {scalar})"

      if own_axis < 0 or (I.constant(value.type.shape[0]) == 1 and not I.same_expr(value.type.shape[0], shape[axis])):
        return broadcast()
      if I.constant(value.type.shape[0]) is None and not I.same_expr(value.type.shape[0], shape[axis]):
        return self.conditional_vector(
          value.type,
          tag,
          f"({self.scalar(value.type.shape[0])}) == 1",
          broadcast,
          lambda: self.widening_dot_vector(value, tag, own_coords, active, shape[axis]),
        )
      return self.widening_dot_vector(value, tag, own_coords, active, shape[axis])
    if value.op == "bitreinterpret":
      if id(value) in self.prepared.register_programs:
        return self.geometry_vector(value, tag, shape, coords, active, axis)
      return NotImplemented  # Same-width elementwise spelling is in vector().
    if self.environment.operations.get(value).family == "register_geometry":
      return self.geometry_vector(value, tag, shape, coords, active, axis)
    if value.op == "gather":
      saved = self.snapshots.get(id(value))
      if saved is not None:
        name = self.unique("indexed_saved")
        representation = "Mask" if value.type.dtype == DT.bool_ else "Vec"
        self.line(f"vecops::vec::{representation}<{tag}> {name};")
        cache = dict(self.chunk_cache)
        self.opening(f"if ({saved[1]})")
        self.line(
          f"{name} = {self.vector(I.Expr(value.type, 'load', data=saved[0]), tag, shape, coords, active, axis)};"
        )
        self.close()
        self.chunk_cache = dict(cache)
        self.opening("else")
        del self.snapshots[id(value)]
        self.line(f"{name} = {self.primitive_vector(value, tag, shape, coords, active, axis)};")
        self.snapshots[id(value)] = saved
        self.close()
        self.chunk_cache = cache
        return name
      *coordinates, predicate, other = value.args
      itag = self.rebound_tag(DT.int64, tag)
      indices = [self.vector(index, itag, shape, coords, active, axis) for index in coordinates]
      options, mask = self.memory_options(predicate, tag, shape, coords, active, axis)
      indices_name = self.indexed_offsets(value.data, indices, tag, itag, mask)
      # Inactive indices may be out of bounds: do not form their addresses.
      inactive = self.unique("indexed_inactive")
      pointer = self.pointer(value.data)
      initial = self.vector(other, tag, shape, coords, active, axis)
      if value.data.dtype == DT.bool_:
        pointer = f"reinterpret_cast<const unsigned char*>({pointer})"
      if value.type.dtype == DT.bool_:
        initial = self.predicate_value(tag, initial)
      self.line(f"auto {inactive} = {initial};")
      loaded = f"vecops::vec::load_convert({tag}{{}}, {pointer}, {options}, vecops::vec::opt::merge({inactive}), vecops::vec::opt::indexed({indices_name}))"
      return self.value_predicate(tag, loaded) if value.type.dtype == DT.bool_ else loaded
    if value.op == "local_shuf":
      source = self.vector(value.args[0], tag, shape, coords, active, axis)
      if value.data is None:
        order = ", ".join(self.scalar(arg) for arg in value.args[1:])
      else:
        indices = ", ".join(map(str, value.data))
        order = f"vecops::vec::opt::LaneOrder<{indices}>{{}}"
      return f"vecops::vec::local_shuf({tag}{{}}, {source}, {order})"
    if value.op == "shuf":
      source = self.vector(value.args[0], tag, shape, coords, active, axis)
      dtype = f"int{value.type.dtype.itemsize * 8}"
      itag = self.rebound_tag(dtype, tag)
      indices = self.vector(value.args[1], itag, shape, coords, active, axis)
      return f"vecops::vec::shuf({tag}{{}}, {source}, {indices})"
    if value.op == "value_transform":
      source = value.args[0]
      kind, axes = value.data
      own = self.coordinates(value.type.shape, shape, coords)
      own_axis = axis - (len(shape) - len(value.type.shape))
      # Consumer axes are not value axes when a transform is broadcast into
      # a higher-rank expression. Never vectorize an absent/singleton axis.
      if own_axis < 0 or (
        I.constant(value.type.shape[own_axis]) == 1 and not (self.fixed_tag_lanes.get(tag) == 1 and str(active) == "1")
      ):
        indices = tuple(I.Expr(I.ScalarType(DT.int64), "raw", data=c) for c in own)
        scalar = self.element_at(I.Expr(I.ScalarType(value.type.dtype), "element_at", (value, *indices)))
        fill = "mfill" if value.type.mask else "fill"
        return f"vecops::vec::{fill}({tag}{{}}, {scalar})"

      def transformed(source_coords, source_axis):
        # Retain the consumer extent along the mapped axis so dynamic size-one
        # sources still take the normal memory broadcast path.
        source_shape = list(source.type.shape)
        source_shape[source_axis] = shape[axis]
        return self.vector(source, tag, tuple(source_shape), source_coords, active, source_axis)

      if kind == "row":
        return transformed((self.scalar(axes), *own), own_axis + 1)
      if kind == "slice":
        mapped = [self.scalar(start) for start in value.args[1:]]
        for output_axis, source_axis in enumerate(axes):
          mapped[source_axis] = f"(({mapped[source_axis]}) + ({own[output_axis]}))"
        # A window maps into the producer's original coordinates; it is not
        # broadcasting that producer to a smaller physical/logical shape.
        return self.vector(source, tag, source.type.shape, tuple(mapped), active, axes[own_axis])
      if kind == "expand_dims":
        mapped = own[:axes] + own[axes + 1 :]
        if own_axis == axes:
          indices = tuple(I.Expr(I.ScalarType(DT.int64), "raw", data=c) for c in mapped)
          scalar = self.element_at(I.Expr(I.ScalarType(source.type.dtype), "element_at", (source, *indices)))
          fill = "mfill" if value.type.mask else "fill"
          return f"vecops::vec::{fill}({tag}{{}}, {scalar})"
        return transformed(mapped, own_axis - (own_axis > axes))
      if kind == "squeeze":
        mapped = own[:axes] + ("0",) + own[axes:]
        return transformed(mapped, own_axis + (own_axis >= axes))
      if kind == "broadcast_to":
        return self.vector(source, tag, value.type.shape, own, active, own_axis)
      if kind == "transpose":
        mapped = [None] * len(axes)
        for i, a in enumerate(axes):
          mapped[a] = own[i]
        return transformed(tuple(mapped), axes[own_axis])
      if kind == "reshape" and len(source.type.shape) == len(value.type.shape) == 1:
        # A validated rank-one reshape preserves every coordinate. The
        # frontend's element-count assertion remains before consumption;
        # changing the extent's spelling does not require lane-wise gather
        # and set, even when a full word was obtained from a clipped slice.
        # Keep the original producer/capture and its conversion boundaries.
        return transformed(own, own_axis)
      projection = getattr(self.prepared, "reshape_suffixes", {}).get(id(value))
      if (
        kind == "reshape"
        and self.environment.codegen_target.architecture == "x86"
        and projection is not None
        and projection.subject is value
      ):
        common = projection.dimensions
        output_prefix = len(value.type.shape) - common
        source_prefix = len(source.type.shape) - common
        if own_axis >= output_prefix:
          prefix = "0"
          for coordinate, extent in zip(own[:output_prefix], value.type.shape[:output_prefix]):
            prefix = f"(({prefix}) * ({self.scalar(extent)}) + ({coordinate}))"
          mapped = []
          for index, extent in enumerate(source.type.shape[:source_prefix]):
            divisor = " * ".join(f"({self.scalar(n)})" for n in source.type.shape[index + 1 : source_prefix]) or "1"
            mapped.append(f"(({prefix}) / ({divisor})) % ({self.scalar(extent)})")
          mapped.extend(own[output_prefix:])
          result = self.unique("reshape_suffix")
          zero = f"vecops::vec::mfill({tag}{{}}, false)" if value.type.mask else f"vecops::vec::zeros({tag}{{}})"
          self.line(f"auto {result} = {zero}; /* preserved reshape suffix */")
          condition = " && ".join(
            [f"({active}) > 0", *(f"({self.scalar(n)}) > 0" for n in source.type.shape[:source_prefix])]
          )
          previous = self.chunk_cache
          self.chunk_cache = dict(previous)
          self.opening(f"if ({condition})")
          try:
            produced = transformed(tuple(mapped), own_axis + len(source.type.shape) - len(value.type.shape))
            if not self.full_vector:
              mask = f"vecops::vec::mwhilelt({tag}{{}}, 0, {active})"
              produced = (
                f"vecops::vec::mask_and({tag}{{}}, {mask}, {produced})"
                if value.type.mask
                else f"vecops::vec::blend({tag}{{}}, {zero}, {mask}, {produced})"
              )
            self.line(f"{result} = {produced};")
          finally:
            self.close()
            self.chunk_cache = previous
          return result
      # General reshape can cross row boundaries within one physical vector.
      # Lane-wise fallback remains register-only; contiguous reads are folded
      # into a view by a separate pass rather than a hidden emitter optimizer.
      result, lane = self.unique("reshape"), self.unique("reshape_lane")
      zero = f"vecops::vec::mfill({tag}{{}}, false)" if value.type.mask else f"vecops::vec::zeros({tag}{{}})"
      self.line(f"auto {result} = {zero};")
      self.opening(f"for (vecops::nint_t {lane}=0; {lane}<({active}); ++{lane})")
      offset = "0"
      for i, (c, extent) in enumerate(zip(own, value.type.shape)):
        c = f"({c}+{lane})" if i == own_axis else c
        offset = f"(({offset}) * ({self.scalar(extent)}) + ({c}))"
      mapped = []
      for i in range(len(source.type.shape)):
        divisor = " * ".join(f"({self.scalar(n)})" for n in source.type.shape[i + 1 :]) or "1"
        mapped.append(
          I.Expr(
            I.ScalarType(DT.int64), "raw", data=f"(({offset}) / ({divisor})) % ({self.scalar(source.type.shape[i])})"
          )
        )
      scalar = self.element_at(I.Expr(I.ScalarType(source.type.dtype), "element_at", (source, *mapped)))
      self.line(f"{result} = vecops::vec::set({tag}{{}}, {result}, {lane}, {scalar});")
      self.close()
      return result
    return NotImplemented

  def rank_one_projection(self, value, tag, shape, coords, axis, broadcast, contiguous):
    own = self.coordinates(value.type.shape, shape, coords)[0]
    own_axis = axis % len(shape) - (len(shape) - 1)
    extent = value.type.shape[0]
    if own_axis < 0:
      return broadcast(own)
    if I.constant(extent) == 1:
      return broadcast("0")
    if I.constant(extent) is None and not self.same_geometry(extent, shape[axis]):
      return self.conditional_vector(
        value.type,
        tag,
        f"({self.scalar(extent)}) == 1",
        lambda: broadcast("0"),
        lambda: contiguous(own),
      )
    return contiguous(own)

  def lane_sequence_vector(self, value, tag, shape, coords, axis):
    start, end = (self.scalar(arg) for arg in value.args)
    if value.op == "iota":
      bits = value.type.dtype.itemsize * 8
      unsigned = f"std::uint{bits}_t"
      cpp = CPP_TYPES[value.type.dtype]

      def lane(index):
        # Unsigned arithmetic implements modular integer iota without signed
        # overflow, including when a narrow element promotes to int.
        if index == "0":
          return start
        return (f"vecops::bitcast<{cpp}>(static_cast<{unsigned}>("
                f"static_cast<std::uint64_t>({start}) + "
                f"static_cast<std::uint64_t>({end}) * static_cast<std::uint64_t>({index})))")

      return self.rank_one_projection(
        value, tag, shape, coords, axis,
        lambda index: f"vecops::vec::fill({tag}{{}}, {lane(index)})",
        lambda origin: f"vecops::vec::iota({tag}{{}}, {lane(origin)}, {end})",
      )

    comparison = {"mwhilelt": "<", "mwhilele": "<=", "mwhilege": ">=", "mwhilegt": ">"}[value.op]
    inclusive = int(value.op in {"mwhilele", "mwhilegt"})

    def contiguous(origin):
      # Shift the *boundary*, not the signed starting value. a + origin may
      # exceed INT64_MAX even though its comparison remains well-defined.
      prefix = self.unique("while_prefix")
      width = self.vector_size(tag)
      limit = f"static_cast<__int128>({end}) - static_cast<__int128>({start}) - ({origin}) + {inclusive}"
      self.line(
        f"const auto {prefix} = static_cast<vecops::nint_t>(std::clamp<__int128>({limit}, 0, {width}));"
      )
      op = "mwhilelt" if value.op in {"mwhilelt", "mwhilele"} else "mwhilege"
      return f"vecops::vec::{op}({tag}{{}}, 0, {prefix})"

    return self.rank_one_projection(
      value, tag, shape, coords, axis,
      lambda index: f"vecops::vec::mfill({tag}{{}}, (static_cast<__int128>({start}) + ({index})) {comparison} ({end}))",
      contiguous,
    )

  def register_update_vector(self, value, tag, shape, coords, active, axis):
    source, position, replacement = value.args
    index = self.scalar(position)
    out = self.unique("lane_update")
    original = self.vector(source, tag, shape, coords, active, axis)
    lane = self.unique("update_lane")
    self.line(f"auto {out} = {original};")

    def broadcast(origin):
      self.opening(f"if (({index}) == ({origin}))")
      fill = "mfill" if value.type.mask or value.type.dtype == DT.bool_ else "fill"
      self.line(f"{out} = vecops::vec::{fill}({tag}{{}}, {self.scalar(replacement)});")
      self.close()
      return out

    def contiguous(origin):
      self.line(f"const auto {lane} = static_cast<vecops::nint_t>({index}) - ({origin});")
      self.opening(f"if ({lane} >= 0 && {lane} < ({active}))")
      self.line(f"{out} = vecops::vec::set({tag}{{}}, {out}, {lane}, {self.scalar(replacement)});")
      self.close()
      return out

    return self.rank_one_projection(value, tag, shape, coords, axis, broadcast, contiguous)

  def indexed_local_shuffle(self, value, tag, shape, coords, active, axis):
    source, indices = value.args
    block = 16 // value.type.dtype.itemsize
    origin = self.coordinates(value.type.shape, shape, coords)[0]
    # Only a full 16-byte physical span can read every lane in that source
    # block. Partial logical tail bits come from the zero-filled load.
    # Sliced and differently sized consumers use the logical lane mapping.
    if axis % len(shape) != len(shape) - 1 or not self.same_geometry(shape[axis], value.type.shape[0]):
      return self.project_register_lanes(value, tag, shape, coords, active, axis)

    def native():
      dtype = f"int{value.type.dtype.itemsize * 8}"
      itag = self.rebound_tag(dtype, tag)
      order = self.vector(indices, itag, shape, coords, active, axis)
      origin_value = self.vector(source, tag, shape, coords, active, axis)
      prefix = f"vecops::vec::mwhilelt({itag}{{}}, 0, {active})"
      lo = f"vecops::vec::cmplt({itag}{{}}, {order}, vecops::vec::zeros({itag}{{}}))"
      hi = f"vecops::vec::cmpge({itag}{{}}, {order}, vecops::vec::fill({itag}{{}}, {block}))"
      valid = f"vecops::vec::mask_and({itag}{{}}, {prefix}, vecops::vec::mask_or({itag}{{}}, {lo}, {hi}))"
      self.line(
        f'if (vecops::vec::mask_any({itag}{{}}, {valid})) throw std::out_of_range("local_shuf index out of range");'
      )
      if not getattr(self, "full_vector", False):
        order = f"vecops::vec::blend({itag}{{}}, vecops::vec::zeros({itag}{{}}), {prefix}, {order})"
        origin_value = (
          f"vecops::vec::blend({tag}{{}}, vecops::vec::zeros({tag}{{}}), "
          f"vecops::vec::mwhilelt({tag}{{}}, 0, {active}), {origin_value})"
        )
      return f"vecops::vec::local_shuf({tag}{{}}, {origin_value}, {order})"

    width = self.vector_size(tag)
    extent = self.scalar(value.type.shape[0])
    complete = f"({active}) == std::min<vecops::nint_t>({width}, ({extent}) - ({origin}))"
    return self.conditional_vector(
      value.type, tag, f"({width}) % {block} == 0 && ({origin}) % {block} == 0 && {complete}",
      native,
      lambda: self.project_register_lanes(value, tag, shape, coords, active, axis),
    )

  def geometry_scalar(self, value, index):
    """Legal fallback for cross-word geometry; no array of native vectors.

    The small closed-register fast path is planned before emission. This
    fallback handles large virtual values and partial/scalar consumers with
    exact logical indexing, including endian-correct bit reinterpretation.
    """
    operation, source = value.op, value.args[0] if value.args else None
    dtype = DT.bool_ if value.type.mask else value.type.dtype
    if operation == "local_shuf_indexed":
      block = 16 // value.type.dtype.itemsize
      order = self.unique("local_shuffle_index")
      self.line(f"const auto {order} = {self.geometry_scalar(value.args[1], index)};")
      self.line(f'if ({order} < 0 || {order} >= {block}) throw std::out_of_range("local_shuf index out of range");')
      lane = f"(({index})/{block}*{block}+{order})"
      predicate = I.Expr(I.ScalarType(DT.bool_), "raw", data=f"{lane} < {self.scalar(source.type.shape[0])}")
      return self.scalar_select(
        predicate, lambda: self.geometry_scalar(source, lane), lambda: f"{CPP_TYPES[dtype]}{{}}", dtype,
      )
    if self.environment.operations.get(value).family != "register_geometry":
      coordinate = I.Expr(I.ScalarType(DT.int64), "raw", data=index)
      return self.element_at(I.Expr(I.ScalarType(dtype), "element_at", (value, coordinate)))
    if operation == "convert_lane":
      return self.lane_conversion_scalar(value, index)
    if operation == "bitreinterpret":
      scalar = self.geometry_scalar(source, index)
      return f"vecops::bitcast<{CPP_TYPES[value.type.dtype]}>(static_cast<{CPP_TYPES[source.type.dtype]}>({scalar}))"
    if operation in {"lower", "upper"}:
      offset = 0 if operation == "lower" else self.scalar(value.type.shape[0])
      return self.geometry_scalar(source, f"(({index})+{offset})")
    if operation in {"even", "odd"}:
      return self.geometry_scalar(source, f"(({index})*2+{int(operation == 'odd')})")
    if operation == "bitcast":
      before, after = source.type.dtype.itemsize, value.type.dtype.itemsize
      uint_source, uint_target = f"std::uint{before * 8}_t", f"std::uint{after * 8}_t"
      if after >= before:
        words = []
        for piece in range(after // before):
          scalar = self.geometry_scalar(source, f"(({index})*{after // before}+{piece})")
          bits = f"vecops::bitcast<{uint_source}>(static_cast<{CPP_TYPES[source.type.dtype]}>({scalar}))"
          shift = f"(std::endian::native==std::endian::little ? {piece * before * 8} : {(after - before - piece * before) * 8})"
          words.append(f"(static_cast<{uint_target}>({bits}) << {shift})")
        bits = " | ".join(words)
      else:
        ratio = before // after
        scalar = self.geometry_scalar(source, f"(({index})/{ratio})")
        bits = f"vecops::bitcast<{uint_source}>(static_cast<{CPP_TYPES[source.type.dtype]}>({scalar}))"
        shift = (
          f"(std::endian::native==std::endian::little ? ({index})%{ratio} : {ratio - 1}-({index})%{ratio})*{after * 8}"
        )
        bits = f"({bits} >> ({shift}))"
      return f"vecops::bitcast<{CPP_TYPES[value.type.dtype]}>(static_cast<{uint_target}>({bits}))"
    if operation in {"concat", "concat_even", "concat_odd"}:
      extent = self.scalar(source.type.shape[0])
      half = extent if operation == "concat" else f"(({extent})/2)"
      parity = int(operation == "concat_odd")
      left, right = index, f"(({index})-{half})"
      if operation != "concat":
        left, right = f"(({left})*2+{parity})", f"(({right})*2+{parity})"
      predicate = I.Expr(I.ScalarType(DT.bool_), "raw", data=f"({index})<{half}")
      return self.scalar_select(
        predicate,
        lambda: self.geometry_scalar(source, left),
        lambda: self.geometry_scalar(value.args[1], right),
        dtype,
      )
    if operation in {
      "interleave", "interleave_even", "interleave_odd", "local_interleave_lower", "local_interleave_upper"
    }:
      if operation == "interleave":
        mapped = f"(({index})/2)"
      elif operation in {"interleave_even", "interleave_odd"}:
        mapped = f"(({index})-({index})%2+{int(operation == 'interleave_odd')})"
      else:
        block = 16 // value.type.dtype.itemsize
        offset = 0 if operation.endswith("lower") else block // 2
        mapped = f"(({index})/{block}*{block}+({index})%{block}/2+{offset})"
      predicate = I.Expr(I.ScalarType(DT.bool_), "raw", data=f"({index})%2==0")
      return self.scalar_select(
        predicate,
        lambda: self.geometry_scalar(source, mapped),
        lambda: self.geometry_scalar(value.args[1], mapped),
        dtype,
      )
    block = 16 // value.type.dtype.itemsize
    blocks = I.constant(value.type.shape[0]) // block

    def select(ordinal):
      chosen = value.data[ordinal]
      argument = value.args[chosen // blocks]
      mapped = f"({chosen % blocks * block}+({index})%{block})"
      if ordinal == len(value.data) - 1:
        return self.geometry_scalar(argument, mapped)
      predicate = I.Expr(I.ScalarType(DT.bool_), "raw", data=f"({index})/{block}=={ordinal}")
      return self.scalar_select(
        predicate,
        lambda: self.geometry_scalar(argument, mapped),
        lambda: select(ordinal + 1),
        dtype,
      )

    return select(0)

  def geometry_vector(self, value, tag, shape, coords, active, axis):
    plan = self.prepared.register_programs.get(id(value))
    extent = I.constant(value.type.shape[0])
    if (
      type(extent) is int and extent > 0
      and self.tag_geometry.get(tag) == (False, extent)
      and len(shape) == 1 and axis in {0, -1}
      and I.same_expr(shape[0], value.type.shape[0])
      and tuple(coords) == ("0",) and str(active) == str(extent)
    ):
      # A complete subexpression can sit inside a partially consumed
      # permutation. Its fixed geometry is sufficient for local legalization.
      if value.op in {"local_interleave_lower", "local_interleave_upper"} and all(
        arg.type.dtype == value.type.dtype and not arg.type.mask
        and I.same_expr(arg.type.shape[0], value.type.shape[0]) for arg in value.args
      ):
        operands = tuple(self.vector(arg, tag, shape, coords, active, axis) for arg in value.args)
        return self.register_instruction(value, tag, operands, (tag,) * len(operands))
      source = value.args[0]
      width = I.constant(source.type.shape[0])
      if value.op == "bitcast" and type(width) is int and width > 0 and not source.type.mask and (
        width * source.type.dtype.itemsize == extent * value.type.dtype.itemsize
      ):
        source_tag = self.state_tag(source.type.dtype, False, width)
        operand = self.vector(source, source_tag, source.type.shape, coords, str(width), axis)
        return self.register_instruction(value, tag, (operand,), (source_tag,))
      if value.op in {"lower", "upper"} and source.op == "state_ref" and not source.type.mask and width == extent * 2:
        state = self.prepared.states[source.data.name]
        start = 0 if value.op == "lower" else extent
        for index, (piece, own) in enumerate(zip(state.pieces, self.state_tags(state, source.type.dtype))):
          if piece.coordinates == (start,) and not piece.scalable and self.same_register_tag(tag, own):
            return f"{source.data.name}_r{index} /* aligned fixed register slice */"
    geometry = self.tag_geometry.get(tag)
    target = self.environment.codegen_target
    native_bytes = (
      self.environment.vector_state.sve_bytes or 16
      if target.architecture == "arm"
      else (target.vector_bits or 128) // 8
    )
    if value.op == "bitcast" and value.args[0].op == "fill" and len(shape) == 1:
      source = value.args[0]
      before, after = source.type.dtype.itemsize, value.type.dtype.itemsize
      fixed = self.fixed_tag_lanes.get(tag)
      minimum_bytes = (
        fixed * after
        if fixed is not None
        else (16 if target.architecture == "arm" else native_bytes) * 2 ** geometry[1]
        if geometry is not None and geometry[0]
        else 0
      )
      if before > after and minimum_bytes >= before:
        # A uniform word is periodic in its smaller lanes. Rotate for a
        # projected, possibly unaligned prefix, then broadcast and reinterpret
        # the entire register instead of extracting/inserting every byte.
        own = self.coordinates(value.type.shape, shape, coords)
        shift = f"static_cast<int>((({own[-1]}) % {before // after}) * {after * 8})"
        bits = f"vecops::bitcast<std::uint{before * 8}_t>(static_cast<{CPP_TYPES[source.type.dtype]}>({self.scalar(source.args[0])}))"
        rotated = f"std::rotr({bits}, (std::endian::native == std::endian::little ? {shift} : -({shift})))"
        scalar = f"vecops::bitcast<{CPP_TYPES[source.type.dtype]}>({rotated})"
        source_tag = f"vecops::vec::ViewAs<{CPP_TYPES[source.type.dtype]}, {tag}>"
        return f"vecops::vec::bitcast({tag}{{}}, {source_tag}{{}}, vecops::vec::fill({source_tag}{{}}, {scalar}))"
    capacity = (
      (native_bytes // value.type.dtype.itemsize) * (1 << geometry[1])
      if geometry is not None and geometry[0] and geometry[1] >= 0
      else None
    )
    complete = len(shape) == 1 and I.same_expr(shape[0], value.type.shape[0]) and tuple(coords) == ("0",)
    if (
      plan is not None
      and complete
      and (self.fixed_tag_lanes.get(tag) == extent or capacity is not None and capacity >= extent)
    ):
      # Closed fixed state updates use the same instruction program as stores.
      # Partial/multi-piece consumers retain exact indexed legalization.
      output_tag, result = self.register_program(
        plan.program,
        lambda index, own: self.vector(
          plan.program.inputs[index],
          own,
          plan.program.inputs[index].type.shape,
          ("0",),
          str(I.constant(plan.program.inputs[index].type.shape[0])),
        ),
        physical_tags=plan.tags,
      )
      result = result[0]
      if target.architecture != "arm" and capacity is not None:
        # State may use a larger physical word than its logical prefix. Pad
        # with named zero registers, not scalar insert loops or Vec arrays.
        while extent < capacity:
          next_tag, padded = self.unique("geometry_pad_tag"), self.unique("geometry_pad")
          self.line(f"using {next_tag}=vecops::vec::FixedTag<{CPP_TYPES[value.type.dtype]}, {extent * 2}>;")
          self.line(
            f"auto {padded}=vecops::vec::concat({next_tag}{{}}, {result}, vecops::vec::zeros({output_tag}{{}}));"
          )
          output_tag, result, extent = next_tag, padded, extent * 2
      return result
    native = self.register_chunk_projection(value, tag, shape, coords, active, axis)
    if native is not NotImplemented:
      return native
    return self.project_register_lanes(value, tag, shape, coords, active, axis)

  def register_chunk_projection(self, value, tag, shape, coords, active, axis):
    halves = {"lower", "upper", "concat"}
    subsets = {"even", "odd", "concat_even", "concat_odd"}
    interleaves = {"interleave_even", "interleave_odd"}
    if value.op not in halves | subsets | interleaves:
      return NotImplemented
    if axis % len(shape) != len(shape) - 1 or not self.same_geometry(value.type.shape[0], shape[axis]):
      return NotImplemented
    origin = self.coordinates(value.type.shape, shape, coords)[0]

    def fallback():
      return self.project_register_lanes(value, tag, shape, coords, active, axis)

    def emit_operand(value, source_tag, source_origin, count):
      return self.vector(value, source_tag, value.type.shape, (source_origin,), count, 0)

    def concatenate(midpoint, part):
      # Only the chunk straddling the logical join needs lane projection.
      return self.conditional_vector(
        value.type, tag, f"(({origin}) + ({active})) <= ({midpoint})",
        lambda: part(value.args[0], origin),
        lambda: self.conditional_vector(
          value.type, tag, f"({origin}) >= ({midpoint})",
          lambda: part(value.args[1], f"(({origin}) - ({midpoint}))"), fallback,
        ),
      )

    if value.op in halves:
      def part(source, start):
        return emit_operand(source, tag, start, active)

      if value.op == "concat":
        return concatenate(self.scalar(value.args[0].type.shape[0]), part)
      if value.op == "upper":
        origin = f"(({origin}) + ({self.scalar(value.type.shape[0])}))"
      return part(value.args[0], origin)

    geometry = self.tag_geometry.get(tag)
    if geometry is None:
      return NotImplemented
    scalable, size = geometry
    target = self.environment.codegen_target
    size_bytes = value.type.dtype.itemsize
    if value.op in interleaves:
      minimum_lanes = (16 >> -size if size < 0 else 16 << size) // size_bytes if scalable else size
      # Auto codegen can target an arbitrary primary ISA. Scalar powers can
      # represent a single lane even when the corresponding SIMD tag is wide.
      if (scalable and target.isa not in {"avx", "avx2", "avx512", "sve", "sme"}) or minimum_lanes < 2:
        return NotImplemented

      def interleave():
        count = f"((({active}) + 1) & -2)"
        arguments = [emit_operand(arg, tag, origin, count) for arg in value.args]
        return self.register_instruction(value, tag, arguments, (tag, tag))

      return self.conditional_vector(value.type, tag, f"({origin}) % 2 == 0", interleave, fallback)

    # A destination chunk containing n results consumes 2*n contiguous
    # input lanes. The vector legalization pass reserves this rebind width.
    if not scalable and 2 * size * size_bytes > (16 if target.architecture == "arm" else 64):
      return NotImplemented
    if scalable and size >= 2:
      return NotImplemented
    input_tag = self.state_tag(value.type.dtype, scalable, size + 1 if scalable else size * 2)
    operation = "odd" if value.op.endswith("odd") else "even"

    def part(source, start):
      operand = emit_operand(source, input_tag, f"(({start}) * 2)", f"(({active}) * 2)")
      return f"vecops::vec::{operation}({input_tag}{{}}, {operand})"

    if len(value.args) == 1:
      return part(value.args[0], origin)
    extent = self.scalar(value.args[0].type.shape[0])
    return concatenate(f"(({extent}) / 2)", part)

  def project_register_lanes(self, value, tag, shape, coords, active, axis):
    mask = value.type.mask or value.type.dtype == DT.bool_

    def broadcast(origin):
      fill = "mfill" if mask else "fill"
      return f"vecops::vec::{fill}({tag}{{}}, {self.geometry_scalar(value, origin)})"

    def contiguous(origin):
      result, lane = self.unique("geometry"), self.unique("geometry_lane")
      zero = f"vecops::vec::mfill({tag}{{}}, false)" if mask else f"vecops::vec::zeros({tag}{{}})"
      self.line(f"auto {result} = {zero};")
      self.opening(f"for (vecops::nint_t {lane} = 0; {lane} < ({active}); ++{lane})")
      scalar = self.geometry_scalar(value, f"(({origin})+{lane})")
      self.line(f"{result} = vecops::vec::set({tag}{{}}, {result}, {lane}, {scalar});")
      self.close()
      return result

    return self.rank_one_projection(value, tag, shape, coords, axis, broadcast, contiguous)

  def indexed_offsets(self, view, coordinates, tag, itag, mask):
    """Check logical coordinates before forming the active physical offsets."""
    if tag != itag:
      converted = self.unique("index_mask")
      self.line(f"const auto {converted} = vecops::vec::convert({itag}{{}}, {tag}{{}}, {mask});")
      mask = converted
    offsets = self.unique("indexed_offsets")
    zero = f"vecops::vec::zeros({itag}{{}})"
    for axis, indices in enumerate(coordinates):
      lower, upper = self.unique("index_lower"), self.unique("index_upper")
      self.line(f"const auto {lower} = vecops::vec::cmpge({itag}{{}}, {indices}, {zero});")
      extent = f"vecops::vec::fill({itag}{{}}, {self.scalar(view.shape[axis])})"
      self.line(f"const auto {upper} = vecops::vec::cmplt({itag}{{}}, {indices}, {extent});")
      valid = f"vecops::vec::mask_and({itag}{{}}, {lower}, {upper})"
      invalid = f"vecops::vec::mask_not({itag}{{}}, {valid})"
      self.line(
        f'if (vecops::vec::mask_any({itag}{{}}, vecops::vec::mask_and({itag}{{}}, {mask}, {invalid}))) '
        'throw std::out_of_range("indexed memory index out of bounds");'
      )
      # Unchecked masked coordinates can be arbitrary signed int64s. Remove
      # them even from offset arithmetic, rather than only masking the access.
      selected = f"vecops::vec::blend({itag}{{}}, {zero}, {mask}, {indices})"
      stride = f"vecops::vec::fill({itag}{{}}, {self.scalar(view.strides[axis])})"
      scaled = f"vecops::vec::mul({itag}{{}}, {selected}, {stride})"
      if axis == 0:
        self.line(f"auto {offsets} = {scaled};")
      else:
        self.line(f"{offsets} = vecops::vec::add({itag}{{}}, {offsets}, {scaled});")
    return offsets

  def mask_query(self, expression):
    source = expression.args[0]
    result = self.unique("mask_result")
    op = expression.op
    init = (
      "true"
      if op in {"mask_all", "mask_none"}
      else "false"
      if op == "mask_any"
      else "-1"
      if op in {"mask_first", "mask_last"}
      else "0"
    )
    self.line(f"{CPP_TYPES[expression.type.dtype]} {result} = {init};")
    plan = self.prepared.primitives[id(expression)]
    self.emitted_regions.append(plan)

    def query(tags, coords, counts, roots, state):
      for tag, c, count, mask in zip(tags, coords, counts, roots[0]):
        active = self.unique("mask_active")
        operation = "mask_or" if op == "mask_all" else "mask_and"
        tail = f"vecops::vec::mwhilelt({tag}{{}}, 0, {count})"
        if op == "mask_all":
          tail = f"vecops::vec::mask_not({tag}{{}}, {tail})"
        self.line(f"auto {active} = vecops::vec::{operation}({tag}{{}}, {mask}, {tail});")
        value = f"vecops::vec::{op}({tag}{{}}, {active})"
        if op in {"mask_first", "mask_last"}:
          found = self.unique("mask_found")
          self.line(f"auto {found} = {value};")
          offset = "0"
          for coordinate, extent in zip(c, source.type.shape):
            offset = f"(({offset})*({self.scalar(extent)})+({coordinate}))"
          condition = f"{found} >= 0" + (f" && {result} < 0" if op == "mask_first" else "")
          self.line(f"if ({condition}) {result} = ({offset}) + {found};")
        else:
          operator = "+=" if op == "mask_count" else "|=" if op == "mask_any" else "&="
          self.line(f"{result} {operator} {value};")

    self.traverse_region(plan, query)
    return result

  def indexed_store(self, statement, future):
    # A scatter is never pointwise-in-place safe, even for identical roots.
    dependencies = {}
    for value in (*statement.indices, statement.value, statement.mask):
      if value is not None:
        dependencies.update((id(load), load) for load in I.loads(value))
    for identity in self.live_loads(future):
      dependencies[identity] = self.active_loads[identity]
    for load in dependencies.values():
      self.snapshot(load, statement.destination, True)
    plan = self.prepared.primitives[id(statement)]
    self.emitted_regions.append(plan)
    shape, rank = statement.shape, len(statement.indices)

    def write(tags, coords, counts, roots, state):
      for slot, (base, c, count) in enumerate(zip(tags, coords, counts)):
        tag = self.rebound_tag(statement.value.type.dtype, base)
        itag = self.rebound_tag(DT.int64, base)
        predicate = (
          I.Expr(statement.mask.type, "vector_ref", data=roots[rank + 1][slot])
          if statement.mask is not None
          else I.literal(True)
        )
        options, mask = self.memory_options(predicate, tag, shape, c, count, -1)
        indices = self.indexed_offsets(statement.destination, [root[slot] for root in roots[:rank]], tag, itag, mask)
        stored, typ = roots[rank][slot], statement.value.type
        if statement.unique:
          pointer = self.pointer(statement.destination)
          is_predicate = typ.dtype == DT.bool_ or getattr(typ, "mask", False)
          if statement.destination.dtype == DT.bool_:
            pointer = f"reinterpret_cast<unsigned char*>({pointer})"
            decision = stored if is_predicate else self.value_predicate(tag, stored)
            stored = self.predicate_value(tag, decision)
          elif is_predicate:
            stored = self.predicate_value(tag, stored)
          self.line(
            f"vecops::vec::store_convert({tag}{{}}, {pointer}, {stored}, {options}, vecops::vec::opt::indexed({indices}));"
          )
        else:
          # Duplicate indices require ordered scalar writes, but the numeric
          # conversion still follows store_convert's public default contract.
          lane = self.unique("scatter_lane")
          self.opening(f"for (vecops::nint_t {lane}=0; {lane}<({count}); ++{lane})")
          self.opening(f"if (vecops::vec::get({tag}{{}}, {mask}, {lane}))")
          converted = self.scalar_convert(
            statement.destination.dtype,
            f"vecops::vec::get({tag}{{}}, {stored}, {lane})",
            statement.value.type.dtype,
          )
          self.line(
            f"{self.pointer(statement.destination)}[vecops::vec::get({itag}{{}}, {indices}, {lane})] = {converted};"
          )
          self.close()
          self.close()

    self.traverse_region(plan, write)
