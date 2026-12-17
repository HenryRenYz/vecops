# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Native register calls, with named C++ outputs for sizeless vector types."""

from ..... import _dtype as DT
from ..capabilities import CPP_TYPES
from .... import ir as I
from .pointwise import vector_options


class RegisterIntrinsicsEmitter:
  def emit_aes_key_schedule(self, value):
    source = value.args[0]
    length = value.data
    key, schedule = self.unique("aes_key"), self.unique("aes_schedule")
    tag = self.state_tag(DT.uint8, False, 16)
    self.line(f"std::array<std::uint8_t, {length}> {key};")
    previous_full, previous_cache = getattr(self, "full_vector", False), self.chunk_cache
    self.full_vector, self.chunk_cache = False, {}
    try:
      for offset in range(0, length, 16):
        count = str(min(16, length - offset))
        data = self.vector(source, tag, source.type.shape, (str(offset),), count)
        access = "vecops::vec::opt::unmasked" if count == "16" else f"vecops::vec::opt::first({count})"
        self.line(f"vecops::vec::store({tag}{{}}, {key}.data() + {offset}, {data}, {access});")
    finally:
      self.full_vector, self.chunk_cache = previous_full, previous_cache
    self.line(f"const auto {schedule} = vecops::vec::aes::expand_key({key});")
    return schedule

  def copy_aes_schedule(self, schedule, pointer):
    round_ = self.unique("round")
    tag = self.state_tag(DT.uint8, False, 16) + "{}"
    self.opening(f"for (std::size_t {round_} = 0; {round_} < {schedule}.size(); ++{round_})")
    self.line(
      f"vecops::vec::store({tag}, {pointer} + 16 * {round_}, "
      f"vecops::vec::load({tag}, {schedule}[{round_}].data(), vecops::vec::opt::unmasked), "
      "vecops::vec::opt::unmasked);"
    )
    self.close()

  def store_aes_key_schedule(self, statement):
    destination = statement.destination
    if (
      statement.value.op != "aes_key_schedule"
      or statement.mask is not None
      or destination.dtype != DT.uint8
      or tuple(I.constant(s) for s in destination.strides) != (16, 1)
    ):
      return False
    schedule = self.emit_aes_key_schedule(statement.value)
    self.copy_aes_schedule(schedule, self.pointer(destination))
    return True

  def vector_aes_key_schedule(self, value, tag, root_shape, coords, active, axis):
    # Generic projection is also available when adjacent private schedules
    # fuse into a region that does not emit their original Store statements.
    schedule = self.emit_aes_key_schedule(value)
    scratch = self.unique("aes_round_bytes")
    self.line(f"std::array<std::uint8_t, {16 * (value.data // 4 + 7)}> {scratch};")
    self.copy_aes_schedule(schedule, f"{scratch}.data()")
    view = I.View(scratch, DT.uint8, value.type.shape, (I.literal(16), I.literal(1)), I.literal(0))
    loaded = I.Expr(value.type, "load", data=view)
    return self.vector(loaded, tag, root_shape, coords, active, axis)

  def register_call(self, call, tag, source_tag, arguments, outputs, options=()):
    signature = call.signature
    qualified = "vecops::vec::" + signature.name.replace(".", "::")
    options = list(options)
    if call.before_key:
      options.append("vecops::vec::aes::before_key")
    if call.shared_key:
      options.append("vecops::vec::aes::shared_key")
    if call.rounds:
      options.append(f"vecops::vec::opt::random::rounds<{call.rounds}>")
    tags = (f"{tag}{{}}",)
    if "dtype" in signature.keywords:
      tags += (f"{source_tag}{{}}",)
    if signature.convention == "update":
      for name, initial in zip(outputs, arguments):
        self.line(f"{name} = {initial};")
      operands = (*outputs, *arguments[signature.outputs :])
    elif signature.convention == "out":
      operands = (*arguments, *outputs)
    else:
      operands = arguments
    expression = f"{qualified}({', '.join((*tags, *operands, *options))})"
    self.line(f"{outputs[0]} = {expression};" if signature.convention == "return" else f"{expression};")

  def register_arguments(self, value, tag, shape, coords, active, axis, *, grid_tag=None):
    def operand(argument):
      if argument.op == "block_intrinsic_result":
        return self.vector(argument, tag, shape, coords, active, axis, grid_tag=grid_tag)
      return self.vector(argument, tag, shape, coords, active, axis)

    if not value.data.call.rounds:
      return tuple(operand(arg) for arg in value.args)
    state = operand(value.args[0])
    keys = value.args[1:]
    name = self.unique("key_at")
    self.opening(f"auto {name} = [&](std::size_t index) VECOPS_INLINE_LAMBDA")
    self.opening("switch (index)")
    enclosing_cache = self.chunk_cache
    for index, key in enumerate(keys):
      # Each AES round calls the provider with a constant index. Deferring
      # its load to that case keeps the other round keys out of live Vec state.
      self.chunk_cache = dict(enclosing_cache)
      self.opening(f"case {index}:" if index + 1 < len(keys) else "default:")
      self.line(f"return {operand(key)};")
      self.close()
    self.chunk_cache = enclosing_cache
    self.close()
    self.close()
    self.lines[-1] += ";"
    return state, name

  def register_outputs(self, call, tag):
    outputs = tuple(self.unique(call.signature.name.replace(".", "_")) for _ in range(call.signature.outputs))
    for name in outputs:
      self.line(f"vecops::vec::Vec<{tag}> {name};")
    return outputs

  def emit_register_results(self, value, tag, root_shape, coords, active, axis, *, guard=False, grid_tag=None):
    call = value.data.call
    outputs = self.register_outputs(call, tag)
    if guard:
      self.opening(f"if ({active} > 0)")
    source_tag = self.rebound_tag(value.args[0].type.dtype, tag)
    arguments = self.register_arguments(value, source_tag, root_shape, coords, active, axis, grid_tag=grid_tag)
    options = ()
    if call.options is not None:
      name = call.signature.name
      options = vector_options(
        self,
        self.environment.operations.get(name),
        self.environment.implementations.get(name),
        call.options,
        tag,
        arguments,
        active,
        getattr(self, "full_vector", False),
      )
      if call.options.masked:
        arguments = arguments[:call.signature.arity]
    self.register_call(call, tag, source_tag, arguments, outputs, options)
    if guard:
      self.close()
      self.opening("else")
      for name in outputs:
        self.line(f"{name} = vecops::vec::zeros({tag}{{}});")
      self.close()
    return outputs

  def scalar_register_result(self, value):
    call = value.data.call
    key = ("scalar_register_results", call, value.args)
    if key not in self.chunk_cache:
      self.chunk_cache[key] = self.emit_scalar_register_results(value)
    tag, outputs = self.chunk_cache[key]
    return f"vecops::vec::get({tag}{{}}, {outputs[value.data.index]}, 0)"

  def emit_scalar_register_results(self, value):
    call = value.data.call
    signature = call.signature
    dtype = value.type.dtype
    source_dtype = value.args[0].type.dtype
    tag = f"vecops::vec::FixedTag<{CPP_TYPES[dtype]}, 1>"
    source_tag = f"vecops::vec::FixedTag<{CPP_TYPES[source_dtype]}, 1>"
    arguments = [
      f"vecops::vec::fill({source_tag}{{}}, static_cast<{CPP_TYPES[source_dtype]}>({self.scalar(arg)}))"
      for arg in value.args[:signature.arity]
    ]
    options = ()
    if call.options is not None:
      if call.options.masked:
        arguments.append(f"vecops::vec::mfill({tag}{{}}, {self.scalar(value.args[signature.arity])})")
        if call.options.merge:
          inactive = self.scalar(value.args[signature.arity + 1])
          arguments.append(f"vecops::vec::fill({tag}{{}}, static_cast<{CPP_TYPES[dtype]}>({inactive}))")
      options = vector_options(
        self, self.environment.operations.get(signature.name), self.environment.implementations.get(signature.name),
        call.options, tag, arguments, "1", True,
      )
    outputs = self.register_outputs(call, tag)
    self.register_call(call, tag, source_tag, arguments[:signature.arity], outputs, options)
    return tag, outputs

  def vector_register_result(self, value, tag, root_shape, coords, active, axis):
    key = ("register_results", value.data.call, value.args, tag, tuple(root_shape), tuple(coords), active, axis)
    if key not in self.chunk_cache:
      self.chunk_cache[key] = self.emit_register_results(value, tag, root_shape, coords, active, axis)
    return self.chunk_cache[key][value.data.index]

  def block_tag_supported(self, tag, lanes):
    geometry = self.tag_geometry.get(tag)
    if geometry is None:
      return False
    scalable, extent = geometry
    target = self.environment.codegen_target
    if not scalable:
      return extent == lanes or extent % lanes == 0 and target.architecture == "x86"
    arm = target.isa in {"sve", "sme"}
    if not arm and target.architecture != "x86":
      return False
    bytes_ = 16 if arm else (target.vector_bits or 0) // 8
    logical = bytes_ // self.tag_dtypes[tag].itemsize
    count = logical << extent if extent >= 0 else logical >> -extent
    return count >= lanes and count % lanes == 0

  def vector_block_result(self, value, tag, root_shape, coords, active, axis, *, grid_tag):
    lanes = value.data.call.signature.block_lanes
    shape = value.type.shape
    own_axis = axis - (len(root_shape) - len(shape))
    owned = self.coordinates(shape, root_shape, coords)
    dim = len(shape) - 1
    previous_full, previous_cache = getattr(self, "full_vector", False), self.chunk_cache
    fast = own_axis == dim and self.block_tag_supported(tag, lanes)
    count = active if previous_full else f"((({active}) - 1) | {lanes - 1}) + 1"
    if fast and self.block_tag_supported(grid_tag, lanes):
      # The scheduler already owns the active-lane guard on this path.
      return self.emit_register_results(value, tag, shape, owned, count, dim, grid_tag=grid_tag)[0]
    output = self.unique("block_value")
    self.line(f"auto {output} = vecops::vec::zeros({tag}{{}});")
    self.opening(f"if ({active} > 0)")
    if fast:
      self.opening(f"if ((({owned[dim]}) & {lanes - 1}) == 0)")
      self.chunk_cache = {}
      args = self.register_arguments(value, tag, shape, owned, count, dim, grid_tag=tag)
      self.register_call(value.data.call, tag, tag, args, (output,))
      self.close()
      self.opening("else")
    self.chunk_cache = {}
    self.full_vector = True
    fixed = self.state_tag(value.type.dtype, False, lanes)
    index = self.unique("block_lane")
    self.opening(f"for (vecops::nint_t {index} = 0; {index} < ({active}); )")
    adjusted = coords[:axis] + (f"(({coords[axis]}) + {index})",) + coords[axis + 1 :]
    current = self.coordinates(shape, root_shape, adjusted)
    within = self.unique("block_byte")
    self.line(f"const auto {within} = ({current[-1]}) & {lanes - 1};")
    block = current[:-1] + (f"(({current[-1]}) - {within})",)
    args = self.register_arguments(value, fixed, shape, block, str(lanes), dim, grid_tag=fixed)
    name = self.register_outputs(value.data.call, fixed)[0]
    self.register_call(value.data.call, fixed, fixed, args, (name,))
    if own_axis == dim:
      length = self.unique("block_overlap")
      self.line(f"const auto {length} = std::min<vecops::nint_t>(({active}) - {index}, {lanes} - {within});")
      lane = self.unique("byte")
      self.opening(f"for (vecops::nint_t {lane} = 0; {lane} < {length}; ++{lane})")
      self.line(
        f"{output} = vecops::vec::set({tag}{{}}, {output}, {index} + {lane}, "
        f"vecops::vec::get({fixed}{{}}, {name}, {within} + {lane}));"
      )
      self.close()
      self.line(f"{index} += {length};")
    else:
      self.line(
        f"{output} = vecops::vec::set({tag}{{}}, {output}, {index}, vecops::vec::get({fixed}{{}}, {name}, {within}));"
      )
      self.line(f"++{index};")
    self.close()
    self.full_vector, self.chunk_cache = previous_full, previous_cache
    if fast:
      self.close()
    self.close()
    return output
