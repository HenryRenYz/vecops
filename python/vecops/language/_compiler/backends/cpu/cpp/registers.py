# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Terminal register instruction spelling, shared by transpose and packing.

Algorithms are staged T.func expression DAGs. This printer does not choose a
butterfly, loop order or tile size, and never represents values as Vec arrays.
"""

from ..... import _dtype as DT
from .... import ir as I
from ....analysis.effects import read_accesses
from ..capabilities import CPP_TYPES
from ..registers import register_element_dtype


class RegistersEmitter:
  def register_instruction(self, value, tag, arguments, argument_tags, *, native_bits=False):
    if value.op == "convert_lane":
      suffix = ", vecops::vec::cvt::wrap" if value.data.wrap else ""
      if len(value.args) == 2:
        merge = arguments[1]
        if isinstance(value.args[1].type, I.ScalarType):
          merge = f"static_cast<{CPP_TYPES[value.type.dtype]}>({merge})"
        suffix += f", vecops::vec::opt::merge({merge})"
      return (
        f"vecops::vec::convert({tag}{{}}, {argument_tags[0]}{{}}, {arguments[0]}, "
        f"vecops::vec::cvt::lane<{value.data.phase}>{suffix})"
      )
    if value.op in {"bitcast", "bitreinterpret"}:
      if native_bits:
        # SVE prefix placement can cross fixed/scalable descriptor domains.
        # Both physical values are one sizeless native word; reinterpret that
        # word, leaving the prepared logical tags to select the valid prefix.
        target = f"vecops::vec::ScalableTag<{CPP_TYPES[value.type.dtype]}, 0>"
        source = f"vecops::vec::ScalableTag<{CPP_TYPES[value.args[0].type.dtype]}, 0>"
        return f"vecops::vec::bitcast({target}{{}}, {source}{{}}, {arguments[0]})"
      return f"vecops::vec::bitcast({tag}{{}}, {argument_tags[0]}{{}}, {arguments[0]})"
    if value.op in {"lower", "upper", "even", "odd"}:
      return f"vecops::vec::{value.op}({argument_tags[0]}{{}}, {arguments[0]})"
    if value.op == "block_shuffle":
      # One physical 512-bit dword word; larger logical vectors are legalized
      # before reaching this ISA spelling. No ISA leaks into the algorithm.
      immediates = {(0, 2, 4, 6): "0x88", (1, 3, 5, 7): "0xdd"}
      immediate = immediates.get(value.data)
      if (
        value.type.dtype == DT.uint32
        and I.constant(value.type.shape[0]) == 16
        and immediate is not None
        and self.environment.codegen_target.architecture != "arm"
      ):
        return (
          f"vecops::vec::Vec<{tag}>{{_mm512_shuffle_i32x4({arguments[0]}.value, {arguments[1]}.value, {immediate})}}"
        )
      block = 16 // value.type.dtype.itemsize
      blocks = I.constant(value.type.shape[0]) // block
      name = self.unique("block_shuffle")
      self.line(f"auto {name}=vecops::vec::zeros({tag}{{}});")
      for ordinal, chosen in enumerate(value.data):
        for lane in range(block):
          source = f"vecops::vec::get({argument_tags[chosen // blocks]}{{}}, {arguments[chosen // blocks]}, {chosen % blocks * block + lane})"
          self.line(f"{name}=vecops::vec::set({tag}{{}}, {name}, {ordinal * block + lane}, {source});")
      return name
    return f"vecops::vec::{value.op}({tag}{{}}, {', '.join(arguments)})"

  def register_program(self, program, load, *, prefix="register", physical_tags=None, consume_output=None):
    """Print a closed typed program using a caller-provided memory boundary."""
    names, tags = {}, {}

    def tag(value):
      own_dtype = register_element_dtype(value.type)
      lanes = I.constant(value.type.shape[0])
      descriptor = value.type.tag if physical_tags is None else physical_tags[id(value)]
      key = own_dtype, lanes, descriptor.pow, descriptor.basis_dtype
      if key not in tags:
        own = self.unique(prefix + "_tag")
        if descriptor.N is None:
          base = f"vecops::vec::ScalableTag<{CPP_TYPES[descriptor.basis_dtype]}, {descriptor.pow}>"
          spelling = (
            base if own_dtype == descriptor.basis_dtype else f"vecops::vec::ViewAs<{CPP_TYPES[own_dtype]}, {base}>"
          )
        else:
          spelling = f"vecops::vec::FixedTag<{CPP_TYPES[own_dtype]}, {descriptor.N}>"
        self.line(f"using {own} = {spelling};")
        self.tag_dtypes[own] = own_dtype
        if descriptor.N is not None:
          # Physical geometry comes from the actual emitted descriptor,
          # never from a scalable vector's clipped logical shape.
          self.tag_geometry[own] = False, descriptor.N
        if lanes is not None:
          self.fixed_tag_lanes[own] = lanes
        tags[key] = own
      return tags[key]

    ordinals = {id(value): index for index, value in enumerate(program.inputs)}
    output_ordinals = {}
    for index, value in enumerate(program.outputs):
      output_ordinals.setdefault(id(value), []).append(index)
    for value in program.operations:
      own = tag(value)
      if id(value) in ordinals:
        names[id(value)] = load(ordinals[id(value)], own)
      else:
        name = self.unique(prefix + "_vec")
        arguments = tuple(self.scalar(a) if isinstance(a.type, I.ScalarType) else names[id(a)] for a in value.args)
        expression = self.register_instruction(
          value,
          own,
          arguments,
          tuple(None if isinstance(a.type, I.ScalarType) else tag(a) for a in value.args),
          native_bits=physical_tags is not None and self.environment.codegen_target.architecture == "arm",
        )
        self.line(f"auto {name} = {expression};")
        names[id(value)] = name
      if consume_output is not None and id(value) in output_ordinals:
        for index in output_ordinals[id(value)]:
          consume_output(index, own, names[id(value)])
    return tag(program.outputs[0]), tuple(names[id(value)] for value in program.outputs)

  def register_store(self, statement):
    plan = self.prepared.register_programs.get(id(statement))
    if plan is None:
      return False
    program = plan.program
    previous_full, cache = getattr(self, "full_vector", False), self.chunk_cache
    self.full_vector, self.chunk_cache = True, {}

    try:
      tag, values = self.register_program(
        program,
        lambda index, own: self.vector(
          program.inputs[index],
          own,
          program.inputs[index].type.shape,
          ("0",),
          str(I.constant(program.inputs[index].type.shape[0])),
        ),
        physical_tags=plan.tags,
      )
      stride = statement.destination.strides[0]
      active = self.scalar(statement.destination.shape[0])
      extent = self.scalar(program.outputs[0].type.shape[0])
      self.line(
        f'if (({active}) < 0 || ({active}) > ({extent})) throw std::invalid_argument("invalid register store prefix");'
      )
      options = f", vecops::vec::opt::first({active})"
      if I.constant(stride) != 1:
        options += f", vecops::vec::opt::strided({self.scalar(stride)})"
      self.write_register_value(statement, program.outputs[0], tag, values[0], options)
      return True
    finally:
      self.full_vector, self.chunk_cache = previous_full, cache

  def register_group_store(self, group, future):
    if any(store.destination.memory_hints is not None for store in group.stores):
      return False
    plan = self.prepared.register_programs.get(id(group))
    if plan is None:
      return False
    reads = read_accesses(
      tuple(value for store in group.stores for value in
            ((store.value, store.mask) if store.mask is not None else (store.value,))),
      self.environment.operations,
    )
    if reads is None:
      return False
    # As for ordinary stores, an empty prefix must not evaluate its inputs.
    self.opening(f"if (({self.scalar(group.stores[0].destination.shape[0])}) > 0)")
    guards = []
    for index, store in enumerate(group.stores):
      for other in group.stores[index + 1:]:
        if not self.register_disjoint_proven(store.destination, other.destination, group=group):
          guards.append(f"!({self.overlap(store.destination, other.destination)})")
      for read in reads:
        if not self.register_disjoint_proven(read.view, store.destination, group=group):
          guards.append(f"!({self.overlap(read.view, store.destination)})")
    conditional = bool(guards)
    self.opening("if (" + " && ".join(dict.fromkeys(guards)) + ") /* shared register outputs */"
                 if conditional else "/* shared register outputs: private disjoint storage */")
    snapshots = dict(self.snapshots)
    for store in group.stores:
      self.protect_store(store, future)
      self.check_store(store)
    previous_full, cache = getattr(self, "full_vector", False), self.chunk_cache
    self.full_vector, self.chunk_cache = True, {}
    def consume(index, tag, value):
      store, output = group.stores[index], plan.program.outputs[index]
      stride = store.destination.strides[0]
      active, extent = self.scalar(store.destination.shape[0]), self.scalar(output.type.shape[0])
      self.line(f'if (({active}) < 0 || ({active}) > ({extent})) throw std::invalid_argument("invalid register store prefix");')
      options = f", vecops::vec::opt::first({active})"
      if I.constant(stride) != 1:
        options += f", vecops::vec::opt::strided({self.scalar(stride)})"
      self.write_register_value(store, output, tag, value, options)

    try:
      self.register_program(
        plan.program,
        lambda index, own: self.vector(plan.program.inputs[index], own,
                                      plan.program.inputs[index].type.shape, ("0",),
                                      str(I.constant(plan.program.inputs[index].type.shape[0]))),
        physical_tags=plan.tags,
        consume_output=consume,
      )
    finally:
      self.full_vector, self.chunk_cache = previous_full, cache
    self.snapshots = snapshots
    self.close()
    if conditional:
      self.opening("else /* overlapping register outputs retain sequential effects */")
      self.block(I.Block(list(group.stores)))
      self.close()
    self.close()
    return True

  def write_register_value(self, statement, output, tag, value, options):
    pointer = self.pointer(statement.destination)
    predicate = output.type.mask or output.type.dtype == DT.bool_
    if statement.destination.dtype == DT.bool_:
      pointer = f"reinterpret_cast<unsigned char*>({pointer})"
      if not predicate:
        value = self.value_predicate(tag, value)
        predicate = True
    if predicate:
      value = self.predicate_value(tag, value)
    self.line(f"vecops::vec::store_convert({tag}{{}}, {pointer}, {value}{options});")
