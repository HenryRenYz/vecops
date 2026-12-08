# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Streaming operands are created and consumed within one SME region."""

from .... import ir as I
from ..capabilities import CPP_TYPES


class SMEInstructionEmitter:
  def streaming_mask(self, tag, dtype, extent):
    """Use all lanes only for the captured or explicit streaming geometry.

    A CPU model, ordinary VL, or a larger logical view does not prove this.
    Partial/unknown prefixes keep the normal bounded mask operation.
    """
    native = self.environment.vector_state.sme_bytes
    if (
      native is not None
      and I.constant(extent) == native // dtype.itemsize
      or extent.op == "streaming_lanes"
      and extent.data.itemsize == dtype.itemsize
    ):
      return f"vecops::vec::mtrue({tag}{{}})"
    return f"vecops::vec::mwhilelt({tag}{{}}, 0, {self.scalar(extent)})"

  def emit_sme_instruction(self, statement):
    if statement.operation == "sme.apply":
      expression, source = statement.operands
      handle = statement.vector
      source_tag = source.name + "_tag"
      self.tag_dtypes[source_tag] = source.dtype
      # A previous selection may have narrowed this logical word. Preserve
      # its geometry when another helper consumes the region-local handle.
      self.tag_geometry.setdefault(source_tag, (True, source.word_power))
      tag = handle.name + "_tag"
      result_tag = self.rebound_tag(handle.dtype, source_tag)
      self.line(f"using {tag} = {result_tag};")
      self.tag_dtypes[tag] = handle.dtype
      self.tag_geometry[tag] = (True, handle.word_power)
      previous_cache = self.chunk_cache
      previous_selection = getattr(self, "streaming_selection_scope", False)
      self.chunk_cache, self.streaming_selection_scope = {}, True
      try:
        value = self.vector(expression, tag, (handle.extent,), ("0",), self.scalar(handle.extent))
        self.line(f"auto {handle.name} = {value};")
        self.line(f"auto {handle.name}_mask = vecops::vec::mwhilelt({tag}{{}}, 0, {self.scalar(handle.extent)});")
      finally:
        self.chunk_cache, self.streaming_selection_scope = previous_cache, previous_selection
    elif statement.operation == "sme.mask":
      mask = statement.vector
      tag = mask.name + "_tag"
      unsigned = f"std::uint{mask.dtype.itemsize * 8}_t"
      self.line(f"using {tag} = vecops::vec::ScalableTag<{unsigned}, 0>;")
      self.line(f"const auto {mask.name} = {self.streaming_mask(tag, mask.dtype, mask.extent)};")
    elif statement.operation in {"sme.load_hor", "sme.load_ver", "sme.store_hor", "sme.store_ver"}:
      view, index = statement.view, statement.slice_index
      word_bytes = statement.operands[0].itemsize
      unsigned = f"std::uint{word_bytes * 8}_t"
      tag, mask = self.unique("za_slice_tag"), self.unique("za_slice_mask")
      self.line(f"using {tag} = vecops::vec::ScalableTag<{unsigned}, 0>;")
      count = view.shape[0]
      if word_bytes != view.dtype.itemsize:
        count = I.binary(
          "floordiv", I.binary("mul", count, I.literal(view.dtype.itemsize)), I.literal(word_bytes)
        )
      self.line(f"auto {mask} = {self.streaming_mask(tag, statement.operands[0], count)};")
      const = "const " if statement.operation.startswith("sme.load") else ""
      instruction = statement.operation.split(".")[1]
      pointer = self.pointer(view)
      if I.constant(view.shape[0]) == 0:
        pointer = self.storage_pointer(view.storage)
      elif I.constant(view.shape[0]) is None:
        pointer = f"({self.scalar(view.shape[0])}>0 ? {pointer} : {self.storage_pointer(view.storage)})"
      self.line(
        f"vecops::vec::sme::{instruction}<{statement.tile}>(static_cast<std::uint32_t>({self.scalar(index)}), {mask}, reinterpret_cast<{const}{unsigned}*>({pointer}));"
      )
    elif statement.operation in {"sme.load_bits", "sme.store_bits"}:
      handle, view = statement.vector, statement.view
      tag = handle.name + "_tag"
      memory_tag = self.unique("streaming_bits_tag")
      memory_type = f"std::uint{view.dtype.itemsize * 8}_t"
      self.line(f"using {memory_tag} = vecops::vec::ScalableTag<{memory_type}, 0>;")
      mask = self.unique("streaming_bits_mask")
      self.line(f"auto {mask} = {self.streaming_mask(memory_tag, view.dtype, view.shape[0])};")
      if statement.operation == "sme.load_bits":
        self.line(f"using {tag} = vecops::vec::ScalableTag<{CPP_TYPES[handle.dtype]}, 0>;")
        self.line(f"auto {handle.name}_mask = {self.streaming_mask(tag, handle.dtype, handle.extent)};")
        self.line(
          f"auto {handle.name} = vecops::vec::bitcast({tag}{{}}, {memory_tag}{{}}, "
          f"vecops::vec::load({memory_tag}{{}}, reinterpret_cast<const {memory_type}*>({self.pointer(view)}), "
          f"vecops::vec::opt::masked({mask})));"
        )
      else:
        self.line(
          f"vecops::vec::store({memory_tag}{{}}, reinterpret_cast<{memory_type}*>({self.pointer(view)}), "
          f"vecops::vec::bitcast({memory_tag}{{}}, {tag}{{}}, {handle.name}), vecops::vec::opt::masked({mask}));"
        )
    elif statement.operation == "sme.load":
      handle = statement.vector
      tag = handle.name + "_tag"
      self.line(f"using {tag} = vecops::vec::ScalableTag<{CPP_TYPES[handle.dtype]}, 0>;")
      self.line(f"auto {handle.name}_mask = {self.streaming_mask(tag, handle.dtype, handle.extent)};")
      access = statement.operands[1] if len(statement.operands) == 2 else handle.extent
      memory_mask = f"{handle.name}_mask"
      if access is not handle.extent:
        # Mask options reference the predicate. Keep the clipped memory mask
        # alive for the load independently of the result's logical prefix.
        memory_mask = f"{handle.name}_memory_mask"
        self.line(f"auto {memory_mask} = {self.streaming_mask(tag, handle.dtype, access)};")
      stride = (
        f", vecops::vec::opt::strided({self.scalar(statement.view.strides[0])})"
        if statement.operands and statement.operands[0] is True and I.constant(statement.view.strides[0]) != 1
        else ""
      )
      pointer = self.pointer(statement.view)
      if I.constant(access) == 0:
        pointer = self.storage_pointer(statement.view.storage)
      elif I.constant(access) is None:
        pointer = f"({self.scalar(access)}>0 ? {pointer} : {self.storage_pointer(statement.view.storage)})"
      # Identical storage/compute types need no conversion or post-load blend.
      # The public masked load already zeroes inactive lanes. A proven unit
      # stride uses contiguous addressing, rather than constructing a gather.
      operation = "load" if handle.dtype == statement.view.dtype else "load_convert"
      self.line(
        f"auto {handle.name} = vecops::vec::{operation}({tag}{{}}, {pointer}, vecops::vec::opt::masked({memory_mask}){stride});"
      )
    elif statement.operation == "sme.store":
      handle = statement.vector
      tag, pointer = handle.name + "_tag", self.pointer(statement.view)
      if statement.operands:
        second, = statement.operands
        wide = self.unique("za_pair_tag")
        self.line(f"using {wide} = vecops::vec::Twice<{tag}>;")
        pair = f"vecops::vec::concat({wide}{{}}, {handle.name}, {second.name})"
        self.line(f"vecops::vec::store_convert({wide}{{}}, {pointer}, {pair});")
      else:
        self.line(f"vecops::vec::store_convert({tag}{{}}, {pointer}, {handle.name}, vecops::vec::opt::masked({handle.name}_mask));")
    elif statement.operation in {"sme.read_hor", "sme.read_ver", "sme.write_hor", "sme.write_ver"}:
      handle, index = statement.vector, statement.slice_index
      tag, bits = handle.name + "_tag", self.unique("za_vector_bits")
      unsigned = f"std::uint{handle.dtype.itemsize * 8}_t"
      self.line(f"using {bits} = vecops::vec::ScalableTag<{unsigned}, 0>;")
      mask = self.unique("za_vector_mask")
      predicate = (
        statement.operands[0].name
        if statement.operands and isinstance(statement.operands[0], I.SMEMask)
        else self.streaming_mask(bits, handle.dtype, handle.extent)
      )
      self.line(f"auto {mask} = {predicate};")
      instruction = statement.operation.split(".")[1]
      slice_index = f"static_cast<std::uint32_t>({self.scalar(index)})"
      if instruction.startswith("read"):
        self.line(f"using {tag} = vecops::vec::ScalableTag<{CPP_TYPES[handle.dtype]}, 0>;")
        self.line(f"auto {handle.name}_mask = {mask};")
        self.line(
          f"auto {handle.name} = vecops::vec::bitcast({tag}{{}}, {bits}{{}}, vecops::vec::sme::{instruction}<{statement.tile}>({bits}{{}}, {slice_index}, {mask}));"
        )
      else:
        self.line(
          f"vecops::vec::sme::{instruction}<{statement.tile}>({slice_index}, {mask}, vecops::vec::bitcast({bits}{{}}, {tag}{{}}, {handle.name}));"
        )
    elif statement.operation == "sme.addha":
      rows, columns, value = statement.operands
      tag = f"{value.name}_tag"
      active = self.unique("za_active_columns")
      self.line(f"auto {active} = vecops::vec::mask_and({tag}{{}}, {columns.name}, {value.name}_mask);")
      self.line(f"vecops::vec::sme::addha<{statement.tile}, {CPP_TYPES[value.dtype]}>({rows.name}, {active}, {value.name});")
    elif statement.operation == "sme.mopa":
      dtype, a, b = statement.operands
      self.line(
        f"vecops::vec::sme::mopa<{statement.tile}, {CPP_TYPES[dtype]}, {CPP_TYPES[a.dtype]}, {CPP_TYPES[b.dtype]}>({a.name}_mask, {b.name}_mask, {a.name}, {b.name});"
      )
    elif statement.operation == "sme.store_tile":
      view = statement.view
      unsigned = "std::uint64_t" if view.dtype.itemsize == 8 else "std::uint32_t"
      row, tag, mask = self.unique("za_row"), self.unique("za_tag"), self.unique("za_mask")
      self.line(f"using {tag} = vecops::vec::ScalableTag<{unsigned}, 0>;")
      self.line(f"auto {mask} = vecops::vec::mwhilelt({tag}{{}}, 0, {self.scalar(view.shape[1])});")
      self.opening(f"for (vecops::nint_t {row}=0; {row}<({self.scalar(view.shape[0])}); ++{row})")
      self.line(
        f"vecops::vec::sme::store_hor<{statement.tile}>({row}, {mask}, reinterpret_cast<{unsigned}*>({self.pointer(view, (row, '0'))}));"
      )
      self.close()
    else:
      return False
    return True
