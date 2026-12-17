# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Physical packed-ABI decoding; no matrix algorithm or packing traversal."""

import json
from contextlib import contextmanager
from functools import wraps

from .... import ir as I
from ....ir.matmul import packed_contract
from ..capabilities import CPP_TYPES
from ..geometry import GeometryDAG
from ..packing import packed_operands, packed_validation_key

FORMATS = {"dense": 0, "amx": 1, "sme": 2}


def validate_vector_region(emit):
  @wraps(emit)
  def scoped(self, region, *args, **kwargs):
    with self.packed_read_scope(*(operation.expression for operation in region.operations)):
      return emit(self, region, *args, **kwargs)

  return scoped


class PackedMemoryEmitter:
  def packed_storage_valid(self, value):
    view = value.data
    shape = ", ".join(self.scalar(n) for n in view.shape)
    strides = ", ".join(self.scalar(s) for s in view.strides)
    storage = (f"vecops_dsl::packed_storage_valid<{len(view.shape)}>("
               f"{self.storage_pointer(view.storage)}, {self.scalar(view.offset)}, {self.scalar(value.args[0])}, "
               f"{{{shape}}}, {{{strides}}})")
    if len(value.args) == 2:
      return f"(vecops_dsl::packed_svl_matches({self.scalar(value.args[1])}) && {storage})"
    return storage

  @contextmanager
  def packed_read_scope(self, *values):
    with self.packed_requirements(packed_operands(*values)):
      yield

  @contextmanager
  def packed_requirements(self, requirements, active=None):
    previous = self.packed_valid
    self.packed_valid = set(previous)
    try:
      if active is not None:
        self.opening(f"if ({active})")
      for packed in requirements:
        key = self.require_packed(packed)
        self.packed_valid.add(key)
      if active is not None:
        self.close()
      yield
    finally:
      self.packed_valid = previous

  @contextmanager
  def packed_store_scope(self, statement):
    """A nonempty store validates once before snapshots or consumption."""
    shape = statement.destination.shape
    required = tuple(packed_operands(statement.value, statement.mask)) if shape and self.packed_backings else ()
    sizes = tuple(map(I.constant, shape))
    if not required or any(type(size) is int and size <= 0 for size in sizes):
      yield None
      return
    active = None
    dynamic = [extent for extent, size in zip(shape, sizes) if size is None]
    if dynamic:
      active = self.unique("packed_store_nonempty")
      condition = " && ".join(f"({self.scalar(extent)}) > 0" for extent in dynamic)
      self.line(f"const bool {active} = {condition};")
    with self.packed_requirements(required, active):
      yield active or "true"

  def require_packed(self, packed):
    if not hasattr(self, "packed_validations"):
      self.packed_validations, self.packed_geometry = {}, GeometryDAG()
    entry = self.packed_validations.get(id(packed))
    if entry is None:
      _, contract = packed_contract(packed)
      key = packed_validation_key(contract.condition, self.packed_geometry)
      self.packed_validations[id(packed)] = packed, key, contract
    else:
      _, key, contract = entry
    if key in self.packed_valid:
      return key
    check = self.packed_storage_valid(contract.condition)
    self.line(f"if (!{check}) throw std::invalid_argument({json.dumps(contract.message)});")
    return key

  def packed_offset(self, packed, s, k):
    shape = packed.shape
    if packed.origins:
      os, ok = packed.origins if packed.side == "A" else packed.origins[::-1]
      s, k = f"(({s})+({self.scalar(os)}))", f"(({k})+({self.scalar(ok)}))"
    spatial, extent_k = shape if packed.side == "A" else shape[::-1]
    return f"vecops_dsl::pack_offset<{CPP_TYPES[packed.view.dtype]}, {FORMATS[packed.format]}, {'true' if packed.side == 'B' else 'false'}>({s}, {k}, {self.scalar(spatial)}, {self.scalar(extent_k)})"

  def packed_vector(self, value, tag, root_shape, coords, active, axis, *, stream=True):
    packed = value.data
    if stream:
      self.require_packed(packed)
    own = self.coordinates(value.type.shape, root_shape, coords)
    own_axis = axis - (len(root_shape) - len(value.type.shape))
    along_k = own_axis == (1 if packed.side == "A" else 0)
    s, k = own if packed.side == "A" else own[::-1]
    backing = value.args[0] if value.args else None
    pointer = self.pointer(backing.data if backing is not None else packed.view)
    if backing is not None and id(backing) in self.snapshots:
      saved, condition = self.snapshots[id(backing)]
      pointer = f"({condition} ? {self.pointer(saved)} : {pointer})"
    offset = self.packed_offset(packed, s, k)
    native = self.tag_dtypes[tag] == packed.view.dtype
    if (
      packed.format == "dense"
      or stream
      and along_k
      and packed.side == "A"
      and packed.format == "amx"
      and self.tag_dtypes[tag].itemsize >= packed.view.dtype.itemsize
    ):

      def contiguous():
        name = self.unique("packed_stream")
        stride = ""
        if not along_k:
          extent_k = packed.shape[1 if packed.side == "A" else 0]
          stride = f",vecops::vec::opt::strided({self.scalar(extent_k)})"
        self.line(
          f"auto {name}=vecops::vec::load_convert({tag}{{}},{pointer}+({offset}),vecops::vec::opt::first({active}){stride});"
        )
        return name

      if packed.format == "dense":
        return contiguous()
      # AMX A is contiguous only inside one physical K block. A virtual
      # reduction vector may cross that block, including a shortened panel.
      origin = packed.origins[1] if packed.origins else None
      physical_k = f"(({k})+({self.scalar(origin)}))" if origin is not None else k
      block = f"vecops_dsl::pack_kblock<{CPP_TYPES[packed.view.dtype]},1>()"
      if self.environment.codegen_target.architecture == "x86":
        origin_s = packed.origins[0] if packed.origins else None
        physical_s = f"(({s})+({self.scalar(origin_s)}))" if origin_s is not None else s
        name = self.unique("packed_amx_panel")
        extent_k = self.scalar(packed.shape[1])
        self.line(
          f"auto {name}=vecops_dsl::load_amx_a_panel({tag}{{}}, {pointer}, {physical_s}, {physical_k}, {extent_k}, {active});"
        )
        return name
      return self.conditional_vector(
        value.type,
        tag,
        f"({active}) <= ({block}) - (({physical_k}) % ({block}))",
        contiguous,
        lambda: self.packed_vector(value, tag, root_shape, coords, active, axis, stream=False),
      )
    kp = max(1, 4 // packed.view.dtype.itemsize)
    # A fixed K tail may contain less than one packed instruction group.
    # Reinterpreting one bf16 lane as uint32 (or 1-3 i8 lanes as uint32)
    # is not a valid ViewAs. Preserve the grouped stream for whole groups;
    # use the scalar packed-offset path below for incomplete fixed vectors.
    complete_groups = self.fixed_tag_lanes.get(tag, kp) % kp == 0
    if (
      stream
      and along_k
      and complete_groups
      and (packed.format == "sme" or packed.side == "B" and packed.format == "amx")
    ):
      input_tag = f"vecops::vec::Rebind<{CPP_TYPES[packed.view.dtype]},{tag}>"
      word_type = "std::uint64_t" if packed.view.dtype.itemsize == 8 else "std::uint32_t"
      bits = f"vecops::vec::ViewAs<{word_type},{input_tag}>"
      panel = f"vecops_dsl::pack_panel<{CPP_TYPES[packed.view.dtype]},{FORMATS[packed.format]}>()"

      def grouped():
        name = self.unique("packed_k_stream")
        self.line(
          f"auto {name}=vecops::vec::bitcast({input_tag}{{}},{bits}{{}},vecops::vec::load({bits}{{}},reinterpret_cast<const {word_type}*>({pointer}+({offset})),vecops::vec::opt::first((({active})+{kp}-1)/{kp}),vecops::vec::opt::strided({panel})));"
        )
        if not native:
          converted = self.unique("packed_stream_conversion")
          self.line(f"auto {converted}=vecops::vec::convert({tag}{{}},{input_tag}{{}},{name});")
          name = converted
        return self.zero_packed_tail(tag, name, active)

      origin = packed.origins[1 if packed.side == "A" else 0] if packed.origins else None
      physical_k = f"(({k})+({self.scalar(origin)}))" if origin is not None else k
      return self.conditional_vector(
        value.type,
        tag,
        f"(({physical_k}) % {kp}) == 0",
        grouped,
        lambda: self.packed_vector(value, tag, root_shape, coords, active, axis, stream=False),
      )
    name, lane = self.unique("packed_vector"), self.unique("packed_lane")
    self.line(f"auto {name} = vecops::vec::zeros({tag}{{}});")
    self.opening(f"for (vecops::nint_t {lane}=0; {lane} < {active}; ++{lane})")
    indices = [f"({c}) + {lane}" if i == own_axis else c for i, c in enumerate(own)]
    s, k = indices if packed.side == "A" else indices[::-1]
    offset = self.packed_offset(packed, s, k)
    scalar = self.scalar_convert(self.tag_dtypes[tag], f"{pointer}[{offset}]", packed.view.dtype)
    self.line(f"{name} = vecops::vec::set({tag}{{}}, {name}, {lane}, {scalar});")
    self.close()
    return name

  def zero_packed_tail(self, tag, value, active):
    name = self.unique("matrix_tail_zero")
    self.line(
      f"auto {name}=vecops::vec::blend({tag}{{}},vecops::vec::zeros({tag}{{}}),vecops::vec::mwhilelt({tag}{{}},0,{active}),{value});"
    )
    return name
