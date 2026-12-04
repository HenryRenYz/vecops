# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""CPU numeric conversion and lane-phase geometry."""

from ..... import _dtype as DT
from .... import ir as I
from ..capabilities import CPP_TYPES


class ConversionEmitter:
  @staticmethod
  def conversion_options(policy):
    if policy.wrap:
      return ", vecops::vec::cvt::wrap"
    if policy.fits_destination:
      return ", vecops::vec::opt::assume(vecops::vec::cvt::fits_destination)"
    if policy.preserve_subnormals:
      return ", vecops::vec::opt::fp::preserve_subnormals"
    return ""

  def lane_conversion_scalar(self, value, index):
    source = value.args[0]
    policy = value.data

    def converted(mapped):
      scalar = self.geometry_scalar(source, mapped)
      if policy.wrap:
        return f"vecops::wrap_convert<{CPP_TYPES[value.type.dtype]}>({scalar})"
      return self.scalar_convert(value.type.dtype, scalar, source.type.dtype)

    if not policy.narrowing:
      return converted(f"(({index})*{policy.ratio}+{policy.phase})")
    condition = I.Expr(I.ScalarType(DT.bool_), "raw", data=f"({index})%{policy.ratio}=={policy.phase}")
    return self.scalar_select(
      condition,
      lambda: converted(f"(({index})/{policy.ratio})"),
      lambda: f"{CPP_TYPES[value.type.dtype]}{{}}",
      value.type.dtype,
    )

  def lane_conversion_vector(self, value, tag, shape, coords, active, axis):
    source = value.args[0]
    policy = value.data
    (origin,) = self.coordinates(value.type.shape, shape, coords)
    extent = value.type.shape[0]

    def broadcast():
      return f"vecops::vec::fill({tag}{{}}, {self.lane_conversion_scalar(value, origin)})"

    def varying():
      geometry = self.tag_geometry.get(tag)
      before, after = source.type.dtype.itemsize, value.type.dtype.itemsize
      if geometry is None or (geometry[0] and 16 * 2 ** geometry[1] < before) or (
        not geometry[0] and geometry[1] * after % before
      ):
        return self.geometry_vector(value, tag, shape, coords, active, axis)

      def native():
        source_tag = self.view_as_tag(source.type.dtype, tag)
        if policy.narrowing:
          source_origin = f"(({origin})/{policy.ratio})"
          source_active = f"((({active})+{policy.ratio - 1})/{policy.ratio})"
        else:
          source_origin = f"(({origin})*{policy.ratio})"
          source_active = f"(({active})*{policy.ratio})"
        operand = self.vector(source, source_tag, source.type.shape, (source_origin,), source_active, 0)
        return self.register_instruction(value, tag, (operand,), (source_tag,))

      if policy.narrowing and origin != "0":
        return self.conditional_vector(
          value.type, tag, f"({origin})%{policy.ratio}==0", native,
          lambda: self.geometry_vector(value, tag, shape, coords, active, axis),
        )
      return native()

    if axis < len(shape) - 1:
      return broadcast()
    if not self.same_geometry(extent, shape[axis]):
      size = I.constant(extent)
      if size == 1:
        return broadcast()
      if size is None:
        return self.conditional_vector(value.type, tag, f"({self.scalar(extent)})==1", broadcast, varying)
    return varying()
