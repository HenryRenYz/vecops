# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Coordinate projections and enclosing byte spans for memory views."""

from dataclasses import replace

from .. import ir as I


def disjoint_by_ownership(first, second):
  """Simultaneously live private allocations cannot overlap other roots.

  Two caller-owned arguments may alias. Distinct views of one allocation
  also require a span or partition proof, even for a private allocation.
  """
  return first.storage != second.storage and (first.owned or second.owned)


def index_in_axis(index, extent):
  """Express an active scalar index's logical view contract."""
  return I.binary("and", I.binary("ge", index, I.literal(0)), I.binary("lt", index, extent))


def clipped_extent_upper(view, axis):
  """Bound the logical length of a clipped slice in its current coordinates."""
  region = view.region
  if region is None or not region.clipped[root_axis := region.axes[axis]]:
    return None
  # Clipping a half-open slice cannot add selected positions. The requested
  # distance is in root coordinates, so divide by the cumulative root step,
  # including when the current slice is itself a subview.
  distance = I.binary("max", I.literal(0), region.widths[root_axis])
  return I.binary("ceildiv", distance, I.literal(region.steps[root_axis]))


def permute_view(view, axes):
  region = view.region
  if region is not None:
    region = replace(region, axes=tuple(region.axes[i] for i in axes))
  return replace(view, shape=tuple(view.shape[i] for i in axes),
                 strides=tuple(view.strides[i] for i in axes), region=region)


def layouts_can_match(first, second):
  """Reject a runtime same-mapping check with a known incompatible layout."""
  if first.dtype != second.dtype or len(first.shape) != len(second.shape):
    return False
  for a, b in zip((*first.shape, *first.strides), (*second.shape, *second.strides)):
    a, b = I.constant(a), I.constant(b)
    if type(a) is int and type(b) is int and a != b:
      return False
  return True


def root_layout_matches(view, root, same=I.same_expr):
  """Match a view's physical root against the view checked at the boundary."""
  region = view.region
  return (
    region is not None and region.root_offset is not None
    and view.storage == root.storage and view.dtype.itemsize == root.dtype.itemsize
    and len(region.root_shape) == len(root.shape)
    and same(region.root_offset, root.offset)
    and all(same(a, b) for a, b in zip(
      (*region.root_shape, *region.root_strides), (*root.shape, *root.strides), strict=True,
    ))
  )


def covered_by_root(view, root, same=I.same_expr):
  """Follow only checked root mappings and recorded bounded reindexings."""
  while view.storage == root.storage and view.dtype.itemsize == root.dtype.itemsize:
    if root_layout_matches(view, root, same) or (
      len(view.shape) == len(root.shape) and same(view.offset, root.offset)
      and all(same(a, b) for a, b in zip(
        (*view.shape, *view.strides), (*root.shape, *root.strides), strict=True,
      ))
    ):
      return True
    source = None if view.region is None else view.region.span_source
    if source is None or source.dtype != view.dtype:
      break
    view = source
  return False


def entry_tensor_root(parameters, view):
  """Whether a checked view is a whole, invocation-stable ABI tensor."""
  return (
    view.storage in parameters and not view.owned and I.constant(view.offset) == 0
    and view.region is not None and view.region.abi_root
    and root_layout_matches(view, view)
  )


def select_view_axis(view, axis, index):
  """Fix one logical axis at an index proven in bounds by the caller."""
  region = view.region
  if region is not None:
    root_axis = region.axes[axis]
    first, exact = list(region.starts), list(region.exact_starts or region.starts)
    widths, clipped = list(region.widths), list(region.clipped)
    displacement = I.binary("mul", index, I.literal(region.steps[root_axis]))
    first[root_axis] = I.binary("add", first[root_axis], displacement)
    exact[root_axis] = I.binary("add", exact[root_axis], displacement)
    affine = region.affine_partition and not clipped[root_axis]
    widths[root_axis], clipped[root_axis] = I.literal(1), False
    region = replace(
      region,
      starts=tuple(first),
      exact_starts=tuple(exact),
      widths=tuple(widths),
      clipped=tuple(clipped),
      axes=region.axes[:axis] + region.axes[axis + 1:],
      affine_partition=affine,
    )
  offset = I.binary("add", view.offset, I.binary("mul", index, view.strides[axis]))
  return replace(
    view,
    shape=view.shape[:axis] + view.shape[axis + 1:],
    strides=view.strides[:axis] + view.strides[axis + 1:],
    offset=offset,
    region=region,
  )


def reindex_bounded_view(view, shape, strides, *, offset=None):
  """Start a new logical root inside a proven byte span.

  The caller establishes that the entire new root lies inside the input
  view, e.g. by checking density and element count for a reshape or prefix.
  Ownership of a descendant also requires keeping its indices inside this
  new root. Retaining the immediate source allows successive reindexings
  to prove containment at each step.
  """
  offset = view.offset if offset is None else offset
  origin = (I.literal(0),) * len(shape)
  indices = () if view.region is None else tuple((None, index, extent) for _, index, extent in view.region.indices)
  region = I.ViewRegion(
    shape, strides, origin, shape, (1,) * len(shape),
    tuple(range(len(shape))), (False,) * len(shape),
    exact_starts=origin, affine_partition=False, root_offset=offset, span_source=view, indices=indices,
  )
  return replace(view, shape=shape, strides=strides, offset=offset, region=region)
