# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Coordinate projections and enclosing byte spans for memory views."""

from dataclasses import replace

from .. import ir as I
from .affine import canonical_integer, interval_endpoint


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
    and root_layout_matches(view, view)
    and all(value.op in {"literal", "raw", "symbol"} for value in (*view.shape, *view.strides))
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
  region = I.ViewRegion(
    shape, strides, origin, shape, (1,) * len(shape),
    tuple(range(len(shape))), (False,) * len(shape),
    exact_starts=origin, affine_partition=False, root_offset=offset, span_source=view,
  )
  return replace(view, shape=shape, strides=strides, offset=offset, region=region)


def axis_footprints(view):
  """Yield axis, lower bound, width, and whether this is a requested clip.

  Requested intervals can keep their affine origin with a runtime guard
  that validates the start for every program. For composed clips, use the
  actual clamped coordinates and active width whenever they are known.
  """
  region = view.region
  if region is None or not region.affine_partition and region.exact_starts is None:
    return
  starts = region.starts if region.affine_partition else region.exact_starts
  for axis, (start, width, clipped) in enumerate(zip(starts, region.widths, region.clipped)):
    if clipped and not region.affine_partition:
      if axis not in region.axes or region.steps[axis] != 1:
        continue
      width = view.shape[region.axes.index(axis)]
    yield axis, start, width, clipped


def interval_within_axis(start, width, extent, bounds):
  """Prove containment including the encoding of checked packed prefixes."""
  if I.constant(start) == 0 and I.same_expr(width, extent):
    return True
  if (
    I.constant(width) == 1 and start.op == "packing_offset" and extent.op == "packing_size"
    and start.data[:2] == extent.data and all(I.same_expr(a, b) for a, b in zip(start.args[2:], extent.args))
  ):
    # In-bounds spatial and reduction coordinates map into the matching
    # padded packing extent. The producer's checked size covers the padding.
    return all(interval_within_axis(index, width, size, bounds) for index, size in zip(start.args, extent.args))
  low = interval_endpoint(start, bounds, upper=False)
  end = interval_endpoint(I.binary("sub", I.binary("add", start, width), extent), bounds, upper=True)
  return proves_sign(low, nonnegative=True) and proves_sign(end, nonnegative=False)


def proves_sign(value, *, nonnegative):
  if value is None:
    return False
  value = canonical_integer(value)
  literal = I.constant(value)
  if type(literal) is int:
    return literal >= 0 if nonnegative else literal <= 0
  if value.op in {"min", "max"}:
    combine = any if nonnegative == (value.op == "max") else all
    return combine(proves_sign(arm, nonnegative=nonnegative) for arm in value.args)
  return False
