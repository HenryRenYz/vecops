# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Prepare every CPU emission alternative before printing C++.

Alias fallbacks, snapshots and axis-reduction tails used to run compiler passes
inside the emitter. The catalog separates that work from source printing. Its
unused alternatives are not reported as emitted regions; identifier binding
for scratch buffers does not re-run lowering or optimization.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from types import MappingProxyType

from .... import _dtype as DT
from ... import ir as I
from ...ir.iteration import AxisResult
from ...lowering.tile_to_vector import lower_axis, lower_axis_fold, lower_reduction, lower_region, lower_stores
from ...operations import Trait, has
from ...pipeline import cpu_memory_pipeline


def snapshot_strides(view):
  """Keep a proven unit-stride axis in dense snapshots.

  Row-major snapshots of K-contiguous B introduce a gather alternative in
  every otherwise contiguous dot load, even when the operands do not alias.
  Preserve that axis without retaining source padding, negative strides or
  overlapping/broadcast storage. Unknown layouts retain the row-major default.
  """
  rank = len(view.shape)
  unit = next((axis for axis in reversed(range(rank)) if I.constant(view.strides[axis]) == 1), rank - 1)
  order = tuple(axis for axis in range(rank) if axis != unit) + (unit,)
  strides, extent = [None] * rank, I.literal(1)
  for axis in reversed(order):
    strides[axis] = extent
    extent = I.binary("mul", extent, view.shape[axis])
  return tuple(strides)


@dataclass(frozen=True)
class PreparedKernel:
  vectors: object
  stores: object
  axes: object
  snapshots: object
  reductions: object
  transposes: object
  grids: object = field(default_factory=dict)
  grid_regions: object = field(default_factory=dict)
  resident_grid: object = None
  states: object = field(default_factory=dict)
  state_regions: object = field(default_factory=dict)
  primitives: object = field(default_factory=dict)
  register_layouts: object = field(default_factory=dict)
  register_layout_decisions: object = field(default_factory=dict)
  register_programs: object = field(default_factory=dict)
  hardware: object = field(default_factory=dict)
  storage: object = None
  private_captures: object = field(default_factory=dict)
  immutable_geometry: object = field(default_factory=dict)
  entry_geometry: object = None
  reshape_suffixes: object = field(default_factory=dict)
  memory_proof_witness: object = field(default=None, repr=False, compare=False)
  partition_proofs: object = field(default_factory=dict)
  broadcast_proofs: object = field(default_factory=dict)
  scalar_geometry: object = field(default_factory=dict)
  store_alignment_proofs: object = field(default_factory=dict)
  aligned_stores: object = field(default_factory=dict)
  loop_versions: object = field(default_factory=dict)
  writable_stores: object = field(default_factory=dict)
  pass_trace: list = field(default_factory=list)

  def store(self, statement):
    return self.stores[id(statement)]

  def axis(self, expression, unroll):
    return self.axes[(id(expression), unroll)]

  def reduction(self, expressions, stores=()):
    return self.reductions[(tuple(map(id, expressions)), tuple(map(id, stores)))]

  def snapshot(self, load, storage):
    template = self.snapshots[id(load)]
    original = template.effects[0].store
    statement = replace(original, destination=replace(original.destination, storage=storage))
    region = replace(template, effects=tuple(replace(effect, store=statement) for effect in template.effects))
    return statement, region


def prepare(vectors, *, memory_manager=None):
  """Lower all latent regions using the same per-compilation pass snapshot."""
  manager = vectors.manager
  stores, axes, snapshots, reductions, transposes = {}, {}, {}, {}, {}
  seen = set()
  state_regions = {}
  primitives = {}

  def visit(value):
    if isinstance(value, (tuple, list)):
      for item in value:
        visit(item)
      return
    if not isinstance(value, I.Node) or id(value) in seen:
      return
    seen.add(id(value))
    if isinstance(value, I.IndexedStore):
      indices = tuple(
        I.Expr(replace(index.type, dtype=DT.int64), "cast", (index,))
        if index.type.dtype != DT.int64 else index
        for index in value.indices
      )
      roots = (*indices, value.value) + ((value.mask,) if value.mask is not None else ())
      primitives[id(value)] = lower_region(
        value.shape, value.value.type.dtype, roots, unroll=1, manager=manager
      )
    if isinstance(value, (I.DeclareState, I.UpdateState)):
      from .state import state_view, stored_value

      store = I.Store(state_view(value.state), stored_value(value.state, value.value))
      state_regions[id(value)] = lower_stores((store,), manager=manager)
      state_regions[(id(value), "register")] = lower_region(
        value.state.type.shape, value.state.type.dtype, (value.value,), unroll=1, manager=manager
      )
    if isinstance(value, I.Store) and value.destination.shape and id(value) not in vectors.plans:
      stores[id(value)] = lower_stores((value,), opaque=vectors.kernel.materializations, manager=manager)
    if isinstance(value, I.Expr):
      if has(value, Trait.MASK_REDUCTION):
        source = value.args[0]
        primitives[id(value)] = lower_region(
          source.type.shape, source.type.dtype, (source,), unroll=value.data, manager=manager
        )
      if value.op == "axis_reduce":
        axis, operation, unroll = value.data
        for count in dict.fromkeys((unroll, 1)):
          axes[(id(value), count)] = (
            lower_axis(value.args[0], value.type.dtype, axis, operation, count, manager=manager)
            if not isinstance(value.data, AxisResult)
            else lower_axis_fold(value.data.fold, value.type.dtype, count, manager=manager)
          )
      elif has(value, Trait.SCALAR_REDUCTION) and id(value) not in vectors.plans:
        reductions[((id(value),), ())] = lower_reduction((value,), manager=manager)
      elif has(value, Trait.MEMORY_READ) and isinstance(value.type, I.TileType):
        shape = value.type.shape
        destination = I.View(
          "snapshot",
          value.type.dtype,
          shape,
          snapshot_strides(value.data)
          if value.op == "load"
          else snapshot_strides(I.View("", value.type.dtype, shape, (I.literal(1),) * len(shape), I.literal(0))),
          I.literal(0),
          owned=True,
        )
        snapshots[id(value)] = lower_stores(
          (I.Store(destination, value),), opaque=vectors.kernel.materializations, manager=manager
        )
    for descriptor in fields(value):
      visit(getattr(value, descriptor.name))

  visit(vectors.kernel.body)
  visit(tuple(vectors.kernel.bindings.values()))
  visit = None
  # Registration changes after this point cannot change a source emission.
  prepared = PreparedKernel(
    vectors,
    *(MappingProxyType(plans) for plans in (stores, axes, snapshots, reductions, transposes)),
    state_regions=MappingProxyType(state_regions),
    primitives=MappingProxyType(primitives),
  )
  prepared = (memory_manager or cpu_memory_pipeline(options=manager.options)).run(prepared)
  return prepared
