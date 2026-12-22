# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Describe one CPU scratch plan and emit non-owning bindings."""

from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import dataclass

from ..... import _dtype as DT
from .... import ir as I
from ....analysis.scoped_geometry import team_capacity
from ..capabilities import CPP_TYPES
from ..workspace import ScratchGeometry
from .geometry import GeometryEmission


@dataclass(frozen=True)
class ScratchExtent:
  shape: tuple[I.Expr, ...]
  guards: tuple[tuple[I.Expr, bool], ...]


@dataclass
class ScratchRequest:
  name: str
  dtype: DT.DType
  capacities: list[ScratchExtent]
  worker: bool
  owner: object | None
  launch_guards: tuple[tuple[I.Expr, bool], ...]


class WorkspaceEmitter:
  def init_scratch(self):
    storage = self.prepared.storage
    self.scratch_geometry = (
      storage.scratch_geometry if storage is not None and storage.scratch_geometry is not None
      else ScratchGeometry(self.ir, self.environment.operations)
    )
    self.scratch_subject = None
    self.scratch_requests = {}
    self.scratch_replica = None
    self.scratch_owner = None
    self.scratch_guards = ()
    self.scratch_launch_guards = ()

  def scratch_binding(self, name, dtype, shape, *, slot=None, origin=None, shared=False, capacity=None):
    worker = not shared and self.scratch_replica is not None
    if capacity is None:
      capacity = self.scratch_geometry.capacity(shape, origin=origin, statement=self.scratch_subject)
    if capacity is None:
      raise TypeError(f"scratch site {name!r} has no metadata-only capacity bound")
    extent = ScratchExtent(capacity, self.entry_scratch_guards(self.scratch_guards))
    owner = self.scratch_owner if worker else None
    key = (slot or name, id(owner))
    entry = self.scratch_requests.get(key)
    if entry is None:
      index = len(self.scratch_requests)
      site = f"{key[0]}_worker_{index}" if worker else key[0]
      self.scratch_requests[key] = (
        index,
        ScratchRequest(site, dtype, [extent], worker, owner, self.entry_scratch_guards(self.scratch_launch_guards)),
      )
    else:
      index, request = entry
      if dtype != request.dtype:
        raise TypeError(f"scratch slot {key[0]!r} has conflicting element types")
      if not any(
        previous.guards == extent.guards
        and len(previous.shape) == len(capacity)
        and all(I.same_expr(a, b) for a, b in zip(previous.shape, capacity))
        for previous in request.capacities
      ):
        request.capacities.append(extent)
    replica = self.scratch_replica if worker else "0"
    return f"auto {name} = vecops_dsl::scratch<{CPP_TYPES[dtype]}>(dsl_scratch_slots[{index}], {replica});"

  def check_scratch(self, name, shape):
    dimensions = ", ".join(self.scalar(extent) for extent in shape)
    self.line(f"{name}.require({self.checked_shape(dimensions)});")

  @contextmanager
  def scratch_branch(self, statement, taken):
    enclosing = self.scratch_guards
    self.scratch_guards = (*enclosing, (statement, taken))
    try:
      yield
    finally:
      self.scratch_guards = enclosing

  def entry_scratch_guards(self, path):
    return tuple(
      (guard, taken) for statement, taken in path
      if (guard := self.scratch_geometry.guard(statement)) is not None and I.constant(guard) is not taken
    )

  @contextmanager
  def worker_workspace_scope(self, statement, worker):
    previous = self.scratch_replica, self.scratch_owner, self.scratch_launch_guards
    if self.scratch_replica is None or worker != "0":
      self.scratch_replica, self.scratch_owner = worker, statement
      self.scratch_launch_guards = self.scratch_guards
    try:
      yield
    finally:
      self.scratch_replica, self.scratch_owner, self.scratch_launch_guards = previous

  def guarded_scratch_value(self, value, guards):
    if not guards:
      return value
    zero = I.literal(0, dtype=value.type.dtype)
    active = I.literal(True)
    for condition, taken in guards:
      if I.constant(condition) is not None and I.constant(condition) is not taken:
        return zero
      term = condition if taken else I.Expr(I.ScalarType(DT.bool_), "not", (condition,))
      active = I.binary("and", active, term)
    return I.Expr(value.type, "where", (active, value, zero))

  def scratch_size(self, shape, guards):
    # Match checked_shape's *ordered* signed products. A later zero
    # cannot undo an earlier overflow. Keep any trap on its original path.
    count = 1
    for extent in shape:
      n = I.constant(extent)
      if (type(n) is not int or extent.type.dtype != DT.int64 or not 0 <= n < 1 << 63
          or count * n >= 1 << 63):
        check = I.Expr(I.ScalarType(DT.uint64), "checked_shape", shape)
        break
      count *= n
    else:
      check = I.literal(count, dtype=DT.uint64)
    return self.guarded_scratch_value(check, guards)

  def scratch_descriptor(self, parameters):
    """Print the metadata-only entry with the exact same requests as execution."""
    original = self.parameter_metadata
    self.parameter_metadata = {}
    self.describing_scratch = True
    try:
      self.opening(f"auto __vecops_dsl_scratch__({', '.join(parameters)})")
      self.line("[[maybe_unused]] const auto dsl_entry_worker_capacity = dsl_workspace.parallelism();")
      sizes, launches = {}, {}
      zero = I.literal(0, dtype=DT.uint64)
      for index, request in self.scratch_requests.values():
        if isinstance(request.owner, I.Grid) and id(request.owner) not in launches:
          shape = self.scratch_geometry.entry_shape(request.owner.extents, statement=request.owner)
          workers = self.scratch_geometry.entry_shape((request.owner.workers,), statement=request.owner)
          count = self.scratch_size(shape, request.launch_guards) if shape is not None else None
          # Scalar arguments can change across metadata-preserving rebinds.
          # Only shape-keyed or constant limits may reduce the reservation.
          cap = self.guarded_scratch_value(workers[0], request.launch_guards) if workers is not None else None
          launches[id(request.owner)] = count, cap
        counts = tuple(self.scratch_size(extent.shape, extent.guards) for extent in request.capacities)
        launch, _ = launches.get(id(request.owner), (None, None))
        if launch is not None and I.constant(launch) is None:
          active = I.binary("gt", launch, zero)
          counts = tuple(I.Expr(count.type, "where", (active, count, zero)) for count in counts)
        elif I.constant(launch) == 0:
          counts = (zero,)
        sizes[index] = counts
      geometry = GeometryEmission(self, (
        *(size for counts in sizes.values() for size in counts),
        *(value for plan in launches.values() for value in plan if value is not None),
      ))
      requests, launch_replicas = [], {}
      for index, request in self.scratch_requests.values():
        counts = [geometry.emit(size) for size in sizes[index]]
        count = counts[0] if len(counts) == 1 else f"std::max<std::size_t>({{{', '.join(counts)}}})"
        dtype = CPP_TYPES[request.dtype]
        domain = "WorkerLocal" if request.worker else "Global"
        replicas = "dsl_entry_worker_capacity" if request.worker else "1"
        if isinstance(request.owner, I.Grid):
          key = id(request.owner)
          if key not in launch_replicas:
            launch_count, cap = launches[key]
            launch = (
              f"static_cast<vecops::nint_t>({geometry.emit(launch_count)})"
              if launch_count is not None else "dsl_entry_worker_capacity"
            )
            limit = "0" if cap is None else geometry.emit(cap)
            replicas = f"dsl_scratch_replicas_{index}"
            self.line(f"const auto {replicas} = std::max<vecops::nint_t>"
                      f"(1,vecops_dsl::grid_workers({launch},dsl_entry_worker_capacity,{limit}));")
            launch_replicas[key] = replicas
          replicas = launch_replicas[key]
        elif isinstance(request.owner, I.Team):
          replicas = self.scalar(team_capacity(request.owner))
        requests.append(
          f"dsl_workspace.request({json.dumps(request.name)}, {{"
          f".bytes=vecops_dsl::scratch_bytes<{dtype}>({count}), .alignment=vecops_dsl::scratch_alignment, "
          f".domain=vecops::execution::BufferDomain::{domain}, .replicas={replicas}}}),"
        )
      self.opening(f"return vecops_dsl::ScratchBindings<{len(requests)}>")
      self.opening("")
      for request in requests:
        self.line(request)
      self.close()
      self.lines[-1] += ", dsl_entry_worker_capacity"
      self.close()
      self.lines[-1] += ";"
      self.close()
    finally:
      self.describing_scratch = False
      self.parameter_metadata = original
