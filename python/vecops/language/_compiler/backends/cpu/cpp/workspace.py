# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Describe one CPU scratch plan and emit non-owning bindings."""

from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import dataclass

from ..... import _dtype as DT
from .... import ir as I
from ..capabilities import CPP_TYPES
from ..workspace import ScratchGeometry, team_capacity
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
    self.scratch_geometry = ScratchGeometry(self.ir, self.environment.operations)
    self.scratch_requests = {}
    self.scratch_replica = None
    self.scratch_owner = None
    self.scratch_guards = ()
    self.scratch_launch_guards = ()

  def scratch_binding(self, name, dtype, shape, *, slot=None, origin=None, shared=False):
    worker = not shared and self.scratch_replica is not None
    capacity = self.scratch_geometry.capacity(shape, origin=origin)
    if capacity is None:
      raise TypeError(f"scratch site {name!r} has no metadata-only capacity bound")
    extent = ScratchExtent(capacity, self.scratch_guards)
    owner = self.scratch_owner if worker else None
    key = (slot or name, id(owner))
    entry = self.scratch_requests.get(key)
    if entry is None:
      index = len(self.scratch_requests)
      site = f"{key[0]}_worker_{index}" if worker else key[0]
      self.scratch_requests[key] = (
        index,
        ScratchRequest(site, dtype, [extent], worker, owner, self.scratch_launch_guards),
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

  def workspace_tensor(self, view, slot):
    self.line(self.scratch_binding(view.storage, view.dtype, view.shape, slot=slot))
    self.check_scratch(view.storage, view.shape)

  def check_scratch(self, name, shape):
    dimensions = ", ".join(self.scalar(extent) for extent in shape)
    self.line(f"{name}.require({self.checked_shape(dimensions)});")

  @contextmanager
  def scratch_branch(self, condition, taken):
    enclosing = self.scratch_guards
    if condition is not None:
      self.scratch_guards = (*enclosing, (condition, taken))
    try:
      yield
    finally:
      self.scratch_guards = enclosing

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

  def guarded_scratch_size(self, geometry, shape, guards):
    if not guards:
      return self.checked_shape(", ".join(geometry.emit(n) for n in shape))
    active = I.literal(True)
    for condition, taken in guards:
      term = condition if taken else I.Expr(I.ScalarType(DT.bool_), "not", (condition,))
      active = I.binary("and", active, term)
    # Keep checked capacity arithmetic in the taken branch.
    check = I.Expr(I.ScalarType(DT.int64), "checked_shape", shape)
    value = I.Expr(I.ScalarType(DT.int64), "where", (active, check, I.literal(0)))
    return GeometryEmission(self, (value,)).emit(value)

  def scratch_descriptor(self, parameters):
    """Print the metadata-only entry with the exact same requests as execution."""
    original = self.parameter_metadata
    self.parameter_metadata = {}
    self.describing_scratch = True
    try:
      self.opening(f"auto __vecops_dsl_scratch__({', '.join(parameters)})")
      self.line("[[maybe_unused]] const auto dsl_entry_worker_capacity = dsl_workspace.parallelism();")
      geometry = GeometryEmission(self, [
        dimension for _, request in self.scratch_requests.values()
        for extent in request.capacities if not extent.guards for dimension in extent.shape
      ])
      requests, launch_sizes = [], {}
      for index, request in self.scratch_requests.values():
        counts = []
        for extent in request.capacities:
          counts.append(self.guarded_scratch_size(geometry, extent.shape, extent.guards))
        count = counts[0] if len(counts) == 1 else f"std::max({{{', '.join(counts)}}})"
        dtype = CPP_TYPES[request.dtype]
        domain = "WorkerLocal" if request.worker else "Global"
        replicas = "dsl_entry_worker_capacity" if request.worker else "1"
        if isinstance(request.owner, I.Grid):
          cap = self.scratch_geometry.entry_shape((request.owner.workers,))
          # Rebinding may change an ordinary scalar without changing the
          # workspace cache key. Reserve the execution budget for that case;
          # only a shape-keyed or constant limit may reduce the reservation.
          cap = "0" if cap is None else self.scalar(cap[0])
          key = id(request.owner)
          if key not in launch_sizes:
            launch_shape = self.scratch_geometry.entry_shape(request.owner.extents)
            programs = None
            if launch_shape is not None:
              programs = f"dsl_scratch_programs_{index}"
              launch = GeometryEmission(self, launch_shape)
              size = self.guarded_scratch_size(launch, launch_shape, request.launch_guards)
              self.line(f"const auto {programs} = static_cast<vecops::nint_t>({size});")
            launch_sizes[key] = programs
          programs = launch_sizes[key]
          if programs is not None:
            count = f"({programs}>0 ? {count} : 0)"
          launch = programs if programs is not None else "dsl_entry_worker_capacity"
          replicas = f"std::max<vecops::nint_t>(1,vecops_dsl::grid_workers({launch},dsl_entry_worker_capacity,{cap}))"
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
