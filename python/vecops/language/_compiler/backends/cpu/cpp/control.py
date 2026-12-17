# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""C++ emission: control."""

from __future__ import annotations

import json

from .... import ir as I
from ....analysis.effects import read_accesses
from ....ir.traversal import nodes
from .memory import scoped_scalar_geometry


class ControlEmitter:
  def serial_loop_header(self, target, start, stop, step, comparison="<"):
    self.opening(f"for (vecops::nint_t {target} = {start}; {target} {comparison} ({stop}); {target} += {step})")

  def serial_block(self, block):
    """Track serial repetition without moving any first-use evaluation."""
    previous = getattr(self, "serial_guard_depth", 0)
    self.serial_guard_depth += 1
    try:
      self.block(block)
    finally:
      self.serial_guard_depth = previous

  def store_statement(self, statement, *, nonempty=None):
    """Emit the ordinary nonempty guard and its prepared store alternative."""
    if nonempty is None:
      nonempty = " && ".join(f"({self.scalar(n)}) > 0" for n in statement.destination.shape)
    if nonempty:
      self.opening(f"if ({nonempty})")
    self.store(statement)
    if nonempty:
      self.close()

  @scoped_scalar_geometry
  def elementwise_group(self, group, future):
    body = I.Block(list(group.stores))
    self.protect_region(body, future)
    if self.register_group_store(group, future):
      return
    from ....ir.traversal import walk

    if any(
      id(store) in self.prepared.transposes
      or id(store) in self.prepared.register_programs
      or any(e.op == "dot" for e in walk(store.value))
      for store in group.stores
    ):
      # A generic streaming fusion would bypass the prepared permutation DAG.
      # Keep each register transpose intact until multi-output transpose
      # fusion has its own layout-aware plan.
      self.block(body)
      return
    if not group.stores[0].destination.shape:
      self.block(body)
      return
    guards = []
    accesses = [
      read_accesses((store.value, store.mask) if store.mask is not None else store.value, self.environment.operations)
      for store in group.stores
    ]
    if any(reads is None for reads in accesses):
      # Conditional/opaque read addresses must not be evaluated speculatively
      # to decide whether the stores can share one vector traversal.
      self.block(body)
      return
    for index, store in enumerate(group.stores):
      own_loads = accesses[index]
      for later_index, later in enumerate(group.stores[index + 1 :], index + 1):
        guards.append(f"!({self.overlap(store.destination, later.destination)})")
        guards.extend(f"!({self.overlap(store.destination, load.view)})" for load in accesses[later_index])
        guards.extend(f"!({self.overlap(later.destination, load.view)})" for load in own_loads)
    self.opening("if (" + (" && ".join(guards) or "true") + ") /* independent elementwise fusion */")
    old_snapshots = dict(self.snapshots)
    for store in group.stores:
      self.protect_store(store, future)
      self.check_store(store)
    plan = self.vector_ir.plans[id(group)]
    self.traverse_region(
      plan, lambda tags, coords, active, roots, state: self.write_effects(plan, tags, coords, active, roots)
    )
    self.snapshots = old_snapshots
    self.close()
    self.opening("else /* preserve sequential effects for overlapping operands */")
    self.block(body)
    self.close()

  def unrolled_for(self, statement, future):
    loop = statement.loop
    self.protect_region(loop.body, future)
    dependencies = self.expression_loads(loop.body)
    guards = []
    old_proofs = getattr(self, "disjoint_roots", {})
    proofs = dict(old_proofs)

    def root(view):
      if view.region is None:
        return view
      return (
        I.View(view.storage, view.dtype, view.region.root_shape, view.region.root_strides, view.region.root_offset)
        if view.region.root_offset is not None
        else view
      )

    for store in self.stores(loop.body):
      output = self.storage_views.get(store.destination.storage)
      if output is None:
        guards.append("false")
        continue
      for load in dependencies.values():
        source = self.storage_views.get(load.data.storage)
        guards.append(f"!({self.overlap(source, output)})" if source is not None else "false")
        if source is not None:
          proofs[tuple(sorted((load.data.storage, store.destination.storage)))] = (
            root(load.data),
            root(store.destination),
          )
    self.opening("if (" + (" && ".join(dict.fromkeys(guards)) or "true") + ") /* operation-major serial unroll */")
    self.disjoint_roots = proofs
    self.line(f"vecops::nint_t {loop.target} = {self.scalar(loop.start)};")
    step = I.constant(loop.step)
    rendered_step = str(step) if step is not None else self.scalar(loop.step)
    increment = str(loop.unroll * step) if step is not None else f"{loop.unroll}*({rendered_step})"
    condition = (
      f"{loop.target}<({self.scalar_inline(loop.stop)}) && (({self.scalar_inline(loop.stop)})-{loop.target})/({rendered_step})>={loop.unroll}"
      if statement.full_vectors
      else f"vecops_dsl::full_group({loop.target}, {self.scalar_inline(loop.stop)}, {rendered_step}, {loop.unroll})"
    )
    self.opening(f"for (; {condition}; {loop.target} += {increment})")
    self.serial_block(statement.copies)
    self.close()
    comparison = "<" if step is None or step > 0 else ">"
    self.opening(
      f"for (; {loop.target} {comparison} ({self.scalar_inline(loop.stop)}); {loop.target} += {rendered_step})"
    )
    self.serial_block(loop.body)
    self.close()
    self.close()
    self.disjoint_roots = old_proofs
    self.opening("else /* alias-dependent iterations retain their original order */")
    self.block(I.Block([loop]))
    self.close()

  def versioned_loop(self, plan):
    """Consume prepared root facts; both branches retain the ordinary loop."""
    roots = {view.storage: view for view in plan.roots}
    guards = [self.try_disjoint_roots(roots[a], roots[b]) for a, b in plan.pairs]
    guards.insert(0, f"vecops_dsl::full_group({self.scalar(plan.loop.start)}, {self.scalar_inline(plan.loop.stop)}, {self.scalar(plan.loop.step)}, {plan.minimum_iterations})")
    previous = getattr(self, "disjoint_roots", {})
    proofs = dict(previous)
    proofs.update({tuple(sorted((a, b))): (roots[a], roots[b]) for a, b in plan.pairs})
    subject = id(plan.loop)
    self.active_loop_versions.add(subject)
    try:
      self.opening("if (" + " && ".join(guards) + ") /* loop-invariant root alias version */")
      self.disjoint_roots = proofs
      self.branch_block(I.Block([plan.loop]))
      self.disjoint_roots = previous
      self.close()
      self.opening("else /* retain original loop and first-use checks */")
      self.branch_block(I.Block([plan.loop]))
      self.close()
    finally:
      self.disjoint_roots = previous
      self.active_loop_versions.remove(subject)

  def alias_proofs(self, condition):
    """Extract root disjointness facts from a dominating true condition."""
    previous = getattr(self, "disjoint_roots", {})
    if condition.op not in {"and", "view_disjoint"}:
      return previous
    pending, proofs = [condition], dict(previous)
    while pending:
      value = pending.pop()
      if value.op == "and":
        pending.extend(value.args)
      elif value.op == "view_disjoint":
        a, b = value.data
        proofs[tuple(sorted((a.storage, b.storage)))] = (a, b)
    return proofs

  def block(self, block):
    before_active, before_snapshots = dict(self.active_loads), dict(self.snapshots)
    before_disjoint = getattr(self, "disjoint_roots", {})
    before_materialized = dict(self.materialized)
    before_scratch_subject = self.scratch_subject
    # Vector temporaries emitted in one branch or loop do not dominate a
    # sibling body, even when both specialize the same IR expression.
    before_chunk_cache, self.chunk_cache = self.chunk_cache, {}
    consumed, deferred_hardware = set(), {}
    for index, statement in enumerate(block.statements):
      if index in consumed:
        continue
      self.scratch_subject = statement
      if isinstance(statement, I.Team):
        self.protect_region(statement.body, self.expression_loads(I.Block(block.statements[index + 1 :])))
        self.emit_team(statement)
      elif isinstance(statement, I.Print):
        self.emit_print(statement)
      elif isinstance(statement, I.Barrier):
        self.line(f"{statement.team}.barrier();")
      elif isinstance(statement, I.TeamReduce):
        self.team_reduce(statement)
      elif isinstance(statement, I.Prefetch):
        self.prefetch(statement)
      elif isinstance(statement, I.Grid):
        phases = self.prepared.grid_regions[id(statement)]
        consumed.update(range(index + 1, index + len(phases)))
        self.protect_region(I.Block(phases), self.expression_loads(I.Block(block.statements[index + len(phases) :])))
        self.grid_region(phases)
        if self.source_grid and id(statement) in self.prepared.resident_grid.join_after:
          self.line("dsl_invocation.join();")
      elif isinstance(statement, I.HardwareRegion):
        deferred = deferred_hardware.pop(id(statement), None)
        remaining = block.statements[index + 1 :]
        target = None if deferred is not None else self.hardware_deferral(statement, remaining)
        if target is not None:
          future = self.expression_loads(I.Block(remaining))
          self.protect_region(statement.body, future)
          self.open_hardware_preflight(statement, future)
          self.close_hardware_guard(statement.kind)
          deferred_hardware[id(target)] = statement
          continue
        continuations = self.hardware_continuations(statement, block.statements, index)
        end = index + 1 + len(continuations)
        consumed.update(range(index + 1, end))
        future = self.expression_loads(I.Block(block.statements[end:]))
        self.protect_region(statement.body, future)
        self.hardware_region(statement, future, continuations, deferred=deferred)
      elif isinstance(statement, (I.DeclareState, I.UpdateState)):
        self.emit_state(statement)
      elif isinstance(statement, I.ExitRegion):
        self.protect_region(statement.body, self.expression_loads(I.Block(block.statements[index + 1 :])))
        if statement.outlined:
          self.opening(f"vecops_dsl::private_call([{self.value_capture(statement)}]()")
        self.opening("/* inlined helper exit region */")
        self.block(statement.body)
        self.close()
        self.line(f"{statement.name}: ;")
        if statement.outlined:
          self.close()
          self.lines[-1] += ");"
      elif isinstance(statement, I.Exit):
        self.line(f"goto {statement.region};")
      elif isinstance(statement, I.Assign):
        value = self.scalar(statement.value)
        self.line(f"{'auto ' if statement.declare else ''}{statement.target} = {value};")
        self.materialized.update(self.reduction_materialized)
        self.reduction_materialized.clear()
      elif isinstance(statement, I.ReductionGroup):
        future = self.expression_loads(I.Block(block.statements[index + 1 :]))
        dependencies = tuple(a.value.args[0] for a in statement.assignments)
        for store in statement.stores:
          # Keep the real side store's geometry certificate while protecting
          # both its input and the roots of the fused reductions.
          self.protect_store(store, future, dependencies=dependencies)
        with self.scalar_geometry(statement):
          reduced = self.reductions(
            tuple(a.value for a in statement.assignments),
            plan=self.vector_ir.plans.get(id(statement)),
            stores=statement.stores,
          )
        for assignment, value in zip(statement.assignments, reduced, strict=True):
          self.line(f"{'auto ' if assignment.declare else ''}{assignment.target} = {value};")
        self.materialized.update(self.reduction_materialized)
        self.reduction_materialized.clear()
      elif isinstance(statement, I.ElementwiseGroup):
        future = self.expression_loads(I.Block(block.statements[index + 1 :]))
        with self.snapshot_lifetime(statement, future):
          self.elementwise_group(statement, future)
      elif isinstance(statement, I.UnrolledFor):
        with self.scratch_branch(statement, True):
          self.unrolled_for(statement, self.expression_loads(I.Block(block.statements[index + 1 :])))
      elif isinstance(statement, I.For):
        # Protect readers after the entire loop before introducing the version
        # branch. Its branch-local single-statement block has no outer future.
        self.protect_region(statement.body, self.expression_loads(I.Block(block.statements[index + 1 :])))
        version = self.prepared.loop_versions.get(id(statement))
        if version is not None and not self.active_loop_versions:
          self.versioned_loop(version)
          continue
        ordered_unroll = self.vector_ir.manager.options.get("cpu_ordered_loop_unroll", False)
        if type(ordered_unroll) is not bool:
          raise TypeError("cpu_ordered_loop_unroll must be bool")
        comparison = "<" if I.constant(statement.step) is None or I.constant(statement.step) > 0 else ">"
        with self.scratch_branch(statement, True):
          self.serial_loop(statement, comparison, ordered_unroll)
      elif isinstance(statement, I.If):
        self.protect_region(I.Block([statement]), self.expression_loads(I.Block(block.statements[index + 1 :])))
        self.opening(f"if ({self.scalar(statement.condition)})")
        old_proofs = getattr(self, "disjoint_roots", {})
        self.disjoint_roots = self.alias_proofs(statement.condition)
        with self.scratch_branch(statement, True):
          self.branch_block(statement.body)
        self.disjoint_roots = old_proofs
        self.close()
        if statement.otherwise.statements:
          self.opening("else")
          with self.scratch_branch(statement, False):
            self.branch_block(statement.otherwise)
          self.close()
      elif isinstance(statement, I.While):
        self.protect_region(statement.body, self.expression_loads(I.Block(block.statements[index + 1 :])))
        if self.scalar_has_statements(statement.condition):
          self.opening("while (true)")
          condition = self.scalar(statement.condition)
          self.line(f"if (!({condition})) break;")
        else:
          self.opening(f"while ({self.scalar(statement.condition)})")
        self.serial_block(statement.body)
        self.close()
      elif isinstance(statement, I.IndexedStore):
        self.indexed_store(statement, self.expression_loads(I.Block(block.statements[index + 1 :])))
      elif isinstance(statement, I.Store):
        future = self.expression_loads(I.Block(block.statements[index + 1 :]))
        with self.snapshot_lifetime(statement, future), self.packed_store_scope(statement) as nonempty:
          def emit(store=statement, active=nonempty):
            self.store_statement(store, nonempty=active)

          if self.single_snapshot_store(statement, future, emit):
            continue
          self.protect_store(statement, future)
          emit()
      elif isinstance(statement, I.BindTile):
        self.active_loads.update({id(load): load for load in I.loads(statement.value)})
      elif isinstance(statement, I.Allocate):
        view = statement.view
        self.storage_views[view.storage] = view
        if self.referenced_storage is None:
          self.referenced_storage = self.used_storage(self.ir.body)
        if view.storage in self.referenced_storage:
          self.allocate_buffer(view.dtype, view.storage, view.shape, statement=statement)
      elif isinstance(statement, I.Pack):
        raise TypeError("packing requires the cpu-expand-packing-recipes pass")
      elif isinstance(statement, I.Assert):
        self.line(
          f"if (!({self.scalar(statement.condition)})) throw std::invalid_argument({json.dumps(statement.message)});"
        )
        self.disjoint_roots = self.alias_proofs(statement.condition)
      elif isinstance(statement, I.Control):
        self.line(statement.kind + ";")
      else:
        raise TypeError(f"unhandled IR statement {type(statement).__name__}")
    self.active_loads, self.snapshots = before_active, before_snapshots
    self.disjoint_roots = before_disjoint
    self.materialized = before_materialized
    self.scratch_subject = before_scratch_subject
    self.chunk_cache = before_chunk_cache

  def serial_loop(self, statement, comparison, ordered_unroll):
    previous = self.serial_amx_tiles
    scopes = ()
    if previous is None and "HAS_AMX_TILE" in self.environment.codegen_target.matrix_features:
      scopes = tuple(nodes(statement.body, skip=(I.Expr, I.View), stop=(I.Grid, I.Team, I.HardwareRegion)))
    owns_tiles = (
      any(isinstance(value, I.HardwareRegion) and value.kind == "amx" for value in scopes)
      and not any(isinstance(value, (I.Grid, I.Team)) for value in scopes)
      and not any(
        isinstance(value, I.ExitRegion) and value.outlined
        and any(isinstance(nested, I.HardwareRegion) and nested.kind == "amx"
                for nested in nodes(value.body, skip=(I.Expr, I.View)))
        for value in scopes
      )
    )
    if owns_tiles:
      self.opening("/* AMX tile lifetime for serial loop */")
      self.serial_amx_tiles = self.unique("serial_tiles")
      self.line("#if defined(HAS_AMX_TILE)")
      self.line(f"vecops::execution::amx::SerialTiles {self.serial_amx_tiles};")
      self.line("#endif")
    try:
      start, stop, step = self.scalar(statement.start), self.scalar_inline(statement.stop), self.scalar(statement.step)
      if ordered_unroll and statement.unroll > 1:
        # Duplicate complete iterations while preserving the recurrence.
        self.line("#if defined(__clang__)")
        self.line(f"#pragma clang loop unroll_count({statement.unroll})")
        self.line("#elif defined(__GNUC__)")
        self.line(f"#pragma GCC unroll {statement.unroll}")
        self.line("#endif")
      self.serial_loop_header(statement.target, start, stop, step, comparison)
      self.serial_block(statement.body)
      self.close()
    finally:
      if owns_tiles:
        self.serial_amx_tiles = previous
        self.close()
