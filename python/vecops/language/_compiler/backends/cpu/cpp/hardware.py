# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Lexical hardware ownership; all throwing preparation precedes entry."""

import json
from dataclasses import replace
from itertools import groupby

from ..... import _dtype as DT
from .... import ir as I
from ....analysis.facts import ValueFacts
from ....ir.traversal import nodes, walk_unique
from ..hardware import ExactHardwareCheck, ExactHardwareLayout
from .geometry import GeometryEmission
from .hardware_sme import SMEInstructionEmitter


class HardwareEmitter(SMEInstructionEmitter):
  def immutable_owner_geometry(self, value, seen=(), budget=8):
    """Rebuild SVL queries/aliases, never caller-dependent scalar work.

    The JIT validates captured SVL before entry; streaming_lanes also keeps
    its public runtime fallback for standalone source. Reissuing this pure
    query inside the owner preserves constants across the SME trampoline.
    Do not extend this to ordinary VL (which changes on streaming entry),
    tensor reads, arbitrary arithmetic, or multiply assigned locals. A small
    multiplication/positive literal division tree covers physical word sizes
    and pitches without expanding general metadata DAGs.
    """
    if type(I.constant(value)) is int or value.op == "streaming_lanes":
      return value
    if budget <= 0:
      return None
    if value.op in {"local", "frozen"} and value.data not in seen:
      definition = self.hardware_geometry_definitions.get(value.data)
      if definition is not None:
        return self.immutable_owner_geometry(definition, (*seen, value.data), budget - 1)
    if value.type.dtype in {DT.int32, DT.int64} and (
      value.op == "mul"
      and any(type(I.constant(v)) is int for v in value.args)
      or value.op == "floordiv"
      and type(I.constant(value.args[1])) is int
      and I.constant(value.args[1]) > 0
    ):
      arguments = tuple(self.immutable_owner_geometry(v, seen, budget - 1) for v in value.args)
      if all(v is not None for v in arguments):
        return replace(value, args=arguments)
    return None

  def snapshot_hardware_inputs(self, program):
    """Snapshot invariant references inside the architectural callback.

    Instruction memory clobbers otherwise force the compiler to reload reference-captured
    pointers and loop metadata on every instruction. Region-local immutable
    values keep their SSA identity without changing storage or ownership.
    No allocation or scalar mutation is legal during this lexical interval.
    """
    statements = tuple(nodes(program))
    defined = {s.target for s in statements if isinstance(s, (I.Assign, I.For))}
    roots, views = [], []
    for statement in statements:
      if isinstance(statement, I.For):
        roots.extend((statement.start, statement.stop, statement.step))
      elif isinstance(statement, I.Assign):
        roots.append(statement.value)
      elif isinstance(statement, I.If):
        roots.append(statement.condition)
      elif isinstance(statement, I.ArchitectureCall):
        roots.extend(value for value in statement.operands if isinstance(value, I.Expr))
        if statement.vector is not None:
          roots.append(statement.vector.extent)
        if statement.slice_index is not None:
          roots.append(statement.slice_index)
        if statement.view is not None:
          views.append(statement.view)
      elif isinstance(statement, I.Prefetch):
        views.append(statement.view)
    for view in views:
      roots.extend((view.offset, *view.shape, *view.strides))
    operands = [s.view for s in statements if isinstance(s, I.ArchitectureCall)
                and s.operation == "sme.load" and s.view is not None]
    borrowed_panels = bool(operands) and all(
      not view.owned and view.storage in self.storage_views and len(self.storage_views[view.storage].shape) == 1
      and view.region is not None and len(view.region.root_shape) >= 3
      for view in operands
    )
    # Reconstruct instruction-private geometry. Fully borrowed physical
    # panels keep the original snapshots: changing their tiny outlined leaf
    # cost ~5 ns at 16x16x8, with no packing work to amortize that cost.
    # Pointers still receive local SSA snapshots and poison-padding repair
    # retains ownership, so the private repaired path remains eligible.
    references = {}
    for root in roots:
      for value in walk_unique(root):
        if (isinstance(value.type, I.ScalarType) and value.op in {"raw", "symbol", "local", "frozen"}
            and not (value.op in {"local", "frozen"} and value.data in defined)):
          references.setdefault((value.op, value.data), value)
    for key, value in sorted(references.items()):
      owned = self.unique("hardware_metadata")
      geometry = None if borrowed_panels else self.immutable_owner_geometry(value)
      self.line(f"const auto {owned} = {self.scalar(geometry if geometry is not None else value)};")
      self.hardware_scalar_bindings[key] = owned
    for storage in sorted({view.storage for view in views}):
      owned = self.unique("hardware_pointer")
      self.line(f"auto* const {owned} = {self.storage_pointer(storage)};")
      self.parameter_pointers[storage] = owned

  def owner_integer(self, value, fallback):
    """Keep known scalar metadata literal inside an outlined state owner.

    Reference captures lose the caller's constant/range facts across the
    streaming trampoline. Only restore exact IR constants; runtime metadata
    and invocation-dependent snapshots retain their callback-local copies.
    """
    return self.scalar(value) if type(I.constant(value)) is int else fallback

  def hardware_program(self, program, *, metadata, pointers):
    """Bind a prepared instruction program to invocation-owned ABI values."""
    previous = self.parameter_metadata, self.parameter_pointers, self.hardware_scope
    self.parameter_metadata = {**self.parameter_metadata, **metadata}
    self.hardware_scope = ("sme", None)
    self.opening("/* library instruction program */")
    try:
      owned_pointers = {}
      for name, pointer in pointers.items():
        owned = self.unique("hardware_pointer")
        # A reference-captured ABI pointer is address-exposed across the
        # streaming trampoline. ZA memory clobbers must not force its reload
        # at each instruction. Keep an uncaptured, region-local pointer SSA
        # value; this preserves const pointees as well as writable outputs.
        self.line(f"auto* const {owned} = {pointer};")
        owned_pointers[name] = owned
      self.parameter_pointers = {**self.parameter_pointers, **owned_pointers}
      self.hardware_block(program)
    finally:
      self.close()
      self.parameter_metadata, self.parameter_pointers, self.hardware_scope = previous

  def hardware_continuations(self, region, statements, index):
    """Share an owner only while the next boundary has no pending snapshots."""
    candidates = self.prepared.hardware[id(region)].continuations
    if not candidates:
      return ()
    # All candidate programs contain only architectural memory accesses.
    # Conservatively share one live-load set for the whole continuation.
    future = self.expression_loads(I.Block(statements[index + 1 :]))
    live = self.live_loads(future)
    joined = []
    for following in candidates:
      plan = self.prepared.hardware[id(following)]
      if any(
        self.snapshot_required(self.active_loads[identity], root)
        for view in plan.writes if (root := self.storage_views.get(view.storage)) is not None
        for identity in live
      ):
        break
      joined.append(following)
    return tuple(joined)

  def hardware_deferral(self, region, remaining):
    region_plan = self.prepared.hardware[id(region)]
    plan = region_plan.deferral
    if plan is not None and any(statement is plan.consumer for statement in remaining):
      def slot(storage):
        return self.scratch_slots.get(storage, storage)

      producer = {slot(storage) for storage in plan.producer_storage}
      producer_writes = {slot(view.storage) for view in region_plan.writes}
      consumer_writes = self.prepared.hardware[id(plan.consumer)].writes
      if (producer.isdisjoint(slot(storage) for storage in plan.intervening_storage)
          and producer_writes.isdisjoint(slot(view.storage) for view in consumer_writes)):
        return plan.consumer
    return None

  def open_hardware_preflight(self, region, future):
    kind = region.kind
    guard = "HAS_SME_FA64" if kind == "sme" else "HAS_AMX_TILE"
    self.line(f"#if defined({guard})")
    plan = self.prepared.hardware[id(region)]
    self.opening("/* hardware preflight */")
    checked = GeometryEmission(self, [value for active, condition, _ in plan.checks for value in (active, condition)],
                               ValueFacts(plan.bindings))
    self.line(f"// {len(checked.dag.nodes)} unique geometry expressions")
    checked.share_total()
    exact_checks, exact_layouts = {}, {}
    for statement in nodes(plan.fallback):
      if isinstance(statement, ExactHardwareCheck):
        exact_checks[statement.index] = self.unique("hardware_check")
      elif isinstance(statement, ExactHardwareLayout):
        exact_layouts[statement.index] = self.unique("hardware_layout")
    for _, group in groupby(enumerate(plan.checks), key=lambda item: checked.dag.number(item[1][0])):
      checks = tuple(group)
      active = checks[0][1][0]
      for index, _ in checks:
        if index in exact_checks:
          self.line(f"bool {exact_checks[index]} = false;")
      guarded = I.constant(active) is not True
      if guarded:
        self.opening(f"if ({checked.emit(active)})")
      available = dict(checked.available) if guarded else checked.available
      for index, (_, condition, message) in checks:
        predicate = checked.emit(condition, available)
        if index in exact_checks:
          self.line(f"{exact_checks[index]} = !({predicate});")
        else:
          self.line(f"if (!({predicate})) throw std::invalid_argument({json.dumps(message)});")
      if guarded:
        self.close()
    for index, (view, active) in enumerate(plan.layouts):
      if index in exact_layouts:
        self.line(f"bool {exact_layouts[index]} = {self.scalar(active)};")
      else:
        self.opening(f"if ({self.scalar(active)})")
        self.hardware_writable_layout(view)
        self.close()
    if plan.fallback is not None:
      self.opening(f"if ({' || '.join((*exact_checks.values(), *exact_layouts.values()))})")
      self.hardware_fallback(plan.fallback, plan, exact_checks, exact_layouts)
      self.close()
    self.close()
    self.lines[-1] += " /* end hardware preflight */"
    for view in plan.writes:
      root = self.storage_views.get(view.storage)
      if root is not None:
        for identity in self.live_loads(future):
          self.snapshot(self.active_loads[identity], root, True)
    return plan

  def hardware_writable_layout(self, view):
    shape = ", ".join(self.scalar(value) for value in view.shape)
    strides = ", ".join(self.scalar(value) for value in view.strides)
    self.line(f"vecops_dsl::check_writable<{len(view.shape)}>({{{shape}}}, {{{strides}}});")

  def open_instruction_loop(self, statement):
    step = I.constant(statement.step)
    comparison = "<" if step is None or step > 0 else ">"
    self.opening(
      f"for (vecops::nint_t {statement.target} = {self.scalar(statement.start)}; "
      f"{statement.target} {comparison} ({self.scalar(statement.stop)}); "
      f"{statement.target} += {self.scalar(statement.step)})"
    )

  def hardware_fallback(self, block, plan, exact_checks, exact_layouts):
    for statement in block.statements:
      if isinstance(statement, I.For):
        self.open_instruction_loop(statement)
        self.hardware_fallback(statement.body, plan, exact_checks, exact_layouts)
        self.close()
      elif isinstance(statement, I.If):
        self.opening(f"if ({self.scalar(statement.condition)})")
        self.hardware_fallback(statement.body, plan, exact_checks, exact_layouts)
        self.close()
        if statement.otherwise.statements:
          self.opening("else")
          self.hardware_fallback(statement.otherwise, plan, exact_checks, exact_layouts)
          self.close()
      elif isinstance(statement, ExactHardwareCheck):
        predicate = self.scalar(statement.condition)
        message = plan.checks[statement.index][2]
        self.line(
          f"if ({exact_checks[statement.index]} && !({predicate})) throw std::invalid_argument({json.dumps(message)});"
        )
      elif isinstance(statement, ExactHardwareLayout):
        pending = exact_layouts[statement.index]
        self.opening(f"if ({pending})")
        self.hardware_writable_layout(plan.layouts[statement.index][0])
        if statement.once:
          self.line(f"{pending} = false;")
        self.close()

  def close_hardware_guard(self, kind):
    guard = "HAS_SME_FA64" if kind == "sme" else "HAS_AMX_TILE"
    self.line("#else")
    self.line(f'#error "explicit {kind.upper()} region requires target feature {guard}"')
    self.line("#endif")

  def hardware_region(self, region, future, continuations=(), *, deferred=None):
    kind = region.kind
    plan = self.open_hardware_preflight(region, future)
    # Generic fusion may group stores; restore instruction order for a region
    # that explicitly owns destructive architectural state.
    statements = []
    for statement in region.body.statements:
      statements.extend(statement.stores if isinstance(statement, I.ElementwiseGroup) else (statement,))
    if kind == "sme":
      destinations = [s.destination for s in statements if isinstance(s, I.Store)]
      for statement in statements:
        if isinstance(statement, I.Store):
          transpose = self.prepared.transposes.get(id(statement))
          if transpose is None or not transpose.sme or transpose.shape_guards or len(statement.destination.shape) != 2:
            raise TypeError("SME region only admits simple whole-view transposes")
          self.check_store(statement)
          loads = tuple(I.loads(statement.value))
          guards = [f"({self.scalar(statement.destination.strides[-1])}) == 1"]
          guards += [f"({self.scalar(load.data.strides[transpose.source_axis])}) == 1" for load in loads]
          guards += [f"!({self.overlap(load.data, destination)})" for load in loads for destination in destinations]
          self.line(
            "if (!("
            + " && ".join(guards)
            + ')) throw std::invalid_argument("explicit SME region requires unit column strides and independent nonoverlapping operands");'
          )
    else:
      configuration = self.unique("tilecfg")
      rows, columns = zip(*region.configuration, strict=True)
      row_counts = ", ".join(map(str, rows))
      column_bytes = ", ".join(map(str, columns))
      self.line(
        f"static constexpr vecops::execution::amx::TileConfiguration {configuration}"
        f"{{.column_bytes = {{{column_bytes}}}, .rows = {{{row_counts}}}}};"
      )
      serial_tiles = self.serial_amx_tiles
      if serial_tiles is not None:
        layouts = self.amx_configuration_ids
        layout_id = layouts.setdefault(region.configuration, len(layouts) + 1)
        initializes_tiles = str(plan.initializes_tiles).lower()
        self.opening("/* configure AMX for this instruction region */")
        self.line(f"{serial_tiles}.configure({configuration}, {layout_id}, {initializes_tiles});")
        previous, self.hardware_scope = self.hardware_scope, (kind, None)
        try:
          self.hardware_instructions(I.Block(statements))
        finally:
          self.hardware_scope = previous
        self.close()
        self.close_hardware_guard(kind)
        return
    session, scope = self.unique("hardware_session"), self.unique("hardware_scope")
    self.line(f"vecops::execution::ExecutionSession {session};")
    self.opening_hardware_owner(kind, session, f"[&](auto& {scope})")
    previous, self.hardware_scope = self.hardware_scope, (kind, scope)
    if kind == "amx":
      self.opening(f"{scope}.with_configuration({configuration}, [&](auto&) VECOPS_INLINE_LAMBDA_NOEXCEPT")
    if deferred is not None:
      self.opening("/* deferred SME producer */")
      self.hardware_instructions(deferred.body, self.prepared.hardware[id(deferred)].instruction_views)
      self.close()
      self.reset_coalesced_za(region)
    self.hardware_instructions(I.Block(statements), plan.instruction_views)
    for following in continuations:
      # Keep each program's fresh ZA and shorten the lifetime of its captures.
      self.opening("/* coalesced SME instruction region */")
      self.reset_coalesced_za(following)
      self.hardware_instructions(following.body, self.prepared.hardware[id(following)].instruction_views)
      self.close()
    if kind == "amx":
      self.indent -= 1
      self.line("});")
    self.hardware_scope = previous
    self.indent -= 1
    self.line("});")
    self.close_hardware_guard(kind)

  def reset_coalesced_za(self, following):
    first = following.body.statements[0] if following.body.statements else None
    if not isinstance(first, I.ArchitectureCall) or first.operation != "sme.zero_za":
      self.line("vecops::vec::sme::zero_za();")

  def hardware_instructions(self, block, instruction_views=()):
    prior_pointers, prior_scalars = self.parameter_pointers, self.hardware_scalar_bindings
    views = dict(instruction_views)
    if not any(isinstance(s, I.Store) for s in nodes(block)):
      self.parameter_pointers = dict(prior_pointers)
      self.hardware_scalar_bindings = dict(prior_scalars)
      self.snapshot_hardware_inputs(block)
    try:
      self.hardware_block(block, views)
    finally:
      self.parameter_pointers, self.hardware_scalar_bindings = prior_pointers, prior_scalars

  def hardware_block(self, block, instruction_views=None):
    """Print already-validated loops without ordinary memory preparation."""
    for statement in block.statements:
      if isinstance(statement, I.For):
        self.line("#if defined(__clang__)")
        self.line(f"#pragma clang loop unroll_count({statement.unroll})")
        self.line("#elif defined(__GNUC__)")
        self.line(f"#pragma GCC unroll {statement.unroll}")
        self.line("#endif")
        self.open_instruction_loop(statement)
        self.hardware_block(statement.body, instruction_views)
        self.close()
      elif isinstance(statement, I.If):
        self.opening(f"if ({self.scalar(statement.condition)})")
        self.hardware_block(statement.body, instruction_views)
        self.close()
        if statement.otherwise.statements:
          self.opening("else")
          self.hardware_block(statement.otherwise, instruction_views)
          self.close()
      elif isinstance(statement, I.Assign):
        self.line(f"const auto {statement.target} = {self.scalar(statement.value)};")
      elif isinstance(statement, I.Prefetch):
        self.prefetch(statement)
      elif isinstance(statement, I.Store):
        plan = self.prepared.transposes[id(statement)]
        self.emitted_regions.append(plan)
        self.sme_transpose(plan, ())
      elif isinstance(statement, I.ArchitectureCall):
        if instruction_views and (view := instruction_views.get(id(statement))) is not None:
          statement = replace(statement, view=view)
        if self.emit_sme_instruction(statement):
          pass
        elif statement.operation == "sme.zero_za":
          self.line("vecops::vec::sme::zero_za();")
        elif statement.operation == "amx.tdp":
          from ..capabilities import CPP_TYPES

          acc, a, b = statement.operands
          self.line(
            f"vecops::vec::amx::dot<{CPP_TYPES[acc.dtype]}, {CPP_TYPES[a.dtype]}, {CPP_TYPES[b.dtype]}, {acc.index}, {a.index}, {b.index}>();"
          )
        else:
          op = statement.operation.split(".")[1]
          args = (
            ""
            if statement.view is None
            else f"{self.pointer(statement.view)}, ({self.scalar(statement.view.strides[0])}) * {statement.view.dtype.itemsize}"
          )
          self.line(f"vecops::vec::amx::{op}<{statement.tile}>({args});")
