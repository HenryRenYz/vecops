# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Emit planned grids, private buffers and dependency-aware resident teams."""

import re
from collections import Counter
from contextlib import contextmanager
from dataclasses import replace
from functools import cached_property

from ..... import _dtype as DT
from .....types import TensorType
from .... import ir as I
from ....analysis.facts import ValueFacts, grid_coordinate
from ....ir.traversal import structure_index
from ....operations.builtin import builtin_integer_arithmetic
from ..capabilities import CPP_TYPES
from ..grid import constant_program_count

# Small bodies benefit from inlining, especially when a single short grid
# is fully unrolled. These thresholds are scheduling choices, never proofs.
_MIN_OUTLINE_LINES = 800
_MIN_RANGE_PROGRAMS = 8


class _CoordinateFacts(ValueFacts):
  """Restrict emission-time proofs to the checked coordinate algebra."""

  def infer(self, value):
    if value.op not in {"literal", "local", "frozen", "add", "sub", "mul", "min", "max"}:
      return None
    return super().infer(value)


class GridEmitter:
  source_grid = False

  @cached_property
  def scalar_writes(self):
    return Counter(structure_index(self.ir.body).writes)

  @contextmanager
  def grid_coordinates(self, statement):
    # Scope the emission-only projection to actual grid bodies. An inner
    # loop, assignment, collective or nested grid can shadow a coordinate.
    old = getattr(self, "coordinate_extents", None)
    self.coordinate_extents = {
      name: extent.data for name, extent in zip(statement.targets, statement.extents, strict=True)
      if extent.op == "literal" and type(extent.data) is int and extent.data > 1 and self.scalar_writes[name] == 1
    }
    previous = getattr(self, "coordinate_facts", None)
    self.coordinate_facts = None
    if (self.source_grid and self.environment.codegen_target.architecture == "x86"
        and (constant_program_count(statement) or 0) >= _MIN_RANGE_PROGRAMS
        and self.standard_grid_arithmetic):
      # A coordinate and any single-definition affine temporaries are stable
      # throughout their lexical scope. Infer only from earlier definitions.
      facts = _CoordinateFacts({("local", name): grid_coordinate(size) for name, size in self.coordinate_extents.items()})
      for step in statement.body.statements:
        if (type(step) is I.Assign and step.declare and self.scalar_writes[step.target] == 1
            and type(step.value.type) is I.ScalarType and step.value.type.dtype == DT.int64):
          bound = facts.infer(step.value)
          if bound is not None:
            facts.bindings["local", step.target] = bound
            facts.bindings["frozen", step.target] = bound
      self.coordinate_facts = facts
    try:
      yield
    finally:
      self.coordinate_extents = old
      self.coordinate_facts = previous

  @cached_property
  def standard_grid_arithmetic(self):
    return builtin_integer_arithmetic(self.environment.operations)

  def grid_serial_only(self, statement):
    return I.constant(statement.workers) == 1 or constant_program_count(statement) in (0, 1)

  def grid_alias_checks(self, grids, active=None):
    """Compute invocation-invariant root facts used by task-local memory operations."""
    plans = [self.prepared.grids[id(statement)] for statement in grids]
    external = self.ir.parameters.keys() & self.storage_views.keys()
    reads = external.intersection(set().union(*(plan.reads for plan in plans)))
    writes = external.intersection(set().union(*(plan.writes for plan in plans)))
    pairs = {tuple(sorted((writer, other))) for writer in writes for other in reads | writes if writer != other}
    checks = {}
    for pair in sorted(pairs):
      roots = tuple(self.storage_views[name] for name in pair)
      if self.disjoint_proven(*roots):
        continue
      flag = self.unique("grid_disjoint")
      test = self.try_disjoint_roots(*roots)
      if active is not None:
        test = f"({active}) && {test}"
      self.line(f"[[maybe_unused]] const bool {flag} = {test};")
      checks[pair] = (roots, flag)
    return checks

  def grid_metadata(self, statement):
    extents = []
    for value in statement.extents:
      size = I.constant(value)
      if type(size) is int:
        extents.append(str(size))
      else:
        name = self.unique("grid_extent")
        self.line(f"const auto {name}={self.scalar(value)};")
        extents.append(name)
    count = constant_program_count(statement)
    if count is None:
      count = self.unique("programs")
      self.line(f"const auto {count}=vecops_dsl::grid_count({{{', '.join(extents)}}});")
    else:
      count = str(count)
    cap = self.scalar(statement.workers)
    if self.grid_serial_only(statement):
      if I.constant(statement.workers) is None:
        self.line(f"(void)vecops_dsl::grid_worker_limit({cap});")
      return count, f"({count}>0)", extents
    workers = self.unique("workers")
    self.line(f"const auto {workers}=vecops_dsl::grid_workers({count}, dsl_grid_capacity, {cap});")
    return count, workers, extents

  def resident_grid_capacity(self, plan, parameters):
    """Advertise a safe upper bound across metadata-preserving rebinds."""
    metadata = self.parameter_metadata
    self.parameter_metadata = {}
    try:
      self.opening(f"vecops::nint_t __vecops_dsl_resident_capacity__({', '.join(parameters)})")
      budget = "dsl_entry_worker_capacity"
      self.line(f"const auto {budget} = dsl_workspace.parallelism();")
      bounds = ["1"]
      for statement in plan.grids:
        if id(statement) in plan.guarded:
          # Capacity is queried before replay. A branch may intentionally
          # protect geometry that is invalid when that branch is inactive.
          known = constant_program_count(statement)
          workers = I.constant(statement.workers)
          count = str(known) if known is not None else budget
          limit = str(workers) if type(workers) is int and workers >= 0 else "0"
        else:
          shape, cap = plan.capacity_inputs[id(statement)]
          extents = ", ".join(self.scalar(extent) for extent in shape) if shape is not None else None
          count = f"vecops_dsl::grid_count({{{extents}}})" if extents is not None else budget
          limit = "0" if cap is None else self.scalar(cap)
        bounds.append(f"vecops_dsl::grid_workers({count}, {budget}, {limit})")
      self.line(f"return std::max<vecops::nint_t>({{{', '.join(bounds)}}});")
      self.close()
    finally:
      self.parameter_metadata = metadata

  def grid_cursor(self, statement):
    cursor = self.unique("cursor")
    self.line(f"std::atomic<vecops::nint_t> {cursor}{{0}};")
    if self.source_grid and statement.schedule == "dynamic":
      phase = self.prepared.resident_grid.cursors[id(statement)]
      return f"dsl_invocation.cursor({cursor}, {phase})"
    return cursor

  def bind_grid_program(self, statement):
    plan = self.prepared.grids[id(statement)]
    if plan.program_batch != 1 or self.grid_version_checks(plan) or self.grid_serial_only(statement):
      return None
    # The program and its workspace sites do not depend on how the caller
    # got its coordinates. Give both dispatch paths the same body and slots.
    name, worker = self.unique("grid_body"), self.unique("worker")
    parameters = ", ".join(f"vecops::nint_t {v}" for v in (worker, *statement.targets))
    # A prior phase can publish a scalar after this declaration.
    self.opening(f"const auto {name}=[&]({parameters})")
    old = self.buffer_declarations
    self.buffer_declarations = {}
    insertion = len(self.lines)
    self.emit_program_body(statement, worker)
    self.worker_buffers(insertion)
    self.buffer_declarations = old
    self.outline_grid_program(statement, worker, parameters, insertion)
    self.close()
    self.lines[-1] += ";"
    return name

  def outline_grid_program(self, statement, worker, parameters, insertion):
    """Separate a large closed tile program from launch and alias checks.

    Use the existing lexical boundary, before adding serial and parallel
    callers. Only forward immutable snapshots and the worker slot table.
    A second grid, scalar argument or unknown capture keeps the lambda.
    """
    plan = self.prepared.resident_grid
    if (not self.source_grid or self.environment.codegen_target.architecture != "x86"
        or len(plan.statements) != 1 or plan.statements[0] is not statement
        or self.vector_ir.manager.options.get("debug_timeline") or self.invariant_alias_predicates
        or self.buffer_declarations or len(self.lines) - insertion < _MIN_OUTLINE_LINES):
      return
    if any(not isinstance(t, TensorType) or t.optional or t.dtype is None for t in self.ir.parameters.values()):
      return
    # The emitter owns all identifiers. Require a closed set of references
    # crossing this boundary, including those introduced by future emitters.
    code = self.lines[insertion:]
    tokens = set(re.findall(r"\b\w+\b", "\n".join(code)))
    if tokens.intersection(self.ir.parameters):
      return
    outer = set(re.findall(r"\bdsl_\w+", "\n".join(self.lines[:insertion - 1])))
    captures = {}
    for name, pointer in self.parameter_pointers.items():
      tensor = self.ir.parameters[name]
      qualifier = "const " if tensor.access == "input" else ""
      captures[pointer] = qualifier + CPP_TYPES[tensor.dtype] + "* const"
    captures.update((local, "const std::int64_t") for local in self.parameter_metadata.values())
    captures.update((flag, "const bool") for _, flag in self.grid_root_aliases.values())
    if (tokens & outer) - captures.keys():
      return
    args = [worker, *statement.targets]
    fields = [parameters]
    for local, kind in captures.items():
      if local in tokens:
        fields.append(f"{kind} {local}")
        args.append(local)
    if "dsl_scratch_slots" in tokens:
      fields.append("const vecops::execution::BoundBufferSlot* dsl_scratch_slots")
      args.append("dsl_scratch_slots.data()")
    entry = "__vecops_dsl_grid_program__"
    self.grid_program_unit = [
      f"void {entry}({', '.join(fields)}) {{", *code, "}",
    ]
    del self.lines[insertion:]
    self.line(f"{entry}({', '.join(args)});")

  def grid_version_checks(self, plan):
    if not plan.alias_version_budget:
      return ()
    checks = tuple(
      check for pair, check in self.grid_root_aliases.items()
      if any(a in plan.writes and b in plan.reads | plan.writes for a, b in (pair, pair[::-1]))
    )
    return checks if len(checks) <= plan.alias_version_budget else ()

  def emit_serial_grid(self, statement, count, extents, body=None):
    """Use the same serial repetition and scope as an ordinary T.serial."""
    if count == "0":
      return
    if body is None:
      old = self.buffer_declarations
      self.buffer_declarations = {}
      insertion = len(self.lines)
    # A one-program Cartesian domain has all-zero coordinates.
    if count == "1":
      self.opening("/* single grid program */")
      for name in statement.targets:
        self.line(f"[[maybe_unused]] constexpr vecops::nint_t {name}=0;")
    else:
      for name, limit in zip(statement.targets, extents, strict=True):
        self.serial_loop_header(name, "0", limit, "1")
    self.trace_grid_program()
    if body is None:
      with self.grid_coordinates(statement), self.worker_workspace_scope(statement, "0"):
        self.serial_block(statement.body)
    else:
      self.line(f"{body}(0, {', '.join(statement.targets)});")
    for _ in range(1 if count == "1" else len(extents)):
      self.close()
    if body is None:
      # Parallel emission of the same IR must bind its own replica. In
      # particular, a serial alternative inside a team cannot publish the
      # lane-zero scratch binding into every lane's lexical scope.
      self.worker_buffers(insertion)
      self.buffer_declarations = old

  def grid_dispatch_count(self, count, workers, batch):
    if batch == 1:
      return count
    dispatch = self.unique("dispatch_programs")
    # Preserve one unit of work per active lane when grouping rows.
    self.line(f"const auto {dispatch}={count}/{batch}>={workers} ? {count}/{batch} : {count};")
    return dispatch

  def grouped_grid_program(self, statement, program, worker, batch, count, dispatch, body):
    if batch == 1:
      self.grid_program(statement, program, worker, body)
      return
    self.opening(f"if ({dispatch} != {count})")
    row = self.unique("row_in_program")
    # Force a bounded group of independent rows into one scheduling unit.
    # The planner proved the domain is an exact multiple of the group size.
    self.line("#if defined(__clang__)")
    self.line("#pragma clang loop unroll(full)")
    self.line("#elif defined(__GNUC__)")
    self.line(f"#pragma GCC unroll {batch}")
    self.line("#endif")
    self.opening(f"for (vecops::nint_t {row}=0; {row}<{batch}; ++{row})")
    self.grid_program(statement, f"{program} * {batch} + {row}", worker, body)
    self.close()
    self.close()
    self.opening("else")
    self.grid_program(statement, program, worker, body)
    self.close()

  def trace_grid_program(self):
    if self.vector_ir.manager.options.get("debug_timeline", False):
      self.line(f'vecops_dsl::TraceScope {self.unique("program_trace")}(dsl_allocation_observer,"grid-program");')

  def grid_program(self, statement, program, worker, body):
    self.trace_grid_program()
    remainder = program
    unit_axes = tuple(I.constant(extent) == 1 for extent in statement.extents)
    outer = next((axis for axis, unit in enumerate(unit_axes) if not unit), None)
    for axis in reversed(range(len(statement.targets))):
      name = statement.targets[axis]
      if unit_axes[axis]:
        coordinate = "0"
      elif axis == outer:
        coordinate = remainder
      else:
        divisor = self.scalar_inline(statement.extents[axis])
        coordinate = f"({remainder}) % ({divisor})"
        remainder = f"(({remainder}) / ({divisor}))"
      self.line(f"const vecops::nint_t {name}=({coordinate});")
    if body is None:
      self.emit_program_body(statement, worker)
    else:
      self.line(f"{body}({worker}, {', '.join(statement.targets)});")

  def emit_program_body(self, statement, worker):
    self.parallel_depth += 1
    try:
      with self.grid_coordinates(statement), self.worker_workspace_scope(statement, worker):
        self.block(statement.body)
    finally:
      self.parallel_depth -= 1

  def emit_grid_programs(self, statement, count, workers, worker, cursor, body=None):
    plan = self.prepared.grids[id(statement)]
    dispatch = self.grid_dispatch_count(count, workers, plan.program_batch)

    def programs():
      program = self.unique("program")
      dynamic = "true" if statement.schedule == "dynamic" else "false"
      self.opening(
        f"vecops::execution::grid_programs({dispatch},{worker},{workers},"
        f"{dynamic},{statement.chunk},{cursor},[{self.value_capture(statement)}]"
        f"(vecops::nint_t {program}) VECOPS_INLINE_LAMBDA"
      )
      self.grouped_grid_program(statement, program, worker, plan.program_batch, count, dispatch, body)
      self.indent -= 1
      self.line("});")

    checked = self.grid_version_checks(plan)
    if checked:
      previous = getattr(self, "disjoint_roots", {})
      condition = " && ".join(flag for _, flag in checked)
      self.opening(f"if ({condition}) /* disjoint task-local memory path */")
      self.disjoint_roots = {**previous, **{tuple(root.storage for root in roots): roots for roots, _ in checked}}
      try:
        programs()
      finally:
        self.disjoint_roots = previous
      self.close()
      self.opening("else /* preserve task-local overlapping reads */")
      programs()
      self.close()
    else:
      programs()

  def worker_buffers(self, insertion):
    # Hoisted allocations belong to this worker callback, never its parent
    # kernel. A worker can safely reuse them across its sequential programs.
    declarations = list(self.buffer_declarations.values())
    self.lines[insertion:insertion] = ["  " * self.indent + line.strip() for line in declarations]

  def emit_grid(self, statement, metadata=None, body=None):
    self.protect_region(statement.body, {})
    count, workers, extents = self.grid_metadata(statement) if metadata is None else metadata
    if self.grid_serial_only(statement):
      if self.source_grid:
        self.opening("if (dsl_invocation.leader())")
      self.emit_serial_grid(statement, count, extents)
      if self.source_grid:
        self.close()
      return
    old_aliases = self.grid_root_aliases
    if metadata is None and not old_aliases:
      self.grid_root_aliases = self.grid_alias_checks((statement,), f"{count}>0")
    if metadata is None:
      body = self.bind_grid_program(statement)
    leader = " && dsl_invocation.leader()" if self.source_grid else ""
    self.opening(f"if ({workers}==1{leader})")
    self.emit_serial_grid(statement, count, extents, body)
    self.close()
    self.opening(f"else if ({workers}>1)")
    lane, cursor = self.unique("lane"), self.grid_cursor(statement)
    lanes = "dsl_invocation.lanes" if self.source_grid else "vecops::execution::grid_lanes"
    self.opening(
      f"{lanes}(dsl_grid_pool,{workers},"
      f"[{self.value_capture(statement)}](vecops::execution::ParallelContext {lane}) VECOPS_INLINE_LAMBDA"
    )
    old = self.buffer_declarations
    self.buffer_declarations = {}
    insertion = len(self.lines)
    self.emit_grid_programs(statement, count, f"{lane}.num_threads", f"{lane}.thread_id", cursor, body)
    self.worker_buffers(insertion)
    self.buffer_declarations = old
    self.indent -= 1
    self.line("});")
    self.close()
    self.grid_root_aliases = old_aliases

  def grid_region(self, phases):
    grids = [p for p in phases if isinstance(p, I.Grid)]
    if len(grids) < 2:
      for phase in phases:
        self.emit_grid(phase)
      return
    if all(self.grid_serial_only(grid) for grid in grids):
      for phase in phases:
        if isinstance(phase, I.Grid):
          self.emit_grid(phase)
        else:
          self.block(I.Block([phase]))
      return
    names = {id(grid): self.grid_metadata(grid) for grid in grids}
    maximum = self.unique("region_workers")
    self.line(f"const auto {maximum}=std::max<vecops::nint_t>({{{','.join(names[id(g)][1] for g in grids)}}});")
    team = self.unique("team")
    for phase in phases:
      if isinstance(phase, I.Assign) and phase.declare:
        from ..capabilities import CPP_TYPES

        self.line(f"{CPP_TYPES[phase.value.type.dtype]} {phase.target}{{}};")
    old_aliases = self.grid_root_aliases
    self.grid_root_aliases = self.grid_alias_checks(grids, f"{maximum}>0")
    bodies = {id(grid): self.bind_grid_program(grid) for grid in grids}
    team_available = "vecops::execution::supports_grid_team(dsl_grid_pool)"
    if self.source_grid:
      team_available = f"(dsl_invocation.borrows_team() || {team_available})"
    self.opening(
      f"if ({maximum}>1 && {team_available}) /* shared grid team */"
    )
    cursors = {id(grid): self.grid_cursor(grid) for grid in grids}
    submit = "dsl_invocation.region" if self.source_grid else "vecops::execution::grid_team"
    self.opening(
      f"{submit}(dsl_grid_pool,{maximum},[{self.value_capture(*grids)}]"
      f"(vecops::execution::GridTeam {team}) VECOPS_INLINE_LAMBDA"
    )
    old = self.buffer_declarations
    self.buffer_declarations = {}
    insertion = len(self.lines)
    pending_read, pending_write = set(), set()
    pending_assertion = False
    for phase in phases:
      if isinstance(phase, I.Assign):
        self.line(f"{team}.barrier();")
        # Resident lanes have separate stack frames. The plan admits only
        # metadata assignments, so each lane can evaluate its local value.
        local = "dsl_invocation.borrows_team() || " if self.source_grid else ""
        self.opening(f"if ({local}{team}.worker_id()==0)")
        self.block(I.Block([replace(phase, declare=False)]))
        self.close()
        self.line(f"{team}.barrier(); /* publish single-worker scalar */")
        pending_read.clear()
        pending_write.clear()
        pending_assertion = False
        continue
      plan = self.prepared.grids[id(phase)]
      hazards = []
      for writer, others in ((pending_write, plan.reads | plan.writes), (plan.writes, pending_read)):
        for a in sorted(writer):
          for b in sorted(others):
            if a == b or a not in self.storage_views or b not in self.storage_views:
              hazards.append("true")
            else:
              pair = tuple(sorted((a, b)))
              roots = tuple(self.storage_views[name] for name in pair)
              # Scratch slots may be reused between lexical phases. Only an
              # ABI storage proof can eliminate this cross-phase hazard here.
              if a in self.ir.parameters and b in self.ir.parameters and self.disjoint_proven(*roots):
                continue
              check = self.grid_root_aliases.get(pair)
              # Unknown spans conservatively synchronize the entire phase.
              if check is None:
                hazards.append(f"!({self.try_disjoint_roots(*roots)})")
              else:
                hazards.append(f"!{check[1]}")
      pending_checked_phase = plan.may_fail and bool(pending_write)
      if pending_assertion or pending_checked_phase or "true" in hazards:
        reason = "assertion completion" if pending_assertion else (
          "before a checked phase" if pending_checked_phase else "RAW/WAR/WAW phase edge"
        )
        self.line(f"{team}.barrier(); /* {reason} */")
        # A definite barrier completes every earlier phase. Keeping their
        # effects pending would add redundant edges for later read-only reuse.
        pending_read.clear()
        pending_write.clear()
      elif hazards:
        self.line(f"if ({' || '.join(dict.fromkeys(hazards))}) {team}.barrier(); /* RAW/WAR/WAW phase edge */")
      count, workers, extents = names[id(phase)]
      lane = f"{team}.worker_id()"
      self.opening(f"if ({workers}==1 && {lane}==0)")
      # Alias caches are not invocation-local inside a shared team callback.
      self.parallel_depth += 1
      try:
        self.emit_serial_grid(phase, count, extents, bodies[id(phase)])
      finally:
        self.parallel_depth -= 1
      self.close()
      if not self.grid_serial_only(phase):
        self.opening(f"else if ({workers}>1 && {lane}<{workers})")
        self.emit_grid_programs(phase, count, workers, lane, cursors[id(phase)], bodies[id(phase)])
        self.close()
      pending_read.update(plan.reads)
      pending_write.update(plan.writes)
      pending_assertion = plan.may_fail
    self.worker_buffers(insertion)
    self.buffer_declarations = old
    self.indent -= 1
    self.line("});")
    self.close()
    self.opening("else /* logical-task-only executor */")
    for phase in phases:
      if isinstance(phase, I.Grid):
        self.emit_grid(phase, names[id(phase)], bodies[id(phase)])
      else:
        self.block(I.Block([replace(phase, declare=False)]))
    self.close()
    self.grid_root_aliases = old_aliases
