# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Effects and scheduling optimizations for unordered grid programs."""

from __future__ import annotations

from dataclasses import dataclass

from ... import ir as I
from ...analysis.affine import expand_definitions
from ...analysis.effects import ARCH_MEMORY_READS, ARCH_MEMORY_WRITES, ARCH_REGISTER_ONLY
from ...analysis.view_footprints import covered_by_root, entry_tensor_root
from ...cost import estimate
from ...ir.traversal import nodes
from ...operations import Trait


@dataclass(frozen=True)
class GridPlan:
  reads: frozenset
  writes: frozenset
  opaque: bool
  may_fail: bool
  program_batch: int
  alias_version_budget: int


@dataclass(frozen=True)
class ResidentGridCheck:
  source: I.Assert
  condition: I.Expr


@dataclass(frozen=True)
class ResidentGridPlan:
  statements: tuple
  grids: tuple[I.Grid, ...]
  preflight: tuple[ResidentGridCheck, ...]
  join_after: frozenset[int]
  guarded: frozenset[int]
  cursors: dict[int, int]
  capacity_inputs: dict[int, tuple[tuple[I.Expr, ...] | None, I.Expr | None]]


def plan_resident_grid(kernel, plans, regions, scoped, metadata):
  """Borrow the replay team across uniform, ordered grid regions."""
  statements = kernel.body.statements
  if not statements or not isinstance(statements[-1], (I.Grid, I.If)):
    return None
  disjoint, capacity_inputs = {}, {}

  def entry_check(condition):
    if condition.op == "and":
      return all(entry_check(value) for value in condition.args)
    if condition.op == "view_disjoint" and all(
      entry_tensor_root(kernel.parameters, view) for view in condition.data
    ):
      for first, second in (condition.data, condition.data[::-1]):
        disjoint[first.storage, second.storage] = first
      return True
    return uniform(condition)

  body, grids, checks, captured = [], [], [], []
  workspace, join_after, guarded = set(), set(), set()

  def capture(view):
    if not isinstance(view, I.View) or view.owned or view.storage not in kernel.parameters:
      return False
    captured.append(view)
    return True

  def stable_load(value):
    view = value.data
    return (
      isinstance(view, I.View) and not view.shape
      and metadata(view.offset, scalar_arguments=True) and capture(view)
    )

  def uniform(condition):
    return metadata(condition, scalar_arguments=True, stable_load=stable_load)

  def scan(block, *, conditional=False, continuation=False, captures=None):
    entry = not conditional
    captures = {} if captures is None else dict(captures)
    for index, statement in enumerate(block.statements):
      definitions = scoped().at(block, index).definitions

      def resolve(value, definitions=definitions):
        return expand_definitions(expand_definitions(value, definitions), captures)

      if isinstance(statement, I.Grid):
        phase = id(statement)
        if phase not in plans or any(isinstance(node, (I.Grid, I.Team, I.Barrier)) for node in nodes(statement.body)):
          return False
        extents, workers = tuple(map(resolve, statement.extents)), resolve(statement.workers)
        if not all(uniform(value) for value in (*extents, workers)):
          return False
        if not conditional:
          capacity_inputs[phase] = (
            extents if all(metadata(value) for value in extents) else None,
            workers if metadata(workers) else None,
          )
        grids.append(statement)
        region = regions.get(phase)
        if region and (continuation or index + len(region) < len(block.statements)):
          # Fused regions already synchronize their internal hazard edges.
          join_after.add(phase)
        if conditional:
          guarded.add(phase)
        entry = False
      elif isinstance(statement, I.If):
        future = continuation or index + 1 < len(block.statements)
        if not uniform(resolve(statement.condition)) or not all(
          scan(branch, conditional=True, continuation=future, captures=captures)
          for branch in (statement.body, statement.otherwise)
        ):
          return False
        entry = False
      elif isinstance(statement, I.Assert) and entry:
        # The separate preflight has parameters but no worker-body locals.
        condition = resolve(statement.condition)
        if not entry_check(condition):
          return False
        checks.append(ResidentGridCheck(statement, condition))
        continue
      elif isinstance(statement, I.Assign) and statement.declare:
        value = resolve(statement.value)
        if not uniform(value):
          return False
        if statement.target in scoped().single_definition:
          # This resolver also admits scalar reads that are proved stable
          # across the resident program below. They are opaque to algebra.
          captures[statement.target] = value
      elif isinstance(statement, I.BindTile):
        if not all(capture(load.data.view if isinstance(load.data, I.PackedView) else load.data)
                   for load in I.loads(statement.value)):
          return False
      elif isinstance(statement, I.Allocate):
        workspace.add(statement.view.storage)
      else:
        return False
      if not conditional:
        body.append(statement)
    return True

  if not scan(kernel.body):
    return None
  if not any(I.constant(grid.workers) != 1 and constant_program_count(grid) not in (0, 1) for grid in grids):
    return None
  if (len(grids) > 1 or captured) and any(plans[id(grid)].opaque for grid in grids):
    return None
  # Each lane evaluates its own control. Entry reads must stay unchanged
  # throughout this kernel, including while another lane runs a selected arm.
  writes = set().union(*(plans[id(grid)].writes for grid in grids))
  for view in captured:
    for writer in writes:
      if writer not in workspace:
        root = disjoint.get((view.storage, writer))
        if root is None or not covered_by_root(view, root):
          return None
  cursors = {id(grid): index for index, grid in enumerate(g for g in grids if g.schedule == "dynamic")}
  return ResidentGridPlan(
    tuple(body), tuple(grids), tuple(checks), frozenset(join_after), frozenset(guarded), cursors, capacity_inputs,
  )


def constant_program_count(grid):
  count = 1
  for extent in grid.extents:
    value = I.constant(extent)
    if type(value) is not int or value < 0:
      return None
    count *= value
    if count > (1 << 63) - 1:
      return None
  return count


def plan_grid(grid, environment, hardware_plans=None):
  """Conservatively summarize phase effects without proving task independence."""
  reads, writes, private, expressions = [], [], set(), []
  assigns, locals_, updated_state = set(), set(), set()
  opaque, may_fail = False, False
  hardware, store_count = False, 0
  for node in nodes(grid.body, skip=(I.ViewRegion,)):
    if isinstance(node, I.Allocate):
      private.add(node.view.storage)
    elif isinstance(node, I.DeclareState):
      private.add(node.state.name)
    elif isinstance(node, I.UpdateState):
      updated_state.add(node.state.name)
    elif isinstance(node, I.Assign):
      (locals_ if node.declare else assigns).add(node.target)
    elif isinstance(node, I.Assert):
      may_fail = True
    elif isinstance(node, (I.Store, I.IndexedStore)):
      writes.append(node.destination)
      store_count += 1
    elif isinstance(node, I.Pack):
      writes.append(node.destination.view)
    elif isinstance(node, I.HardwareRegion):
      hardware = True
      owner = hardware_plans.get(id(node)) if hardware_plans is not None else None
      may_fail |= bool(owner is not None and (owner.checks or owner.layouts))
    elif isinstance(node, I.ArchitectureCall):
      if node.operation in ARCH_MEMORY_READS and node.view is not None:
        reads.append(node.view)
      elif node.operation in ARCH_MEMORY_WRITES and node.view is not None:
        writes.append(node.view)
      elif node.operation not in ARCH_REGISTER_ONLY:
        opaque = True
    elif isinstance(node, I.Expr):
      expressions.append(node)
      effect = environment.operations.get(node).effects
      if effect == "read":
        view = node.data
        if isinstance(view, I.PackedView):
          view = view.view
        elif node.op == "gather" and isinstance(view, tuple):
          view = view[0]
        if isinstance(view, I.View):
          reads.append(view)
        elif not environment.operations.has(node, Trait.STATE_REFERENCE):
          opaque = True
      elif effect != "none":
        opaque = True
    elif isinstance(node, (I.Print, I.TeamReduce, I.Barrier)):
      opaque = True

  # A single-program grid may update enclosing state for a later phase.
  # Keep that phase independently joined unless we model the capture's edge.
  opaque |= bool(assigns - locals_ or updated_state - private)
  reads = frozenset(view.storage for view in reads if view.storage not in private)
  root_writes = frozenset(view.storage for view in writes if view.storage not in private)
  # A phase can amortize one disjoint branch across several stores. Native
  # multi-output phases also benefit when their tiled epilogues repeatedly
  # consume broadcast inputs. Limit source duplication by IR size and the
  # number of external pointer pairs.
  alias_version_budget = 0
  if not opaque and 2 <= store_count <= 8:
    external_outputs = {view.storage for view in writes if not view.owned}
    if not hardware and len(expressions) <= 128:
      alias_version_budget = 6
    elif hardware and len(external_outputs) >= 2 and len(expressions) <= 2048:
      alias_version_budget = 24
  return GridPlan(reads, root_writes, opaque, may_fail, row_batch(grid, environment, expressions, writes, private),
                  alias_version_budget)


def row_batch(grid, environment, expressions, writes, private):
  """Batch narrow, straight-line row folds for static scheduling."""
  target = environment.codegen_target
  vector_bytes = (environment.vector_state.sve_bytes if target.architecture == "arm" else
                  (target.vector_bits or 0) // 8)
  rows = I.constant(grid.extents[0]) if len(grid.extents) == 1 else None
  if (
    not vector_bytes or grid.schedule == "dynamic" or type(rows) is not int or rows < 1024 or rows % 4
    or not writes or private or not all(
      isinstance(stmt, (I.Assign, I.BindTile, I.Store, I.ReductionGroup, I.ElementwiseGroup))
      for stmt in grid.body.statements
    )
  ):
    return 1
  reductions = [value for value in expressions if environment.operations.has(value, Trait.REDUCTION)]
  if not reductions or any(value.op == "dot" for value in expressions):
    return 1

  def one_word(shape, dtype):
    extent = I.constant(shape[0]) if len(shape) == 1 else None
    return type(extent) is int and 0 < extent * dtype.itemsize <= vector_bytes

  if all(one_word(e.args[0].type.shape, e.args[0].type.dtype) for e in reductions) and all(
    one_word(view.shape, view.dtype) and I.constant(view.strides[0]) == 1 for view in writes
  ):
    return 4
  return 1


def short_scalar_phase(statement, environment):
  if not isinstance(statement, I.Assign) or not statement.declare:
    return False
  if any(
    isinstance(e.type, I.TileType) or environment.operations.get(e).effects != "none"
    for e in nodes(statement.value) if isinstance(e, I.Expr)
  ):
    return False
  return estimate(
    statement.value, environment.costs, implementation="scalar"
  ).estimated_cycles <= environment.costs.policy("grid_single_cycles", 64)


def plan_regions(block, plans, environment):
  """Share teams only when phase effects and launch geometry are available."""
  regions, consumed = {}, set()
  for index, statement in enumerate(block.statements):
    if index in consumed or not isinstance(statement, I.Grid):
      continue
    phases = [statement]
    if not plans[id(statement)].opaque:
      pending = []
      for later_index, later in enumerate(block.statements[index + 1 :], index + 1):
        if isinstance(later, I.Grid) and not plans[id(later)].opaque:
          names = {s.target for _, s in pending} | {s.target for s in phases if isinstance(s, I.Assign)}
          if any(
            environment.operations.get(e).effects != "none"
            or environment.operations.has(e, Trait.REDUCTION)
            or e.op in {"local", "frozen"} and e.data in names
            for e in nodes((*later.extents, later.workers)) if isinstance(e, I.Expr)
          ):
            break
          phases.extend(s for _, s in pending)
          consumed.update(i for i, _ in pending)
          pending.clear()
          phases.append(later)
          consumed.add(later_index)
        elif short_scalar_phase(later, environment):
          pending.append((later_index, later))
        else:
          break
    regions[id(statement)] = tuple(phases)
  return regions
