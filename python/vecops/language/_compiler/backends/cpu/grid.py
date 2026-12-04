# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Effects and scheduling optimizations for unordered grid programs."""

from dataclasses import dataclass

from ... import ir as I
from ...analysis.effects import ARCH_MEMORY_READS, ARCH_MEMORY_WRITES, ARCH_REGISTER_ONLY
from ...cost import estimate
from ...ir.traversal import nodes
from ...operations import Trait


@dataclass(frozen=True)
class GridPlan:
  reads: frozenset
  writes: frozenset
  opaque: bool
  program_batch: int
  alias_version_budget: int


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


def plan_grid(grid, environment):
  """Conservatively summarize phase effects without proving task independence."""
  reads, writes, private, expressions = [], [], set(), []
  assigns, locals_, updated_state = set(), set(), set()
  opaque = False
  hardware, store_count = False, 0
  for node in nodes(grid.body, skip=(I.ViewRegion,)):
    if isinstance(node, (I.Allocate, I.WorkspaceAllocate)):
      private.add(node.view.storage)
    elif isinstance(node, I.DeclareState):
      private.add(node.state.name)
    elif isinstance(node, I.UpdateState):
      updated_state.add(node.state.name)
    elif isinstance(node, I.Assign):
      (locals_ if node.declare else assigns).add(node.target)
    elif isinstance(node, (I.Store, I.IndexedStore)):
      writes.append(node.destination)
      store_count += 1
    elif isinstance(node, I.Pack):
      writes.append(node.destination.view)
    elif isinstance(node, I.HardwareRegion):
      hardware = True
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
  return GridPlan(reads, root_writes, opaque, row_batch(grid, environment, expressions, writes, private),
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
