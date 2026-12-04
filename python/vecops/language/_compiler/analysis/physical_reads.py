# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Lexical proof for replacing captured reads with physical matrix operands."""

from .. import ir as I
from .effects import ARCH_MEMORY_READS, ARCH_MEMORY_WRITES, ARCH_REGISTER_ONLY
from ..ir.iteration import FoldLoop
from ..ir.traversal import children, walk_unique
from ..operations import Trait


def same_geometry(first, second):
  return len(first) == len(second) and all(I.same_expr(a, b) for a, b in zip(first, second))


def physical_reads(ir, catalog):
  """Use original lexical positions even while the caller rewrites blocks."""
  captures, lexical_blocks, parents = {}, {}, {}
  scopes = {I.If, I.For, I.UnrolledFor, I.Team, I.Grid, I.HardwareRegion}

  def collect(block):
    lexical_blocks[id(block)] = tuple(block.statements)
    for index, statement in enumerate(block.statements):
      if isinstance(statement, I.BindTile):
        for load in walk_unique(statement.value):
          if load.op == "packed_load" or catalog.has(load, Trait.MEMORY_READ):
            captures.setdefault(id(load), (id(block), index))
      for child in children(statement):
        parent = (id(block), index, statement)
        key = id(child)
        if key not in parents:
          parents[key] = parent
        elif parents[key] != parent:
          parents[key] = None
        collect(child)

  collect(ir.body)

  # Whole-parameter disjointness checked in the entry prefix is stable for
  # the invocation. Validate the root mapping when consuming it: a guard on
  # two projected windows cannot certify other views with the same names.
  disjoint_inputs = {}

  def covered_by_root(view, root):
    region = view.region
    return (
      region is not None and region.root_offset is not None
      and view.storage == root.storage and view.dtype == root.dtype
      and I.same_expr(region.root_offset, root.offset)
      and same_geometry(region.root_shape, root.shape)
      and same_geometry(region.root_strides, root.strides)
    )

  def record_disjoint(condition):
    if condition.op == "and":
      for argument in condition.args:
        record_disjoint(argument)
    elif condition.op == "view_disjoint":
      a, b = condition.data
      if all(
        view.storage in ir.parameters and not view.owned and I.constant(view.offset) == 0
        and covered_by_root(view, view)
        and all(value.op in {"literal", "raw", "symbol"} for value in (*view.shape, *view.strides))
        for view in (a, b)
      ):
        disjoint_inputs.setdefault((a.storage, b.storage), []).append((a, b))
        disjoint_inputs.setdefault((b.storage, a.storage), []).append((b, a))

  for statement in ir.body.statements:
    if type(statement) is I.Assert:
      record_disjoint(statement.condition)
    elif type(statement) not in {I.Assign, I.BindTile, I.Allocate, I.WorkspaceAllocate}:
      break

  def disjoint_read(view, other):
    return view.storage != other.storage and (
      view.owned or other.owned or any(
        covered_by_root(view, a) and covered_by_root(other, b)
        for a, b in disjoint_inputs.get((view.storage, other.storage), ())
      )
    )

  effects = {}

  def writes(statement):
    identity = id(statement)
    if identity in effects:
      return effects[identity]
    if type(statement) in {I.BindTile, I.Assert, I.Assign, I.Control}:
      result = ()
      for name in ("value", "condition"):
        value = getattr(statement, name, None)
        if isinstance(value, I.Expr) and any(
          catalog.get(expression).effects not in {"none", "read"}
          for expression in walk_unique(value)
        ):
          result = None
          break
    elif type(statement) in {I.Allocate, I.WorkspaceAllocate}:
      result = (statement.view,)
    elif type(statement) is I.Barrier:
      result = ()
    elif type(statement) in {I.Store, I.IndexedStore}:
      result = (statement.destination,)
    elif type(statement) is I.Pack:
      result = (statement.destination.view,)
    elif type(statement) in {I.ElementwiseGroup, I.ReductionGroup, FoldLoop}:
      effects_in_children = [writes(item) for item in (*getattr(statement, "assignments", ()), *statement.stores)]
      result = None if None in effects_in_children else tuple(view for group in effects_in_children for view in group)
    elif type(statement) is I.ArchitectureCall:
      operation = statement.operation
      if operation in ARCH_MEMORY_WRITES and isinstance(statement.view, I.View):
        result = (statement.view,)
      elif (operation in ARCH_MEMORY_READS and isinstance(statement.view, I.View)
            or operation in ARCH_REGISTER_ONLY and statement.view is None):
        result = ()
      else:
        result = None
    elif type(statement) in scopes:
      effects_in_children = [
        writes(item) for child in children(statement) for item in lexical_blocks[id(child)]
      ]
      result = None if None in effects_in_children else tuple(view for group in effects_in_children for view in group)
    else:
      result = None
    effects[identity] = result
    return result

  def current(operand, block, index, *, raw_amx=False):
    values = tuple(walk_unique(operand))
    packed_backings = {value.args[0] for value in values if value.op == "packed_load" and value.args}
    for load in values:
      if load in packed_backings:
        continue  # The enclosing packed read owns this same physical dependency.
      if load.op != "packed_load" and not catalog.has(load, Trait.MEMORY_READ):
        continue
      capture = captures.get(id(load))
      if capture is None:
        continue  # Inline producer: evaluated at this consumer.
      owner, first = capture
      view = load.data.view if isinstance(load.data, I.PackedView) else load.data
      amx_load = raw_amx and load.op != "packed_load"
      if not amx_load and not isinstance(view, I.View):
        return False
      # Borrowing a physical panel across a loop requires its exact packed
      # representation. Raw-view selection keeps its local capture contract.
      if owner != id(block) and load.op != "packed_load":
        return False

      def unaffected(statement):
        if amx_load and type(statement) is I.Allocate:
          # A lexical scratch declaration introduces a new binding; it does
          # not invalidate a previously captured raw operand.
          return True
        if load.op != "packed_load" and type(statement) in {I.If, I.For, I.UnrolledFor}:
          # A raw operand also needs its coordinate/capture representation
          # preserved for native selection. Only packed panels carry that
          # independent contract across summarized control.
          return False
        output_views = writes(statement)
        return output_views is not None and (
          not output_views or isinstance(view, I.View) and all(
            disjoint_read(view, other) for other in output_views
          )
        )

      position, last = id(block), index
      while position != owner:
        parent = parents.get(position)
        if parent is None:
          return False
        outer, preceding, enclosing = parent
        if type(enclosing) not in scopes:
          return False
        if type(enclosing) is I.If:
          if not all(unaffected(previous) for previous in lexical_blocks[position][:last]):
            return False
        # The entire repeated/concurrent body must preserve the captured
        # bytes, including later writes and writes by other team members.
        elif not unaffected(enclosing):
          return False
        position, last = outer, preceding
      if last < first:
        # A raw AMX producer used before its first BindTile is an inline
        # read. The later binding cannot establish a historical value here.
        if amx_load:
          continue
        return False
      if not all(unaffected(previous) for previous in lexical_blocks[owner][first:last]):
        return False
    return True

  return current, disjoint_read
