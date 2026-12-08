# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Registered CPU grid planning, independent of C++ printing."""

from dataclasses import replace
from types import MappingProxyType

from ... import ir as I
from ...ir.pipeline import PipelineFor
from ...ir.traversal import children
from ...passes.manager import register_pass
from .grid import plan_grid, plan_regions, plan_resident_grid
from .workspace import ScratchGeometry


@register_pass("cpu-plan-grids", stage="cpu-memory", after=("cpu-plan-transpose",))
def plan_grids(prepared, context):
  plans, blocks = {}, []
  kernel = prepared.vectors.kernel
  geometry = None

  def visit(block, inside_worker=False, inside_hardware=False, grid_control=False):
    nonlocal geometry
    blocks.append(block)
    for statement in block.statements:
      is_grid = isinstance(statement, I.Grid)
      if is_grid:
        if inside_worker or inside_hardware:
          raise TypeError("T.grid cannot launch inside a worker or hardware region; use a multidimensional grid or T.serial")
        if I.constant(statement.workers) is None:
          if geometry is None:
            geometry = ScratchGeometry(kernel, context.environment.operations)
          if geometry.entry_shape((statement.workers,), scalar_arguments=True) is None:
            raise TypeError("grid workers must be available from invocation metadata")
        plans[id(statement)] = plan_grid(statement, context.environment)
      if grid_control and isinstance(statement, I.Control) and statement.kind in {"break", "continue"}:
        raise TypeError("break and continue require a serial loop inside T.grid")
      loop = isinstance(statement, (I.For, I.While, I.UnrolledFor, PipelineFor))
      for child in children(statement):
        visit(
          child, inside_worker or isinstance(statement, (I.Grid, I.Team)),
          inside_hardware or isinstance(statement, I.HardwareRegion), is_grid or grid_control and not loop,
        )

  visit(kernel.body)
  regions = {
    key: phases for block in blocks for key, phases in plan_regions(block, plans, context.environment).items()
  }
  return replace(prepared, grids=MappingProxyType(plans), grid_regions=MappingProxyType(regions),
                 resident_grid=plan_resident_grid(kernel, plans, regions, context.environment.operations))
