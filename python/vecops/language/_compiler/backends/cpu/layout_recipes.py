# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Bind exact register-load geometry to ordinary source-level layout control."""

from dataclasses import replace

from .... import _dtype as DT
from ... import ir as I
from ...analysis.view_footprints import permute_view
from ...frontend.helpers import ValueFunction, expand_helper
from ...ir.traversal import children
from ...passes.manager import PassResult, register_pass
from .transpose import plan_layout_stores, small_vla_conversion


@register_pass("cpu-expand-layout-recipes", after="cpu-expand-packing-recipes", before="fuse-elementwise")
def expand_layout_recipes(ir, context):
  from ...._library.layout import register_transpose_into

  environment, serial = context.environment, 0
  target = environment.codegen_target
  native_bytes = (target.vector_bits or 128) // 8 if target.architecture == "x86" else 16
  plans = plan_layout_stores(ir, context.options, register_recipes=True)

  def visit(block):
    nonlocal serial
    output = []
    for statement in block.statements:
      for child in children(statement):
        visit(child)
      plan = plans.get(id(statement))
      if (
        plan is None
        or len(statement.destination.shape) != 2
        or target.isa == "scalar"
        or statement.implementation == "sme"
        or small_vla_conversion(plan, context.options)
        or (
          plan.sme
          and target.isa == "sme"
          and (statement.implementation == "sme" or statement.implementation == "auto" and plan.sme_preferred)
        )
      ):
        output.append(statement)
        continue
      serial += 1
      source = statement.value
      if source.op == "cast" and source.type.dtype == statement.destination.dtype:
        source = source.args[0]
      destination = statement.destination
      if plan.destination_axes:
        # Change the traversal coordinates, retaining the original loads so
        # earlier bindings still refer to the same historical snapshots.
        axes = plan.destination_axes
        shape = tuple(source.type.shape[axis] for axis in axes)
        source = I.Expr(replace(source.type, shape=shape), "value_transform", (source,), ("transpose", axes))
        destination = permute_view(destination, axes)
      compute_dtype = source.type.dtype
      # A lane-wise final conversion commutes with the permutation. Shorter
      # lanes can keep more rows resident without changing the compute dtype.
      dtype = destination.dtype if 1 < destination.dtype.itemsize < compute_dtype.itemsize else compute_dtype
      columns = min(16, native_bytes // plan.lane_bytes)
      rows = min(columns, 8 if dtype.itemsize >= 4 else 16)
      row, column = (I.Expr(I.ScalarType(DT.int64), "region_argument", data=name) for name in ("row", "column"))
      extent = (I.literal(columns),)
      compute = I.VectorType(compute_dtype, extent, tag=I.VectorTag(N=columns, basis_dtype=compute_dtype))
      projected = I.Expr(compute, "value_transform", (source, column, row), ("slice", (0,)))
      if dtype != compute_dtype:
        packed = I.VectorType(dtype, extent, tag=I.VectorTag(N=columns, basis_dtype=dtype))
        projected = I.Expr(packed, "cast", (projected,))
      load_row = ValueFunction((row, column), projected)
      destination = replace(
        destination,
        shape=tuple(I.literal(size) if size is not None else original
                    for size, original in zip(plan.constant_shape, destination.shape)),
      )
      _, body = expand_helper(
        register_transpose_into,
        (source, destination, load_row),
        catalog=environment.operations,
        keyword_arguments={"rows": rows, "columns": columns, "dtype": dtype, "cache": plan.cache_block},
        prefix=f"dsl_layout_{serial}",
      )
      guard = I.binary("eq", destination.strides[-1], I.literal(1))
      for a, b in plan.shape_guards:
        guard = I.binary("and", guard, I.binary("eq", a, b))
      for load in I.loads_unique(source):
        guard = I.binary("and", guard, I.binary("eq", load.data.strides[plan.source_axis], I.literal(1)))
        guard = I.binary(
          "and", guard, I.Expr(I.ScalarType(DT.bool_), "view_disjoint", data=(load.data, statement.destination))
        )
      # Alias or unsupported strides use the ordinary historical-read path,
      # not another transpose algorithm hidden in a native printer.
      fallback = replace(statement, implementation="gather")
      output.append(I.If(guard, I.Block(body), I.Block([fallback])))
    block.statements = output

  visit(ir.body)
  if serial:
    ir.diagnostics.append(f"staged {serial} register transpose traversal(s) from DSL library")
  return PassResult(ir, changed=bool(serial))
