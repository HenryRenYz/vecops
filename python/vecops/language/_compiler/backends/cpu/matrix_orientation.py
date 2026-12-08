# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Choose legal matrix operand and output orientation."""

from dataclasses import replace

from .... import _dtype as DT
from ... import ir as I
from ...analysis.physical_reads import physical_reads
from ...analysis.view_footprints import permute_view
from ...ir.traversal import children, walk_unique
from ...operations import Trait
from ...passes.manager import register_pass
from .matrix_values import matrix_epilogue_products
from .policies import sme_narrow_fp32


def _transpose_matrix(value, catalog, *, relayout, swap_sme_packed=False):
  """Orient a product DAG, preserving the coordinate maps of its boundaries.

  Pointwise nodes commute with an axis exchange. Other operations keep their
  original operand graph behind a logical transpose, including read identities
  whose physical use may no longer observe the captured value.
  """
  memo = {}

  def visit(value):
    if isinstance(value.type, I.ScalarType):
      return value
    if value in memo:
      return memo[value]
    if not isinstance(value.type, I.TileType):
      return None
    rank = len(value.type.shape)
    if rank not in (1, 2):
      return None
    shape = (value.type.shape[0], I.literal(1)) if rank == 1 else value.type.shape[::-1]
    typ = I.TileType(value.type.dtype, shape, value.type.mask)
    if (
      value.op == "packed_load" and swap_sme_packed and not value.data.origins
      and value.data.format in {"sme", "auto"} and value.type.dtype == DT.float32
    ):
      # The SME FP32 format indexes panels by (spatial, K) for both roles.
      # Swap those logical axes and keep the identical physical byte read.
      data = replace(value.data, shape=shape, side="B" if value.data.side == "A" else "A")
      result = replace(value, type=typ, data=data)
    elif value.op == "load" and not value.args and relayout(value):
      view = value.data
      if rank == 2:
        view = permute_view(view, (1, 0))
      else:
        zero, one = I.literal(0), I.literal(1)
        region = view.region
        if region is not None:
          region = replace(
            region,
            root_shape=(*region.root_shape, one),
            root_strides=(*region.root_strides, zero),
            starts=(*region.starts, zero),
            widths=(*region.widths, one),
            steps=(*region.steps, 1),
            axes=(*region.axes, len(region.root_shape)),
            clipped=(*region.clipped, False),
            exact_starts=(*region.exact_starts, zero) if region.exact_starts is not None else None,
          )
        view = replace(view, shape=shape, strides=(*view.strides, zero), region=region)
      result = replace(value, type=typ, data=view)
    elif value.op == "arange":
      axis = value.data if value.data is not None else rank - 1
      result = replace(value, type=typ, data=0 if rank == 1 else 1 - axis)
    elif value.op == "dot" or catalog.has(value, Trait.ELEMENTWISE) and catalog.get(value).effects == "none":
      args = tuple(visit(argument) for argument in value.args)
      if any(argument is None for argument in args):
        return None
      data = value.data
      if value.op == "dot":
        args = (args[1], args[0], *args[2:])
        packing = {"A": "B", "B": "A"}.get(data.packing, data.packing)
        data = replace(data, block_m=data.block_n, block_n=data.block_m, packing=packing)
      result = replace(value, type=typ, args=args, data=data)
    else:
      if any(argument.op == "dot" for argument in walk_unique(value)):
        return None
      transform = ("expand_dims", 1) if rank == 1 else ("transpose", (1, 0))
      result = I.Expr(typ, "value_transform", (value,), transform)
    memo[value] = result
    return result

  return visit(value)


@register_pass("orient-matmul", after=("cpu-stage-matrix-values",), before=("fuse-elementwise",))
def orient_matmul(ir, context):
  """Orient the complete producer/consumer DAG using proven layout metadata.

  `output` retains the previous column-contiguous policy. `target` additionally
  uses AMX role/shape costs, and leaves eligible SME zero-epilogue products to
  their direct vertical stores. Unknown layouts never become layout promises.
  """
  policy = context.options.get("cpu_matmul_orientation", "output")
  if policy not in {"none", "output", "target"}:
    raise ValueError("cpu_matmul_orientation must be none, output or target")
  if policy == "none":
    return ir
  environment = context.environment
  catalog = environment.operations
  current_read, disjoint = physical_reads(ir, catalog)

  def should_swap(statement, products):
    destination = statement.destination
    column = I.constant(destination.strides[0]) == 1 and I.constant(destination.strides[1]) != 1
    if policy == "output":
      return column
    target = context.environment.codegen_target
    if len(products) != 1:
      return column
    product = products[0]
    if target.isa == "sme" and statement.value is product and destination.dtype == product.type.dtype:
      return False
    a, b = product.args[:2]
    if (target.architecture != "x86" or target.isa == "scalar" or
        a.type.dtype not in {DT.bfloat16, DT.float16, DT.int8, DT.uint8} or
        b.type.dtype not in {DT.bfloat16, DT.float16, DT.int8, DT.uint8} or
        product.data.implementation not in {"auto", "amx"}):
      return column
    def backing(value):
      while value.op == "cast":
        value = value.args[0]
      return value.data if value.op == "load" and not value.args else None
    left, right = backing(a), backing(b)
    if left is None or right is None:
      return column
    a_row = I.constant(left.strides[1]) == 1
    a_column = I.constant(left.strides[0]) == 1
    # C++ exposes B as [N,K]; DSL uses [K,N]. Its BRow means K-contiguous.
    b_k = I.constant(right.strides[0]) == 1
    m, n, k = map(I.constant, (*product.type.shape, a.type.shape[1]))
    if column and a_column and b_k:
      return True
    if column and a_row and b_k and type(m) is int and type(n) is int and n >= m:
      return True
    if (I.constant(destination.strides[1]) == 1 and a_column and b_k and
        all(type(v) is int for v in (m, n, k)) and m >= 4 and 2 * m >= n and k >= 16):
      return True
    return False

  def visit(block):
    result = []
    for index, statement in enumerate(block.statements):
      for child in children(statement):
        visit(child)
      if isinstance(statement, I.Store) and statement.mask is None and len(statement.destination.shape) == 2:
        products = tuple(e for e in walk_unique(statement.value) if e.op == "dot")

        def current(load):
          return current_read(load, block, index)

        mirror_sme = (
          environment.codegen_target.isa == "sme"
          and "HAS_SME_FA64" in environment.codegen_target.matrix_features
          and statement.value.op == "dot"
          and sme_narrow_fp32(statement.value, statement.destination, environment.vector_state.sme_bytes,
                             current, disjoint, packed_side="A")
        )
        orient_tiled = (
          products and all(e.data.tiled for e in products) and should_swap(statement, products)
          and not any(e.op == "packed_load" for e in walk_unique(statement.value))
        )
        # Ordinary stores include the pointwise consumer of staged matrix
        # values and the scalar fill for inactive tiles. Give both paths
        # the same physical unit-stride writeback.
        orient_store = (
          not products and statement.implementation == "auto"
          and I.constant(statement.destination.strides[0]) == 1
          and I.constant(statement.destination.strides[1]) not in (None, 1)
        )
        if mirror_sme or orient_tiled or orient_store:
          value = _transpose_matrix(statement.value, catalog, relayout=current, swap_sme_packed=mirror_sme)
          if value is not None and (orient_store or matrix_epilogue_products(value, catalog) is not None):
            destination = permute_view(statement.destination, (1, 0))
            statement = replace(statement, destination=destination, value=value)
      result.append(statement)
    block.statements = result

  visit(ir.body)
  return ir
