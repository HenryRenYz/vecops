# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Place pure matrix products at their common use or fused output."""

from dataclasses import replace

from ... import ir as I
from ...analysis.effects import ValueEffects
from ...analysis.projection import row_window_source
from ...ir.traversal import children, map_expression_arguments, nodes, walk_unique
from ...operations import Trait
from ...passes.manager import PassResult, register_pass


def _products(value):
  return (expression for expression in walk_unique(value) if expression.op == "dot")


def _statement_values(statement):
  for name in ("value", "source", "mask", "condition", "indices"):
    value = getattr(statement, name, None)
    if isinstance(value, I.Expr):
      yield name, (value,)
    elif name == "indices" and isinstance(statement, I.IndexedStore):
      yield name, value


def matrix_epilogue_products(value, catalog, *, materialized=()):
  """Caller's pointwise path, stopping at captured loads and product results."""
  products, seen = [], set()
  pending = [value]
  while pending:
    value = pending.pop()
    if value in materialized or value in seen:
      continue
    seen.add(value)
    if value.op == "dot":
      products.append(value)
    elif isinstance(value.type, I.ScalarType):
      if any(_products(value)):
        return None
    elif not isinstance(value.type, I.TileType) or not 1 <= len(value.type.shape) <= 2:
      return None
    elif row_window_source(value):
      if any(_products(value)):
        return None
    elif catalog.has(value, Trait.ELEMENTWISE):
      pending.extend(reversed(value.args))
    else:
      return None
  return products


@register_pass("cpu-stage-matrix-values", after="expression-cse", before="orient-matmul")
def stage_matrix_values(ir, context):
  consumers, serial = {}, 0
  catalog = context.environment.operations
  effects = ValueEffects(catalog)
  for statement in nodes(ir.body):
    if not isinstance(statement, I.BindTile):
      for _, values in _statement_values(statement):
        for value in values:
          for product in _products(value):
            consumers.setdefault(product, set()).add(id(statement))

  def first_products(statement):
    # Examine only the first executable statement of each path. A store or
    # a scalar update before the shared use could change the operands or
    # make the relative order of errors observable.
    if isinstance(statement, I.Store) and statement.mask is None:
      return set(matrix_epilogue_products(statement.value, catalog) or ())
    if isinstance(statement, I.If) and effects.speculatable(statement.condition):
      # Tile bindings record lexical captures. They neither execute their
      # producer nor write bytes visible to a dominating matrix value.
      left, right = (
        next((item for item in block.statements if not isinstance(item, I.BindTile)), None)
        for block in (statement.body, statement.otherwise)
      )
      return first_products(left) & first_products(right)
    return set()

  def fused_product(statement, saved):
    if not isinstance(statement, I.Store) or statement.mask is not None:
      return None
    products = matrix_epilogue_products(statement.value, catalog, materialized=saved)
    if products:
      return next((product for product in reversed(products) if consumers.get(product) == {id(statement)}), None)
    return None

  def visit(block, enclosing_saved, enclosing_bound):
    nonlocal serial
    output, saved, bound = [], dict(enclosing_saved), dict(enclosing_bound)
    for statement in block.statements:
      if isinstance(statement, I.BindTile):
        for product in _products(statement.value):
          bound.setdefault(product, None)
        output.append(statement)
        continue
      memo = {}
      retained = fused_product(statement, saved)

      def rewrite(value):
        nonlocal serial
        if value in saved:
          return saved[value]
        if value in memo:
          return memo[value]
        result = map_expression_arguments(value, rewrite)
        if value.op == "dot" and value is not retained:
          serial += 1
          zero = I.literal(0)
          shape = result.type.shape
          strides = shape[1], I.literal(1)
          region = I.ViewRegion(shape, strides, (zero, zero), shape, (1, 1), (0, 1), (False, False), root_offset=zero)
          view = I.View(f"dsl_matrix_value_{serial}", result.type.dtype, shape, strides, zero, owned=True, region=region)
          output.extend((I.Allocate(view), I.Store(view, result)))
          saved[value] = result = I.Expr(result.type, "load", data=view)
        memo[value] = result
        return result

      if isinstance(statement, I.If):
        common = first_products(statement)
        # Require a dominating value binding. Branch-local values may have
        # required assertions and frozen coordinates that are unavailable here.
        for product in bound:
          if product in common:
            rewrite(product)
      updates = {}
      for name, values in _statement_values(statement):
        rewritten = tuple(rewrite(value) for value in values)
        updates[name] = rewritten if isinstance(getattr(statement, name), tuple) else rewritten[0]
      for child in children(statement):
        visit(child, saved, bound)
      output.append(replace(statement, **updates) if updates else statement)
    block.statements = output

  visit(ir.body, {}, {})
  if serial:
    ir.diagnostics.append(f"staged {serial} shared/non-pointwise matrix value(s)")
  return PassResult(ir, changed=bool(serial))
