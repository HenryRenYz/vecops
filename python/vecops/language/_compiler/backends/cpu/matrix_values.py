# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Place pure matrix products at their common use or fused output."""

from dataclasses import replace

from ... import ir as I
from ...analysis.effects import ValueEffects
from ...analysis.projection import row_window_source
from ...analysis.scoped_geometry import ScopedGeometry
from ...ir.traversal import children, map_expression_arguments, nodes, walk_unique
from ...operations import Trait
from ...passes.manager import PassResult, register_pass
from .matrix_selection import extent_upper_bound, native_matrix_family
from .state import matrix_state_view


def _products(value):
  return (expression for expression in walk_unique(value) if expression.op == "dot")


def _statement_values(statement):
  for name in ("value", "source", "mask", "condition", "indices"):
    value = getattr(statement, name, None)
    if isinstance(value, I.Expr):
      yield name, (value,)
    elif name == "indices" and isinstance(statement, I.IndexedStore):
      yield name, value


def _row_major_value(name, dtype, shape):
  zero = I.literal(0)
  strides = shape[1], I.literal(1)
  region = I.ViewRegion(shape, strides, (zero, zero), shape, (1, 1), (0, 1), (False, False), root_offset=zero)
  return I.View(name, dtype, shape, strides, zero, owned=True, region=region)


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
  consumers, serial, resident, transposed = {}, 0, 0, 0
  catalog = context.environment.operations
  effects = ValueEffects(catalog)
  geometry = None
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

  def epilogue_needs_transpose(statement, products):
    strides = statement.destination.strides
    return (len(products) > 1 and len(strides) == 2 and I.constant(strides[0]) == 1
            and I.constant(strides[1]) not in (None, 1))

  def epilogue_fits_scratch(statement, block, index):
    nonlocal geometry
    if (statement.implementation != "auto" or statement.vector_extent is not None
        or context.environment.codegen_target.isa == "scalar"
        or context.options.get("cpu_matmul_orientation", "output") == "none"):
      return False
    if geometry is None:
      geometry = ScopedGeometry(ir)
    scope = geometry.at(block, index)
    facts = scope.value_facts(geometry.bindings)
    proof = ValueEffects(catalog, facts)
    shape = statement.destination.shape
    if not scope.same_extents(shape, statement.value.type.shape) or not all(scope.total(v, proof) for v in shape):
      return False
    rows, columns = (extent_upper_bound(axis, scope, facts) for axis in shape)
    # Bound the additional per-worker buffer. Larger epilogues keep their
    # current lowering until materialization can be tiled with the producer.
    return (rows is not None and columns is not None
            and 0 < rows * columns * statement.destination.dtype.itemsize <= 32 * 1024)

  def resident_update(statement, block, index):
    nonlocal geometry
    if not isinstance(statement, I.UpdateState) or type(statement.state.type) is not I.TileType:
      return None
    state, product = statement.state, statement.value
    if (state.type.mask or len(state.type.shape) != 2 or product.op != "dot"
        or state.type.dtype != product.type.dtype
        or product.data.tiled or consumers.get(product) != {id(statement)}
        or native_matrix_family(context.environment.codegen_target, product.args[0].type.dtype,
                                product.args[1].type.dtype, product.type.dtype,
                                product.data.implementation) is None):
      return None

    # The native recipe materializes its initializer before issuing a tile
    # store. Its reads of the previous state may therefore use the same
    # coordinates as the seed destination, even when that destination is
    # reused. A matrix input may be read after output stores have started.
    references, pointwise_values = {}, {}

    def reads_state(value):
      if value not in references:
        references[value] = True  # An ownership cycle is unproved.
        owned = effects.owned_expressions(value)
        if owned is not None:
          # Lowered projections may already be loads from an explicit
          # View of the state, with no state_ref left in the value DAG.
          references[value] = (
            value.op == "state_ref" and value.data.name == state.name
            or any(isinstance(node, I.View) and node.storage == state.name
                   for node in nodes(value.data, stop=(I.Expr,)))
            or any(reads_state(argument) for argument in (*value.args, *owned))
          )
      return references[value]

    if any(reads_state(operand) for operand in product.args[:2]):
      return None
    if geometry is None:
      geometry = ScopedGeometry(ir)
    scope = geometry.at(block, index)
    proof_effects = ValueEffects(catalog, scope.value_facts(geometry.bindings))

    def same_shape(shape):
      return scope.same_extents(state.type.shape, shape) and all(scope.total(v, proof_effects) for v in shape)

    def pointwise(value):
      if value not in pointwise_values:
        pointwise_values[value] = (
          not reads_state(value) or value.op == "state_ref"
          or (
            isinstance(value.type, I.TileType) and same_shape(value.type.shape)
            and catalog.has(value, Trait.ELEMENTWISE)
            and not catalog.has(value, Trait.REGISTER_TRANSFORM | Trait.MEMORY_READ | Trait.REDUCTION)
            and value.op != "value_transform"
            and all(pointwise(argument) for argument in value.args)
            and (owned := effects.owned_expressions(value)) is not None
            and not any(reads_state(argument) for argument in owned)
          )
        )
      return pointwise_values[value]

    if (not all(scope.total(v, proof_effects) for v in state.type.shape)
        or not same_shape(product.type.shape) or not all(pointwise(acc) for acc in product.args[2:])):
      return None
    return I.Store(matrix_state_view(state), product)

  def visit(block, enclosing_saved, enclosing_bound):
    nonlocal serial, resident, transposed
    output, saved, bound = [], dict(enclosing_saved), dict(enclosing_bound)
    for index, statement in enumerate(block.statements):
      if isinstance(statement, I.BindTile):
        for product in _products(statement.value):
          bound.setdefault(product, None)
        output.append(statement)
        continue
      memo = {}
      direct = resident_update(statement, block, index)
      epilogue, destination = None, None
      if direct is None:
        products = ()
        if isinstance(statement, I.Store) and statement.mask is None:
          products = matrix_epilogue_products(statement.value, catalog, materialized=saved) or ()
        retained = next((product for product in reversed(products) if consumers.get(product) == {id(statement)}), None)
        if products and epilogue_needs_transpose(statement, products):
          if retained is not None and epilogue_fits_scratch(statement, block, index):
            transposed += 1
            destination = statement.destination
            epilogue = _row_major_value(f"dsl_matrix_epilogue_{transposed}", destination.dtype, destination.shape)
            output.append(I.Allocate(epilogue))
            statement = replace(statement, destination=epilogue)
          else:
            retained = None
      else:
        resident += 1
        statement, retained = direct, direct.value

      def rewrite(value):
        nonlocal serial
        if value in saved:
          return saved[value]
        if value in memo:
          return memo[value]
        result = map_expression_arguments(value, rewrite)
        if value.op == "dot" and value is not retained:
          serial += 1
          view = _row_major_value(f"dsl_matrix_value_{serial}", result.type.dtype, result.type.shape)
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
      if epilogue is not None:
        output.append(I.Store(destination, I.Expr(I.TileType(epilogue.dtype, epilogue.shape), "load", data=epilogue)))
    block.statements = output

  visit(ir.body, {}, {})
  if serial:
    ir.diagnostics.append(f"staged {serial} shared/non-pointwise matrix value(s)")
  if resident:
    ir.diagnostics.append(f"wrote {resident} matrix update(s) directly to carried state")
  if transposed:
    ir.diagnostics.append(f"staged {transposed} matrix epilogue(s) for contiguous transpose writeback")
  return PassResult(ir, changed=bool(serial or resident or transposed))
