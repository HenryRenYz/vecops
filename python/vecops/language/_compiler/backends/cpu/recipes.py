# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Specialize source-parsed library leaves before ordinary kernel/vector passes.

Adapters select a measured legal region, not its arithmetic or instruction
schedule. The recipe's control, state and producer/consumer DAGs then use the
same optimization/legalization pipeline as user-written DSL code.
"""

from dataclasses import replace
from functools import partial

from .... import _dtype as DT
from ... import ir as I
from ...analysis.effects import ValueEffects
from ...analysis.facts import ValueFacts
from ...analysis.physical_reads import physical_reads
from ...analysis.projection import pointwise_matrix_projection, pointwise_scalar_projection
from ...analysis.scoped_geometry import ScopedGeometry
from ...cost import estimate
from ...frontend.capture import CaptureGraph
from ...frontend.helpers import ValueFunction, expand_helper
from ...ir.matmul import packed_contract
from ...ir.traversal import children, nodes, walk_unique
from ...operations import Trait
from ...passes.manager import PassResult, register_pass
from .geometry import GeometryDAG
from .instruction_metadata import simplify_loop_metadata
from .matrix_selection import native_matrix_family, prefer_native_matrix
from .matrix_values import matrix_epilogue_products
from .packed_views import aligned_packed_view
from .packing import packed_operands, packed_validation_key
from .policies import prefer_amx_stream_b, prefer_sme_paired_fringe, recompute_limit, sme_narrow_fp32


@register_pass("cpu-expand-dot-recipes", after="orient-matmul", before="fuse-elementwise")
def expand_dot_recipes(ir, context):
  from ...._library.matmul import (
    blocked_dot_into,
    vector_dot_into,
    vector_gemv_into,
    vector_short_k_into,
    vector_tile_dot,
  )

  environment = context.environment
  captures = CaptureGraph()
  expand_recipe = partial(expand_helper, catalog=environment.operations, captures=captures)
  target = environment.codegen_target
  shape_facts = ValueFacts.from_kernel(ir)
  vector_state = environment.vector_state
  native_bytes = vector_state.sve_bytes or 16 if target.isa in {"sve", "sme"} else (target.vector_bits or 128) // 8
  budget = context.options.get("cpu_state_register_budget", 12)
  serial, rewritten, sme_rewritten, native_rewritten = 0, set(), set(), set()
  fusion = context.options.get("cpu_matmul_fusion", "auto")
  if fusion not in {"auto", "always", "never"}:
    raise ValueError("cpu_matmul_fusion must be auto, always or never")
  pipeline = context.options.get("cpu_matmul_pipeline", "auto")
  if pipeline not in {"auto", "off", "prefetch", "staged"}:
    raise ValueError("cpu_matmul_pipeline must be auto, off, prefetch or staged")
  if pipeline == "auto":
    policy = environment.costs.policy("matmul_pipeline", 0)
    if policy not in (0, 1, 2):
      raise ValueError("target matmul_pipeline policy must be 0, 1 or 2")
    pipeline = ("off", "prefetch", "staged")[int(policy)]
  distance = context.options.get("cpu_matmul_prefetch_distance", 1)
  if type(distance) is not int or not 1 <= distance <= 16:
    raise ValueError("cpu_matmul_prefetch_distance must be in [1,16]")
  unroll = context.options.get("cpu_gemv_k_unroll", 2)
  if type(unroll) is not int or unroll not in (1, 2, 4):
    raise ValueError("cpu_gemv_k_unroll must be 1, 2 or 4")

  def input_policy(product, ordinal, prefix):
    expression = product.args[ordinal]
    cost = estimate(expression, environment.costs, boundaries=ir.materializations).compute_cycles
    if not cost or fusion == "always":
      return expression, []
    condition = (
      I.literal(True)
      if fusion == "never"
      else I.binary("gt", product.type.shape[1 - ordinal], I.literal(int(recompute_limit(cost, environment.costs))))
    )
    if I.constant(condition) is False:
      return expression, []
    shape = expression.type.shape
    view = I.View(
      prefix + "_input_cache", expression.type.dtype, shape, (shape[1], I.literal(1)), I.literal(0), owned=True
    )
    body = I.Block([I.Allocate(view), I.Store(view, expression)])
    if I.constant(condition) is True:
      return I.Expr(expression.type, "load", data=view), body.statements
    flag = prefix + "_cache_enabled"
    enabled = I.Expr(I.ScalarType(DT.bool_), "local", data=flag)
    return I.Expr(expression.type, "cached_value", (expression,), (view, enabled)), [
      I.Assign(flag, condition),
      I.If(enabled, body, I.Block([])),
    ]

  def unconfigured(product):
    data = product.data
    return (data.implementation == "auto" and data.packing == "auto"
            and all(block is None for block in (data.block_m, data.block_n, data.block_k)))

  def raw_fp32(product):
    return product.type.dtype == DT.float32 and len(product.args) == 2 and all(
      operand.op == "load" and not operand.args and operand.type.dtype == DT.float32
      for operand in product.args
    )

  def raw_gemv(product):
    return (unconfigured(product) and raw_fp32(product) and 1 in map(I.constant, product.type.shape)
            and all(I.constant(operand.data.strides[axis]) == 1
                    for operand, axis in zip(product.args, (1, 0))))

  def short_k_axis(product):
    if not unconfigured(product) or not raw_fp32(product):
      return None
    m, n, k = map(I.constant, (*product.type.shape, product.args[0].type.shape[1]))
    if type(k) is int and 0 < k <= 4:
      for axis, short, wide in ((0, n, m), (1, m, n)):
        if type(short) is int and 0 < short <= 4 and (wide is None or wide > 4):
          return axis, k, short
    return None

  def tiny_unconfigured(product):
    # Constant tiny products need no cache traversal. Keep explicit blocking
    # and packing authoritative, and leave empty/large/dynamic domains on
    # their existing wrapper rather than expanding both sides speculatively.
    if (
      not product.data.tiled
      or product.data.packing != "auto"
      or any(v is not None for v in (product.data.block_m, product.data.block_n, product.data.block_k))
    ):
      return False
    m, n, k = map(I.constant, (*product.type.shape, product.args[0].type.shape[1]))
    return (
      all(type(v) is int and v > 0 for v in (m, n, k))
      and m * n <= 256
      and k <= 256
      and k * (m * product.args[0].type.dtype.itemsize + n * product.args[1].type.dtype.itemsize) <= 32768
    )

  def eligible(product, scope, block, index):
    hint = product.data.implementation
    a, b = (value.type.dtype for value in product.args[:2])
    family = native_matrix_family(target, a, b, product.type.dtype, hint)
    if product.type.dtype not in {DT.float32, DT.float64, DT.int32, DT.int64}:
      return False
    if any(value.op == "dot" for arg in product.args for value in walk_unique(arg)):
      return False
    if raw_gemv(product) or short_k_axis(product) is not None:
      return "streaming"
    if family is not None:
      packed = any(
        value.op == "packed_load" and value.data.format in {family, "auto"}
        and current_physical_read(value, block, index)
        for value in product.args[:2]
      )
      if hint != "auto" or prefer_native_matrix(
        product, family, scope, scope.value_facts(shape_facts.bindings), packed, vector_state=environment.vector_state
      ):
        return family
      if not product.data.tiled:
        return "streaming"
    if product.data.tiled:
      return "streaming" if tiny_unconfigured(product) else "blocked"
    if pipeline != "off":
      return "streaming"
    m, n = map(I.constant, product.type.shape)
    widest = max(
      value.type.dtype.itemsize for value in walk_unique(product) if isinstance(value.type, I.TileType)
    )
    lanes = max(1, native_bytes // widest)
    return (
      "tile"
      if type(m) is int and 0 < m <= 4 and type(n) is int and 0 < n <= lanes and m * n.bit_count() <= budget
      else "streaming"
    )

  def replace_product(value, product, result, memo):
    if value is product:
      return result
    if id(value) not in memo:
      args = tuple(replace_product(arg, product, result, memo) for arg in value.args)
      memo[id(value)] = replace(value, args=args) if any(a is not b for a, b in zip(args, value.args)) else value
    return memo[id(value)]

  def packed_checks(product, destination):
    # The native recipe replaces packed_load with separate hardware reads.
    # Preserve the same contract used by the generic decoder at that boundary.
    output, seen = [], set()
    packed_geometry = GeometryDAG()
    for packed in packed_operands(*product.args):
      _, contract = packed_contract(packed)
      key = packed_validation_key(contract.condition, packed_geometry)
      if key in seen:
        continue
      seen.add(key)
      output.append(contract)
      if not packed.view.owned and not disjoint_read(packed.view, destination):
        output.append(I.Assert(
          I.Expr(I.ScalarType(DT.bool_), "view_disjoint", data=(packed.view, destination)),
          "packed input and matrix output may not overlap",
        ))
    return output

  # A register result is scoped to its sink. Do not replace a product consumed
  # by another sink or a nonlocal/state/conditional consumer with that local.
  consumers = {}
  for statement in nodes(ir.body):
    if isinstance(statement, I.BindTile):
      continue
    for name in ("value", "source", "condition", "mask"):
      value = getattr(statement, name, None)
      if isinstance(value, I.Expr):
        for product in walk_unique(value):
          if product.op == "dot":
            consumers.setdefault(id(product), set()).add(id(statement))

  current_read, disjoint_read = physical_reads(ir, environment.operations)
  geometry = ScopedGeometry.for_kernel(ir, context)
  def current_physical_read(operand, block, index):
    return current_read(operand, block, index, raw_amx=target.architecture == "x86")

  def native_epilogue(statement, product, reference, row, column, extent, current, family, scope):
    parameters = (reference, row, column)
    catalog = environment.operations
    exact_extent = None
    same_extent = I.same_extent
    if scope is not None:
      effects = ValueEffects(catalog, scope.value_facts(geometry.bindings))
      exact_extent = lambda value: scope.exact_extent(value, effects)
      same_extent = scope.same

    def project(operands=None):
      return pointwise_matrix_projection(
        statement.value, product, reference, row, column, extent, catalog,
        operands=operands, exact_extent=exact_extent, same_extent=same_extent,
      )

    result = project()
    if family not in {"sme", "amx"} or reference.type.dtype != DT.float32:
      return ValueFunction(parameters, result)

    # Reading prior output lanes at writeback requires the exact current
    # destination view. External row reads have their own proof below.
    destination = statement.destination
    if not scope.same_extents(destination.shape, product.type.shape):
      return ValueFunction(parameters, result)
    prior = I.Expr(reference.type, "region_argument", data="destination_value")
    producer_reads = {id(load) for load in I.loads_unique(product)}
    operands = {
      id(load): prior
      for load in I.loads_unique(statement.value)
      if load.op == "load" and not load.args and id(load) not in producer_reads
      and load.type.dtype == reference.type.dtype and not load.type.mask
      and load.data.storage == destination.storage and load.data.dtype == destination.dtype
      and scope.same_extents(load.data.shape, destination.shape)
      and scope.same_extents(load.data.strides, destination.strides)
      and scope.same(load.data.offset, destination.offset)
      and current(load)
    }
    reads_destination = bool(operands)
    formals = (*parameters, prior) if reads_destination else parameters
    row_destination = None
    if reads_destination:
      row_destination = ValueFunction(formals, project(operands))
      ir.diagnostics.append(f"{family.upper()} matrix writeback reads its current destination lanes")
    if family == "amx":
      return ValueFunction(parameters, result, row_destination=row_destination, reads_destination=reads_destination)

    loads = []
    # SME external operands enter the streaming owner as explicit values.
    # The buffered row path retains the original identities of those reads.
    for load in I.loads_unique(statement.value):
      if (id(load) in operands or id(load) in producer_reads or load.op != "load" or load.args
          or load.type.dtype != reference.type.dtype or load.type.mask or not current(load)):
        continue
      view = load.data
      shape = view.shape
      if (view.region is None or view.storage == destination.storage or len(shape) not in {1, 2}
          or not scope.same_extents(shape, destination.shape[-len(shape):])
          or I.constant(view.strides[-1]) != 1 or view.dtype not in {DT.bfloat16, DT.float16, DT.float32}):
        continue
      parameter = I.Expr(reference.type, "region_argument", data=f"row_operand_{len(loads)}")
      formals = (*formals, parameter)
      operands[id(load)] = parameter
      loads.append((view, load.type.dtype))
    if not operands:
      return ValueFunction(parameters, result)
    streaming = row_destination
    if loads:
      streaming = ValueFunction(formals, project(operands))
    return ValueFunction(parameters, result, streaming=streaming, row_destination=row_destination,
                         streaming_rows=tuple(loads), reads_destination=reads_destination)

  def conversion_source(value, side, current):
    source = value.args[0] if value.op == "cast" else value
    if source.op != "load" or source.args or not current(value):
      return None
    view = source.data
    # One exact conversion at the load boundary. Preserve an intervening
    # user cast, mask or producer expression via the existing staged path.
    if source is not value and source.type.dtype != view.dtype:
      return None
    types = {view.dtype, value.type.dtype}
    if types not in ({DT.float32, DT.bfloat16}, {DT.float32, DT.float16}):
      return None
    if I.constant(view.strides[1 if side == "a" else 0]) != 1:
      return None
    return view

  def check_output_layout(output, destination, scope):
    if not scope.writable_layout(destination, geometry.bindings, environment.operations):
      condition = I.Expr(I.ScalarType(DT.bool_), "view_nonoverlap", data=destination)
      output.append(I.Assert(condition, "matrix output layout overlaps"))

  def visit(block, *, top=False):
    nonlocal serial
    output = []
    for statement_index, statement in enumerate(block.statements):
      for child in children(statement):
        visit(child)
      if isinstance(statement, I.Store) and statement.mask is None:
        products = {id(value): value for value in walk_unique(statement.value) if value.op == "dot"}
        if len(products) == 1:
          product = next(iter(products.values()))
          epilogue = matrix_epilogue_products(statement.value, environment.operations) is not None
          scope = geometry.at(block, statement_index)
          family = eligible(product, scope, block, statement_index)
          raw_sme = (
            top
            and family == "sme"
            and not product.data.tiled
            and not raw_gemv(product)
            and short_k_axis(product) is None
            and product.type.dtype in {DT.float32, DT.float64}
            and len(product.args) == 2
            and statement.value is product
            and I.constant(statement.destination.strides[-1]) == 1
            and statement.destination.dtype == product.type.dtype
            and all(
              operand.op == "load"
              and not operand.args
              and operand.data.dtype == operand.type.dtype == product.type.dtype
              and operand.data.region is not None
              for operand in product.args
            )
            # Passing views to a raw instruction recipe must not turn an old
            # captured read into a fresh read after any possible earlier write.
            # More general captures use the existing identity-bearing path.
            and all(isinstance(item, (I.BindTile, I.Assert, I.Assign)) for item in output)
          )
          if raw_sme and consumers[id(product)] == {id(statement)}:
            from ...._library.sme_matmul import direct_dot

            paired_fringe = prefer_sme_paired_fringe(product, environment)
            if paired_fringe:
              ir.diagnostics.append("paired SME tiles along the complete spatial axis")
            serial += 1
            check_output_layout(output, statement.destination, scope)
            _, body = expand_recipe(
              direct_dot,
              (*[operand.data for operand in product.args], statement.destination),
              keyword_arguments={"paired_fringe": paired_fringe},
              prefix=f"dsl_recipe_sme_dot_{serial}",
            )
            output.extend(body)
            rewritten.add(id(product))
            sme_rewritten.add(id(product))
            continue
          if family and epilogue:
            serial += 1
            # Expanding a whole-matrix store into row stores must preserve
            # inline epilogue reads as captures at the original store point.
            # An unbound broadcast Prior that aliases C's first row otherwise
            # observes that row's updated value in every subsequent row.
            product_loads = {id(load) for load in I.loads_unique(product)}
            output.extend(I.BindTile(load) for load in I.loads_unique(statement.value)
                          if id(load) not in product_loads)
            check_output_layout(output, statement.destination, scope)
            output.extend(packed_checks(product, statement.destination))
            short_k = short_k_axis(product)
            if short_k is not None:
              scope = geometry.at(block, statement_index)
              shape = product.type.shape
              if (scope.same_extents(shape, statement.destination.shape)
                  and scope.same_extents(shape, statement.value.type.shape)):
                axis, k_extent, short_extent = short_k
                row, column, extent = (
                  I.Expr(I.ScalarType(DT.int64), "region_argument", data=name) for name in ("row", "column", "prefix")
                )
                reference = I.Expr(I.TileType(DT.float32, (extent,)), "region_argument", data="result")
                finish = None if statement.value is product else ValueFunction(
                  (reference, row, column), pointwise_matrix_projection(
                    statement.value, product, reference, row, column, extent, environment.operations, axis=axis,
                  ),
                )
                _, body = expand_recipe(
                  vector_short_k_into, (product.args, statement.destination),
                  keyword_arguments={"axis": axis, "k_extent": k_extent, "short_extent": short_extent,
                                     "epilogue": finish},
                  prefix=f"dsl_recipe_short_k_{serial}",
                )
                output.extend(body)
                rewritten.add(id(product))
                ir.diagnostics.append("raw FP32 matrix uses unrolled short-K vector writeback")
                continue
            if raw_gemv(product):
              scope = geometry.at(block, statement_index)
              shape = product.type.shape
              reference = I.Expr(I.ScalarType(DT.float32), "region_argument", data="result")
              row, column = (
                I.Expr(I.ScalarType(DT.int64), "region_argument", data=name) for name in ("row", "column")
              )
              projected = pointwise_scalar_projection(statement.value, product, reference, (row, column))
              if (projected is not None and scope.same_extents(shape, statement.destination.shape)
                  and scope.same_extents(shape, statement.value.type.shape)):
                finish = None if statement.value is product else ValueFunction((reference, row, column), projected)
                _, body = expand_recipe(
                  vector_gemv_into,
                  (product.args, statement.destination),
                  keyword_arguments={"vary_rows": I.constant(shape[1]) == 1, "epilogue": finish, "unroll": unroll},
                  prefix=f"dsl_recipe_gemv_{serial}",
                )
                output.extend(body)
                rewritten.add(id(product))
                ir.diagnostics.append("raw FP32 matrix uses a scalar GEMV writeback")
                continue
            kwargs = {"acc": product.args[2] if len(product.args) > 2 else None, "acc_dtype": product.type.dtype}
            kwargs["unroll"] = unroll
            arguments = (product.args[:2],)
            if family in {"streaming", "blocked", "amx", "sme"}:
              native = family in {"amx", "sme"}
              if not native:
                kwargs.update(pipeline=pipeline, distance=distance)
              inputs = []
              for ordinal in range(2):
                operand, preamble = ((product.args[ordinal], []) if native else
                                    input_policy(product, ordinal, f"dsl_recipe_dot_{serial}_{ordinal}"))
                output.extend(preamble)
                inputs.append(operand)
              arguments = (tuple(inputs),)
              primary = next(
                (
                  load
                  for load in I.loads_unique(product.args[1])
                  if len(load.type.shape) == 2
                  and all(I.same_expr(a, b) for a, b in zip(load.type.shape, product.args[1].type.shape))
                ),
                None,
              )
              prefer_k = (
                I.literal(True)
                if product.args[1].op == "packed_load" and product.args[1].data.format == "dense"
                else I.literal(False)
                if primary is None
                else I.binary("eq", primary.data.strides[0], I.literal(1))
              )
              if not native:
                kwargs["prefer_k"] = prefer_k
              extent = I.Expr(I.ScalarType(DT.int64), "region_argument", data="prefix")
              reference = I.Expr(
                I.TileType(product.type.dtype, (extent,)) if native else
                I.VectorType(product.type.dtype, (extent,), tag=I.VectorTag(basis_dtype=product.type.dtype)),
                "region_argument",
                data="result",
              )
              row, column = (I.Expr(I.ScalarType(DT.int64), "region_argument", data=name) for name in ("row", "column"))
              kwargs["epilogue"] = None if statement.value is product else native_epilogue(
                statement, product, reference, row, column, extent,
                lambda load: current_physical_read(load, block, statement_index), family,
                geometry.at(block, statement_index) if native else None,
              )
              arguments += (statement.destination,)
              if family == "blocked":
                kwargs.update(
                  BM=product.data.block_m,
                  BN=product.data.block_n,
                  BK=product.data.block_k,
                  packing=product.data.packing,
                  packed_pair=all(operand.op == "packed_load" for operand in product.args[:2]),
                )
            recipe = vector_tile_dot if family == "tile" else blocked_dot_into if family == "blocked" else vector_dot_into
            native_bindings = []
            static_dimensions = all(
              type(I.constant(v)) is int for v in (*product.type.shape, product.args[0].type.shape[1])
            )
            if family in {"amx", "sme"}:
              from ...._library.amx_matmul import dot_into as amx_dot
              from ...._library.sme_matmul import dot_into as sme_dot

              recipe = amx_dot if family == "amx" else sme_dot
              kwargs.pop("unroll")
              # Capture the original initializer's broadcast domain before
              # source expansion turns it into a full matrix projection.
              if family == "sme" and len(product.args) > 2:
                shape = getattr(product.args[2].type, "shape", ())
                kwargs["broadcast_acc"] = len(shape) < 2 or I.constant(shape[0]) == 1
              # Broadcast-domain validation can throw. Evaluate such shape
              # metadata before entering an architectural state owner; its
              # bounded logical domain remains identical for projection.
              dimensions = (product.args[0].type.shape[0], product.args[1].type.shape[1], product.args[0].type.shape[1])
              scope = geometry.at(block, statement_index)
              effects = ValueEffects(environment.operations, scope.value_facts(geometry.bindings))
              exact = tuple(scope.exact_extent(dim, effects) if I.constant(dim) is None else dim for dim in dimensions)
              needs_binding = any(not environment.operations.has(v, Trait.HARDWARE_SCALAR)
                                  and v.op not in {"floordiv", "mod"} for dim in exact for v in walk_unique(dim))
              if needs_binding or any(left is not right for left, right in zip(dimensions, exact)):
                bound = []
                for index, dim in enumerate(exact):
                  if not needs_binding or I.constant(dim) is not None:
                    bound.append(dim)
                    continue
                  name = f"dsl_recipe_dot_{serial}_dimension_{index}"
                  native_bindings.append(I.Assign(name, dim))
                  bound.append(I.Expr(I.ScalarType(DT.int64), "local", data=name))
                m, n, k = bound
                # Rebinding dimensions must retain a historical read's exact
                # DAG edge. Cloning its load would invent a new lexical read,
                # so later layout folding could bypass the old snapshot.
                inputs = tuple(
                  replace(v, type=replace(v.type, shape=shape))
                  if current_physical_read(v, block, statement_index)
                  else I.Expr(replace(v.type, shape=shape), "identity", (v,))
                  for v, shape in zip(arguments[0], ((m, k), (k, n)))
                )
                arguments = (inputs, replace(arguments[1], shape=(m, n)))
              static_dimensions = all(type(I.constant(dim)) is int for dim in exact)
              if product.data.tiled:
                from ...._library.amx_matmul import prepare_b as amx_prepare_b
                from ...._library.matrix_recipe import blocked_matrix
                from ...._library.sme_matmul import prepare_a as sme_prepare_a
                from ...._library.sme_matmul import prepare_b as sme_prepare_b

                arguments += (captures.capture(recipe.function, inline=recipe.inline),)
                recipe = blocked_matrix
                kwargs.update(BM=product.data.block_m, BN=product.data.block_n, BK=product.data.block_k,
                              packing=product.data.packing,
                              prepare_a=(captures.capture(sme_prepare_a.function) if family == "sme" and
                                         product.type.dtype != DT.int64 and product.type.dtype.itemsize >
                                         product.args[0].type.dtype.itemsize else None),
                              prepare_b=(captures.capture((amx_prepare_b if family == "amx" else sme_prepare_b).function)
                                         if product.type.dtype != DT.int64 and
                                         (family == "amx" or product.type.dtype.itemsize >
                                          product.args[0].type.dtype.itemsize) else None),
                              pack_raw_inputs=family == "sme" and product.data.packing == "auto",
                              quantum=(64 // product.args[0].type.dtype.itemsize if family == "amx" else
                                       product.type.dtype.itemsize // product.args[0].type.dtype.itemsize),
                              span=I.literal(32) if family == "amx" else I.binary("mul", I.literal(2),
                                    I.Expr(I.ScalarType(DT.int64), "streaming_lanes", data=product.type.dtype)))
              a, b = product.args[:2]
              current = lambda v, block=block, index=statement_index: current_physical_read(v, block, index)
              raw = lambda v, current=current: current(v) and v.op == "load" and not v.args and v.data.dtype == v.type.dtype and v.data.region is not None
              if family == "amx" and prefer_amx_stream_b(product, environment) and current(b):
                kwargs["stream_b"] = True
                ir.diagnostics.append("streaming AMX load for resident B panels")
              elif family == "sme" and prefer_sme_paired_fringe(product, environment):
                kwargs["paired_fringe"] = True
                ir.diagnostics.append("paired SME tiles along the complete spatial axis")
              if family == "amx":
                if raw(a):
                  kwargs["raw_a"] = a.data
                # A cast chain preserves source coordinates and capture
                # identity. Pass only its layout as a packing proof; the
                # recipe still evaluates every conversion on the original
                # producer, rather than loading raw_b as native storage.
                source_b = b
                while source_b.op == "cast":
                  source_b = source_b.args[0]
                # Direct dots share their matrix consumer across packing
                # layouts. Dynamic cache traversal keeps the materialized
                # fallback: extra runtime layouts grew GCC's frame and
                # regressed small BiasRelu kernels by 10-19%, also at a
                # 1.8 GHz cap. Exact full-panel metadata avoids that cost.
                # Every fast branch still retains the original producer,
                # conversion boundaries and captured-read identity.
                static_full_b = (type(I.constant(b.type.shape[0])) is int
                                 and type(I.constant(b.type.shape[1])) is int
                                 and I.constant(b.type.shape[0]) % (64 // a.type.dtype.itemsize) == 0
                                 and I.constant(b.type.shape[1]) % 16 == 0)
                # A raw automatic BF16 resident leaf can use B's layout
                # proof just like dot. Keep converted/transformed inputs,
                # initializers, fused epilogues and explicit cache policies
                # on the established path: broad exposure previously grew
                # GCC's dynamic BiasRelu frame and regressed those kernels.
                raw_resident_b = (
                  product.data.tiled and product.data.implementation == "auto"
                  and product.data.packing == "auto"
                  and all(v is None for v in (product.data.block_m, product.data.block_n, product.data.block_k))
                  and raw(a) and raw(b) and len(product.args) == 2
                  and a.type.dtype == b.type.dtype == DT.bfloat16 and product.type.dtype == DT.float32
                  and statement.value is product
                )
                if current(b) and (not product.data.tiled or static_full_b or raw_resident_b) and source_b.op == "load" and not source_b.args and source_b.data.region is not None:
                  kwargs["raw_b"] = source_b.data
                if current(b) and product.data.tiled and source_b.op == "load" and not source_b.args and source_b.data.region is not None:
                  # Layout evidence for the cache packer only. Keep the
                  # resident leaf's deliberately narrower raw-B contract.
                  kwargs["cache_raw_b"] = source_b.data
                  kwargs["whole_b_panel"] = (raw(a) and raw(b) and a.type.dtype == DT.bfloat16 and
                                             b.type.dtype == DT.bfloat16 and product.type.dtype == DT.float32)
              elif family == "sme":
                if raw(a):
                  kwargs["raw_a"] = a.data
                if raw(b):
                  kwargs["raw_b"] = b.data
                if (
                  product.data.tiled and product.data.packing == "auto"
                  and all(v is None for v in (product.data.block_m, product.data.block_n, product.data.block_k))
                  and len(product.args) == 2 and "raw_a" in kwargs and "raw_b" in kwargs
                  and a.type.dtype == b.type.dtype == statement.destination.dtype == product.type.dtype == DT.float32
                  and I.constant(a.data.strides[1]) == I.constant(b.data.strides[0])
                  == I.constant(statement.destination.strides[1]) == 1
                ):
                  from ...._library.sme_matmul import bounded_raw_fp32

                  scope = geometry.at(block, statement_index)
                  m, n, k = (I.constant(scope.normalized(extent))
                             for extent in (*product.type.shape, a.type.shape[1]))
                  resident_a = type(m) is int and 0 < m <= 128 and (n is None or n > m)
                  resident_b = type(n) is int and 0 < n <= 128 and (m is None or m >= n)
                  finish = kwargs["epilogue"]
                  if (resident_a or resident_b) and type(k) is int and 64 <= k <= 512 and (
                    finish is None
                    or all(node not in finish.parameters[1:] for node in walk_unique(finish.result))
                  ):
                    kwargs["bounded_raw"] = captures.capture(bounded_raw_fp32.function)
                    kwargs["resident_a"] = resident_a and not resident_b
                    ir.diagnostics.append("SME matrix has a bounded full-K cache candidate")
              # Native aligned windows borrow physical panels with the
              # original K pitch. Nonaligned/converted windows keep their
              # logical decoder; never reinterpret them using child K.
              prepared = {
                side: aligned_packed_view(operand, family, product.type.dtype, vector_state.sme_bytes,
                                          facts=effects.facts, scope=scope, bound_shape=bound_operand.type.shape)
                if current(operand) else None
                for side, operand, bound_operand in zip(("a", "b"), (a, b), arguments[0], strict=True)
              }
              direct_windows = any(v is not None for v in prepared.values()) and (
                not product.data.tiled or product.data.packing == "auto" and
                all(prepared[side] is not None or operand.op == "packed_load" and
                    operand.data.format in {family, "auto"} for side, operand in (("a", a), ("b", b))) and
                all(v is None for v in (product.data.block_m, product.data.block_n, product.data.block_k)))
              if direct_windows:
                if product.data.tiled:
                  recipe = amx_dot if family == "amx" else sme_dot
                  arguments = arguments[:2]
                  for name in ("BM", "BN", "BK", "packing", "prepare_a", "prepare_b", "pack_raw_inputs",
                               "quantum", "span", "cache_raw_b", "whole_b_panel"):
                    kwargs.pop(name, None)
                kwargs.update({f"prepared_{side}": view for side, view in prepared.items() if view is not None})
                ir.diagnostics.append("borrowed aligned native packed subview with original panel pitch")
              for side, operand in (("a", a), ("b", b)):
                if (
                  current(operand)
                  and operand.op == "packed_load"
                  and operand.data.format in {family, "auto"}
                  and (family == "sme" and product.type.dtype != DT.int64 or family == "amx")
                ):
                  view = operand.data.view
                  count = I.Expr(I.ScalarType(DT.int64), "checked_shape", view.shape)
                  name = f"dsl_recipe_dot_{serial}_packed_{side}_capacity"
                  native_bindings.append(I.Assign(name, count))
                  capacity = I.Expr(I.ScalarType(DT.int64), "local", data=name)
                  kwargs[f"packed_{side}"] = replace(view, shape=(capacity,), strides=(I.literal(1),), region=None)
              if family == "sme" and recipe is sme_dot and product.type.dtype == DT.float32:
                from ...._library.sme_matmul import prepare_converted

                if (
                  statement.value is product and "packed_b" in kwargs
                  and sme_narrow_fp32(product, statement.destination, vector_state.sme_bytes, current, disjoint_read,
                                     packed_side="B")
                ):
                  kwargs["register_fp32_narrow"] = True
                  ir.diagnostics.append("SME narrow FP32 dot transposes A within its compute owner")

                for side, operand, other_extent in (("a", a, b.type.shape[1]), ("b", b, a.type.shape[0])):
                  source = conversion_source(operand, side, current)
                  if source is None:
                    continue
                  extent = I.constant(other_extent)
                  # With a resident peer and few opposite spatial tiles,
                  # transpose the original narrow storage and widen its
                  # contiguous words at MOPA. Wide reuse keeps FP32 panels.
                  defer_widening = (
                    operand.type.dtype == DT.float32 and f"packed_{'b' if side == 'a' else 'a'}" in kwargs
                    and type(extent) is int and 0 < extent <= (vector_state.sme_bytes or 0)
                  )
                  panel, preparation = expand_recipe(
                    prepare_converted, (source,),
                    keyword_arguments={"side": side.upper(), "dtype": operand.type.dtype,
                                       "acc_dtype": product.type.dtype, "other_extent": other_extent,
                                       "defer_widening": defer_widening},
                    prefix=f"dsl_recipe_convert_pack_{serial}_{side}",
                  )
                  native_bindings.extend(preparation)
                  kwargs[f"prepared_{side}"] = panel
                  route = "deferred native panel widening" if defer_widening else "fused native panel conversion"
                  ir.diagnostics.append(f"{route} for matrix operand {side.upper()}")
            # The late metadata pass already specializes these guarded native
            # recipes to the captured streaming length. Give the helper the
            # same fact so it can choose literal branches before emitting IR.
            svl = vector_state.sme_bytes if family == "sme" and static_dimensions else None
            result, body = expand_recipe(
              recipe,
              arguments,
              keyword_arguments=kwargs,
              prefix=f"dsl_recipe_dot_{serial}",
              streaming_bytes=svl,
            )
            if family != "blocked" and static_dimensions:
              # Specialize architectural addresses while the recipe's
              # logical and physical tile domains are still explicit.
              body = simplify_loop_metadata(I.Block(native_bindings + body), streaming_bytes=svl).statements
              native_bindings = []
            if family in {"amx", "sme"}:
              body = native_bindings + body
              ir.diagnostics.append(f"staged {family.upper()} matrix instruction recipe from DSL library")
              native_rewritten.add(id(product))
            output.extend(body)
            rewritten.add(id(product))
            if family in {"streaming", "blocked", "amx", "sme"}:
              continue
            statement = replace(statement, value=replace_product(statement.value, product, result, {}))
      output.append(statement)
    block.statements = output

  visit(ir.body, top=True)

  # Keep original lazy-load provenance, but discard unused opaque products.
  def provenance(block):
    output = []
    for statement in block.statements:
      for child in children(statement):
        provenance(child)
      if isinstance(statement, I.BindTile) and any(id(value) in rewritten for value in walk_unique(statement.value)):
        output.extend(I.BindTile(load) for load in I.loads_unique(statement.value))
      else:
        output.append(statement)
    block.statements = output

  provenance(ir.body)
  if rewritten:
    # The pipeline's post-recipe cleanup normalizes newly staged windows.
    # Adapters do not invoke hidden optimization passes.
    vector_count = len(rewritten - sme_rewritten - native_rewritten)
    if vector_count:
      ir.diagnostics.append(f"staged {vector_count} vector dot leaf/leaves from DSL library")
    if sme_rewritten:
      ir.diagnostics.append(f"staged {len(sme_rewritten)} direct SME dot leaf/leaves from DSL library")
  return PassResult(ir, changed=bool(rewritten))
