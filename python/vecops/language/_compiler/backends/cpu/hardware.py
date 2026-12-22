# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Checked preflight for structured no-throw hardware instruction regions.

All potentially throwing metadata checks precede ownership. A relational
proof discharges common obligations. When its sufficient condition fails,
exact checks visit the original metadata domain without issuing instructions.
"""

from dataclasses import dataclass, replace
from types import MappingProxyType

from .... import _dtype as DT
from ... import ir as I
from ...analysis.affine import affine_contains, branch_bounds, expand_definitions, metadata_queries, positive_extent
from ...analysis.constraints import IterationConstraints, local_references
from ...analysis.effects import ARCH_MEMORY_WRITES, ValueEffects
from ...analysis.facts import IntegerFacts, ValueFacts, abi_metadata_constants, induction_facts
from ...analysis.loops import trivial_true
from ...analysis.scalar_proofs import ScalarInputs
from ...analysis.scoped_geometry import ScopedGeometry, prove_writable_layout
from ...analysis.view_footprints import clipped_extent_upper, index_in_axis
from ...ir.traversal import children, nodes
from ...operations import current
from ...passes.manager import register_pass
from .geometry import GeometryDAG


@dataclass(frozen=True)
class HardwareDeferral:
  consumer: I.HardwareRegion
  producer_storage: frozenset[str]
  intervening_storage: frozenset[str]


@dataclass(frozen=True)
class HardwarePreflight:
  checks: tuple
  layouts: tuple
  writes: tuple
  bindings: tuple
  fallback: I.Block | None = None
  continuations: tuple = ()
  instruction_views: tuple = ()
  initializes_tiles: bool = False
  deferral: HardwareDeferral | None = None


@dataclass(frozen=True)
class ExactHardwareCheck(I.Node):
  index: int
  condition: I.Expr


@dataclass(frozen=True)
class ExactHardwareLayout(I.Node):
  index: int
  once: bool


@dataclass(frozen=True)
class PreflightScope:
  domain: IterationConstraints
  active: I.Expr
  exact_activity: bool
  block: I.Block
  definitions: dict


_SME_DATA_MOVES = frozenset({
  "sme.load_hor", "sme.load_ver", "sme.store_hor", "sme.store_ver",
  "sme.load_bits", "sme.store_bits", "sme.read_hor", "sme.read_ver",
  "sme.write_hor", "sme.write_ver", "sme.zero_za", "sme.mask",
})


def _storage_references(values):
  return frozenset(
    value.storage if isinstance(value, I.View) else value.name
    for value in nodes(values) if isinstance(value, (I.View, I.TileState))
  )


def _defer_sme_producer(producer, intervening, consumer, plans, catalog):
  """Keep a preflight at its original site and move only private instructions.

  The intervening statements may trap, so the producer must write only
  private scratch. Disjoint logical roots alone do not certify scratch-slot
  reuse: the emitter also checks the final physical slots before deferring.
  """
  first, second = plans[id(producer)], plans[id(consumer)]
  if (not first.writes or any(not view.owned for view in first.writes)
      or first.continuations or second.checks or second.layouts):
    return None
  # Numeric conversions or matrix arithmetic could change floating-point
  # status even if the bytes they write are private.
  if any(isinstance(node, I.ArchitectureCall) and node.operation not in _SME_DATA_MOVES
         for node in nodes(producer.body)):
    return None
  written = frozenset(view.storage for view in first.writes)
  if (not written & _storage_references(consumer)
      or any(view.storage in written for view in second.writes)):
    return None
  for statement in intervening:
    if type(statement) is I.Store:
      if not statement.destination.owned:
        return None
    elif type(statement) not in {I.Assert, I.BindTile}:
      # A definition, workspace rebinding, call or control edge can change
      # the producer's operands or escape the consumer site.
      return None
    if any(isinstance(value, I.Expr) and catalog.get(value).effects not in {"none", "read"}
           for value in nodes(statement)):
      return None
  touched = _storage_references(producer)
  between = _storage_references(intervening)
  if touched.isdisjoint(between):
    return HardwareDeferral(consumer, touched, between)
  return None


def amx_initializes_tiles(block, initialized=frozenset()):
  """Prove that no instruction reads an incoming AMX tile value."""
  initialized = set(initialized)
  for statement in block.statements:
    if isinstance(statement, I.For):
      if amx_initializes_tiles(statement.body, initialized) is None:
        return None
      # Zero iterations are possible. No newly defined tile is live out.
    elif isinstance(statement, I.If):
      taken = amx_initializes_tiles(statement.body, initialized)
      otherwise = amx_initializes_tiles(statement.otherwise, initialized)
      if taken is None or otherwise is None:
        return None
      initialized = taken & otherwise
    elif isinstance(statement, I.ArchitectureCall):
      operation = statement.operation
      if operation in {"amx.zero", "amx.load", "amx.stream_load"}:
        initialized.add(statement.tile)
      elif operation == "amx.tdp":
        if any(tile.index not in initialized for tile in statement.operands):
          return None
      elif operation != "amx.store" or statement.tile not in initialized:
        return None
    elif not isinstance(statement, (I.Assign, I.Assert, I.Prefetch)):
      return None
  return initialized


@metadata_queries(reuse=True)
class _MetadataFolds(ScalarInputs):
  """One hardware plan has one catalog, ABI and streaming configuration."""

  def __init__(self, catalog, abi_constants, streaming_bytes):
    super().__init__(catalog)
    self.constants = dict(abi_constants or {})
    self.streaming_bytes = streaming_bytes
    self.folds = {}


def preflight(region, catalog=None, *, available, abi_constants=None, streaming_bytes=None, facts=None, ambient=None):
  metadata = _MetadataFolds(catalog or current(), abi_constants, streaming_bytes)
  return _preflight(region, metadata, available=available, facts=facts, ambient=ambient)


def _preflight(region, inputs, *, available, facts, ambient):
  catalog = inputs.syntax.catalog
  abi_constants = inputs.constants
  streaming_bytes = inputs.streaming_bytes
  checks, layouts, writes = [], [], []
  established, obligations, layout_checks = set(), set(), set()
  geometry = GeometryDAG()
  resolved = {}
  combined_domains = {}
  facts = facts or ValueFacts()
  effects = ValueEffects(catalog, facts)
  external = frozenset(available)

  def number(value):
    key = inputs.syntax.number(value)
    return key if key < 0 else geometry.number(value)

  def references(value):
    if inputs.syntax.number(value) < 0:
      return frozenset(name for kind, name in inputs.names(value) if kind in {"local", "frozen"})
    return local_references(value)

  def scoped(value, defined=frozenset()):
    if unknown := references(value) - external - defined:
      raise TypeError(f"hardware preflight references unavailable metadata: {', '.join(sorted(unknown))}")
    return value

  def metadata(value):
    # Negative scalar numbers are structural. Other expressions belong
    # exclusively to the local geometry DAG. Availability and access
    # checks still run for every use, including successful fold hits.
    key = number(value)
    if key not in resolved:
      proof = None
      if key < 0 and value.args and len(inputs.folds) < 32768:
        proof = inputs.projection(value, facts)
        if proof in inputs.folds:
          resolved[key] = inputs.folds[proof]
          return resolved[key]
      if value.op == "streaming_lanes" and streaming_bytes is not None:
        result = I.literal(streaming_bytes // value.data.itemsize)
      elif value.op == "raw" and value.data in abi_constants:
        result = I.literal(abi_constants[value.data])
      else:
        args = tuple(metadata(arg) for arg in value.args)
        result = value if all(a is b for a, b in zip(args, value.args)) else replace(value, args=args)
        if value.op == "not" and args[0].op == "literal":
          result = I.literal(not args[0].data)
        elif value.op in {"and", "or"} and args[0].op == "literal":
          left = bool(args[0].data)
          result = I.literal(left) if left == (value.op == "or") else args[1]
        elif value.op in {"and", "or"} and args[1].op == "literal":
          right = bool(args[1].data)
          if right != (value.op == "or"):
            result = args[0]
          elif effects.discardable(args[0]):
            result = I.literal(right)
        elif len(args) == 2 and all(arg.op == "literal" for arg in args) and value.op in {
          "add", "sub", "mul", "min", "max", "ge", "gt", "le", "lt", "eq", "ne", "floordiv", "ceildiv", "mod"
        } and (value.op not in {"floordiv", "ceildiv", "mod"} or args[1].data > 0):
          folded = I.binary(value.op, *args)
          if not value.type.dtype.is_integer or (
            folded.op == "literal" and value.type.dtype.integer_min <= folded.data <= value.type.dtype.integer_max
          ):
            result = folded
        if result.op in {"min", "max"} and all(a.type == result.type for a in result.args):
          selected = facts.ordered_operand(result)
          if selected is not None and effects.discardable(result.args[1 - selected]):
            result = result.args[selected]
        if result.op != "literal" and result.type.dtype in {DT.int64, DT.bool_}:
          known = facts.infer(result)
          if known is not None and known.constant is not None and effects.discardable(result):
            value_ = bool(known.constant) if result.type.dtype == DT.bool_ else known.constant
            result = I.Expr(result.type, "literal", data=value_)
      resolved[key] = result
      if proof is not None:
        inputs.folds[proof] = result
    return resolved[key]

  def expand(value, scope):
    return scoped(metadata(expand_definitions(value, scope.definitions)), scope.domain.bounds.keys())

  def prove(condition, domain, *, access_retry=False):
    result = domain.predicate(condition)
    if result is not None or ambient is None or not (ambient.bounds or ambient.definitions):
      return result

    def normalize(value):
      return metadata(expand_definitions(value, ambient.definitions))

    if domain not in combined_domains:
      combined_domains[domain] = IterationConstraints({
        name: (normalize(lo), normalize(hi))
        for name, (lo, hi) in (ambient.bounds | domain.bounds).items()
      })
    combined = combined_domains[domain]
    # Only the optional second proof of a memory access has an exact
    # executable fallback below. Never budget activity or control proofs.
    if access_retry and not combined.static_box:
      return None
    return combined.predicate(normalize(condition))

  def require(condition, scope, message, *, alternative=None):
    condition = expand(condition, scope)
    domain = scope.domain
    obligation = domain, number(condition)
    if obligation in obligations:
      return
    obligations.add(obligation)
    if alternative is not None:
      alternative = expand(alternative, scope)
      if prove(alternative, domain) is True:
        return
    sufficient = domain.sufficient(condition)
    if sufficient is not None:
      sufficient = metadata(sufficient)
      if trivial_true(sufficient):
        return

    # A direct invariant check needs no fallback if its precise activation
    # is available. A known failing obligation also needs no loop variables.
    constant = prove(condition, domain, access_retry=True)
    if constant is True:
      return
    if constant is False:
      condition = I.literal(False)
    invariant = not (references(condition) & domain.bounds.keys())
    direct = invariant and scope.exact_activity
    if direct:
      guard = condition
      key = number(scope.active), number(condition)
    else:
      # Synthetic endpoint arithmetic can overflow even when the original
      # expressions fit. Only speculate a representable endpoint check.
      guard = sufficient if sufficient is not None and effects.speculatable(sufficient) else I.literal(False)
      key = id(scope.block), number(condition)
    if key in established:
      return
    established.add(key)
    index = len(checks)
    checks.append((scoped(scope.active), scoped(guard), message))
    if not direct:
      scope.block.statements.append(ExactHardwareCheck(index, condition))

  def compare(op, left, right, scope, message):
    require(I.binary(op, left, right), scope, message)

  def within(value, limit, *, inclusive):
    return I.binary(
      "and", I.binary("ge", value, I.literal(0)), I.binary("le" if inclusive else "lt", value, limit)
    )

  def memory(statement, scope, *, hint=False):
    view = statement.view
    if view is None:
      return
    if view.region is None and any(
      affine_contains(v, scope.domain.bounds, scope.definitions) for v in (view.offset, *view.shape, *view.strides)
    ):
      raise TypeError("structured hardware memory access requires root-coordinate provenance")
    writable = statement.operation in ARCH_MEMORY_WRITES
    if writable:
      writes.append(view)
    if view.region is not None:
      message = "hardware view index is outside its tensor"
      parent_axes = set()
      for axis, index, extent in view.region.indices:
        parent_axes.add(axis)
        require(index_in_axis(index, extent), scope, message)
      axes = zip(
        view.region.exact_starts or view.region.starts, view.region.widths, view.region.root_shape, view.region.clipped
      )
      for axis, (start, width, extent, clipped) in enumerate(axes):
        if clipped or axis in parent_axes:
          continue
        # The frontend clips region slices. Scalar indices, by contrast,
        # must stay in the logical view from which they were taken.
        if axis not in view.region.axes and I.constant(width) == 1:
          require(index_in_axis(start, extent), scope, message)
        else:
          require(
            I.binary("and", within(start, extent, inclusive=True),
                     I.binary("le", width, I.binary("sub", extent, start))),
            scope,
            message,
          )
    if hint:
      return

    if region.kind == "sme":
      # The actual logical extent accounts for the slice step. In particular
      # a gather consumes one lane per selected element, irrespective of the
      # distance between the first and last source coordinates.
      word_dtype = statement.vector.dtype if statement.vector is not None else view.dtype
      rounding = None
      if statement.operation in {"sme.load_hor", "sme.load_ver", "sme.store_hor", "sme.store_ver"}:
        word_dtype = statement.operands[0]
        rounding = "floordiv"
      elif statement.operation in {"sme.load_bits", "sme.store_bits"}:
        # Mask off the absent bytes of a partial word. Raw ZA moves above
        # transfer whole words and leave a fractional suffix untouched.
        rounding = "ceildiv"

      def words(extent):
        if rounding is None or word_dtype.itemsize == view.dtype.itemsize:
          return extent
        bytes_ = I.binary("mul", extent, I.literal(view.dtype.itemsize))
        return I.binary(rounding, bytes_, I.literal(word_dtype.itemsize))

      lanes = I.Expr(I.ScalarType(DT.int64), "streaming_lanes", data=word_dtype)
      if not (statement.operation == "sme.load" and statement.operands and statement.operands[0] is True):
        compare("eq", view.strides[-1], I.literal(1), scope, "SME operand must have unit column stride")
      paired_store = statement.operation == "sme.store" and bool(statement.operands)
      capacity = I.binary("mul", lanes, I.literal(2)) if paired_store else lanes
      for axis, shape in enumerate(view.shape):
        bound = clipped_extent_upper(view, axis)
        require(
          within(words(shape), capacity, inclusive=True),
          scope,
          "SME store destination exceeds two streaming words" if paired_store else "SME operand must fit one streaming word/tile",
          alternative=None if bound is None else I.binary("le", words(bound), capacity),
        )
      if statement.slice_index is not None:
        require(within(statement.slice_index, lanes, inclusive=False), scope,
                "SME ZA slice index is outside its streaming tile")
    else:
      rows, columns = region.configuration[statement.tile]
      needed = (rows, (columns + view.dtype.itemsize - 1) // view.dtype.itemsize)
      # A tile always reads its configured rectangle, including every row
      # and column that would be outside a clipped view of insufficient size.
      for shape, size in zip(view.shape, needed):
        compare("ge", shape, I.literal(size), scope, "AMX memory view is smaller than its configured tile")
      compare("eq", view.strides[-1], I.literal(1), scope, "AMX memory view is not row-contiguous")
    if writable and not (region.kind == "sme" and len(view.shape) == 1):
      # Check the subview rather than the whole root. An AMX store writes
      # its invariant configured rectangle even if the view is larger.
      shape = view.shape if region.kind == "sme" else tuple(I.literal(v) for v in needed)
      shape = tuple(expand(v, scope) for v in shape)
      strides = tuple(expand(v, scope) for v in view.strides)
      invariant = not (local_references((shape, strides)) & scope.domain.bounds.keys())
      direct = scope.exact_activity and invariant
      identity = number(scope.active) if direct else scope.domain
      key = identity, tuple(map(number, shape)), tuple(map(number, strides))
      if key in layout_checks:
        return
      layout_checks.add(key)
      if not prove_writable_layout(shape, strides, facts, total=effects.discardable):
        checked_view = replace(view, shape=shape, strides=strides)
        index = len(layouts)
        layouts.append((checked_view, scoped(scope.active)))
        if not direct:
          scope.block.statements.append(ExactHardwareLayout(index, invariant))

  def visit(block, scope):
    for statement in block.statements:
      if isinstance(statement, I.Assign):
        scope.definitions[statement.target] = expand(statement.value, scope)
      elif isinstance(statement, I.For):
        start, stop, step_expression = (expand(v, scope) for v in (statement.start, statement.stop, statement.step))
        step = I.constant(step_expression)
        native_step = step is None and (
          positive_extent(step_expression, catalog)
          or induction_facts(replace(statement, start=start, stop=stop, step=step_expression), facts) is not None
        )
        if not native_step and (type(step) is not int or step == 0):
          raise TypeError("hardware instruction loops require a proven nonzero step")
        ascending = native_step or step > 0
        proof_stop = scope.domain.loop_stop(start, stop, ascending=ascending)
        test = I.binary("lt" if ascending else "gt", start, proof_stop)
        enters = prove(test, scope.domain)
        if enters is False:
          continue
        independent = not (references(test) & scope.domain.bounds.keys())
        exact_activity = scope.exact_activity and (independent or enters is True)
        possible = I.literal(True)
        if enters is not True:
          if independent and (scope.exact_activity or effects.speculatable(test)):
            possible = test
          elif not independent:
            candidate = scope.domain.loop_activity(start, proof_stop, ascending=ascending)
            if candidate is not None and effects.speculatable(candidate):
              possible = candidate
        active = scoped(metadata(I.binary("and", scope.active, possible)))
        if I.constant(active) is False:
          continue

        # The half-open range retains stop/start relations even for a
        # nonunit step. If ignoring the step's congruence leaves a proof
        # inconclusive, the fallback uses the original step.
        first, last = (start, I.binary("sub", proof_stop, I.literal(1))) if ascending else (
          I.binary("add", proof_stop, I.literal(1)), start
        )
        bounds = scope.domain.bounds
        refined = branch_bounds(test, bounds) if bounds else bounds
        nested = {name: refined[name] for name in bounds}
        nested[statement.target] = (first, last)
        domain = IterationConstraints(nested)
        nested_block = I.Block()
        visit(statement.body, PreflightScope(domain, active, exact_activity, nested_block, dict(scope.definitions)))
        if nested_block.statements:
          scope.block.statements.append(replace(
            statement, start=start, stop=stop, step=step_expression, body=nested_block
          ))
      elif isinstance(statement, I.If):
        condition = expand(statement.condition, scope)
        inverse = I.Expr(I.ScalarType(DT.bool_), "not", (condition,))
        bodies = []
        for body, take in ((statement.body, condition), (statement.otherwise, inverse)):
          nested_block = I.Block()
          bodies.append(nested_block)
          proof = prove(take, scope.domain)
          if proof is False:
            continue
          independent = not (references(take) & scope.domain.bounds.keys())
          exact_activity = scope.exact_activity and (independent or proof is True)
          may_take = take if independent and proof is not True and (
            scope.exact_activity or effects.speculatable(take)
          ) else I.literal(True)
          active = scoped(metadata(I.binary("and", scope.active, may_take)))
          if I.constant(active) is False:
            continue
          bounds = scope.domain.bounds
          refined = branch_bounds(take, bounds) if bounds else bounds
          domain = IterationConstraints({name: refined[name] for name in bounds})
          visit(body, PreflightScope(domain, active, exact_activity, nested_block, dict(scope.definitions)))
        if any(body.statements for body in bodies):
          scope.block.statements.append(I.If(condition, *bodies))
      elif isinstance(statement, I.ArchitectureCall):
        memory(statement, scope)
        if statement.vector is None:
          continue
        vector = statement.vector
        lanes = I.Expr(I.ScalarType(DT.int64), "streaming_lanes", data=vector.dtype)
        require(within(vector.extent, lanes, inclusive=True), scope, "SME vector must fit one streaming word")
        if statement.view is None and statement.slice_index is not None:
          require(within(statement.slice_index, lanes, inclusive=False), scope,
                  "SME ZA slice index is outside its streaming tile")
        if statement.operation == "sme.store":
          extent = vector.extent
          if statement.operands:
            second, = statement.operands
            for word in (vector, second):
              compare("eq", word.extent, lanes, scope, "SME store pair requires two full streaming words")
            extent = I.binary("mul", lanes, I.literal(2))
          compare("ge", statement.view.shape[0], extent, scope, "SME store destination is shorter than its streaming vector")
      elif isinstance(statement, I.Prefetch):
        memory(I.ArchitectureCall("prefetch", view=statement.view), scope, hint=True)
      elif isinstance(statement, I.Assert):
        require(statement.condition, scope, statement.message)

  fallback = I.Block()
  visit(region.body, PreflightScope(IterationConstraints({}), I.literal(True), True, fallback, {}))
  return HardwarePreflight(tuple(checks), tuple(layouts), tuple(writes), tuple(facts.bindings.items()),
                           fallback if fallback.statements else None)


@register_pass("cpu-plan-hardware", stage="cpu-memory", after="cpu-plan-register-programs")
def plan_hardware(prepared, context):
  with metadata_queries(context=context):
    return _plan_hardware(prepared, context)


def _plan_hardware(prepared, context):
  kernel = prepared.vectors.kernel
  constants = abi_metadata_constants(kernel)
  environment = context.environment
  plans = {}
  abi_facts = ValueFacts.from_kernel(kernel).bindings
  streaming_bytes = environment.vector_state.sme_bytes
  metadata = _MetadataFolds(environment.operations, constants, streaming_bytes)
  if streaming_bytes is not None:
    for value in nodes(kernel.body):
      if isinstance(value, I.Expr) and value.op == "streaming_lanes":
        lanes = streaming_bytes // value.data.itemsize
        abi_facts["streaming_lanes", value.data] = IntegerFacts(lanes, lanes, 0, lanes)

  scope = ScopedGeometry.for_kernel(kernel, context, abi_facts)

  def instructions_only(region):
    # Ordinary stores still run the transpose and alias validation in the
    # emitter. Only an instruction program has a complete preflight here.
    return not any(isinstance(value, (I.Store, I.ElementwiseGroup)) for value in nodes(region.body))

  def instruction_views(block):
    for index, statement in enumerate(block.statements):
      if (isinstance(statement, I.ArchitectureCall)
          and statement.operation in {"sme.load_hor", "sme.load_ver", "sme.store_hor", "sme.store_ver"}):
        # The checked view is retained for preflight and overlap analysis.
        # Reuse the lexical domain to discard only redundant instruction-local
        # clipping. Normalize the offset as well as the mask's logical extent.
        view = statement.view
        site = scope.at(block, index)
        effects = ValueEffects(environment.operations, site.value_facts(abi_facts))

        def exact(value):
          if not site.immutable(value) or not effects.discardable(value):
            return value
          if (known := effects.facts.infer(value)) is not None and known.constant is not None:
            return I.literal(known.constant)
          result = site.normalized(value)
          return result if effects.speculatable(result) else value

        shape = tuple(exact(value) for value in view.shape)
        offset = exact(view.offset)
        if shape != view.shape or offset is not view.offset:
          yield id(statement), replace(view, shape=shape, offset=offset)
      else:
        for child in children(statement):
          yield from instruction_views(child)

  def visit(block, available=frozenset()):
    sme_programs = set()
    for index, statement in enumerate(block.statements):
      if isinstance(statement, I.HardwareRegion):
        site = scope.at(block, index)
        plan = _preflight(statement, metadata, facts=site.value_facts(abi_facts), available=available, ambient=site)
        if statement.kind == "sme":
          plan = replace(plan, instruction_views=tuple(instruction_views(statement.body)))
          if instructions_only(statement):
            sme_programs.add(id(statement))
        elif statement.kind == "amx":
          plan = replace(plan, initializes_tiles=amx_initializes_tiles(statement.body) is not None)
        plans[id(statement)] = plan
      else:
        nested = available
        if isinstance(statement, I.For):
          nested = nested | {statement.target}
        elif isinstance(statement, (I.PipelineFor, I.UnrolledFor)):
          nested = nested | {statement.loop.target}
        elif isinstance(statement, I.Grid):
          nested = nested | set(statement.targets)
        for child in children(statement):
          visit(child, nested)
        if (isinstance(statement, I.Assign) and statement.declare) or isinstance(statement, I.TeamReduce):
          available = available | {statement.target}
        elif isinstance(statement, I.ReductionGroup):
          available = available | {assignment.target for assignment in statement.assignments if assignment.declare}

    leader, runs = None, {}
    for statement in block.statements:
      if id(statement) not in sme_programs:
        leader = None
        continue
      plan = plans[id(statement)]
      if leader is not None and not plan.checks and not plan.layouts:
        runs.setdefault(leader, []).append(statement)
      else:
        leader = id(statement)
    for identity, following in runs.items():
      plans[identity] = replace(plans[identity], continuations=tuple(following))

    # The earlier program may cross private ordinary stores and scalar
    # checks, but never an intervening hardware owner or control boundary.
    previous = None
    for index, statement in enumerate(block.statements):
      if not isinstance(statement, I.HardwareRegion):
        continue
      if id(statement) not in sme_programs:
        previous = None
        continue
      if previous is not None:
        prior_index, producer = previous
        gap = block.statements[prior_index + 1:index]
        if gap:
          deferral = _defer_sme_producer(producer, gap, statement, plans, environment.operations)
          if deferral is not None:
            plans[id(producer)] = replace(plans[id(producer)], deferral=deferral)
            previous = None
            continue
      previous = index, statement

  visit(kernel.body)
  return replace(prepared, hardware=MappingProxyType(plans))
