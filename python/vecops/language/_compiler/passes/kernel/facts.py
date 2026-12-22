# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Fold integer predicates and specialize math with lexical input facts.

Facts never move evaluation, change memory/state identities, or escape a loop
or branch. Each fact environment owns its expression memo: one DAG node may
denote different local values at different use sites.
"""

from dataclasses import replace

from .... import _dtype as DT
from .... import fp
from ... import ir as I
from ...analysis.affine import canonical_integer, metadata_queries
from ...analysis.effects import ValueEffects
from ...analysis.facts import ScalarAliases, ValueFacts, grid_coordinate, induction_facts, type_range
from ...analysis.floating_facts import predicate_facts as floating_predicate_facts
from ...analysis.floating_facts import scalar_name
from ...analysis.scalar_proofs import ScalarProofs
from ...analysis.scoped_geometry import ScopedGeometry
from ...ir.iteration import AxisFold, AxisResult, FoldLoop, IterationDomain, LoopSchedule, ReductionSpec
from ...ir.traversal import children, lexical_blocks, nodes, owned_values, walk_unique
from ...operations import Trait
from ...operations.pointwise import PointwiseOptions
from ...operations.register_intrinsics import RegisterCall, RegisterIntrinsic, RegisterResult
from ..manager import PassResult, register_pass


def _writes(value, blocks):
  """Union nested write sets once per block during value propagation.

  This pass rewrites values, never assignment targets or the control tree.
  Stop at memoized boundaries. Occurrence counts are still computed
  separately by _single_definitions.
  """
  result = set()
  for node in nodes(value, skip=(I.Expr, I.View), stop=(I.Block,)):
    if isinstance(node, I.Block):
      key = id(node)
      if key not in blocks:
        blocks[key] = _writes(node.statements, blocks)
      result.update(blocks[key])
    elif isinstance(node, (I.Assign, I.For, I.TeamReduce)):
      result.add(node.target)
    elif isinstance(node, I.Grid):
      result.update(node.targets)
  return result


def _single_definitions(layout):
  """Only declarations executed at one syntactic site can be aliases."""
  declared, excluded = set(), set()
  for key, (_, statements) in layout.blocks.items():
    for statement in statements:
      if isinstance(statement, I.Assign):
        if key in layout.shared or not statement.declare or statement.target in declared:
          excluded.add(statement.target)
        declared.add(statement.target)
      elif isinstance(statement, I.ReductionGroup):
        excluded.update(a.target for a in statement.assignments)
      elif isinstance(statement, (I.For, I.TeamReduce)):
        excluded.add(statement.target)
      elif isinstance(statement, I.Grid):
        excluded.update(statement.targets)
      elif isinstance(statement, (I.UnrolledFor, I.PipelineFor)):
        excluded.add(statement.loop.target)
  return declared - excluded


@register_pass("propagate-value-facts", stage="kernel-cleanup", before="simplify-ir")
def propagate_value_facts(ir, context):
  with metadata_queries(context=context):
    return _propagate_value_facts(ir, context)


def _propagate_value_facts(ir, context):
  catalog = context.environment.operations
  base = ValueFacts.from_kernel(ir).bindings
  updates = []
  lexical = None
  block_writes = {}
  layout = lexical_blocks(ir.body, context)
  opaque_effects = ValueEffects(catalog)
  uses = getattr(context, "uses", None)
  opaque_memo = {}

  # A cached producer owns a conditional storage read in its descriptor. Keep
  # its named allocation predicate for this round, even if a use can select
  # the producer now: later uses may cross a fact-killing control/effect edge.
  # A subsequent cleanup round can remove the owner only after no descriptor
  # still refers to that guard. Never rewrite arbitrary owned metadata or
  # clone a historical memory/state read to make this possible.
  blocked_guards, scanned, scanning = set(), {}, set()
  assignment_targets = {}
  preserve_boolean_conditions = False
  lists, owned_blocks, repeated = [], set(), set()
  mutable_descriptor = False
  metadata_containers = {}
  known = (I.Assign, I.Assert, I.If, I.For, I.While, I.Control, I.Exit, I.TeamReduce,
           I.ReductionGroup, I.ElementwiseGroup, I.BindTile, I.Store, I.IndexedStore,
           I.Allocate, I.Print, I.DeclareState, I.UpdateState, I.Prefetch, I.Barrier,
           I.Grid, I.Team, I.HardwareRegion, I.ExitRegion, I.UnrolledFor, I.PipelineFor,
           I.Pack, I.ArchitectureCall)
  owned_nodes = frozenset((*known, I.Expr, I.Block, I.ScalarType, I.TileType, I.VectorType,
                          I.VectorTag, I.View, I.ViewRegion, I.PackedView, I.DotOptions,
                          I.TileState, I.FormattedText, I.RowMap, I.AMXTile, I.SMEVector,
                          I.SMEMask, FoldLoop, AxisFold, AxisResult, IterationDomain,
                          LoopSchedule, ReductionSpec))
  known_option_types = frozenset({
    PointwiseOptions, fp.Dyadic, fp.Interval, fp.OrNaN, RegisterCall, RegisterIntrinsic, RegisterResult,
  })

  leaves = frozenset((I.ScalarType, type(None), bool, int, float, str, bytes, DT.DType, fp.Special))

  def unknown_metadata(value):
    if type(value) is I.Expr or type(value) in leaves:
      return False
    identity = id(value)
    if identity in metadata_containers:
      return metadata_containers[identity][1]
    metadata_containers[identity] = value, True
    if type(value) in owned_nodes or type(value) in known_option_types:
      items = owned_values(value)
    elif type(value) in (tuple, list):
      items = iter(value)
    elif type(value) is dict:
      items = (item for pair in value.items() for item in pair)
    else:
      return True
    result = any(unknown_metadata(item) for item in items)
    metadata_containers[identity] = value, result
    return result

  def cached_details(value):
    if (
      type(value) is I.Expr and value.op == "cached_value" and len(value.args) == 1
      and type(value.data) is tuple and len(value.data) == 2
      and type(value.data[0]) is I.View and type(value.data[1]) is I.Expr
      and type(value.data[1].type) is I.ScalarType and value.data[1].type.dtype == DT.bool_
      and value.args[0].type == value.type
    ):
      return value.data
    return None

  def transparent(value):
    return (
      type(value) is I.Expr and catalog.get(value).effects == "none"
      and not catalog.has(value, Trait.MEMORY_READ | Trait.STATE_REFERENCE)
      and not unknown_metadata(value.type) and not unknown_metadata(value.data)
      and opaque_effects.owned_expressions(value) is not None
    )

  def opaque_expression(value):
    if type(value) is not I.Expr:
      return True
    if uses is not None and value in uses.opacity:
      return uses.opacity[value]
    if value not in opaque_memo:
      # Owned metadata is not rewritten, but it can still evaluate an opaque
      # operation (for example a View address). Retain subjects in this memo.
      opaque_memo[value] = True
      if unknown_metadata(value.type) or unknown_metadata(value.data):
        return True
      owned = opaque_effects.owned_expressions(value)
      opaque_memo[value] = (
        catalog.get(value).effects == "unknown"
        or value.op == "raw" and not opaque_effects.discardable(value)
        or owned is None
        or any(opaque_expression(argument) for argument in value.args)
        or any(opaque_expression(node) for node in owned)
      )
      if uses is not None and uses.immutable(value):
        uses.opacity[value] = opaque_memo[value]
    return opaque_memo[value]

  # A plain map/copy with only affine indexing has no predicates or
  # alignment to resolve. Keep range information for the proof consumers
  # but avoid repeatedly canonicalizing all its address expressions.
  stores = range_users = False
  affine_grids = set()

  def scan(value):
    nonlocal stores, range_users
    nonlocal preserve_boolean_conditions, mutable_descriptor
    if type(value) in leaves:
      return
    if type(value) is I.Block:
      if id(value) in owned_blocks:
        repeated.add(id(value))
      owned_blocks.add(id(value))
    elif type(value) is list:
      lists.append(value)
    elif type(value) is dict:
      mutable_descriptor = True
    if isinstance(value, I.Node) and type(value) not in owned_nodes:
      preserve_boolean_conditions = True
      return
    key = None
    if isinstance(value, I.Node) or type(value) in (tuple, list, dict):
      key = id(value)
      if key in scanned:
        preserve_boolean_conditions |= key in scanning
        return
      scanned[key] = value  # Strong subjects; one visit per owned node.
      scanning.add(key)
    if type(value) in (tuple, list):
      for item in value:
        scan(item)
    elif type(value) is dict:
      for name, item in value.items():
        scan(name)
        scan(item)
    elif isinstance(value, I.Expr):
      if value.op in {"floordiv", "ceildiv", "mod", "where", "bit_and"}:
        range_users = True
      if value.op == "cached_value":
        details = cached_details(value)
        guard = value.data[1] if type(value.data) is tuple and len(value.data) == 2 else None
        if (
          type(guard) is I.Expr and guard.op in {"local", "frozen"}
          and not guard.args and type(guard.data) is str
        ):
          blocked_guards.add(guard.data)
        elif not (
          details is not None and guard.op == "literal" and not guard.args and type(guard.data) is bool
        ):
          # Unmodeled selectors need a conservative whole-predicate barrier;
          # their dependencies may themselves live in opaque metadata.
          preserve_boolean_conditions = True
      if type(value.args) is tuple:
        for argument in value.args:
          scan(argument)
      else:
        scan(value.args)
      if type(value.type) is not I.ScalarType:
        scan(value.type)
      if type(value.data) not in leaves:
        scan(value.data)
    elif isinstance(value, I.Node):
      if type(value) is I.Store:
        stores = True
      elif type(value) in (I.If, I.Assert, I.While, I.HardwareRegion, I.Allocate):
        range_users = True
      if isinstance(value, I.Assign) and type(value.value) is I.Expr:
        assignment_targets.setdefault(value.value, set()).add(value.target)
      for item in owned_values(value):
        if type(value) is I.Grid and item is value.body:
          outer = stores, range_users
          stores = range_users = False
          scan(item)
          if stores and not range_users:
            affine_grids.add(id(item))
          stores, range_users = outer
        else:
          scan(item)
    elif type(value) in known_option_types:
      for item in owned_values(value):
        scan(item)
    else:
      # A plugin descriptor/container can hide a selector that this pass
      # cannot enumerate. Preserve allocation predicates before reaching its
      # use; do not execute arbitrary iteration or attribute access to inspect
      # ownership. Container subclasses need the same conservative treatment.
      preserve_boolean_conditions = True
    if key is not None:
      scanning.remove(key)

  # lexical_blocks validates every lexical statement sequence. For a
  # closed program with no additional mutable owners this also certifies
  # the ownership scan. Recompute incoming facts and effects regardless.
  previous = uses.fact_scan if uses is not None else None
  if previous is not None and previous[0] is layout:
    # Passes may replace a statement list even when every item survives.
    # Recheck the current owners; never reuse an old list as a witness.
    owners = [body.statements for body, _ in layout.blocks.values()]
    if not all(type(seq) is list for seq in owners) or len(set(map(id, owners))) != len(owners):
      previous = None
  else:
    previous = None
  if previous is not None:
    _, single_definitions, affine_grids = previous
    lists, owned_blocks = owners, layout.blocks.keys()
  else:
    scan(ir.body)
    single_definitions = _single_definitions(layout)
    if (uses is not None and not (layout.shared or repeated or blocked_guards
                                 or preserve_boolean_conditions or mutable_descriptor)
        and owned_blocks == layout.blocks.keys() and len(lists) == len(owned_blocks)):
      owners = {id(body.statements) for body, _ in layout.blocks.values()}
      if len(owners) == len(lists) and owners == set(map(id, lists)):
        uses.fact_scan = layout, single_definitions, affine_grids
  scan = None
  # Single-parent specialization cannot mutate a shared block. Leave it
  # untouched, including descendants. The caller still kills all its writes.
  # Metadata may own blocks through edges absent from the control graph.
  if owned_blocks != layout.blocks.keys() or repeated - layout.shared:
    return PassResult(ir, changed=False)
  # A selector can reach its allocation through another scalar alias or an
  # And/Not predicate. Follow those reverse edges once, preserving the whole
  # dependent predicate without disabling unrelated boolean optimizations.
  if blocked_guards:
    expression_parents, named_references = {}, {}
    for node in scanned.values():
      if type(node) is not I.Expr:
        continue
      if node.op in {"local", "frozen", "raw", "symbol"} and type(node.data) is str:
        named_references.setdefault(node.data, set()).add(node)
      for argument in node.args:
        if type(argument) is I.Expr:
          expression_parents.setdefault(argument, set()).add(node)
  blocked_expressions, pending_names = set(), list(blocked_guards)
  while pending_names:
    pending = list(named_references.get(pending_names.pop(), ()))
    while pending:
      value = pending.pop()
      if value in blocked_expressions:
        continue
      blocked_expressions.add(value)
      pending.extend(expression_parents.get(value, ()))
      for name in assignment_targets.get(value, ()):
        if name not in blocked_guards:
          blocked_guards.add(name)
          pending_names.append(name)

  scanned = None

  def blocked_predicate(value):
    return value in blocked_expressions or (
      preserve_boolean_conditions and isinstance(value.type, I.ScalarType) and value.type.dtype == DT.bool_
    )

  # Statement fields are frozen, nested Block contents are mutable. Cache
  # only the former; always visit the current children after a rewrite.
  direct_effects, block_effects = {}, {}

  def opaque(value):
    if isinstance(value, I.Expr):
      return opaque_expression(value)
    if isinstance(value, I.Block):
      if id(value) not in block_effects:
        block_effects[id(value)] = any(not isinstance(s, known) or opaque(s) for s in value.statements)
      return block_effects[id(value)]
    # opaque_expression already checks argument and owned-metadata DAGs.
    # Re-expanding them at every statement makes shared graphs quadratic.
    identity = id(value)
    if identity not in direct_effects:
      expressions = (uses.direct_expressions(value) if uses is not None else
                     (node for node in nodes(value, skip=(I.Block,), stop=(I.Expr,)) if isinstance(node, I.Expr)))
      direct_effects[identity] = value, any(map(opaque_expression, expressions))
    return direct_effects[identity][1] or any(opaque(child) for child in children(value))

  class Scope:
    def __init__(self, bindings, aliases=None, floating=None):
      self.facts = ValueFacts(bindings)
      self.effects = ValueEffects(catalog, self.facts)
      self.memo, self.total = {}, {}
      self.cached_memo = {}
      self.aliases = aliases or ScalarAliases()
      self.floating = {} if floating is None else floating.copy()
      self.floating_memo = {}

    def copy(self):
      return Scope(self.facts.bindings, self.aliases.copy(), self.floating)

    def invalidate(self, keys=(), alias_keys=()):
      # All range-dependent expression/effect proofs query ValueFacts.infer.
      # A fresh, unrelated SSA declaration cannot alter any cached answer.
      if self.facts.queried.isdisjoint(keys) and self.aliases.queried.isdisjoint(alias_keys):
        return
      self.facts.memo.clear()
      self.facts.owned.clear()
      self.facts.queried.clear()
      self.effects = ValueEffects(catalog, self.facts)
      self.memo.clear()
      self.cached_memo.clear()
      self.total.clear()
      self.aliases.queried.clear()

    def forget(self, names):
      alias_keys = self.aliases.write(names)
      keys = [key for key in self.facts.bindings if key[1] in names]
      if keys:
        for key in keys:
          del self.facts.bindings[key]
      self.invalidate(keys, alias_keys)
      if not self.floating.keys().isdisjoint(names):
        for name in names:
          self.floating.pop(name, None)
        self.floating_memo.clear()
      return self

    def aliasable(self, value):
      # Restrict equalities to exact modeled native integers/booleans. This
      # deliberately excludes promoted narrow/unsigned locals and all owned
      # metadata, reads, hardware queries and plugin operations.
      references = {"local", "frozen", "raw", "symbol"}
      arithmetic = {"add", "sub", "mul", "min", "max", "floordiv", "mod", "bit_and", "neg"}
      comparisons = {"lt", "le", "gt", "ge", "eq", "ne"}
      logical = {"and", "or", "not"}
      if not ScalarAliases.bounded(value):
        return False
      for node in walk_unique(value):
        if type(node.type) is not I.ScalarType or node.type.dtype not in {DT.int64, DT.bool_}:
          return False
        if node.op in references:
          if node.args or type(node.data) is not str or self.facts.infer(node) is None:
            return False
          # Only validated entry metadata is a stable raw/symbol leaf. A
          # bare hardware-geometry identifier has no lexical write to track.
          if node.op in {"raw", "symbol"} and (node.op, node.data) not in base:
            return False
        elif node.op == "literal":
          if node.args or type(node.data) not in (int, bool) or self.facts.infer(node) is None:
            return False
        elif node.data is not None:
          return False
        elif node.op in arithmetic:
          if (len(node.args) != (1 if node.op == "neg" else 2) or node.type.dtype != DT.int64
              or any(a.type.dtype != DT.int64 for a in node.args)):
            return False
        elif node.op in comparisons:
          if len(node.args) != 2 or node.type.dtype != DT.bool_ or any(a.type.dtype != DT.int64 for a in node.args):
            return False
        elif node.op in logical:
          if (len(node.args) != (1 if node.op == "not" else 2) or node.type.dtype != DT.bool_
              or any(a.type.dtype != DT.bool_ for a in node.args)):
            return False
        else:
          return False
      return self.safe(value)

    def project(self, value):
      if proofs is None or self.floating or type(value) is not I.Expr or type(value.type) is not I.ScalarType:
        return self.assignment(value)
      return proofs.query(value, self, self.assignment)

    def assignment(self, original):
      value = self.specialize_math(self.expression(original))
      fact = self.facts.infer(value) if self.safe(value) else None
      if isinstance(value.type, I.ScalarType) and fact == type_range(value.type.dtype):
        fact = None
      return value, fact

    def assign_alias(self, statement, original, value, fact):
      eligible = (
        statement.target in single_definitions and statement.declare
        and value.op != "literal" and (fact is None or fact.constant is None)
        and self.aliasable(original) and self.aliasable(value)
      )
      dependencies = self.aliases.dependencies(original) if eligible else frozenset()
      eligible = eligible and dependencies is not None and not any(
        key[1] == statement.target for key, _version in dependencies
      )
      changed_keys = self.aliases.write({statement.target})
      if eligible:
        changed_keys |= self.aliases.define(statement.target, value, dependencies)
      self.invalidate(alias_keys=changed_keys)

    def bind(self, name, value):
      keys = (("local", name), ("frozen", name))
      if all(self.facts.bindings.get(key) == value for key in keys):
        return self
      for key in keys:
        self.facts.bindings.pop(key, None)
        if value is not None:
          self.facts.bindings[key] = value
      self.invalidate(keys)
      return self

    def refine(self, condition, *, taken=True):
      for name, fact in floating_predicate_facts(condition, taken):
        previous = self.floating.get(name, ())
        if fact not in previous:
          self.bind_floating(name, (*previous, fact))
      if blocked_predicate(condition) or not self.safe(condition):
        return self
      changed = self.facts.refinement(condition, taken=taken)
      self.facts.bindings.update(changed)
      self.invalidate(changed)
      return self

    def input_facts(self, value):
      if value.op == "assumed_value":
        return value.data
      return self.floating.get(scalar_name(value), ())

    def bind_floating(self, name, facts):
      if self.floating.get(name, ()) != facts:
        if facts:
          self.floating[name] = facts
        else:
          self.floating.pop(name, None)
        self.floating_memo.clear()

    def specialize_math(self, value):
      """Attach an input fact only to this executed use of an operand."""
      if not self.floating or type(value) is not I.Expr or not value.args or not transparent(value):
        return value
      if value in self.floating_memo:
        return self.floating_memo[value]
      arguments = tuple(self.specialize_math(argument) for argument in value.args)
      result = value if all(a is b for a, b in zip(arguments, value.args)) else replace(value, args=arguments)
      facts = self.input_facts(arguments[0])
      if facts:
        contract = catalog.get(value).pointwise
        if contract is not None and contract.assumptions:
          options = value.data if type(value.data) is PointwiseOptions else PointwiseOptions(accuracy=value.data or "strict")
          assumptions = tuple(dict.fromkeys((*options.assumptions, *facts)))
          if assumptions != options.assumptions:
            result = replace(result, data=replace(options, assumptions=assumptions))
        elif value.op == "intrinsic_result":
          projection = value.data
          call = projection.call
          if "assume" in call.signature.keywords:
            options = call.options
            assumptions = tuple(dict.fromkeys((*options.assumptions, *facts)))
            if assumptions != options.assumptions:
              specialized = replace(call, options=replace(options, assumptions=assumptions))
              result = replace(result, data=replace(projection, call=specialized))
      self.floating_memo[value] = result
      return result

    def safe(self, value):
      if type(value) is not I.Expr:
        return False
      if value not in self.total:
        key = None
        if value.args and proofs is not None and len(proofs.safety) < 32768:
          key = proofs.projection(value, self.facts)
          if key is not None and key in proofs.safety:
            self.total[value] = proofs.safety[key]
            return self.total[value]
        self.total[value] = (
          type(value) is I.Expr and not opaque_expression(value) and self.facts.integer_semantics_modeled(value)
          and self.effects.speculatable(value)
          # speculatable already checks all signed arithmetic intermediates.
          and (value.type.dtype.is_signed_integer or self.facts.arithmetic_fits(value))
          and all(self.safe(argument) for argument in value.args)
        )
        if key is not None:
          proofs.safety[key] = self.total[value]
      return self.total[value]

    def scalar(self, value):
      if proofs is not None and not self.floating and type(value) is I.Expr and type(value.type) is I.ScalarType:
        return proofs.query(value, self, self.assignment)[0]
      return self.expression(value)

    def expression(self, value):
      if type(value) is not I.Expr:
        return value
      value = self.cached_expression(value)
      if value.op == "literal" or value in self.memo:
        return self.memo.get(value, value)
      if blocked_predicate(value):
        return value
      limits = type_range(value.type.dtype) if isinstance(value.type, I.ScalarType) else None
      # Reads/state/captured tiles carry value identity. Never clone their
      # indices, View payload or type metadata independently per use site.
      if limits is None or catalog.get(value).effects != "none" or any(
        catalog.has(value, trait) for trait in (Trait.MEMORY_READ, Trait.STATE_REFERENCE)
      ):
        return value
      if opaque(value):
        return value
      if not self.facts.integer_semantics_modeled(value):
        # Keep the whole expression, including binding operand types. A
        # later canonical/literal fold must not bypass conversion legality.
        return value
      args = tuple(self.expression(argument) for argument in value.args)
      result = value if all(a is b for a, b in zip(args, value.args)) else replace(value, args=args)
      if value.op in {"local", "frozen"}:
        alias = self.aliases.lookup(value)
        if alias is not None and alias.type == value.type and self.aliasable(alias) and self.safe(value):
          result = alias
      if self.safe(value):
        fact = self.facts.infer(result)
        if fact is not None and fact.constant is not None:
          data = bool(fact.constant) if value.type.dtype == DT.bool_ else fact.constant
          result = I.Expr(value.type, "literal", data=data)
        else:
          candidate = result
          selected = self.facts.ordered_operand(result)
          if selected is not None:
            candidate = result.args[selected]
          # Only cancel integers if the original AND candidate have total,
          # representable intermediates. Never reassociate floating values.
          try:
            candidate = canonical_integer(candidate)
          except (ArithmeticError, ValueError):
            candidate = result
          constant = I.constant(candidate)
          if type(constant) in (int, bool) and limits.lower <= constant <= limits.upper:
            data = bool(constant) if value.type.dtype == DT.bool_ else constant
            candidate = I.Expr(value.type, "literal", data=data)
          if candidate.type == value.type and self.safe(candidate):
            result = result if I.same_expr(candidate, result) else candidate
      self.memo[value] = result
      return result

    def cached_expression(self, value):
      if type(value) is not I.Expr:
        return value
      if value in self.cached_memo:
        return self.cached_memo[value]
      self.cached_memo[value] = value
      if not transparent(value) or opaque_expression(value):
        return value
      details = cached_details(value)
      if details is not None:
        _view, guard = details
        # Prove totality before using its bool fact; I.constant alone would
        # discard malformed literal operands, reads or trapping selectors.
        fact = self.facts.infer(guard) if self.safe(guard) else None
        if fact is not None and fact.constant == 0:
          result = self.cached_expression(value.args[0])
          self.cached_memo[value] = result
          return result
      args = tuple(self.cached_expression(argument) for argument in value.args)
      result = value if all(a is b for a, b in zip(args, value.args)) else replace(value, args=args)
      self.cached_memo[value] = result
      return result

  def bounds_references(loop):
    return {
      node.data for value in (loop.start, loop.stop, loop.step) for node in nodes(value)
      if isinstance(node, I.Expr) and node.op in {"local", "frozen", "raw", "symbol"}
      and isinstance(node.data, str)
    }

  work = proofs = None
  cache = getattr(context, "iteration_cache", None)
  if cache is not None and cache.get("incremental"):
    from .incremental import FactWorklist

    # A standard cleanup program may return after an unrelated lowering
    # pass. Only this worklist validates all descendant and incoming facts.
    cache = getattr(context, "regions", cache)
    if blocked_guards or preserve_boolean_conditions or mutable_descriptor:
      cache.pop(FactWorklist, None)
      cache.pop(ScalarProofs, None)
    else:
      candidate = cache.setdefault(FactWorklist, FactWorklist())
      if candidate.assumptions is not None and candidate.assumptions[0] != base:
        cache.pop(ScalarProofs, None)
      if candidate.begin(ir.body, (base, single_definitions, affine_grids), lists, owned_blocks, layout=layout):
        work = candidate
        block_writes = work.writes
        proofs = cache.get(ScalarProofs)
        if proofs is None or proofs.syntax.catalog is not catalog:
          proofs = cache[ScalarProofs] = ScalarProofs(catalog)

  def block(body, scope):
    nonlocal lexical
    if id(body) in layout.shared or (work is not None and work.enter(body, scope)):
      return
    first_update = len(updates)
    modified = False
    output = []
    for ordinal, statement in enumerate(body.statements):
      if isinstance(statement, I.Assign):
        original = statement.value
        # Project only the pure integer RHS. Targets, alias versions,
        # floating assumptions and kills are replayed at every occurrence.
        value, fact = scope.project(original)
        statement = statement if value is original else replace(statement, value=value)
        floating = scope.input_facts(value) if isinstance(value.type, I.ScalarType) else ()
        if opaque(value):
          scope = Scope(base)
        scope.assign_alias(statement, original, value, fact)
        scope = scope.bind(statement.target, fact)
        scope.bind_floating(statement.target, floating)
      elif isinstance(statement, I.Assert):
        condition = scope.scalar(statement.condition)
        if I.constant(condition) is None and scope.safe(condition) and any(
          arg.op in {"local", "frozen"} for arg in walk_unique(condition)
        ):
          if lexical is None:
            lexical = ScopedGeometry.for_kernel(ir, context, base)
          point = lexical.at(body, ordinal)
          predicate = point.predicate(condition) if point.bounds else None
          if predicate is not None and point.constraints.predicate(predicate) is True:
            condition = I.literal(True)
        statement = statement if condition is statement.condition else replace(statement, condition=condition)
        if opaque(condition):
          scope = Scope(base)
        else:
          scope.refine(condition)
      elif isinstance(statement, I.If):
        condition = scope.scalar(statement.condition)
        statement = statement if condition is statement.condition else replace(statement, condition=condition)
        if opaque(condition):
          scope = Scope(base)
        block(statement.body, scope.copy().refine(condition))
        block(statement.otherwise, scope.copy().refine(condition, taken=False))
        scope = Scope(base) if opaque(statement) else scope.forget(_writes(statement, block_writes))
      elif isinstance(statement, I.For):
        written = _writes(statement.body, block_writes)
        unknown = opaque(statement)
        incoming = (Scope(base) if unknown else scope.copy()).forget(written | {statement.target})
        # Keep a shared symbolic slice length intact. Reassociating the
        # loop header alone disconnects it from the captured view used by
        # checked accesses. A speculative candidate is not a committed edit.
        header = {}
        for name in ("start", "stop", "step"):
          original = getattr(statement, name)
          value = incoming.scalar(original)
          if value is not original and (
            value.op == "literal" or not any(v.op in {"min", "max"} for v in walk_unique(original))
          ):
            header[name] = value
        if header:
          statement = replace(statement, **header)
        fact = None
        if (
          not unknown and statement.target not in written
          and not bounds_references(statement) & written
          and all(incoming.safe(value) for value in (statement.start, statement.stop, statement.step))
        ):
          fact = induction_facts(statement, incoming.facts)
        block(statement.body, incoming.bind(statement.target, fact))
        scope = Scope(base) if unknown else scope.forget(written | {statement.target})
      elif isinstance(statement, I.Grid):
        written = _writes(statement.body, block_writes)
        killed = written | set(statement.targets)
        unknown = opaque(statement)
        incoming = (Scope(base) if unknown else scope.copy()).forget(killed)
        if not unknown:
          for name, extent in zip(statement.targets, statement.extents, strict=True):
            if name not in written:
              fact = grid_coordinate(I.constant(extent))
              if fact is not None and (fact.constant is not None or id(statement.body) not in affine_grids):
                incoming.bind(name, fact)
        block(statement.body, incoming)
        scope = Scope(base) if unknown else scope.forget(killed)
      elif isinstance(statement, I.While):
        written = _writes(statement.body, block_writes)
        unknown = opaque(statement)
        incoming = (Scope(base) if unknown else scope.copy()).forget(written)
        condition = incoming.scalar(statement.condition)
        statement = statement if condition is statement.condition else replace(statement, condition=condition)
        block(statement.body, incoming.refine(condition))
        scope = Scope(base) if unknown else scope.forget(written)
      elif tuple(children(statement)):
        # Owners, teams and unrolled/pipelined wrappers do not export
        # facts. Treat their execution multiplicity conservatively.
        written = _writes(statement, block_writes)
        for child in children(statement):
          block(child, (Scope(base) if opaque(statement) else scope.copy()).forget(written))
        scope = Scope(base) if opaque(statement) else scope.forget(written)
      elif isinstance(statement, I.Store):
        if opaque(statement):
          scope = Scope(base)
        else:
          value = scope.specialize_math(scope.expression(statement.value))
          statement = statement if value is statement.value else replace(statement, value=value)
      elif isinstance(statement, I.BindTile):
        if opaque(statement):
          scope = Scope(base)
        value = scope.cached_expression(statement.value)
        statement = statement if value is statement.value else replace(statement, value=value)
      elif isinstance(statement, (I.Control, I.Exit, I.TeamReduce, I.ReductionGroup)):
        scope = scope.forget(_writes(statement, block_writes)) if isinstance(statement, (I.TeamReduce, I.ReductionGroup)) else Scope(base)
      elif not isinstance(statement, known) or opaque(statement):
        scope = Scope(base)
      modified |= statement is not body.statements[ordinal]
      output.append(statement)
    if modified:
      updates.append((body, output))
    if work is not None and len(updates) != first_update:
      work.entries.pop(id(body), None)

  # Every query sees one coherent input snapshot. Speculative rewrites
  # (notably clipped loop headers) do not invalidate unrelated regions.
  block(ir.body, Scope(base))
  # Break the local scope class and recursive visitors away from the
  # completed proof tables. No visitor participates in applying edits.
  block = Scope = opaque = opaque_expression = unknown_metadata = None  # noqa: F811 -- release recursive closures and their IR
  for body, statements in updates:
    body.statements = statements
  return PassResult(ir, changed=bool(updates))
