# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Plan bounded, same-base register-store separation before emission.

Certificates are intersections over lexical occurrences, not node-identity
caches. A shared group can occur under different induction domains. Unknown
arithmetic, ownership or execution scopes retain runtime alias versioning.
"""

import re
from dataclasses import dataclass, replace
from types import MappingProxyType

from .... import _dtype as DT
from ....types import TensorType
from ... import ir as I
from ...analysis.affine import canonical_integer, interval, simplify_ordered
from ...analysis.effects import ValueEffects, assigned_scalars, scalar_references
from ...analysis.facts import ScalarAliases, ValueFacts, grid_coordinate, induction_facts
from ...analysis.scalar_proofs import ScalarProofs
from ...analysis.scoped_geometry import GeometryRelations, block_has_no_fallthrough
from ...ir.traversal import children, nodes, owned_values, walk_unique
from ...operations import current


@dataclass(frozen=True)
class PartitionProof:
  group: I.ElementwiseGroup
  first: I.View
  second: I.View
  occurrences: int


def partition_key(group, first, second):
  return id(group), *sorted((id(first), id(second)))


class _Scope(GeometryRelations):
  def __init__(self, base, bindings=None, aliases=None, roots=None, abi=None, effects=None, references=None,
               proofs=None):
    self.base = base
    self.facts = ValueFacts(base if bindings is None else bindings)
    self.aliases = aliases or ScalarAliases()
    self.roots = dict(roots or {})
    self.abi = dict(abi or {})
    self.effects = effects or ValueEffects(current())
    self.references = {} if references is None else references
    self.proofs = proofs or ScalarProofs(current())
    self.normalized = {}
    self.total = {}
    self.magnitudes = {}
    self.ranges = {}
    self.bound_expressions = {}
    self.expressions = {}

  def copy(self):
    return _Scope(self.base, self.facts.bindings, self.aliases.copy(), self.roots, self.abi, self.effects,
                  self.references, self.proofs)

  def referenced_scalars(self, value):
    # Syntax can be reused between scopes. Range and alias facts remain local
    # because they depend on the occurrence, not just this expression.
    key = id(value)
    if key not in self.references:
      self.references[key] = value, frozenset(scalar_references(value))
    return self.references[key][1]

  def forget(self, names):
    self.aliases.write(names)
    for name in names:
      self.abi.pop(name, None)
    # Allocate evaluates metadata once. A later write to any of that view's
    # symbolic dependencies cannot reinterpret the existing allocation as a
    # newly sized root, even when current scalar facts are exact again.
    self.roots = {storage: root for storage, root in self.roots.items() if not self.referenced_scalars(root) & names}
    bindings = {key: value for key, value in self.facts.bindings.items() if key[1] not in names}
    self.facts = ValueFacts(bindings)
    self.invalidate()
    return self

  def invalidate(self):
    self.normalized.clear()
    self.total.clear()
    self.magnitudes.clear()
    self.ranges.clear()
    self.bound_expressions.clear()
    self.expressions.clear()

  def bind(self, name, fact):
    self.forget({name})
    if fact is not None:
      self.facts.bindings.update({(kind, name): fact for kind in ("local", "frozen")})

  def safe(self, value):
    """Bound absolute intermediate magnitudes, including normalization sums.

    This deliberately supports only native signed integer metadata. A
    triangle bound also protects cancellation/reassociation intermediates;
    merely proving the final subtraction small would not establish that.
    """
    if value in self.total:
      return self.total[value]
    # Check the root budget even when all of its children are cached.
    # Only completed subproofs survive within this binding environment.
    magnitudes, active = self.magnitudes, set()
    ordered = list(walk_unique(value))
    if len(ordered) > ScalarAliases.max_nodes:
      return False

    def visit(node):
      if node in magnitudes:
        return True
      if type(node) is not I.Expr or id(node) in active or self.effects.owned_expressions(node) != ():
        return False
      active.add(id(node))
      if not all(visit(argument) for argument in node.args):
        return False
      if type(node.type) is not I.ScalarType or node.type.dtype != DT.int64:
        return False
      definition = current().get(node)
      if definition.effects != "none" or definition.may_trap and node.op not in {"floordiv", "mod"}:
        return False
      if node.op in {"local", "frozen", "raw", "symbol", "literal"}:
        if (
          node.args
          or node.op != "literal"
          and type(node.data) is not str
          or node.op in {"raw", "symbol"}
          and (node.op, node.data) not in self.base
        ):
          return False
        fact = self.facts.infer(node)
        if fact is None:
          return False
        size = max(abs(fact.lower), abs(fact.upper))
      elif node.op in {"add", "sub", "mul", "min", "max", "floordiv", "mod"} and len(node.args) == 2:
        if node.data is not None:
          return False
        sizes = [magnitudes.get(argument) for argument in node.args]
        if any(size is None for size in sizes) or not self.facts.integer_semantics_modeled(node):
          return False
        if node.op == "mul":
          size = sizes[0] * sizes[1]
        elif node.op in {"floordiv", "mod"}:
          divisor = self.facts.infer(node.args[1])
          if divisor is None or divisor.constant is None or divisor.constant <= 0:
            return False
          size = sizes[0] + divisor.constant
        else:
          # min/max ordering queries also form the operand difference.
          size = sum(sizes)
      else:
        return False
      if size > (1 << 63) - 1 or not self.facts.arithmetic_fits(node):
        return False
      magnitudes[node] = size
      active.remove(id(node))
      return True

    self.total[value] = visit(value)
    visit = None
    return self.total[value]

  def bounds(self, value):
    if value not in self.bound_expressions:
      references = {(node.op, node.data) for node in walk_unique(value) if node.op in {"local", "raw", "symbol"}}
      self.bound_expressions[value] = {
        name if kind == "local" else (kind, name): (I.literal(fact.lower), I.literal(fact.upper))
        for (kind, name), fact in self.facts.bindings.items() if (kind, name) in references
      }
    return self.bound_expressions[value]

  def normalize(self, value):
    if value in self.normalized:
      return self.normalized[value]
    result = self.proofs.query(value, self, self._normalize)
    self.normalized[value] = result
    return result

  def _normalize(self, value):
    if not self.safe(value):
      return None
    if value.op in {"local", "frozen"}:
      alias = self.aliases.lookup(value)
      if alias is not None and alias.type == value.type:
        value = alias
      fact = self.facts.infer(value)
      if fact is not None and fact.constant is not None:
        value = I.Expr(value.type, "literal", data=fact.constant)
      elif value.op == "frozen":
        value = replace(value, op="local")
    args = tuple(self.normalize(argument) for argument in value.args)
    if any(argument is None for argument in args):
      return None
    value = replace(value, args=args) if any(a is not b for a, b in zip(args, value.args)) else value
    value = canonical_integer(simplify_ordered(value, self.bounds(value)))
    return value if self.safe(value) else None

  def range(self, value):
    if value not in self.ranges:
      self.ranges[value] = self._range(value)
    return self.ranges[value]

  def _range(self, value):
    value = self.normalize(value)
    if value is None:
      return None
    endpoints = interval(value, self.bounds(value))
    if endpoints is None or not all(self.safe(endpoint) for endpoint in endpoints):
      return None
    limits = tuple(I.constant(endpoint) for endpoint in endpoints)
    return limits if all(type(limit) is int for limit in limits) else None

  def loop_entry(self, loop, written):
    """The header and induction range must survive every body write."""
    incoming = self.copy().forget(written | {loop.target})
    values = loop.start, loop.stop, loop.step
    if loop.target in written or any(written & self.referenced_scalars(v) for v in values):
      return incoming, None
    start, stop, step = (incoming.normalize(v) for v in values)
    if start is None or stop is None or step is None:
      return incoming, None
    normalized = replace(loop, start=start, stop=stop, step=step)
    return incoming, induction_facts(normalized, incoming.facts)

  def binary(self, operation, first, second):
    # Only intern the expression. Its range and its safety depend on
    # the live bindings and must be discarded together on every write.
    key = operation, first, second
    if key not in self.expressions:
      self.expressions[key] = I.binary(operation, first, second)
    return self.expressions[key]

  def prove_equal(self, first, second):
    # Avoid normalizing offsets with disjoint ranges. This is only
    # a rejection filter; it cannot authorize a missing runtime check.
    left, right = self.facts.infer(first), self.facts.infer(second)
    if left is not None and right is not None and (left.upper < right.lower or right.upper < left.lower):
      return False
    a, b = self.normalize(first), self.normalize(second)
    if a is None or b is None:
      return False
    if I.same_extent(a, b):
      return True
    # Compare a whole family of constants against the same projected
    # interval once, without building N equivalent difference DAGs.
    for constant, other in ((a, b), (b, a)):
      if constant.op == "literal":
        return self.range(other) == (constant.data, constant.data)
    return self.range(self.binary("sub", a, b)) == (0, 0)

  def assign(self, statement):
    value = self.normalize(statement.value)
    fact = None if value is None else self.facts.infer(value)
    dependencies = None if value is None else self.aliases.dependencies(statement.value)
    self.bind(statement.target, fact)
    if dependencies is not None and all(key[1] != statement.target for key, _version in dependencies):
      self.aliases.define(statement.target, value, dependencies)

  def refine(self, condition, *, taken=True):
    """Retain checked integer bounds without treating a fact as a scalar write."""
    additions = self.facts.refinement(condition, taken=taken, native_locals=True)
    if additions:
      self.facts = ValueFacts({**self.facts.bindings, **additions})
      self.invalidate()


def _address_span(scope, view):
  """A conservative element-address span, not a capacity/bounds proof.

  Physical offsets and strides are the ones consumed by pointer emission.
  Holes stay inside the bounding interval, so interleaved views do not gain a
  positive certificate merely because their individual elements are distinct.
  """
  if len(view.shape) != len(view.strides):
    return None
  offset = scope.range(view.offset)
  if offset is None or offset[0] < 0:
    return None
  span = I.literal(1)
  for extent, stride in zip(view.shape, view.strides):
    count, step = scope.range(extent), scope.range(stride)
    if count is None or step is None or count[0] < 0 or step[0] < 0:
      return None
    span = scope.binary("add", span, scope.binary("mul", scope.binary("sub", extent, I.literal(1)), stride))
  count = scope.range(span)
  # Checking the end as well as the difference prevents cancellation from
  # hiding a signed overflow in the actual address-span arithmetic.
  end = scope.range(scope.binary("add", view.offset, span))
  return span if count is not None and count[0] >= 0 and end is not None else None


def _abi_separated(scope, first, second, spans):
  if first.owned or second.owned or scope.abi.get(first.storage) != first.dtype:
    return False
  for view in (first, second):
    if id(view) not in spans:
      spans[id(view)] = _address_span(scope, view)
    if spans[id(view)] is None:
      return False
  for a, b in ((first, second), (second, first)):
    span = spans[id(a)]
    gap = scope.range(scope.binary("sub", scope.binary("sub", b.offset, a.offset), span))
    if gap is not None and gap[0] >= 0:
      return True
  return False


def _separated(scope, first, second, spans):
  if first.storage != second.storage or first.dtype != second.dtype:
    return False
  if not first.owned or not second.owned:
    return _abi_separated(scope, first, second, spans)
  # The root layout and each destination's containment are independent
  # of the other destination. Reuse them only in this group occurrence.
  root_key = ("root", first.storage, first.dtype)
  if root_key not in spans:
    spans[root_key] = _dense_root(scope, first)
  root = spans[root_key]
  if root is None:
    return False
  intervals = []
  for view in (first, second):
    key = ("region", id(view))
    if key not in spans:
      spans[key] = _owned_axes(scope, root, view)
    if spans[key] is None:
      return False
    intervals.append(spans[key])
  for (start_a, width_a, lo_a, end_a), (start_b, width_b, lo_b, end_b) in zip(*intervals):
    # The half-open hulls are already available from the containment
    # proof. Only overlapping hulls need correlated symbolic differences.
    if end_a <= lo_b or end_b <= lo_a:
      return True
    gap = scope.range(scope.binary("sub", scope.binary("sub", start_b, start_a), width_a))
    if gap is not None and gap[0] >= 0:
      return True
    reverse = scope.range(scope.binary("sub", scope.binary("sub", start_a, start_b), width_b))
    if reverse is not None and reverse[0] >= 0:
      return True
  return False


def _dense_root(scope, first):
  root = scope.roots.get(first.storage)
  if (
    root is None
    or not root.owned
    or root.dtype != first.dtype
    or not root.shape
    or len(root.shape) != len(root.strides)
  ):
    return None
  expected = I.literal(1)
  for extent, stride in zip(reversed(root.shape), reversed(root.strides)):
    difference = scope.range(scope.binary("sub", stride, expected))
    if difference != (0, 0):
      return None
    expected = scope.binary("mul", expected, extent)
  if not scope.safe(expected):
    return None
  return root


def _owned_axes(scope, root, view):
  region = view.region
  rank = len(root.shape)
  if region is None or any(
    len(values) != rank
    for values in (
      region.root_shape,
      region.root_strides,
      region.starts,
      region.widths,
      region.steps,
      region.clipped,
      region.exact_starts or region.starts,
    )
  ):
    return None
  if (
    len(region.axes) != len(view.shape)
    or len(view.shape) != len(view.strides)
    or (
      len(set(region.axes)) != len(region.axes)
      or any(type(axis) is not int or not 0 <= axis < rank for axis in region.axes)
    )
  ):
    return None
  if any(step != 1 for step in region.steps):
    return None
  if not all(
    I.same_extent(a, b) for a, b in zip((*region.root_shape, *region.root_strides), (*root.shape, *root.strides))
  ):
    return None
  starts = region.exact_starts or region.starts
  offset = root.offset
  for start, stride in zip(starts, root.strides):
    offset = scope.binary("add", offset, scope.binary("mul", start, stride))
  if not scope.prove_equal(offset, view.offset):
    return None
  widths = [I.literal(1) for _axis in root.shape]
  for axis, extent, stride in zip(region.axes, view.shape, view.strides):
    if not scope.prove_equal(stride, root.strides[axis]):
      return None
    widths[axis] = extent
  axes = []
  for start, width, requested, extent in zip(starts, widths, region.widths, root.shape):
    lower, count = scope.range(start), scope.range(width)
    coverage = scope.range(scope.binary("sub", width, requested))
    remainder = scope.range(scope.binary("sub", scope.binary("add", start, width), extent))
    if (
      lower is None
      or count is None
      or coverage is None
      or remainder is None
      or lower[0] < 0
      or count[0] < 0
      or coverage[1] > 0
      or remainder[1] > 0
    ):
      return None
    axes.append((start, width, lower[0], lower[1] + count[1]))
  return axes


class _CyclicSyntax(Exception):
  pass


def walk_lexical_scopes(kernel, callback):
  """Visit each statement after opaque invalidation, before its own writes.

  Callbacks may query the temporary scope's normalizer/ranges, but must not
  retain or mutate the scope. Shared blocks are visited at every occurrence.
  Allocation identity, required ABI pointers and scalar facts use one common
  lexical invalidation policy for prepared CPU certificates.
  """
  required = {name: value for name, value in kernel.parameters.items() if not getattr(value, "optional", False)}
  bindings = {}
  for name, value in kernel.bindings.items():
    match = (
      re.fullmatch(r"([A-Za-z_]\w*)\.(?:size|stride)\(\d+\)", value.data)
      if (value.op == "raw" and isinstance(value.data, str))
      else None
    )
    if match is not None and match[1] in required:
      bindings[name] = value
  base = ValueFacts.from_kernel(replace(kernel, parameters=required, bindings=bindings)).bindings
  active = set()
  catalog = current()
  effects = ValueEffects(catalog)
  references = {}
  proofs = ScalarProofs(catalog)
  summaries, opacity = {}, {}
  active_syntax = set()

  def new_scope(**kwargs):
    return _Scope(base, effects=effects, references=references, proofs=proofs, **kwargs)
  # The frontend rejects optional/default-None DSL operands; explicitly filter
  # optional annotations too for manually constructed or transformed IR.
  # This records only pointer identity/dtype, never a capacity or nonalias
  # promise between separate arguments. View arithmetic remains authoritative.
  abi = {name: value.dtype for name, value in required.items() if isinstance(value, TensorType)}

  def opaque(statement):
    key = id(statement)
    if key not in opacity:
      result = any(
        catalog.get(value).effects == "unknown"
        or value.op == "raw"
        and not effects.discardable(value)
        or effects.owned_expressions(value) is None
        for value in nodes(statement, skip=(I.Block,))
        if isinstance(value, I.Expr)
      )
      opacity[key] = statement, result
    return opacity[key][1]

  empty = frozenset()
  neutral = empty, empty, empty

  def syntax(value):
    """Scalar assignments, structural writes and allocations for a subtree."""
    if not isinstance(value, (I.Node, tuple, list)):
      return neutral
    key = id(value)
    if key not in summaries:
      if key in active_syntax:
        # Node-identity traversal handles cycles without trusting a partially
        # constructed summary for a shared subtree.
        raise _CyclicSyntax
      active_syntax.add(key)
      try:
        assigned = frozenset((value.target,)) if isinstance(value, (I.Assign, I.For)) else empty
        writes = frozenset(value.targets) if isinstance(value, I.Grid) else (
          frozenset((value.target,)) if isinstance(value, I.TeamReduce) else empty
        )
        allocations = frozenset((value.view.storage,)) if isinstance(value, I.Allocate) else empty
        structural = not isinstance(value, (I.Expr, I.View))
        for item in owned_values(value) if isinstance(value, I.Node) else value:
          child_assigned, child_writes, child_allocations = syntax(item)
          if child_assigned:
            if not isinstance(assigned, set):
              assigned = set(assigned)
            assigned.update(child_assigned)
          if structural and child_writes:
            if not isinstance(writes, set):
              writes = set(writes)
            writes.update(child_writes)
          if structural and child_allocations:
            if not isinstance(allocations, set):
              allocations = set(allocations)
            allocations.update(child_allocations)
        summary = (frozenset(assigned), frozenset(writes), frozenset(allocations)) if (
          assigned or writes or allocations
        ) else neutral
        summaries[key] = value, summary
      finally:
        active_syntax.remove(key)
    return summaries[key][1]

  def summarize(statement):
    try:
      return syntax(statement)
    except _CyclicSyntax:
      writes, allocations = set(), set()
      for value in nodes(statement, skip=(I.Expr, I.View)):
        if isinstance(value, I.Grid):
          writes.update(value.targets)
        elif isinstance(value, I.TeamReduce):
          writes.add(value.target)
        elif isinstance(value, I.Allocate):
          allocations.add(value.view.storage)
      return assigned_scalars(statement), writes, allocations

  def allocations(statement):
    return summarize(statement)[2]

  def writes(statement):
    scalars, writes, _ = summarize(statement)
    return scalars | writes

  def block(body, scope):
    if id(body) in active:
      raise ValueError("cyclic block in CPU partition planning")
    active.add(id(body))
    uncertain = False
    try:
      for statement in body.statements:
        if opaque(statement):
          scope = new_scope()
          uncertain = True
        callback(statement, scope)
        if isinstance(statement, I.Assign):
          scope.assign(statement)
        elif isinstance(statement, I.Allocate):
          scope.abi.pop(statement.view.storage, None)
          scope.roots[statement.view.storage] = statement.view
        elif isinstance(statement, I.BindTile):
          # This retains historical readers; it neither evaluates its value
          # nor rebinds storage (cpp.control handles the same distinction).
          pass
        elif isinstance(statement, I.ElementwiseGroup):
          pass
        elif isinstance(statement, I.Grid):
          written = writes(statement.body)
          coordinates = set(statement.targets)
          incoming = scope.copy().forget(written | coordinates)
          for name, extent in zip(statement.targets, statement.extents, strict=True):
            size = incoming.range(extent)
            if name not in written and size is not None:
              incoming.bind(name, grid_coordinate(size[1]))
          if block(statement.body, incoming):
            scope = new_scope()
            uncertain = True
          else:
            scope.forget(written | coordinates)
          for storage in allocations(statement):
            scope.roots.pop(storage, None)
        elif isinstance(statement, I.For):
          written = writes(statement.body)
          incoming, fact = scope.loop_entry(statement, written)
          incoming.bind(statement.target, fact)
          if block(statement.body, incoming):
            scope = new_scope()
            uncertain = True
          else:
            scope.forget(written | {statement.target})
          for storage in allocations(statement):
            scope.roots.pop(storage, None)
        elif tuple(children(statement)):
          written = writes(statement)
          child_unknown = False
          for child in children(statement):
            incoming = scope.copy()
            if isinstance(statement, I.If) and statement.body is not statement.otherwise:
              incoming.refine(statement.condition, taken=child is statement.body)
            child_unknown |= block(child, incoming.forget(written))
          if child_unknown:
            scope = new_scope()
            uncertain = True
          else:
            scope.forget(written)
            if isinstance(statement, I.If) and not scope.referenced_scalars(statement.condition) & written:
              exits_body = block_has_no_fallthrough(statement.body)
              exits_otherwise = block_has_no_fallthrough(statement.otherwise)
              if exits_body != exits_otherwise:
                scope.refine(statement.condition, taken=exits_otherwise)
          for storage in allocations(statement):
            scope.roots.pop(storage, None)
        elif isinstance(statement, (I.Control, I.Exit, I.TeamReduce)):
          scope = new_scope()
        elif isinstance(statement, I.ReductionGroup):
          scope.forget(writes(statement))
        elif isinstance(statement, I.Assert):
          scope.refine(statement.condition)
        elif not isinstance(
          statement,
          (
            I.Store,
            I.IndexedStore,
            I.Assert,
            I.BindTile,
            I.DeclareState,
            I.UpdateState,
            I.ArchitectureCall,
            I.AMXTile,
            I.SMEVector,
            I.SMEMask,
          ),
        ):
          scope = new_scope()
          uncertain = True
    finally:
      active.remove(id(body))
    return uncertain

  block(kernel.body, new_scope(abi=abi))
  block = syntax = None  # noqa: F811 -- release recursive closures and their IR


def make_partition_collector():
  """Return an occurrence collector and its conservative proof finalizer."""
  proofs, counts, failed = {}, {}, set()

  def collect(statement, scope):
    if not isinstance(statement, I.ElementwiseGroup):
      return
    # Pairwise separation reuses each destination N-1 times. The group
    # holds all views alive. Never share spans across lexical occurrences.
    spans = {}
    occurrence_pairs = set()
    for index, first in enumerate(statement.stores):
      for second in statement.stores[index + 1 :]:
        key = partition_key(statement, first.destination, second.destination)
        if key in occurrence_pairs:
          continue
        occurrence_pairs.add(key)
        counts[key] = counts.get(key, 0) + 1
        if not _separated(scope, first.destination, second.destination, spans):
          failed.add(key)
        proofs[key] = PartitionProof(statement, first.destination, second.destination, counts[key])

  def finish():
    return MappingProxyType({key: proof for key, proof in proofs.items() if key not in failed})

  return collect, finish


def collect_partition_proofs(kernel):
  """Intersect each group/pair proof across every lexical occurrence."""
  collect, finish = make_partition_collector()
  walk_lexical_scopes(kernel, collect)
  return finish()
