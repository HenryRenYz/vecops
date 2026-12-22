# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Shared integer affine decomposition and conservative loop intervals.

Preserve cancellation before taking intervals (i + width - i is width).
Unknown nonlinear expressions remain unproved, never optimistic bounds.
"""

import operator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
from functools import wraps

from ... import _dtype as DT
from .. import ir as I
from .effects import ValueEffects
from .facts import type_range

# One proof query owns its identity/bounds caches. Strong references
# retain both expressions and endpoints until that query exits, preventing id
# reuse. Bounds insertion order and _ordered are part of the key. No facts are
# transferred across a scope, branch, definition environment, catalog, or query.
# Nested operation catalogs get independent caches and restore the outer state.
_metadata_query = ContextVar("vecops_affine_metadata_query", default=None)


class _ScalarNumbers:
  """Hash-cons pure scalar syntax, preserving the exact type and ordered edges.

  These are identities for analysis, never a license to merge execution.
  Unknown operations, data owners and effects remain separate occurrences.
  Only region-local clients with the same lexical inputs may reuse results.
  """
  __slots__ = ("catalog", "clamps", "forms", "inputs", "keys", "rendered", "standard_arithmetic")

  def __init__(self, catalog):
    self.catalog = catalog
    # A plugin can replace a builtin while keeping its name. Direct Python
    # arithmetic is valid only for the standard unguarded integer folds.
    self.standard_arithmetic = all(
      (definition := catalog.definitions.get(name)) is not None
      and definition.fold is fold and definition.fold_guard is None and definition.effects == "none"
      for name, fold in (("add", operator.add), ("sub", operator.sub), ("mul", operator.mul))
    )
    self.inputs = {}
    self.keys = {}
    self.clamps = set()
    self.forms = {}
    self.rendered = {}

  def number(self, value, depth=0):
    # Numbered keys are negative. Identity fallbacks are positive and
    # held alive by the query cache, including all endpoint owners.
    if type(value) is not I.Expr:
      return id(value)
    if (entry := self.inputs.get(value)) is not None:
      return entry
    if (depth >= 96 or len(self.inputs) >= 65536 or type(value.args) is not tuple
        or type(value.type) is not I.ScalarType or value.type.dtype not in (DT.int64, DT.bool_)):
      return id(value)
    # Break cycles and remember opaque subgraphs even when many parents
    # refer to them. Retain the subject until the region exits.
    self.inputs[value] = id(value)
    children = ()
    if value.op in {"raw", "symbol", "local", "frozen", "literal"}:
      valid = type(value.data) in (int, bool) if value.op == "literal" else type(value.data) is str
      if (value.args or not valid or self.catalog.get(value).effects != "none"
          or value.op == "raw" and not ValueEffects._known_raw(value)):
        return id(value)
      key = value.op, value.type, type(value.data), value.data
    elif (value.op in {"add", "sub", "mul", "min", "max", "mod", "floordiv", "ceildiv", "where",
                        "eq", "ne", "lt", "le", "gt", "ge", "and", "or", "not"}
          and value.data is None and self.catalog.get(value).effects == "none"):
      children = tuple(self.number(a, depth + 1) for a in value.args)
      if any(child >= 0 for child in children):
        return id(value)
      key = value.op, value.type, children
    else:
      return id(value)
    number = self.keys.setdefault(key, -1 - len(self.keys))
    if value.op in {"min", "max"} or any(n in self.clamps for n in children):
      self.clamps.add(number)
    self.inputs[value] = number
    return number

  def linear(self, value):
    """An ordered sparse sum over symbol numbers, with no lexical facts.

    Keep the first surviving representative of each symbol. Never traverse
    two paths to the same subexpression twice. Check each prefix before
    cancellation, retaining the ordinary checked path on overflow.
    """
    number = self.number(value)
    if number >= 0 or not self.standard_arithmetic:
      return None
    if number not in self.forms:
      self.forms[number] = self._linear(value, number)
    return self.forms[number]

  def _linear(self, value, number):
    if value.type.dtype != DT.int64:
      return None
    if value.op == "literal":
      if value.type.weak and type(value.data) is int and -(1 << 63) <= value.data < 1 << 63:
        return value.data, {}
      return None
    if value.op in {"local", "raw", "symbol", "frozen"} and type(value.data) is str and not value.type.weak:
      return 0, {number: (value, 1)}
    if value.op not in {"add", "sub", "mul"} or len(value.args) != 2:
      return None
    left, right = map(self.linear, value.args)
    if left is None or right is None or not (left[1] or right[1]):
      # Leave literal folding, including strong provenance, to the catalog.
      return None
    if value.op == "mul":
      if left[1] and right[1]:
        return None
      if left[1]:
        left, right = right, left
      scale = left[0]
      offset = scale * right[0]
      terms = {k: (x, scale * c) for k, (x, c) in right[1].items() if scale}
    else:
      scale = 1 if value.op == "add" else -1
      offset = left[0] + scale * right[0]
      terms = left[1].copy()
      for key, (expr, coefficient) in right[1].items():
        first, old = terms.get(key, (expr, 0))
        total = old + scale * coefficient
        if total:
          terms[key] = first, total
        else:
          del terms[key]
    if (len(terms) > 64 or not -(1 << 63) <= offset < 1 << 63
        or any(not -(1 << 63) <= factor < 1 << 63 for _, factor in terms.values())):
      return None
    return offset, terms

  def project(self, value, bounds, upper):
    """Evaluate a bounded linear objective without building an Expr per edge.

    Only independent literal coordinates enter this path. A residual symbol,
    dependent bound or typed endpoint goes through the ordered projector.
    """
    form = self.linear(value)
    if form is None or not form[1]:
      return None
    result, terms = form
    for term, factor in terms.values():
      name = metadata_reference(term)
      pair = bounds.get(name) if name is not None else None
      if pair is None:
        return None
      endpoint = pair[upper != (factor < 0)]
      if (type(endpoint) is not I.Expr or type(endpoint.type) is not I.ScalarType
          or not endpoint.type.weak or endpoint.type.dtype != DT.int64):
        return None
      n = I.constant(endpoint)
      if type(n) is not int or not -(1 << 63) <= n < 1 << 63:
        return None
      product = factor * n
      result += product
      if not -(1 << 63) <= product < 1 << 63 or not -(1 << 63) <= result < 1 << 63:
        return None
    return I.literal(result)

  def normalize(self, value):
    number = self.number(value)
    if number in self.rendered:
      return self.rendered[number]
    form = self.linear(value)
    if form is None:
      return None
    offset, terms = form
    result = I.literal(offset) if offset or not terms else None
    for term, factor in terms.values():
      part = term if factor == 1 else I.binary("mul", I.literal(factor), term)
      result = part if result is None else I.binary("add", result, part)
    self.rendered[number] = result
    return result


class _ScalarDAG:
  """Region-local numbering of frozen scalar expressions and their free names.

  Children have smaller indices than their parents. Different roots reuse
  shared subgraphs, independent of the particular loop bounds being queried.
  Only ordinary argument edges are indexed. A definition, opaque owner,
  cycle or budget overflow uses the full reachability traversal instead.
  """

  __slots__ = ("domains", "ids", "inputs", "references", "terms")

  def __init__(self):
    self.ids = {}
    self.inputs = []
    self.references = []
    self.domains = {}
    self.terms = _IntegerTermKeys()

  def index(self, value, depth=0):
    identity = id(value)
    if identity in self.ids:
      return self.ids[identity]
    if (depth >= 96 or len(self.inputs) >= 65536 or type(value) is not I.Expr
        or type(value.args) is not tuple or not isinstance(value.type, I.ScalarType)
        or isinstance(value.data, (I.Node, tuple, list))):
      return None
    if value.op in {"local", "frozen"} and not isinstance(value.data, str):
      return None
    name = value.data if value.op == "frozen" else metadata_reference(value)
    names = frozenset() if name is None else frozenset((name,))
    for child in value.args:
      number = self.index(child, depth + 1)
      if number is None:
        return None
      other = self.references[number]
      if other:
        names = names | other if names else other
        if len(names) > 64:
          return None
    number = len(self.inputs)
    self.inputs.append(value)
    self.references.append(names)
    self.ids[identity] = number
    return number

  def _dependencies(self, bounds, domain):
    # In scope order both endpoints may mention only earlier coordinates.
    # A single forward pass computes transitive dependencies for every root.
    masks = {}
    for i, (name, lo, hi) in enumerate(domain):
      if lo >= 0 or hi >= 0:
        return None
      mask = 1 << i
      for endpoint in bounds[name]:
        index = self.index(endpoint)
        if index is None:
          return None
        for ref in self.references[index]:
          if ref in bounds:
            if ref not in masks:
              return None
            mask |= masks[ref]
      masks[name] = mask
    return masks

  def project_bounds(self, value, bounds, domain, *, clamps):
    """Return a strict numeric subproblem, never an execution domain."""
    if domain not in self.domains:
      if len(self.domains) >= 4096:
        return None
      self.domains[domain] = self._dependencies(bounds, domain)
    masks = self.domains[domain]
    if masks is None or (index := self.index(value)) is None:
      return None
    keep = 0
    for name in self.references[index]:
      keep |= masks.get(name, 0)
    # Ordered clamp folding distinguishes an empty environment from an
    # unrelated nonempty one. Preserve that distinction for invariant arms.
    if keep == (1 << len(domain)) - 1 or (not keep and clamps):
      return None
    return {name: pair for i, (name, pair) in enumerate(bounds.items()) if keep & (1 << i)}


@contextmanager
def metadata_queries(*, region=True, reuse=False, context=None):
  """Share pure DAG queries in one analysis of frozen input expressions.

  Every key retains its own ordered bounds and direction. In particular this
  never memoizes lexical facts or the success of a memory obligation.
  """
  from ..operations import current

  outer = _metadata_query.get()
  if reuse and outer is not None and outer.get("region") and outer["catalog"] is current():
    yield
    return
  catalog = current()
  # Share only syntax and pure, fully numbered obligations across passes.
  # Identity fallbacks and dependency graphs belong to one analysis.
  regions = getattr(context, "regions", None)
  pool = regions.get(metadata_queries) if regions is not None else None
  if pool is None or pool["numbers"].catalog is not catalog or len(pool["numbers"].inputs) >= 60000:
    pool = {"numbers": _ScalarNumbers(catalog), "interval": {}, "ordered": {}, "order": {},
            "canonical": {}, "reduced": {}, "comparisons": {}}
    if regions is not None:
      regions[metadata_queries] = pool
  token = _metadata_query.set({
    "catalog": catalog, "region": region, "dag": _ScalarDAG(), "numbers": pool["numbers"],
    "pool": pool if regions is not None else None, "changes": {},
    "interval": {}, "ordered": {}, "order": {}, "canonical": {},
    "reduced": pool["reduced"], "comparisons": pool["comparisons"],
  })
  try:
    yield
  finally:
    _metadata_query.reset(token)


def _query_cached(kind, *, clamps_only=False, project=False):
  def decorate(function):
    @wraps(function)
    def query(value, bounds, **options):
      from ..operations import current

      state = _metadata_query.get()
      catalog = current()
      token = None
      if state is None or state["catalog"] is not catalog:
        state = {"catalog": catalog, "interval": {}, "ordered": {}, "order": {}, "canonical": {}}
        token = _metadata_query.set(state)
      try:
        numbers = state.get("numbers")
        key_for = numbers.number if numbers is not None else id
        subject = key_for(value)
        if clamps_only and numbers is not None and subject < 0 and subject not in numbers.clamps:
          return value
        endpoints = tuple((name, pair[0], pair[1]) for name, pair in bounds.items())
        key = (subject, tuple((name, key_for(lo), key_for(hi)) for name, lo, hi in endpoints),
               tuple(sorted(options.items())))
        pool = state.get("pool")
        pure = pool is not None and subject < 0 and all(lo < 0 and hi < 0 for _, lo, hi in key[1])
        cache = pool[kind] if pure else state[kind]
        if key in cache:
          return cache[key][2]
        if kind == "interval" and len(cache) >= 65536:
          # The shared table is a space bound, not a budget for subsequent
          # independent obligations in the same region.
          if state.get("region"):
            with metadata_queries(region=False):
              return query(value, bounds, **options)
          return None
        # Probe the full ordered key first. Only pure numeric queries may
        # delegate a miss, with their original direction and proof options.
        # Domain emptiness, reachability and access checks stay with callers.
        reduced = None
        if project and numbers is not None and subject < 0 and 1 < len(bounds) <= 64:
          reduced = state["dag"].project_bounds(value, bounds, key[1], clamps=subject in numbers.clamps)
        if reduced is not None:
          result = query(value, reduced, **options)
        else:
          result = function(value, bounds, **options)
        if len(cache) < 65536:
          cache[key] = value, endpoints, result
        return result
      finally:
        if token is not None:
          _metadata_query.reset(token)

    return query

  return decorate


def metadata_reference(value):
  """Induction names and immutable ABI metadata use distinct namespaces."""
  if value.op == "local":
    return value.data
  if value.op in {"raw", "symbol"} and isinstance(value.data, str):
    return value.op, value.data
  return None


def positive_extent(value, catalog, names=frozenset()):
  """Strictly positive metadata, including products of native extents.

  Unknown parameters and subtraction/division remain unproved. As with all
  shape arithmetic, callers must separately validate representable extents.
  """
  from ..operations import Trait

  visited = {}

  def prove(expr):
    key = id(expr)
    if key not in visited:
      constant = I.constant(expr)
      visited[key] = (
        type(constant) is int and constant > 0
        or catalog.has(expr, Trait.POSITIVE_EXTENT)
        or expr.op in {"local", "frozen"} and expr.data in names
        or expr.op in {"mul", "min"} and all(prove(v) for v in expr.args)
        or expr.op == "max" and any(prove(v) for v in expr.args)
        or expr.op == "where" and all(prove(v) for v in expr.args[1:])
      )
    return visited[key]

  return prove(value)


def nonnegative_extent(value, catalog):
  """Prove the sign of an invariant size factor without a numeric lower bound."""
  literal = I.constant(value)
  if type(literal) is int:
    return literal >= 0
  if positive_extent(value, catalog):
    return True
  if value.op in {"floordiv", "ceildiv"}:
    return nonnegative_extent(value.args[0], catalog) and positive_extent(value.args[1], catalog)
  return False


def expand_definitions(value, definitions, seen=frozenset()):
  """Expand argument-edge definitions without copying untouched metadata.

  Preserve existing reader/capture identities. A query-local memo retains the
  original and result together and distinguishes excluded definition sets;
  shared DAG edges reuse one rewritten expression without leaking scope facts.
  Shape/provenance data remains opaque, as in the original substitution.
  """
  if not definitions:
    return value
  return _expand_definitions(value, definitions, frozenset(seen), {})


def _expand_definitions(value, definitions, seen, memo):
  key = id(value), seen
  if key in memo:
    return memo[key][1]
  if value.op in {"local", "frozen"} and value.data in definitions and value.data not in seen:
    result = _expand_definitions(definitions[value.data], definitions, seen | {value.data}, memo)
  else:
    arguments = tuple(_expand_definitions(a, definitions, seen, memo) for a in value.args)
    result = value if all(a is b for a, b in zip(arguments, value.args)) else replace(value, args=arguments)
  memo[key] = value, result
  return result


def affine(value, variables, definitions, seen=frozenset()):
  """Decompose a shared DAG once per definition path and variable set."""
  return _affine_cached(value, variables, definitions, seen, {})


def _affine_cached(value, variables, definitions, seen, memo):
  key = value, seen
  if key not in memo:
    memo[key] = _affine(value, variables, definitions, seen, memo)
  return memo[key]


def _affine(value, variables, definitions, seen, memo):
  """Return integer variable coefficients and an invariant remainder."""
  if value.op in {"local", "frozen"} and value.data in definitions and value.data not in seen:
    return _affine_cached(definitions[value.data], variables, definitions, seen | {value.data}, memo)
  reference = metadata_reference(value)
  if reference is not None and reference in variables:
    return {reference: 1}, I.literal(0)
  if value.op in {"add", "sub"}:
    left, right = (_affine_cached(a, variables, definitions, seen, memo) for a in value.args)
    if left is None or right is None:
      return None
    sign = 1 if value.op == "add" else -1
    coefficients = dict(left[0])
    for name, factor in right[0].items():
      coefficients[name] = coefficients.get(name, 0) + sign * factor
    return {k: v for k, v in coefficients.items() if v}, I.binary(value.op, left[1], right[1])
  if value.op == "mul":
    for constant, operand in (value.args, value.args[::-1]):
      factor = I.constant(constant)
      if type(factor) is int:
        result = _affine_cached(operand, variables, definitions, seen, memo)
        if result is not None:
          return {k: v * factor for k, v in result[0].items()}, I.binary("mul", result[1], constant)
  if affine_contains(value, variables, definitions, seen):
    return None
  return {}, expand_definitions(value, definitions, seen)


def affine_contains(value, variables, definitions, seen=frozenset()):
  """Find a referenced variable in one expression/definition graph query.

  This is existential reachability, not a context-dependent value rewrite.
  Visit each expression once: keeping every ancestor-definition set in a memo
  key expands an acyclic SSA diamond exponentially. The caller's initial
  ``seen`` still excludes those definition edges; internal cycles are bounded
  by expression identity. Data-owned shape/provenance nodes remain edges too.
  """
  if not variables:
    return False
  if not definitions:
    if not value.args and value.op == "literal" and not isinstance(value.data, (I.Node, tuple, list)):
      return False
    state = _metadata_query.get()
    if state is not None and (dag := state.get("dag")) is not None:
      number = dag.index(value)
      if number is not None:
        return not dag.references[number].isdisjoint(variables)
  from ..ir.traversal import nodes

  visited, data_seen, pending = set(), set(), [value]
  while pending:
    current = pending.pop()
    if id(current) in visited:
      continue
    visited.add(id(current))
    reference = metadata_reference(current)
    if (
      reference is not None
      and reference in variables
      or current.op in {"local", "frozen"}
      and current.data in variables
    ):
      return True
    if current.op in {"local", "frozen"} and current.data in definitions and current.data not in seen:
      if current.args:
        # Frontend references are leaves. Preserve the older path-dependent
        # fallback semantics for independently constructed non-leaf references.
        return _affine_contains_nonleaf(value, variables, definitions, seen, {})
      # Preserve definition substitution: a bound local's own args/data do
      # not replace the definition selected by the caller.
      pending.append(definitions[current.data])
    else:
      pending.extend(current.args)
      if isinstance(current.data, (I.Node, tuple, list)):
        pending.extend(node for node in nodes(current.data, data_seen) if isinstance(node, I.Expr))
  return False


def _affine_contains_nonleaf(value, variables, definitions, seen, memo):
  key = id(value), seen
  if key in memo:
    return memo[key]
  reference = metadata_reference(value)
  if reference is not None and reference in variables or value.op in {"local", "frozen"} and value.data in variables:
    result = True
  elif value.op in {"local", "frozen"} and value.data in definitions and value.data not in seen:
    result = _affine_contains_nonleaf(definitions[value.data], variables, definitions, seen | {value.data}, memo)
  else:
    from ..ir.traversal import nodes

    result = any(_affine_contains_nonleaf(a, variables, definitions, seen, memo) for a in value.args) or any(
      isinstance(a, I.Expr) and _affine_contains_nonleaf(a, variables, definitions, seen, memo)
      for a in nodes(value.data)
    )
  memo[key] = result
  return result


def interval(value, bounds, *, _ordered=True):
  """Inclusive bounds in loop-invariant metadata, or None if unproved."""
  from ..operations import current

  outer = _metadata_query.get()
  if outer is not None and outer.get("region") and outer["catalog"] is current():
    # The region key includes direction and ordered bounds; a full table
    # already falls back to a fresh per-query budget in _query_cached.
    lo = interval_endpoint(value, bounds, upper=False, _ordered=_ordered)
    if lo is None:
      return None
    hi = interval_endpoint(value, bounds, upper=True, _ordered=_ordered)
    return None if hi is None else (lo, hi)

  catalog = current()
  state = {"catalog": catalog, "interval": {}, "ordered": {}, "order": {}, "canonical": {}}
  token = _metadata_query.set(state)
  try:
    lo = interval_endpoint(value, bounds, upper=False, _ordered=_ordered)
    if lo is None:
      return None
    # Share exact ordering and normalization work. Each direction keeps the
    # same search budget as a standalone endpoint query.
    state["interval"].clear()
    hi = interval_endpoint(value, bounds, upper=True, _ordered=_ordered)
  finally:
    _metadata_query.reset(token)
  return None if hi is None else (lo, hi)


def _unit_changes(value, name, memo):
  """Bounds on f(x + 1) - f(x), with all other coordinates fixed."""
  if value in memo:
    return memo[value]
  changes = None
  if metadata_reference(value) == name or value.op == "frozen" and value.data == name:
    changes = (1, 1)
  elif not affine_contains(value, {name}, {}):
    changes = (0, 0)
  elif value.op in {"add", "sub", "min", "max"}:
    left, right = (_unit_changes(arg, name, memo) for arg in value.args)
    if left is not None and right is not None:
      if value.op == "add":
        changes = left[0] + right[0], left[1] + right[1]
      elif value.op == "sub":
        changes = left[0] - right[1], left[1] - right[0]
      else:
        # Both a minimum and a maximum move by at least the least change
        # and at most the greatest change among their arms.
        changes = min(left[0], right[0]), max(left[1], right[1])
  elif value.op == "mul":
    for factor, arg in (value.args, value.args[::-1]):
      multiplier = I.constant(factor)
      if type(multiplier) is int:
        inner = _unit_changes(arg, name, memo)
        if inner is not None:
          changes = tuple(sorted((multiplier * inner[0], multiplier * inner[1])))
        break
  elif value.op in {"floordiv", "ceildiv"}:
    numerator, denominator = value.args
    divisor = I.constant(denominator)
    if type(divisor) is int and divisor > 0:
      inner = _unit_changes(numerator, name, memo)
      if inner is not None:
        # A quotient may cross a remainder boundary. When the numerator's
        # change is a multiple of the divisor the change is exact.
        changes = inner[0] // divisor, -(-inner[1] // divisor)
    elif not affine_contains(denominator, {name}, {}):
      from ..operations import current

      if positive_extent(denominator, current()):
        inner = _unit_changes(numerator, name, memo)
        if inner is not None:
          changes = min(0, inner[0]), max(0, inner[1])
  memo[value] = changes
  return changes


def _replace_coordinate(value, name, endpoint, memo):
  if value not in memo:
    if metadata_reference(value) == name or value.op == "frozen" and value.data == name:
      result = endpoint
    else:
      state = _metadata_query.get()
      if state is not None and (dag := state.get("dag")) is not None:
        index = dag.index(value)
        if index is not None and name not in dag.references[index]:
          memo[value] = value
          return value
      args = tuple(_replace_coordinate(arg, name, endpoint, memo) for arg in value.args)
      result = value if all(a is b for a, b in zip(args, value.args)) else replace(value, args=args)
    memo[value] = result
  return memo[value]


@_query_cached("interval", project=True)
def interval_endpoint(value, bounds, *, upper, _ordered=True):
  """Prove one endpoint, eliminating nested induction variables in scope order."""
  numbers = _metadata_query.get().get("numbers")
  if numbers is not None and bounds and value.op in {"add", "sub", "mul"}:
    projected = numbers.project(value, bounds, upper)
    if projected is not None:
      return projected
  # Simplify the input ordering once. During projection, keep a clamp as one
  # term so substituting a nested bound cannot duplicate both of its arms at
  # every level. Canonicalization still cancels matching affine terms.
  value = canonical_integer(simplify_ordered(value, bounds) if _ordered else value, distribute=False)
  if not bounds or not affine_contains(value, bounds, {}):
    return value

  def bound(operand, ranges=bounds, *, high=upper):
    return interval_endpoint(operand, ranges, upper=high, _ordered=False)

  # A linear form over independent intervals needs one substitution per
  # coefficient. Correlated endpoints must be substituted from inner to
  # outer and only for the requested direction.
  linear = affine(value, bounds, {})
  if linear is not None:
    coefficients, result = linear
    if not any(affine_contains(endpoint, bounds, {}) for pair in bounds.values() for endpoint in pair):
      for name, factor in coefficients.items():
        result = I.binary("add", result, I.binary("mul", I.literal(factor), bounds[name][upper != (factor < 0)]))
      return result
  for name in reversed(bounds):
    if not affine_contains(value, {name}, {}):
      continue
    if linear is not None:
      partial = affine(value, {name}, {})
      coefficient, rest = partial[0].get(name, 0), partial[1]
      endpoint = bounds[name][upper != (coefficient < 0)]
      result = I.binary("add", rest, I.binary("mul", I.literal(coefficient), endpoint))
    else:
      # Local sensitivity depends on syntax and the coordinate only.
      # Share unchanged subgraphs across endpoint and ordering queries.
      tables = _metadata_query.get().get("changes")
      changes = _unit_changes(value, name, tables.setdefault(name, {}) if tables is not None else {})
      if changes is None or changes[0] < 0 < changes[1]:
        # An unresolved inner coordinate can reintroduce an outer name
        # through its bounds. Preserve the scope when decomposing below.
        break
      endpoint = bounds[name][upper != (changes[0] < 0)]
      result = _replace_coordinate(value, name, endpoint, {})
    remaining = {key: pair for key, pair in bounds.items() if key != name}
    if affine_contains(result, {name}, {}):
      return None
    return bound(result, remaining)

  if value.op == "where":
    endpoints = tuple(bound(arm) for arm in value.args[1:])
    if all(endpoint is not None for endpoint in endpoints):
      return I.binary("max" if upper else "min", *endpoints)
  if value.op in {"min", "max", "add", "sub"}:
    lhs = bound(value.args[0])
    rhs = bound(value.args[1], high=upper != (value.op == "sub"))
    return None if lhs is None or rhs is None else I.binary(value.op, lhs, rhs)
  if value.op in {"floordiv", "ceildiv", "mod", "mul"}:
    from ..operations import current

    if value.op in {"floordiv", "ceildiv", "mod"}:
      arg, divisor = value.args
      if not affine_contains(divisor, bounds, {}) and positive_extent(divisor, current()):
        endpoint = bound(arg)
        if endpoint is None:
          return None
        if value.op == "mod":
          return I.binary("sub", divisor, I.literal(1)) if upper else I.literal(0)
        return I.binary(value.op, endpoint, divisor)
    else:
      for index, factor in enumerate(value.args):
        literal = I.constant(factor)
        if type(literal) is int or (
          not affine_contains(factor, bounds, {}) and nonnegative_extent(factor, current())
        ):
          endpoint = bound(value.args[1 - index], high=upper != (type(literal) is int and literal < 0))
          return None if endpoint is None else I.binary("mul", factor, endpoint)
  return None


def logical_join(op, left, right):
  identity = op == "and"
  for constant, other in ((left, right), (right, left)):
    value = I.constant(constant)
    if type(value) is bool:
      return other if value == identity else constant
  return I.binary(op, left, right)


_DIRECTION_REVERSED = {"lt": "gt", "le": "ge", "gt": "lt", "ge": "le"}


def compare_zero(value, op, *, distribute=True):
  """Compare a normalized signed bound with zero, retaining lattice facts."""
  value = canonical_integer(value, distribute=distribute)
  state = _metadata_query.get()
  if state is not None and (numbers := state.get("numbers")) is not None:
    from ..operations import current

    if numbers.catalog is current() and (subject := numbers.number(value)) < 0:
      comparisons = state["comparisons"]
      key = subject, op
      if key in comparisons:
        return comparisons[key]
      result = _compare_normalized(value, op)
      if len(comparisons) < 65536:
        comparisons[key] = result
      return result
  return _compare_normalized(value, op)


def _compare_normalized(operand, relation):
  if relation in _DIRECTION_REVERSED:
    if operand.op in {"min", "max"}:
      both = (operand.op == "min") == (relation in {"ge", "gt"})
      return logical_join("and" if both else "or", *(_compare_normalized(arm, relation) for arm in operand.args))
    if operand.op == "mul":
      for factor, term in (operand.args, operand.args[::-1]):
        coefficient = I.constant(factor)
        if type(coefficient) is int and coefficient:
          direction = _DIRECTION_REVERSED[relation] if coefficient < 0 else relation
          proof = _compare_normalized(term, direction)
          # Keep potential checked multiplication in a residual predicate.
          # A proved sign does not need to evaluate the product.
          if type(I.constant(proof)) is bool:
            return proof
          break
  return I.binary(relation, operand, I.literal(0))


def _one_sided_limits(value, upper, budget):
  # An upper endpoint min(a, b) can be replaced by either a or b. The
  # dual rule applies to a lower endpoint. Traverse only affine contexts
  # so these alternatives remain valid bounds on the original endpoint.
  if budget[0] == 0:
    return
  budget[0] -= 1
  if value.op == ("min" if upper else "max"):
    yield from reversed(value.args)
  elif value.op in {"add", "sub"}:
    lhs, rhs = value.args
    yield from (I.binary(value.op, arm, rhs) for arm in _one_sided_limits(lhs, upper, budget))
    yield from (I.binary(value.op, lhs, arm) for arm in _one_sided_limits(rhs, upper != (value.op == "sub"), budget))
  elif value.op == "mul":
    for factor, operand in (value.args, value.args[::-1]):
      coefficient = I.constant(factor)
      if type(coefficient) is int and coefficient:
        yield from (
          I.binary("mul", factor, arm) for arm in _one_sided_limits(operand, upper != (coefficient < 0), budget)
        )
        break


def _prove_correlated_sign(value, op, bounds):
  """Prove a signed comparison by choosing a sufficient endpoint facet.

  Cancel the selected facet against the objective before eliminating an
  outer variable. Flattening every clamp first can split an invariant
  clipped extent into several terms and hide identical occurrences.
  """
  upper = op in {"lt", "le"}
  attempts, terms_budget = 16, [64]

  def prove(expression, ranges, *, projected=False):
    nonlocal attempts
    if attempts == 0:
      return False
    attempts -= 1
    if projected:
      # Keep both occurrences of a shared clipped extent intact until the
      # selected facet cancels them. Distributing the clamp here can hide
      # that equality before the next outer coordinate is eliminated.
      known = I.constant(compare_zero(expression, op, distribute=False))
      if type(known) is bool:
        return known
    for name in reversed(ranges):
      if not affine_contains(expression, {name}, {}):
        continue
      partial = affine(expression, {name}, {})
      if partial is None:
        return False
      terms, rest = partial
      coefficient = terms.get(name, 0)
      remaining = {key: pair for key, pair in ranges.items() if key != name}
      if not coefficient:
        return prove(rest, remaining, projected=projected)
      direction = upper != (coefficient < 0)
      endpoint = ranges[name][direction]
      if affine_contains(endpoint, bounds.keys() - remaining.keys(), {}):
        return False
      for edge in _one_sided_limits(endpoint, direction, terms_budget):
        candidate = I.binary("add", rest, I.binary("mul", I.literal(coefficient), edge))
        if prove(candidate, remaining, projected=True):
          return True
        if attempts == 0:
          return False
      candidate = I.binary("add", rest, I.binary("mul", I.literal(coefficient), endpoint))
      return prove(candidate, remaining, projected=projected)
    return False

  return prove(value, bounds)


@_query_cached("order", project=True)
def prove_order(value, bounds, *, op, correlated=True):
  """Prove one direction without invoking ordered simplification recursively."""
  upper = op in {"lt", "le"}
  endpoint = interval_endpoint(value, bounds, upper=upper, _ordered=False)
  if endpoint is not None and I.constant(compare_zero(endpoint, op)) is True:
    return True
  return correlated and bool(bounds) and _prove_correlated_sign(value, op, bounds)


@_query_cached("ordered", project=True, clamps_only=True)
def simplify_ordered(value, bounds):
  """Remove metadata clamps already implied by an induction domain.

  Do this before separating a subtraction into independent intervals. The
  exact clipped origin max(0, min(i, extent)) is i when 0 <= i < extent;
  forgetting that equality loses the correlation with the tail length.
  Unknown/nonlinear orders stay untouched.
  """
  arguments = tuple(simplify_ordered(a, bounds) for a in value.args)
  if any(a is not b for a, b in zip(arguments, value.args)):
    value = replace(value, args=arguments)
  if value.op not in {"min", "max"} or not bounds:
    return value
  difference = I.binary("sub", *value.args)
  # Test each direction independently: a proven result needs only one bound.
  if prove_order(difference, bounds, op="le", correlated=False):
    return value.args[value.op == "max"]
  if prove_order(difference, bounds, op="ge", correlated=False):
    return value.args[value.op == "min"]
  return value



_integer_term_keys = object()


class _IntegerTermKeys:
  """Compact structural keys within one canonical integer traversal.

  Unlike lexical CSE keys, named affine symbols deliberately compare by their
  namespace and spelling. Effectful/opaque terms retain identity. Interning
  child numbers avoids recursively hashing a shared DAG as an expanded tree.
  Inputs remain strongly owned within one catalog and analysis region.
  These keys carry no facts between proof environments.
  """

  def __init__(self):
    from ..operations import current

    self.catalog = current()
    self.inputs, self.numbers = {}, {}

  def key(self, expression):
    identity = id(expression)
    if identity in self.inputs:
      return self.inputs[identity][1]
    if expression.op in {"raw", "symbol", "local", "frozen"}:
      signature = expression.op, expression.data, expression.type.dtype
    elif expression.op in {"literal", "min", "max", "streaming_lanes"}:
      signature = expression.op, expression.data, expression.type.dtype, tuple(self.key(a) for a in expression.args)
    elif expression.data is None and self.catalog.get(expression).effects == "none":
      signature = expression.op, expression.type.dtype, tuple(self.key(a) for a in expression.args)
    else:
      signature = identity
    number = self.numbers.setdefault(signature, len(self.numbers))
    self.inputs[identity] = expression, number
    return number


def ordered_select(value):
  """Recognize a scalar integer selection of its two comparison operands."""
  if value.op != 'where' or type(value.type) is not I.ScalarType or not value.type.dtype.is_signed_integer:
    return value
  predicate, yes, no = value.args
  if predicate.op not in {'lt', 'le', 'gt', 'ge'}:
    return value
  left, right = predicate.args
  if any(arg.type != value.type for arg in (left, right, yes, no)):
    return value
  direct = I.same_expr(left, yes) and I.same_expr(right, no)
  reverse = I.same_expr(left, no) and I.same_expr(right, yes)
  if direct or reverse:
    return I.binary('min' if (predicate.op in {'lt', 'le'}) == direct else 'max', yes, no)
  return value


def canonical_integer(value, *, distribute=True, _memo=None):
  """Normalize pure integer metadata sums without touching floating DAGs.

  Proofs can keep clamps as terms to cancel repeated operands before
  distributing an additive expression into separate lattice arms.
  """
  if not value.args and value.op in {"literal", "local", "symbol", "raw", "frozen"}:
    return value
  shared = None
  identity = id(value)
  shared_key = identity, distribute
  if _memo is None:
    from ..operations import current

    state = _metadata_query.get()
    if state is not None and state["catalog"] is current():
      shared = state["canonical"]
      if (numbers := state.get("numbers")) is not None:
        shared_key = numbers.number(value), distribute
        if shared_key[0] < 0 and state.get("pool") is not None:
          shared = state["pool"]["canonical"]
      if shared_key in shared:
        return shared[shared_key][1]
  # Each traversal has its own recursive memo. Canonicalization is not
  # idempotent: a returned expression may simplify further on a later call.
  # Only exact top-level inputs may be shared across traversals; recursive
  # result->result entries must never promise cross-traversal fixed points.
  memo = {} if _memo is None else _memo
  if identity in memo:
    return memo[identity][1]
  result = _canonical_integer(value, memo, distribute)
  # Retain the original too: synthesized temporary Exprs can otherwise lose
  # their last reference and have an id reused during this same traversal.
  memo[identity] = value, result
  memo[id(result)] = result, result
  if shared is not None and len(shared) < 65536:
    shared[shared_key] = value, result
  return result


def _canonical_integer(value, memo, distribute):
  if not isinstance(value.type, I.ScalarType) or not (value.type.dtype.is_signed_integer or value.type.dtype == DT.bool_):
    return value
  if value.op in {"add", "sub", "mul"}:
    state = _metadata_query.get()
    if state is not None and (numbers := state.get("numbers")) is not None:
      from ..operations import current

      if numbers.catalog is current() and (result := numbers.normalize(value)) is not None:
        return result
  arguments = tuple(canonical_integer(a, distribute=distribute, _memo=memo) for a in value.args)
  if any(a is not b for a, b in zip(arguments, value.args)):
    value = replace(value, args=arguments)
  if value.op == 'where':
    return ordered_select(value)
  if len(arguments) == 2 and all(a.op == "literal" for a in arguments):
    from ..operations import current

    if current().get(value).fold is not None:
      try:
        # Reuse the operation registry's folds/promotion, including comparisons
        # and quotient/remainder after a captured length became a literal.
        candidate = I.binary(value.op, *arguments)
        if value.op == "broadcast_dim":
          limits = type_range(value.type.dtype)
          if (candidate.op == "literal" and limits is not None and value.type.dtype != DT.bool_
              and candidate.type.dtype == value.type.dtype and type(candidate.data) is int
              and limits.lower <= candidate.data <= limits.upper):
            candidate = I.Expr(value.type, "literal", data=candidate.data)
          else:
            candidate = value
        value = candidate
      except (ArithmeticError, ValueError):
        # Keep invalid arithmetic/shape checks for their original path. A
        # dead branch is not permission to raise its runtime failure early.
        pass
  if value.type.dtype == DT.bool_:
    return value
  if distribute and value.op == "sub" and value.args[0].op in {"min", "max"}:
    first, second = value.args
    for index, operand in enumerate(first.args):
      if I.same_expr(operand, second):
        return I.binary(
          first.op, I.literal(0), canonical_integer(I.binary("sub", first.args[1 - index], second), _memo=memo)
        )
  if value.op not in {"add", "sub", "mul"}:
    return value
  # Memoize a pure reduction *after* visiting children. Traversal-local
  # result aliases are not fixed points and must never enter this table.
  # Distribution synthesizes further memo-sensitive queries. Keep it local.
  state = _metadata_query.get()
  if state is not None and (numbers := state.get("numbers")) is not None:
    from ..operations import current

    if numbers.catalog is current() and numbers.standard_arithmetic:
      number = numbers.number(value)
      if number < 0 and (not distribute or number not in numbers.clamps):
        key = number, distribute
        reduced = state["reduced"]
        if key in reduced:
          return reduced[key]
        result = _reduce_sum(value, memo, distribute)
        if len(reduced) < 65536:
          reduced[key] = result
        return result
  return _reduce_sum(value, memo, distribute)


def _reduce_sum(value, memo, distribute):
  constants, terms = 0, {}

  if _integer_term_keys not in memo:
    state = _metadata_query.get()
    dag = state.get("dag") if state is not None else None
    if dag is not None:
      from ..operations import current

      if dag.terms.catalog is not current() or len(dag.terms.inputs) >= 65536:
        dag = None
    memo[_integer_term_keys] = dag.terms if dag is not None else _IntegerTermKeys()
  key = memo[_integer_term_keys].key

  def collect(expression, factor):
    nonlocal constants
    constant = I.constant(expression)
    if type(constant) is int:
      constants += factor * constant
    elif expression.op in {"add", "sub"}:
      collect(expression.args[0], factor)
      collect(expression.args[1], factor if expression.op == "add" else -factor)
    elif expression.op == "mul" and any(type(I.constant(a)) is int for a in expression.args):
      literal, operand = expression.args if type(I.constant(expression.args[0])) is int else expression.args[::-1]
      collect(operand, factor * I.constant(literal))
    else:
      identity = key(expression)
      previous, coefficient = terms.get(identity, (expression, 0))
      terms[identity] = previous, coefficient + factor

  collect(value, 1)
  collect = None
  bits = value.type.dtype.bits
  minimum, maximum = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
  if not minimum <= constants <= maximum or any(not minimum <= factor <= maximum for _, factor in terms.values()):
    # MAX - (positive_width - 1) is representable. Reassociating it into
    # (MAX + 1) - positive_width introduces an unrepresentable literal and
    # makes otherwise valid Const-shape instruction kernels fail to compile.
    # Keep the original arithmetic when collecting constants exceeds its
    # signed metadata type; do not weaken the overflow check or cast to uint.
    return value
  for expression, factor in tuple(terms.values()):
    if expression.op != "floordiv" or not factor:
      continue
    numerator, denominator = expression.args
    divisor = I.constant(denominator)
    if type(divisor) is not int or divisor <= 0 or factor % divisor:
      continue
    own_key, numerator_key = key(expression), key(numerator)
    multiplier = factor // divisor
    if numerator_key not in terms or terms[numerator_key][1] != -multiplier:
      continue
    # d * floor(n/d) - n == -(n % d). Retaining that correlation makes
    # full-chunk bounds provable rather than bounding n and n/d separately.
    terms[own_key] = expression, 0
    terms[numerator_key] = numerator, 0
    remainder = I.binary("mod", numerator, denominator)
    remainder_key = key(remainder)
    previous, coefficient = terms.get(remainder_key, (remainder, 0))
    terms[remainder_key] = previous, coefficient - multiplier
  result = I.literal(constants)
  # Distributing several independent clamps builds a Cartesian product of
  # arms, exponential in nested slicing depth. Retain exact arithmetic when
  # more than one clamp survives cancellation; one-clamp affine rewrites
  # still preserve the origin/tail relationships needed by interval proofs.
  distribute &= sum(bool(factor) and expression.op in {"min", "max"} for expression, factor in terms.values()) <= 1
  for expression, factor in sorted(terms.values(), key=lambda term: term[0].op in {"min", "max"}):
    if factor:
      if distribute and expression.op in {"min", "max"}:
        operation = expression.op if factor > 0 else "max" if expression.op == "min" else "min"
        # Keep the affine terms inside each clamp arm before bounding.
        # (-1 - i) + min(i + width, N) is min(width - 1, N - i - 1),
        # not the sum of two independent ranges.
        result = I.binary(
          operation,
          *(
            canonical_integer(I.binary("add", result, I.binary("mul", I.literal(factor), arm)), _memo=memo)
            for arm in expression.args
          ),
        )
      else:
        result = I.binary("add", result, I.binary("mul", I.literal(factor), expression))
  return result


def branch_bounds(condition, bounds, *, taken=True):
  """Refine enclosing integer induction ranges on one branch edge.

  Affine comparisons allow unit coefficients with symbolic remainders and
  arbitrary nonzero coefficients with constant remainders. A bound may refer
  to outer indices, never its own or an inner index; this preserves the acyclic
  substitution order used by interval(). Unknown/disjunctive facts remain
  unproved, and facts from one arm cannot escape to its sibling or successor.
  """
  if condition.op == "not":
    return branch_bounds(condition.args[0], bounds, taken=not taken)
  if condition.op == ("and" if taken else "or"):
    for operand in condition.args:
      bounds = branch_bounds(operand, bounds, taken=taken)
    return bounds
  operation = condition.op
  if operation not in {"lt", "le", "gt", "ge", "eq", "ne"}:
    return bounds
  if not taken:
    operation = {"lt": "ge", "le": "gt", "gt": "le", "ge": "lt", "eq": "ne", "ne": "eq"}[operation]
  if operation == "ne" or any(
    not isinstance(v.type, I.ScalarType) or not v.type.dtype.is_signed_integer for v in condition.args
  ):
    return bounds
  # An upper bound on max() or a lower bound on min() implies the same
  # comparison for both arms. This commonly exposes the nonempty portion
  # of a clipped inner-loop extent.
  for index, argument in enumerate(condition.args):
    clamp = "max" if (operation in {"lt", "le"}) == (index == 0) else "min"
    if operation != "eq" and argument.op == clamp:
      for arm in argument.args:
        operands = list(condition.args)
        operands[index] = arm
        bounds = branch_bounds(I.binary(operation, *operands), bounds)
      return bounds
  # ABI metadata is invariant outside every induction domain. Place its
  # namespace before loop indices even when first encountered in an inner
  # branch, so no metadata endpoint can depend on an inner induction value.
  result = {name: pair for name, pair in bounds.items() if isinstance(name, tuple)}
  from ..ir.traversal import walk_unique

  for argument in condition.args:
    for value in walk_unique(argument):
      reference = metadata_reference(value)
      if isinstance(reference, tuple) and value.type.dtype == DT.int64:
        result.setdefault(reference, (I.literal(-(1 << 63)), I.literal((1 << 63) - 1)))
  result.update({name: pair for name, pair in bounds.items() if not isinstance(name, tuple)})
  names = tuple(result)
  difference = canonical_integer(I.binary("sub", *condition.args))
  for position, name in enumerate(names):
    linear = affine(difference, {name}, {})
    if linear is None or name not in linear[0]:
      continue
    coefficient, remainder = linear[0][name], linear[1]
    if affine_contains(remainder, set(names[position:]), {}):
      continue
    selected = operation
    if coefficient < 0:
      selected = {"lt": "gt", "le": "ge", "gt": "lt", "ge": "le", "eq": "eq"}[selected]
    if abs(coefficient) == 1:
      endpoint = canonical_integer(I.binary("mul", I.literal(-coefficient), remainder))
    else:
      literal = I.constant(canonical_integer(remainder))
      if type(literal) is not int:
        continue
      rhs = -literal if coefficient > 0 else literal
      magnitude = abs(coefficient)
      if selected == "eq" and rhs % magnitude:
        continue
      if selected in {"gt", "ge"}:
        threshold = rhs // magnitude + 1 if selected == "gt" else -(-rhs // magnitude)
        selected = "ge"
      else:
        threshold = (rhs - (selected == "lt")) // magnitude
        if selected == "lt":
          selected = "le"
      endpoint = I.literal(threshold)
    endpoint_value = I.constant(endpoint)
    if type(endpoint_value) is int and not -(1 << 63) < endpoint_value < (1 << 63) - 1:
      # Do not synthesize an unrepresentable signed endpoint/strict offset.
      # Keeping the original range remains conservative on extreme inputs.
      continue
    lower, upper = result[name]
    if selected in {"gt", "ge", "eq"}:
      candidate = I.binary("add", endpoint, I.literal(int(selected == "gt")))
      lower = canonical_integer(simplify_ordered(I.binary("max", lower, candidate), result))
    if selected in {"lt", "le", "eq"}:
      candidate = I.binary("sub", endpoint, I.literal(int(selected == "lt")))
      upper = canonical_integer(simplify_ordered(I.binary("min", upper, candidate), result))
    result[name] = lower, upper
  return result
