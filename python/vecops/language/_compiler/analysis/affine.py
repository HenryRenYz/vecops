# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Shared integer affine decomposition and conservative loop intervals.

Preserve cancellation before taking intervals (i + width - i is width).
Unknown nonlinear expressions remain unproved, never optimistic bounds.
"""

from contextvars import ContextVar
from dataclasses import fields, replace
from functools import wraps

from ... import _dtype as DT
from .. import ir as I
from .facts import type_range

# One proof query owns its identity/bounds caches. Strong references
# retain both expressions and endpoints until that query exits, preventing id
# reuse. Bounds insertion order and _ordered are part of the key. No facts are
# transferred across a scope, branch, definition environment, catalog, or query.
# Nested operation catalogs get independent caches and restore the outer state.
_metadata_query = ContextVar("vecops_affine_metadata_query", default=None)


def _query_cached(kind):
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
        endpoints = tuple((name, pair[0], pair[1]) for name, pair in bounds.items())
        key = (id(value), tuple((name, id(lo), id(hi)) for name, lo, hi in endpoints), tuple(sorted(options.items())))
        cache = state[kind]
        if key in cache:
          return cache[key][2]
        if kind == "interval" and len(cache) >= 65536:
          return None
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
  """Return integer variable coefficients and an invariant remainder."""
  if value.op in {"local", "frozen"} and value.data in definitions and value.data not in seen:
    return affine(definitions[value.data], variables, definitions, seen | {value.data})
  reference = metadata_reference(value)
  if reference is not None and reference in variables:
    return {reference: 1}, I.literal(0)
  if value.op in {"add", "sub"}:
    left, right = (affine(a, variables, definitions, seen) for a in value.args)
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
        result = affine(operand, variables, definitions, seen)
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
      args = tuple(_replace_coordinate(arg, name, endpoint, memo) for arg in value.args)
      result = value if all(a is b for a, b in zip(args, value.args)) else replace(value, args=args)
    memo[value] = result
  return memo[value]


@_query_cached("interval")
def interval_endpoint(value, bounds, *, upper, _ordered=True):
  """Prove one endpoint, eliminating nested induction variables in scope order."""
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
      changes = _unit_changes(value, name, {})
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

  def compare(operand, relation):
    if relation in _DIRECTION_REVERSED:
      if operand.op in {"min", "max"}:
        both = (operand.op == "min") == (relation in {"ge", "gt"})
        return logical_join("and" if both else "or", *(compare(arm, relation) for arm in operand.args))
      if operand.op == "mul":
        for factor, term in (operand.args, operand.args[::-1]):
          coefficient = I.constant(factor)
          if type(coefficient) is int and coefficient:
            direction = _DIRECTION_REVERSED[relation] if coefficient < 0 else relation
            proof = compare(term, direction)
            # Keep potential checked multiplication in a residual predicate.
            # A proved sign does not need to evaluate the product.
            if type(I.constant(proof)) is bool:
              return proof
            break
    return I.binary(relation, operand, I.literal(0))

  return compare(value, op)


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


@_query_cached("order")
def prove_order(value, bounds, *, op, correlated=True):
  """Prove one direction without invoking ordered simplification recursively."""
  upper = op in {"lt", "le"}
  endpoint = interval_endpoint(value, bounds, upper=upper, _ordered=False)
  if endpoint is not None and I.constant(compare_zero(endpoint, op)) is True:
    return True
  return correlated and bool(bounds) and _prove_correlated_sign(value, op, bounds)


@_query_cached("ordered")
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
  Inputs remain strongly owned, and neither keys nor the catalog escape the
  traversal's memo; these keys carry no facts between proof environments.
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
  shared = None
  identity = id(value)
  shared_key = identity, distribute
  if _memo is None:
    from ..operations import current

    state = _metadata_query.get()
    if state is not None and state["catalog"] is current():
      shared = state["canonical"]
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
  constants, terms = 0, {}

  if _integer_term_keys not in memo:
    memo[_integer_term_keys] = _IntegerTermKeys()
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


def simplify_loop_metadata(block, bounds=None, *, streaming_bytes=None, _constants=None, _equalities=()):
  """Simplify integer addresses in a validated immutable structured region.

  This is an induction-domain optimization, not an operator-name pattern.
  It retains SSA references, execution order and payload types. An explicitly
  captured SVL may specialize native lengths; unknown/cross-target geometry
  retains native queries. Only literal SSA definitions are propagated, never
  expanded runtime queries. Branch ranges and exact integer equality facts
  stay lexical. A full clipped extent proved equal to a native width need not
  reconstruct a tail mask at each instruction in that branch.
  Scopes have separate DAG memoization because an expression can be shared
  between loops with different induction domains.
  """
  bounds = {} if bounds is None else bounds
  if streaming_bytes is not None and (
    type(streaming_bytes) is not int or not 16 <= streaming_bytes <= 256 or streaming_bytes & (streaming_bytes - 1)
  ):
    raise ValueError("captured streaming length must be a power of two between 16 and 256 bytes")
  constants = {} if _constants is None else dict(_constants)
  equalities = tuple(_equalities)
  memo = {}

  def nested(body, ranges, *, shadow=None, exact=None, facts=()):
    inherited = {name: value for name, value in constants.items() if name != shadow}
    if exact is not None:
      inherited[shadow] = exact
    known = tuple(pair for pair in equalities if shadow is None or not affine_contains(pair[0], {shadow}, {}))
    return simplify_loop_metadata(
      body, ranges, streaming_bytes=streaming_bytes, _constants=inherited, _equalities=(*known, *facts)
    )

  def edge_equalities(condition, taken=True):
    from ..ir.traversal import walk_unique
    from ..operations import current

    if condition.op == "not":
      return edge_equalities(condition.args[0], not taken)
    if condition.op == ("and" if taken else "or"):
      return tuple(pair for arg in condition.args for pair in edge_equalities(arg, taken))
    if condition.op != ("eq" if taken else "ne"):
      return ()
    for expression, literal in (condition.args, condition.args[::-1]):
      if (
        type(I.constant(literal)) is int
        and isinstance(expression.type, I.ScalarType)
        and expression.type.dtype.is_signed_integer
        and isinstance(literal.type, I.ScalarType)
        and literal.type.dtype.is_signed_integer
        and all(
          isinstance(value.type, I.ScalarType)
          and value.type.dtype in {DT.bool_, DT.int32, DT.int64}
          and current().get(value).effects == "none"
          for value in walk_unique(expression)
        )
      ):
        return ((expression, I.literal(I.constant(literal), expression.type.dtype)),)
    return ()

  def visit(value):
    if isinstance(value, I.Expr):
      from ..operations import Trait, current

      # A read/captured state is a timed value, not loop-local metadata to
      # clone separately in each branch. Keep identity and root geometry.
      if current().has(value, Trait.MEMORY_READ | Trait.STATE_REFERENCE) or value.op == "packed_load":
        return value
    if isinstance(value, I.For):
      start, stop, step = (visit(v) for v in (value.start, value.stop, value.step))
      increment = I.constant(step)
      # Validated nonconstant steps are positive native extents. Conservative
      # endpoints are sufficient here; preflight retains exact trip intervals.
      endpoints = (
        (I.binary("add", stop, I.literal(1)), start)
        if increment is not None and increment < 0
        else (start, I.binary("sub", stop, I.literal(1)))
      )
      first, limit = I.constant(start), I.constant(stop)
      if type(first) is int and type(limit) is int and type(increment) is int and increment > 0 and first < limit:
        endpoints = (start, I.literal(first + ((limit - first - 1) // increment) * increment))
      exact = (
        start if type(first) is int and type(limit) is int and type(increment) is int
        and (0 < limit - first <= increment or increment <= limit - first < 0)
        else None
      )
      return replace(
        value,
        start=start,
        stop=stop,
        step=step,
        body=nested(value.body, {**bounds, value.target: endpoints}, shadow=value.target, exact=exact),
      )
    if isinstance(value, I.If):
      condition = visit(value.condition)
      return replace(
        value,
        condition=condition,
        body=nested(value.body, branch_bounds(condition, bounds), facts=edge_equalities(condition)),
        otherwise=nested(
          value.otherwise, branch_bounds(condition, bounds, taken=False), facts=edge_equalities(condition, False)
        ),
      )
    if isinstance(value, I.Assign):
      changed = replace(value, value=visit(value.value))
      constants.pop(value.target, None)
      if value.declare and type(I.constant(changed.value)) is int:
        constants[value.target] = changed.value
      return changed
    if isinstance(value, I.Block):
      return I.Block([visit(s) for s in value.statements])
    if isinstance(value, tuple):
      return tuple(visit(v) for v in value)
    if isinstance(value, I.Node):
      if id(value) not in memo:
        changes = {field.name: visit(getattr(value, field.name)) for field in fields(value)}
        changed = value if all(v is getattr(value, k) for k, v in changes.items()) else replace(value, **changes)
        if isinstance(changed, I.Expr):
          if changed.op in {"local", "frozen"} and changed.data in constants:
            changed = constants[changed.data]
          elif changed.op == "streaming_lanes" and streaming_bytes is not None:

            changed = I.literal(streaming_bytes // changed.data.itemsize)
        if isinstance(changed, I.Expr):
          changed = canonical_integer(simplify_ordered(changed, bounds))
          if isinstance(changed.type, I.ScalarType) and changed.type.dtype.is_signed_integer:
            changed = next((literal for expression, literal in equalities if I.same_expr(changed, expression)), changed)
        memo[id(value)] = changed
      return memo[id(value)]
    return value

  return visit(block)


def bind_instruction_metadata(block, *, prefix="instruction_metadata"):
  """Share pure metadata in lexical SSA instead of printing expression trees.

  Only use after validating an immutable, no-throw instruction program.
  Definitions never escape a branch/loop scope and loop-dependent addresses
  are evaluated inside that loop. View provenance/payload values are retained;
  only the integer metadata consumed by terminal printing is rewritten.
  """
  counter = 0
  identities, table, dependencies = {}, {}, {}

  def identity(value):
    if id(value) not in identities:
      operands = tuple(identity(v) for v in value.args)
      key = (value.type, value.op, operands, repr(value.data))
      index = table.setdefault(key, len(table))
      dependencies[index] = (frozenset((value.data,)) if value.op in {"local", "frozen"} else frozenset()).union(
        *(dependencies[v] for v in operands)
      )
      identities[id(value)] = index
    return identities[id(value)]

  def scope(block, inherited):
    known, output = dict(inherited), []

    def scalar(value, *, bind=True):
      nonlocal counter
      key = identity(value)
      if key in known:
        return known[key]
      changed = replace(value, args=tuple(scalar(v) for v in value.args))
      if bind and value.args:
        counter += 1
        name = f"{prefix}_{counter}"
        output.append(I.Assign(name, changed))
        changed = I.Expr(value.type, "local", data=name)
      known[key] = changed
      return changed

    def metadata(value):
      if isinstance(value, I.Expr):
        return scalar(value)
      if isinstance(value, I.View):
        return replace(
          value,
          offset=scalar(value.offset),
          shape=tuple(map(scalar, value.shape)),
          strides=tuple(map(scalar, value.strides)),
        )
      if isinstance(value, (I.SMEVector, I.SMEMask)):
        return replace(value, extent=scalar(value.extent))
      if isinstance(value, tuple):
        return tuple(map(metadata, value))
      return value

    for statement in block.statements:
      if isinstance(statement, I.For):
        start, stop, step = map(scalar, (statement.start, statement.stop, statement.step))
        available = {key: value for key, value in known.items() if statement.target not in dependencies[key]}
        changed = replace(statement, start=start, stop=stop, step=step, body=scope(statement.body, available))
      elif isinstance(statement, I.If):
        condition = scalar(statement.condition)
        changed = replace(
          statement, condition=condition, body=scope(statement.body, known), otherwise=scope(statement.otherwise, known)
        )
      elif isinstance(statement, I.Assign):
        changed = replace(statement, value=scalar(statement.value, bind=False))
        # A literal is already an SSA value. Replacing it with a local name
        # hides native-width facts from primitive lowering (e.g. a full mask)
        # without sharing any work. Preserve its original type/weakness.
        known[identity(statement.value)] = (
          changed.value
          if changed.value.op == "literal"
          else I.Expr(statement.value.type, "local", data=statement.target)
        )
      elif isinstance(statement, (I.ArchitectureCall, I.Prefetch)):
        changed = replace(
          statement, **{field.name: metadata(getattr(statement, field.name)) for field in fields(statement)}
        )
      else:
        raise TypeError("metadata binding requires a validated architecture instruction program")
      output.append(changed)
    return I.Block(output)

  return scope(block, {})
