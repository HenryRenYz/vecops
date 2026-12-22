# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Specialize and bind integer operands of validated CPU instruction programs."""

from dataclasses import fields, replace

from .... import _dtype as DT
from ... import ir as I
from ...analysis.affine import affine_contains, branch_bounds, canonical_integer, simplify_ordered
from ...analysis.facts import ValueFacts, induction_facts
from .geometry import GeometryDAG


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
    from ...ir.traversal import walk_unique
    from ...operations import current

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
      from ...operations import Trait, current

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
      exact = None
      if all(type(I.constant(v)) is int for v in (start, stop, step)):
        loop = replace(value, start=start, stop=stop, step=step)
        fact = induction_facts(loop, ValueFacts())
        if fact is not None:
          endpoints = I.literal(fact.lower), I.literal(fact.upper)
          if fact.constant is not None:
            exact = start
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
  dag = GeometryDAG()
  dependencies = []

  def identity(value):
    index = dag.number(value)
    while len(dependencies) < len(dag.nodes):
      expression, children = dag.nodes[len(dependencies)]
      local = (expression.data,) if expression.op in {"local", "frozen"} else ()
      dependencies.append(frozenset(local).union(*(dependencies[child] for child in children)))
    return index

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
