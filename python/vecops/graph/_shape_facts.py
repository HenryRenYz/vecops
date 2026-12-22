# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Use the DSL integer domain for shape-only FX decisions and arena capacities."""
import operator
from functools import reduce

import torch

from vecops.language._compiler.analysis.facts import IntegerFacts, ValueFacts

from ._shape_program import ARITHMETIC

_LIMITS = IntegerFacts(-2**63, 2**63 - 1)
_OPERATIONS = {**ARITHMETIC,
               operator.lt: 'lt', operator.le: 'le', operator.gt: 'gt', operator.ge: 'ge',
               operator.eq: 'eq', operator.ne: 'ne', min: 'min', max: 'max'}


def literal(n):
  return IntegerFacts(n, n, 0, n)


def binary(op, left, right):
  if left is None or right is None:
    return None
  if op in ('floordiv', 'mod', 'ceildiv') and right.lower <= 0:
    return None
  if op in ('lshift', 'rshift') and (right.lower < 0 or right.upper >= 64):
    return None
  if left.constant is not None and right.constant is not None:
    for fn, name in _OPERATIONS.items():
      if name == op:
        result = int(fn(left.constant, right.constant))
        return literal(result) if _LIMITS.lower <= result <= _LIMITS.upper else None
  if op in ('lshift', 'rshift') and right.constant is not None:
    return binary('mul' if op == 'lshift' else 'floordiv', left, literal(1 << right.constant))
  if op == 'bit_or' and left.lower >= 0 and right.lower >= 0:
    bits = max(left.upper, right.upper).bit_length()
    return IntegerFacts(max(left.lower, right.lower), (1 << bits) - 1)
  return ValueFacts.binary(op, left, right, _LIMITS)


class ShapeTracer(torch.fx.Tracer):
  """Only fold predicates proven for the full declared domain, never sample values."""

  def __init__(self, items, axes, tree):
    self.tree = tree
    self.groups = {}
    self.specializations = {}
    super().__init__()
    from ._shape_program import Builder
    self.builder = Builder({d.name: d for group in axes.values() for d in group.values()})
    self.sizes = {}
    self.paths = {}
    self.checks = []
    self.inputs = {}
    for name, tensor in items:
      dims = [literal(n) for n in tensor.shape]
      for axis, dim in axes.get(name, {}).items():
        self.paths[name, axis] = self.builder.inputs[dim.name]
        self.sizes[dim.name] = tensor.shape[axis]
        dims[axis] = IntegerFacts(dim.first, dim.last, dim.alignment)
      self.inputs[name] = tuple(dims)

  def create_args_for_root(self, root_fn, is_module, concrete_args=None):
    # FX sees one placeholder per leaf. Only Python tracing sees containers.
    values = [self.create_proxy('placeholder', name, (), {}) for name in self.inputs]
    arguments = torch.utils._pytree.tree_unflatten(values, self.tree)
    return root_fn, ([self.root] if is_module else []) + list(arguments.values())

  def _expression(self, node, *, abstract):
    if type(node) is int:
      return literal(node) if abstract else node
    if not isinstance(node, torch.fx.Node):
      return None
    args = node.args
    if node.op == 'call_function' and node.target is operator.getitem and type(args[1]) is int:
      source, axis = args
      if not isinstance(source, torch.fx.Node):
        return None
      if ((source.target is getattr and source.args[1] == 'shape') or
          (source.op == 'call_method' and source.target == 'size' and len(source.args) == 1)):
        return self._axis(source.args[0], axis, abstract)
    if node.op == 'call_method' and node.target == 'size' and len(args) == 2:
      return self._axis(*args, abstract)
    if node.op == 'call_function' and node.target in _OPERATIONS and len(args) == 2:
      x, y = (self._expression(arg, abstract=abstract) for arg in args)
      if x is None or y is None:
        return None
      op = _OPERATIONS[node.target]
      if abstract:
        return binary(op, x, y)
      if op == 'ne':
        return self.builder.emit('eq', self.builder.emit('eq', x, y), 0)
      if op in ('gt', 'ge'):
        return self.builder.emit('lt' if op == 'gt' else 'le', y, x)
      return self.builder.emit(op, x, y)

  def _axis(self, source, axis, abstract):
    if isinstance(source, torch.fx.Node) and source.op == 'placeholder' and type(axis) is int:
      dims = self.inputs[source.target]
      fact = dims[axis]
      if abstract:
        return fact
      return self.paths.get((source.target, axis % len(dims)), fact.constant)

  def to_bool(self, obj):
    fact = self._expression(obj.node, abstract=True)
    if fact is not None and fact.constant is not None:
      return bool(fact.constant)
    # Never use the value of an example Tensor to decide a branch. Only
    # shape expressions in the closed integer language may select a variant.
    test = self._expression(obj.node, abstract=False)
    if test is None:
      return super().to_bool(obj)
    program = self.builder.compile({0: test})
    taken = bool(program(self.sizes)[0])
    self.checks.append((test, taken))
    return taken

  def guards(self):
    if self.checks:
      expressions, outcomes = zip(*self.checks)
      return self.builder.compile(dict(enumerate(expressions))), outcomes


def symbol_key(dim):
  return dim.node.expr


class ShapeFacts:
  """Structural export expression keys; unknown and overflowing envelopes are unplanned."""
  def __init__(self):
    self.ranges = {}

  def bind(self, dim, low, high, factor):
    import sympy
    expr = symbol_key(dim)
    self.ranges[expr] = IntegerFacts(low, high, factor)
    base = expr / factor
    if isinstance(base, sympy.Symbol):
      self.ranges[base] = IntegerFacts(low // factor, high // factor)

  def infer(self, expr):
    import sympy
    from torch.utils._sympy.functions import FloorDiv, Mod, PythonMod
    if expr in self.ranges:
      return self.ranges[expr]
    if isinstance(expr, sympy.Integer):
      return literal(int(expr))
    op = {sympy.Add: 'add', sympy.Mul: 'mul', sympy.Min: 'min', sympy.Max: 'max',
          FloorDiv: 'floordiv', Mod: 'mod', PythonMod: 'mod', sympy.Mod: 'mod'}.get(expr.func)
    if op is None:
      return None
    result = reduce(lambda a, b: binary(op, a, b), map(self.infer, expr.args))
    self.ranges[expr] = result
    return result
