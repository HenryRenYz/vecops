# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Lower shape-only expressions to the framework-independent integer evaluator."""
from dataclasses import dataclass
import operator

from .._graph_template_native import shape_opcodes as _OPS


ARITHMETIC = {
    operator.add: 'add', operator.sub: 'sub', operator.mul: 'mul',
    operator.floordiv: 'floordiv', operator.mod: 'mod', operator.and_: 'bit_and',
    operator.or_: 'bit_or', operator.lshift: 'lshift', operator.rshift: 'rshift'}


@dataclass(frozen=True, eq=False)
class _Value:
  builder: object
  reg: int

  def __bool__(self):
    raise TypeError('shape expressions require explicit selection')

  def __add__(self, other): return self.builder.emit('add', self, other)
  def __radd__(self, other): return self + other
  def __sub__(self, other): return self.builder.emit('sub', self, other)
  def __rsub__(self, other): return self.builder.emit('sub', other, self)
  def __mul__(self, other): return self.builder.emit('mul', self, other)
  def __rmul__(self, other): return self * other
  def __floordiv__(self, other): return self.builder.emit('floordiv', self, other)
  def __mod__(self, other): return self.builder.emit('mod', self, other)
  def __and__(self, other): return self.builder.emit('bit_and', self, other)
  def __or__(self, other): return self.builder.emit('bit_or', self, other)
  def __lshift__(self, other): return self.builder.emit('lshift', self, other)
  def __rshift__(self, other): return self.builder.emit('rshift', self, other)
  def __rand__(self, other): return self & other
  def __ror__(self, other): return self | other
  def __rlshift__(self, other): return self.builder.emit('lshift', other, self)
  def __rrshift__(self, other): return self.builder.emit('rshift', other, self)
  def __eq__(self, other): return self.builder.emit('eq', self, other)
  def __ne__(self, other): return (self == other) == 0
  def __lt__(self, other): return self.builder.emit('lt', self, other)
  def __le__(self, other): return self.builder.emit('le', self, other)
  def __gt__(self, other): return self.builder.emit('lt', other, self)
  def __ge__(self, other): return self.builder.emit('le', other, self)
  def ceildiv(self, divisor): return self.builder.emit('ceildiv', self, divisor)
  def maximum(self, other): return self.builder.emit('max', self, other)
  def minimum(self, other): return self.builder.emit('min', self, other)
  def select(self, yes, no): return self.builder.emit('select', self, yes, no)


class Builder:
  def __init__(self, symbols):
    self.symbols = dict(symbols)
    self.nodes = {}
    self.inputs = {name: self._row('input', i) for i, name in enumerate(symbols)}

  def _row(self, op, a, b=0, c=0):
    row = (_OPS[op], a, b, c)
    return _Value(self, self.nodes.setdefault(row, len(self.nodes)))

  def value(self, x):
    if type(x) is int and -2**63 <= x < 2**63:
      return self._row('constant', x)
    if isinstance(x, _Value) and x.builder is self:
      return x
    raise TypeError('expected signed 64-bit integer or local shape expression')

  def emit(self, op, *args):
    return self._row(op, *(self.value(x).reg for x in args))

  def compile(self, outputs):
    return Program(self, outputs)


class Program:
  def __init__(self, builder, outputs):
    from .._graph_template_native import ShapeProgram
    self.outputs = tuple((name, builder.value(x).reg) for name, x in outputs.items())
    self.names = tuple(builder.symbols)
    self.bounds = tuple((d.min, d.max, d.alignment) for d in builder.symbols.values())
    self.code = tuple(builder.nodes)
    self.native = ShapeProgram(self.bounds, self.code)

  def __call__(self, sizes):
    values = self.native.evaluate([sizes[name] for name in self.names])
    return {name: values[i] for name, i in self.outputs}

  def dependencies(self, name):
    return tuple(self.names[i] for i in self.native.dependencies(dict(self.outputs)[name]))
