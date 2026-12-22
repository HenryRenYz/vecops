# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Fuse pure integer chains without moving work across effect boundaries."""
import operator

from ._shape_program import ARITHMETIC, Builder
from ._metadata_program import _Ref, _assert, Unsupported


_PREDICATE = {operator.eq, operator.ne, operator.lt, operator.gt, operator.le, operator.ge}


def _integer(row):
  f, operands, count, spec, _ = row
  if spec is not None or operands.spec is not None:
    return False
  args = operands.leaves
  if f is _assert:
    if len(args) != 4 or args[0] not in _PREDICATE:
      return False
    args = args[1:3]
  elif count != -1 or type(f) is not type(operator.add) or f not in ARITHMETIC:
    return False
  return all(type(x) is _Ref or (type(x) is int and -2**63 <= x < 2**63) for x in args)


class Block:
  def __init__(self, first, rows):
    from .._graph_template_native import ShapeProgram
    refs = dict.fromkeys(x.index for _, tree, *_ in rows for x in tree.leaves
                         if type(x) is _Ref and x.index < first)
    builder = Builder(refs)
    registers = builder.inputs.copy()
    self.inputs = tuple(refs)
    self.outputs = []
    self.drops = []
    for fn, tree, _, _, drops in rows:
      self.drops.extend(drops)
      args = [registers[x.index] if type(x) is _Ref else x for x in tree.leaves]
      if fn is _assert:
        op, a, b, expected = args
        predicate = op(a, b)
        builder.emit('require_eq', predicate, int(expected))
      else:
        value = builder.emit(ARITHMETIC[fn], *args)
        registers[first + len(self.outputs)] = value
        self.outputs.append(value.reg)
    self.program = ShapeProgram.block(len(refs), tuple(builder.nodes))

  def apply(self, values):
    try:
      result = self.program.evaluate([values[i] for i in self.inputs])
    except (OverflowError, ValueError, TypeError) as error:
      raise Unsupported(str(error)) from error
    values.extend(result[i] for i in self.outputs)
    for slot in self.drops:
      values[slot] = None


def lower(commands, slot):
  index = 0
  while index < len(commands):
    end = index
    while end < len(commands) and _integer(commands[end]):
      end += 1
    if end - index >= 2:
      block = Block(slot, commands[index:end])
      yield index, block
      slot += len(block.outputs)
      index = end
    else:
      yield index, commands[index]
      slot += abs(commands[index][2])
      index += 1
