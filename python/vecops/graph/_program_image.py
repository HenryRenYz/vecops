# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Relocatable metadata SSA for the verified model/implementation cache.

Only the application can extend the operation catalogue. A cache entry
cannot request imports, supply bytecode or look up arbitrary attributes.
Module slots and closure code are resolved from the *live* program.
"""
from collections import namedtuple
import dataclasses
import enum
import operator
import math
import sys
import types

import torch
from torch.utils import _pytree as tree

from . import _metadata_program as ir
from ._torch_effects import EFFECTS_VERSION
from .template_cache import TemplateStore, _digest


class Catalog:
  def __init__(self, owner, exports=()):
    from ._scan import scan
    from ..ops.random._kernels import compiled
    from .capture import enter_scope, leave_scope, wrap_region, _region
    from ._value_cache import _instantiate
    from .metadata_regions import memory_phase
    from ..language._runtime.kernel import invoke_torch
    self.forward = {}
    self.inverse = {}
    self.modules = dict(owner.named_modules())
    self.paths = {id(x): path for path, x in self.modules.items()}
    self.code = {}

    def add(key, value):
      if key in self.forward and self.forward[key] is not value:
        raise ValueError(f'ambiguous metadata symbol {key}')
      self.forward[key] = value
      self.inverse.setdefault(id(value), key)

    def nested(fn):
      if not isinstance(fn, types.FunctionType):
        return
      module = fn.__globals__['__name__']
      def visit(code):
        for item in code.co_consts:
          if isinstance(item, types.CodeType):
            key = f'{module}.{item.co_qualname}:{item.co_firstlineno}'
            self.code[key] = item
            visit(item)
      visit(fn.__code__)

    add('tree.namedtuple', namedtuple)
    add('begin', ir._begin)
    add('end', ir._end)
    nested(wrap_region)
    for fn in (ir._assert, ir._invoke, ir._state_tensor, ir._object, ir._restore_function, ir._mapped_module,
               enter_scope, leave_scope, scan, compiled, _instantiate, _region, memory_phase, invoke_torch,
               torch.nn.functional.layer_norm, torch.functional.norm, slice, tuple, list,
               dict, torch.device, torch.Size, tree.LeafSpec, tree.TreeSpec, *exports):
      add('export.' + fn.__module__ + '.' + fn.__qualname__, fn)
      nested(fn)
    for name in ('eq ne lt gt le ge add sub mul floordiv mod and_ or_ lshift rshift').split():
      add('op.' + name, getattr(operator, name))
    for name in ('empty empty_like as_tensor asarray zeros ones full sum cat relu broadcast_to '
                 'clamp sqrt addcmul cross stack log cos arange index_select tensor where '
                 'pow exp abs neg randn rand matmul mul add sub div mean maximum minimum '
                 'clone empty_strided ones_like zeros_like full_like bmm gather').split():
      add('torch.' + name, getattr(torch, name))
    for name in ('contiguous stride is_contiguous __getitem__ reshape to reshape_as mul view '
                 'as_strided broadcast_to add size div new_empty transpose narrow copy_ element_size '
                 'is_neg is_conj sub pow __pow__ unbind scatter bool add_ __len__ fill_ sum flatten gt '
                 'clamp_min div_ clone select __rdiv__ numel dim ndimension storage_offset '
                 'permute squeeze unsqueeze expand detach expand_as mean float long type_as '
                 'split chunk masked_fill repeat index_select new_zeros').split():
      add('tensor.' + name, getattr(torch.Tensor, name))
    for name, value in vars(torch).items():
      if isinstance(value, (torch.dtype, torch.layout, torch.memory_format)):
        add('torch.' + name, value)
    for cls in {base for x in self.modules.values() for base in type(x).__mro__}:
      for value in vars(cls).values():
        while isinstance(value, types.FunctionType):
          nested(value)
          value = getattr(value, '__wrapped__', None)
    package = type(owner).__module__.split('.')[0]
    roots = ('vecops.',) if package == 'torch' else (package + '.', 'vecops.')
    for name, module in tuple(sys.modules.items()):
      if not name.startswith(roots) or module is None:
        continue
      for value in tuple(vars(module).values()):
        if isinstance(value, types.FunctionType) and getattr(value, '_binding_snapshot', None):
          add('dsl.' + value.__module__ + '.' + value.__qualname__, value)
        elif isinstance(value, type) and value.__module__ == name and (
            dataclasses.is_dataclass(value) or issubclass(value, enum.Enum)
            or (issubclass(value, tuple) and hasattr(value, '_fields'))):
          add('type.' + name + '.' + value.__qualname__, value)
    for fn in ir._declarations.values():
      add('decl.' + fn.__module__ + '.' + fn.__qualname__, fn)
      nested(fn)
    self.codes = {id(v): k for k, v in self.code.items()}

  def encode(self, x):
    if type(x) is range:
      return ['range', [x.start, x.stop, x.step]]
    if type(x) is float and not math.isfinite(x):
      return ['float', x.hex()]
    if x is None or type(x) in (bool, int, float, str):
      return x
    if type(x) is ir._Ref:
      return ['slot', x.index]
    if id(x) in self.paths:
      return ['module', self.paths[id(x)]]
    if id(x) in self.inverse:
      return ['symbol', self.inverse[id(x)]]
    if type(x) is types.MethodType:
      return ['method', [self.encode(x.__self__), self.encode(x.__func__)]]
    if type(x) is types.CodeType:
      if id(x) not in self.codes:
        raise ValueError('unknown closure '+x.co_qualname)
      return ['code', self.codes[id(x)]]
    if type(x) is types.MethodWrapperType and x.__name__ == '__get__':
      name = x.__self__.__name__
      if x.__self__ is vars(torch._C.TensorBase).get(name):
        return ['property', name]
    if type(x) is torch.device:
      return ['device', str(x)]
    if type(x) is bytes:
      return ['bytes', x.hex()]
    if x is Ellipsis:
      return ['ellipsis', None]
    if isinstance(x, ir.DType):
      return ['dtype', x.name]
    if isinstance(x, enum.Enum):
      return ['enum', [self.encode(type(x)), x.name]]
    if type(x) in (list, tuple):
      return [type(x).__name__, list(map(self.encode, x))]
    raise ValueError(f'unsupported program operand {type(x).__name__} {getattr(x, "__qualname__", "")}')

  def decode(self, row):
    if row is None or type(row) in (bool, int, float, str):
      return row
    tag, x = row
    if tag == 'range':
      return range(*x)
    if tag == 'float':
      return float.fromhex(x)
    if tag == 'slot':
      return ir._Ref(x)
    if tag == 'symbol':
      return self.forward[x]
    if tag == 'module':
      return self.modules[x]
    if tag == 'code':
      return self.code[x]
    if tag == 'method':
      obj, fn = map(self.decode, x)
      if not isinstance(obj, torch.nn.Module) or getattr(type(obj), fn.__name__, None) is not fn:
        raise ValueError('changed model method')
      return types.MethodType(fn, obj)
    if tag == 'property':
      descriptor = vars(torch._C.TensorBase)[x]
      if isinstance(descriptor, types.GetSetDescriptorType):
        return descriptor.__get__
    if tag == 'device':
      return torch.device(x)
    if tag == 'bytes':
      return bytes.fromhex(x)
    if tag == 'ellipsis':
      return Ellipsis
    if tag == 'dtype':
      return ir.DType(x)
    if tag == 'enum':
      return self.decode(x[0])[x[1]]
    if tag in ('tuple', 'list'):
      return (tuple if tag == 'tuple' else list)(map(self.decode, x))
    raise ValueError('invalid program operand')

  def dump(self, programs):
    def spec(s):
      if s is None:
        return None
      if s.is_leaf():
        return []
      return [self.encode(s.type), self.encode(s.context), list(map(spec, s.children_specs))]
    def args(t):
      return [list(map(self.encode, t.leaves)), spec(t.spec)]
    def checks(items):
      return [[i, self.encode(x)] for i, x in items]
    def command(row):
      f, operands, count, result = row[:4]
      return [self.encode(f), args(operands), count,
              [spec(result[0]), checks(result[1])] if result is not None else None]
    return {name: [spec(p.inputs), checks(p.constants), list(map(command, p.commands)), args(p.result)]
            for name, p in programs.items()}

  def load(self, data):
    def spec(s):
      if s is None:
        return None
      if s == []:
        return tree.LeafSpec()
      return tree.TreeSpec(self.decode(s[0]), self.decode(s[1]), list(map(spec, s[2])))
    def args(row, bound):
      leaves, layout = tuple(map(self.decode, row[0])), spec(row[1])
      if layout is not None and layout.num_leaves != len(leaves):
        raise ValueError('program operand arity')
      for x in leaves:
        if type(x) is ir._Ref and (type(x.index) is not int or not 0 <= x.index < bound):
          raise ValueError('invalid program reference')
      return ir._Tree(leaves, layout)
    def checks(items, arity):
      seen = set()
      result = []
      for i, encoded in items:
        if type(i) is not int or not 0 <= i < arity or i in seen:
          raise ValueError('invalid program guard index')
        seen.add(i)
        value = self.decode(encoded)
        if not (ir._literal(value) or ir._symbol(value, self.paths)):
          raise ValueError('invalid program guard operand')
        result.append((i, value))
      return result
    def restore(inputs, constants, instructions, result):
      inputs = spec(inputs)
      bound, depth, commands = inputs.num_leaves, 0, []
      for symbol, operands, n, output in instructions:
        f = self.decode(symbol)
        out = None if output is None else (spec(output[0]), checks(output[1], n))
        if type(n) is not int or n < -1 or (n > 0 if out is None else n != out[0].num_leaves):
          raise ValueError('invalid program result arity')
        if f is ir._begin:
          depth += 1
        elif f is ir._end:
          depth -= 1
        elif not callable(f):
          raise ValueError('invalid program target')
        if depth < 0:
          raise ValueError('invalid program scope')
        commands.append((f, args(operands, bound), n, out))
        bound += abs(n)
      if depth:
        raise ValueError('unbalanced program scopes')
      return ir.Program(inputs, checks(constants, inputs.num_leaves), commands, args(result, bound))
    return {name: restore(*row) for name, row in data.items()}


def attach(invocation, cache, identity, exports):
  """Defer all I/O until a concrete discovery miss."""
  store = TemplateStore(cache.root)
  store.read_only = cache.read_only
  key = _digest(['metadata-ssa-v2', EFFECTS_VERSION, identity])
  invocation.image = store, key, exports


def restore(invocation):
  if invocation.image is None or invocation.family.programs:
    return
  store, key, exports = invocation.image
  try:
    packet = store.load(key)
    if packet is None:
      invocation.image_status = store.read_status
      return
    programs = Catalog(invocation.owner, exports).load(packet)
    if 'model' not in programs:
      raise ValueError('missing program root')
    invocation.family.programs.update(programs)
    invocation.image_status = 'hit'
  except (ValueError, TypeError, KeyError, AttributeError, IndexError, RuntimeError) as error:
    invocation.image_status = f'rejected: {error}'


def publish(invocation):
  if not invocation.image or not invocation.candidates or invocation.rejections:
    return
  store, key, exports = invocation.image
  if store.read_only:
    return
  try:
    packet = Catalog(invocation.owner, exports).dump(invocation.family.programs)
    invocation.image_status = 'written' if store.save(key, packet) else 'write failed'
  except (ValueError, TypeError, KeyError, AttributeError, IndexError, RuntimeError) as error:
    invocation.image_status = f'bypassed: {error}'
