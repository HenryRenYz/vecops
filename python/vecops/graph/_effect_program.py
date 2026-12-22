# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Typed operand and effect templates for symbolic Torch instructions.

A template owns no observed shape, tensor, storage, or Python frame. The
dispatcher normalizes overloads before lookup. Only actual tensor operands
and their live versions have to be resolved at instantiation.
"""
import torch
from torch._subclasses.fake_tensor import FakeTensor, in_kernel_invocation_manager

from ._torch_effects import deterministic_empty_fill, effects
from .ir import AccessKind
from .torch import (register_tensor, tensor_leaves, tensor_metadata, _storage_identity,
                    _storage_bytes, _alias_set, _source_location)


_SCALARS = frozenset(('int', 'float', 'bool', 'str', 'Device', 'Optional[Device]',
                      'List[int]', 'Optional[int]', 'Optional[bool]', 'Optional[float]'))


def _operands(schema):
  # Tensor lists (including index lists) can have dynamic arity. Non-tensor
  # arguments can be omitted without walking sizes, names and scalar kwargs.
  return tuple(i for i, arg in enumerate(schema.arguments)
               if str(arg.type) not in _SCALARS)


class CallLayout:
  """Normalize a dispatcher calling convention once, including omitted defaults."""
  __slots__ = ('defaults', 'keywords', 'dtype')

  def __init__(self, contract, arity, keys, encode):
    self.keywords = tuple((contract.options.index(k), k) for k in keys)
    self.dtype = contract.options.index('dtype') if 'dtype' in contract.options else -1
    self.defaults = contract.bind((None,) * arity, dict.fromkeys(keys), None, encode)

  def arguments(self, tape, args, kwargs, direct):
    values = list(self.defaults)
    for i, item in enumerate(args):
      values[i] = tape.reference(item, direct[i]) if i in direct else tape.encode(item)
    for i, key in self.keywords:
      item = kwargs[key]
      values[i] = tape.reference(item, direct[i]) if i in direct else tape.encode(item)
    return values

  def finish(self, values, result):
    if self.dtype >= 0 and values[self.dtype] is None and isinstance(result, torch.Tensor):
      values[self.dtype] = result.dtype
    return tuple(values)


class Effect:
  __slots__ = ('function', 'name', 'contract', 'fields', 'attributes', 'geometry', 'layouts')

  def __init__(self, function):
    self.layouts = {}
    self.function = function
    self.name = str(function)
    schema = getattr(function, '_schema', None)
    if schema is None:
      self.contract = None
      self.fields = ()
      self.attributes = {'schema': None}
      self.geometry = False
      return
    contract = self.contract = effects(schema)
    self.fields = tuple((i, contract.options[i], contract.arguments[i]) for i in _operands(schema))
    self.attributes = {'schema': contract.signature}
    if contract.metadata_query:
      self.attributes['metadata_query'] = True
    if not contract.writes_fresh:
      self.attributes['writes_allocated_payload'] = False
    self.geometry = function in _GEOMETRY

  def bind(self, capture, args, kwargs, counts):
    contract = self.contract
    tape = getattr(capture, '_torch_replay_tape', None)
    if contract and contract.metadata_query and getattr(tape, 'metadata_only', False):
      if counts is not None and self.function is torch.ops.prim.device.default and type(args[0]) is FakeTensor:
        counts['property'] += 1
        return args[0].fake_device
      return self.function(*args, **kwargs)
    direct = {}
    inputs = []
    explicit = []
    aliases = []
    if contract is None:
      for value in tensor_leaves((args, kwargs)):
        ident = capture._object_entry(value)
        if ident is None:
          ident = register_tensor(capture, value, kind='external', external=True)
        inputs.append((ident, AccessKind.read, None))
    for i, name, access in self.fields:
      x = args[i] if i < len(args) else kwargs.get(name)
      for value in tensor_leaves(x):
        ident = capture._object_entry(value)
        if ident is None:
          ident = register_tensor(capture, value, kind='external', external=True)
        if value is x:
          direct[i] = ident
        inputs.append((ident, access, name))
        if contract.aliases[i] is not None:
          aliases.append((value, contract.aliases[i]))
        if tape is not None and i in contract.explicit_outputs:
          explicit.append((value, tensor_metadata(value), _storage_identity(value), _storage_bytes(value)))
    if tape is not None:
      tape.validate_operator(self.function, args, kwargs)
      form = len(args), tuple(kwargs)
      layout = self.layouts.get(form)
      if layout is None:
        self.layouts[form] = layout = CallLayout(contract, *form, tape.encode)
        if counts is not None:
          counts['layouts'] += 1
      values = layout.arguments(tape, args, kwargs, direct)
    result = None
    if counts is not None:
      if self.geometry:
        result = geometry(self.function, args, kwargs)
      elif self.function is torch.ops.prim.device.default and type(args[0]) is FakeTensor:
        result = args[0].fake_device
      counts['dispatch' if result is None else 'geometry' if self.geometry else 'property'] += 1
    if result is None:
      result = self.function(*args, **kwargs)
    for tensor, metadata, storage, size in explicit:
      if (tensor_metadata(tensor) != metadata or _storage_identity(tensor) != storage
          or _storage_bytes(tensor) != size):
        raise ValueError(f'graph capture requires fixed out= storage and geometry: {self.function._schema}')
    output_ids = []
    fresh = False
    outputs = tensor_leaves(result)
    for index, value in enumerate(outputs):
      ident = capture._object_entry(value)
      if ident is None:
        ident = register_tensor(capture, value)
        if aliases and _storage_identity(value) is None and capture.tensors[ident].alias_of is None:
          returns = self.function._schema.returns
          if len(returns) in (1, len(outputs)):
            returned = _alias_set(returns[index if len(returns) > 1 else 0].alias_info)
            for operand, alias in aliases:
              if returned & _alias_set(alias):
                capture.mark_alias(value, operand, kind='schema')
                break
        fresh |= capture.tensors[ident].alias_of is None
      else:
        register_tensor(capture, value)
      output_ids.append(ident)
    attributes = self.attributes.copy()
    if fresh and counts is None and (source := _source_location()) is not None:
      attributes['source'] = source
    if contract and contract.empty and deterministic_empty_fill():
      attributes = dict(attributes, writes_allocated_payload=True)
    if contract and contract.may_copy and not fresh:
      inputs = [(ident, AccessKind.alias, name) for ident, _, name in inputs]
    event = capture.instantiate_operator(self.name, inputs, output_ids, attributes)
    if tape is not None:
      tape.emit(self.function, layout.finish(values, result), result, event, outputs)
    if contract and (collect := getattr(capture, '_artifact_observer', None)):
      collect(self.function, args, kwargs, result, event, contract)
    return result


def _ordinary(x, mode):
  return (type(x) is FakeTensor and x.fake_mode is mode and x.fake_device.type == 'cpu'
          and x.constant is None and not x.requires_grad and x.layout == torch.strided
          and not x.is_quantized and not x.is_nested and not x.is_conj() and not x.is_neg())


def geometry(function, args, kwargs, mode=None):
  """Use Meta directly only for operators with no CPU allocation or data effects."""
  if not args or type(args[0]) is not FakeTensor:
    return None
  x = args[0]
  if mode is None:
    mode = x.fake_mode
  if not (_ordinary(x, mode) and mode.shape_env is None and torch.is_inference_mode_enabled()):
    return None
  if kwargs.keys() - {'memory_format', 'alpha', 'dtype', 'non_blocking', 'copy'}:
    return None
  for value in (*args[1:], *kwargs.values()):
    if value is None or type(value) in (int, float, bool, torch.dtype, torch.memory_format):
      continue
    if type(value) in (tuple, list) and all(type(n) is int for n in value):
      continue
    if not _ordinary(value, mode):
      return None
  with in_kernel_invocation_manager(mode):
    raw = function(*args, **kwargs)
  if raw is x:
    return x
  return FakeTensor(mode, raw, x.fake_device)


aten = torch.ops.aten
VIEWS = frozenset((aten.view.default, aten._unsafe_view.default, aten.as_strided.default,
                    aten.select.int, aten.slice.Tensor, aten.unsqueeze.default,
                    aten.squeeze.dim, aten.permute.default, aten.transpose.int,
                    aten.expand.default, aten.t.default, aten.narrow.default))
_GEOMETRY = VIEWS | frozenset((
    aten.reshape.default, aten.broadcast_to.default, aten.reshape_as.default, aten.detach.default,
    aten.clone.default, aten.to.dtype, aten.empty_like.default, aten.mul.Tensor, aten.add.Tensor,
    aten.sub.Tensor, aten.div.Tensor, aten.neg.default, aten.sqrt.default, aten.square.default))


class EffectSlots:
  """Relocate immutable rows, publishing only the last accepted generation.

  The event ID is a lookup hint. A reusable instruction must have the same
  overload, typed operands, output slot and precision. No state, tensors,
  mutable arguments, opaque operations or communication handles are retained.
  Storage versions and allocation/alias decisions come from the new graph.
  """
  def __init__(self, previous, counts):
    self.counts = counts
    self.uses, self.instructions = {}, {}
    self.old_uses, self.old_instructions = previous or ({}, {})

  def commit(self):
    self.old_uses = self.old_instructions = {}
    return self.uses, self.instructions

  def use(self, identity, access, argument, before, after):
    from .ir import TensorUse
    key = identity, access, argument, before, after
    item = self.uses.get(key)
    if item is None:
      item = self.old_uses.get(key)
      if item is None:
        item = TensorUse(*key)
        self.counts['new_uses'] += 1
      else:
        self.counts['shared_uses'] += 1
      self.uses[key] = item
    return item

  def instruction(self, event, function, arguments, result, precision):
    from ._replay import _Instruction, _Ref
    row = self.old_instructions.get(event)
    if (row is not None and function is row.function and row.result == result
        and row.matmul_precision == precision and len(arguments) == len(row.arguments)
        and all(type(x) is type(y) and x == y for x, y in zip(arguments, row.arguments))):
      self.counts['shared_instructions'] += 1
    else:
      row = _Instruction(event, function, arguments, result, precision)
      # Even equal floats can differ in sign bits. Containers may carry
      # mutable parameters. Leave both with the current specialization.
      if type(arguments) is not tuple or any(type(x) not in (
          _Ref, int, bool, str, type(None), torch.dtype, torch.device, torch.layout, torch.memory_format)
          for x in arguments):
        self.counts['local_instructions'] += 1
        return row
      self.counts['new_instructions'] += 1
    self.instructions[event] = row
    return row
