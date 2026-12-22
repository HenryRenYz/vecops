# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Dispatcher schema facts shared by the Torch graph adapter.

Allocation and alias effects belong here. Kernel selectors add layout and
arithmetic requirements for individual implementations. Unclassified effects
remain conservative.
"""

from dataclasses import dataclass

from .ir import AccessKind


# Bump when a serialized capture's effects or a prepared lowering can change.
EFFECTS_VERSION = 6


def schema_key(schema):
  return schema.name, schema.overload_name


def deterministic_empty_fill():
  import torch
  return torch.are_deterministic_algorithms_enabled() and torch.utils.deterministic.fill_uninitialized_memory


def _overloads(name, *overloads):
  return {('aten::' + name, overload) for overload in overloads}


_EMPTY = (
    _overloads('empty', 'memory_format') | _overloads('empty_like', '') |
    _overloads('empty_strided', '') | _overloads('new_empty', '') |
    _overloads('new_empty_strided', '')
)
_CONSTANT_INITIALIZERS = {
    ('aten::' + name, ''): value
    for base, value in (('zeros', 0), ('ones', 1), ('full', None))
    for name in (base, base + '_like', 'new_' + base)
}
_INITIALIZED = _CONSTANT_INITIALIZERS.keys() | {(name, 'out') for name, _ in _CONSTANT_INITIALIZERS}
_VIEW_FAMILIES = {
    'view': ('', 'dtype'), 'view_as': ('',), '_unsafe_view': ('',),
    '_reshape_alias': ('',), 'select': ('int',), 'slice': ('Tensor',),
    'narrow': ('',), 'unsqueeze': ('',), 'squeeze': ('', 'dim', 'dims'),
    'expand': ('',), 'expand_as': ('',), 'transpose': ('int',), 't': ('',), 'permute': ('',),
    'detach': ('',), 'alias': ('',), 'broadcast_to': ('',), 'unflatten': ('int',),
    'movedim': ('int', 'intlist'), 'split': ('Tensor',), 'split_with_sizes': ('',),
    'unbind': ('int',), 'diagonal': ('',), 'unfold': ('',),
}
_VIEW = set().union(*(_overloads(name, *variants) for name, variants in _VIEW_FAMILIES.items()))
_OFFSET_VIEW = _overloads('as_strided', '')
_TENSOR_INDEXED_VIEW = ('aten::narrow', 'Tensor')
_MAY_COPY = _overloads('reshape', '') | _overloads('reshape_as', '') | _overloads('flatten', 'using_ints')
# These operations have also proved safe for metadata-region offset relocation.
_RELOCATABLE = {('aten::' + name, '') for name in
                ('alias', 'detach', 'reshape', 'view', '_reshape_alias', '_unsafe_view')} | {
    ('aten::select', 'int'),
}
_METADATA_ONLY = {
    ('prim::device', ''), ('prim::dtype', ''), ('prim::layout', ''),
    ('aten::size', 'int'), ('aten::size', ''), ('aten::sym_size', 'int'),
    ('aten::sym_size', ''), ('aten::stride', 'int'), ('aten::stride', ''),
}


@dataclass(frozen=True, slots=True)
class TorchEffects:
  arguments: tuple[AccessKind, ...]
  mutations: tuple[int, ...]
  explicit_outputs: tuple[int, ...]
  factory: bool
  empty: bool
  writes_fresh: bool
  view: bool
  may_copy: bool
  relocatable: bool
  metadata_query: bool
  options: tuple[str, ...]
  aliases: tuple[object, ...]
  defaults: tuple[tuple[bool, object], ...]
  signature: str

  def bind(self, positional, keywords, result, encode):
    """Resolve arguments for executable recording and artifact selection."""
    import torch
    values = []
    for index, name in enumerate(self.options):
      if index < len(positional):
        value = positional[index]
      elif name in keywords:
        value = keywords[name]
      else:
        available, default = self.defaults[index]
        if not available:
          raise ValueError(f'missing schema argument {name}')
        value = encode(default)
      if name == 'dtype' and value is None and isinstance(result, torch.Tensor):
        # Preserve the observed dtype, including for factories and like ops.
        value = result.dtype
      values.append(value)
    return tuple(values)

  def static_empty(self, args):
    return self.empty and ('pin_memory' not in self.options or
                           not args[self.options.index('pin_memory')])


_effects_by_schema = {}


def effects(schema):
  # FunctionSchema's hash can fail for defaults such as List[int]. OpOverload
  # holds one immutable schema object. Retaining it prevents identity reuse.
  identity = id(schema)
  entry = _effects_by_schema.get(identity)
  if entry is None:
    entry = (schema, _describe(schema))
    _effects_by_schema[identity] = entry
  return entry[1]


def _describe(schema):
  key = schema_key(schema)
  arguments = schema.arguments
  mutations = tuple(index for index, arg in enumerate(arguments)
                    if arg.alias_info is not None and arg.alias_info.is_write)
  explicit_outputs = tuple(index for index in mutations
                           if arguments[index].kwarg_only and
                           any(ret.alias_info is not None and
                               ret.alias_info.before_set & arguments[index].alias_info.before_set
                               for ret in schema.returns))
  empty = key in _EMPTY and not mutations and len(schema.returns) == 1 and schema.returns[0].alias_info is None
  factory = empty or (key in _CONSTANT_INITIALIZERS and not mutations and len(schema.returns) == 1
                      and schema.returns[0].alias_info is None)
  view, may_copy, metadata = key in _VIEW, key in _MAY_COPY, key in _METADATA_ONLY
  metadata_arguments = empty or key in _INITIALIZED or view or metadata or key in _OFFSET_VIEW
  accesses = tuple(
      AccessKind.write if index in explicit_outputs or
      (index in mutations and schema.name in {'aten::fill_', 'aten::zero_', 'aten::copy_'})
      else AccessKind.read_write if index in mutations
      else AccessKind.alias if metadata_arguments
      else AccessKind.alias if key == _TENSOR_INDEXED_VIEW and arguments[index].name != 'start'
      else AccessKind.alias if key == ('aten::reshape_as', '') and arguments[index].name == 'other'
      else AccessKind.read
      for index in range(len(arguments))
  )
  return TorchEffects(accesses, mutations, explicit_outputs, factory, empty,
                      not (empty or view or metadata), view, may_copy,
                      key in _RELOCATABLE, metadata, tuple(arg.name for arg in arguments),
                      tuple(arg.alias_info for arg in arguments),
                      tuple((arg.has_default_value(), arg.default_value) for arg in arguments),
                      str(schema))


def constant_initializer(schema, args):
  key = schema_key(schema)
  if key not in _CONSTANT_INITIALIZERS or effects(schema).mutations:
    return None
  contract = effects(schema)
  if 'pin_memory' in contract.options and args[contract.options.index('pin_memory')]:
    return None
  constant = _CONSTANT_INITIALIZERS[key]
  return args[contract.options.index('fill_value')] if constant is None else constant
