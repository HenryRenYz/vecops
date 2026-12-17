# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Address-free capture templates. No tensor payloads or Python pickles."""
from __future__ import annotations

import weakref
from collections import ChainMap

import torch
from torch.utils._pytree import tree_flatten, treespec_dumps, treespec_loads

from ._replay import _check_context, _Instruction, _Ref, _Tape
from ._template_ir import load_graph, pack_graph
from ._torch_effects import EFFECTS_VERSION
from .torch import tensor_binding_metadata

try:
  from .._graph_template_native import materialize_instructions as _native_instruction_rows
except ImportError:
  _native_instruction_rows = None


class TemplateUnsupported(ValueError):
  """A capture cannot be relocated without guessing its dependencies."""


def _operator_identity(function, *, allow_declared=False):
  schema = function._schema
  if schema.name.split('::', 1)[0] in {'aten', 'prims'}:
    return 'torch'
  from vecops import _schema_bridge
  from .torch_extension import _operators as transfers

  if (transfer := transfers.get(function)) is not None and transfer.binding is not None:
    return transfer.implementation
  key = tuple(schema.name.split('::', 1))
  registration = _schema_bridge._registrations.get(key)
  if registration is not None and registration.implementation is not None and not schema.overload_name:
    if registration.materialized and registration.torch_op[0] is function:
      return registration.implementation
    if allow_declared and getattr(function, '_region_unresolved', False):
      signature = _schema_bridge._torch_schema(registration.name, registration.kernel_def,
                                                spec_order=registration.spec_order)
      if schema == torch._C.parse_schema(f'{registration.library}::{signature}'):
        return registration.implementation
  raise TemplateUnsupported(f'operator implementation/owner is not tracked: {schema.name}')


def _bind_operator(function, schema, identities):
  if str(function._schema) != schema:
    raise ValueError(f'template operator schema changed: {function._schema.name}')
  if identities.get(schema) != _operator_identity(function):
    raise ValueError(f'template operator implementation changed: {function._schema.name}')


def encode(value):
  if isinstance(value, _Ref):
    return {'ref': value.id}
  if isinstance(value, (tuple, list)):
    return {type(value).__name__: [encode(x) for x in value]}
  if isinstance(value, dict):
    return {'dict': [[k, encode(v)] for k, v in value.items()]}
  if isinstance(value, (torch.dtype, torch.layout, torch.memory_format)):
    return {'torch': str(value).removeprefix('torch.')}
  if isinstance(value, torch.device):
    return {'device': str(value)}
  if value is None or type(value) in (str, int, float, bool):
    return value
  raise TemplateUnsupported(f'unsupported value: {type(value).__name__}')


def decode(value):
  if not isinstance(value, dict):
    return value
  if len(value) != 1:
    raise ValueError('invalid template value')
  tag, item = next(iter(value.items()))
  if tag == 'ref':
    return _Ref(item)
  if tag == 'tuple':
    return tuple(map(decode, item))
  if tag == 'list':
    return list(map(decode, item))
  if tag == 'dict':
    return {k: decode(v) for k, v in item}
  if tag == 'device':
    return torch.device(item)
  if tag == 'torch':
    result = getattr(torch, item)
    if isinstance(result, (torch.dtype, torch.layout, torch.memory_format)):
      return result
  raise ValueError(f'invalid template tag: {tag}')


def _pack_operand(value):
  if isinstance(value, str):
    return [6, value]
  if not isinstance(value, dict):
    return value
  tag, item = next(iter(value.items()))
  if tag == 'ref':
    return item
  if tag in ('tuple','list'):
    return [1 if tag == 'tuple' else 2, *map(_pack_operand,item)]
  if tag == 'dict':
    return [3, [[key,_pack_operand(child)] for key,child in item]]
  if tag in ('device','torch'):
    return [4 if tag == 'device' else 5,item]
  raise ValueError(f'invalid template tag: {tag}')


def _operand_symbol(tag, name):
  return torch.device(name) if tag == 4 else decode({'torch':name})


def _unpack_operand(value, resolved, depth=0):
  if depth == 128:
    raise ValueError('replay operand nesting is too deep')
  if type(value) is str:
    ref = resolved.get(value)
    if ref is None:
      ref = resolved[value] = _Ref(value)
    return ref
  if value is None or type(value) in (bool, int, float):
    return value
  if type(value) is not list or not value or type(value[0]) is not int:
    raise ValueError('invalid compact replay operand')
  tag = value[0]
  if tag == 1:
    return tuple(_unpack_operand(item, resolved, depth+1) for item in value[1:])
  if tag == 2:
    return [_unpack_operand(item, resolved, depth+1) for item in value[1:]]
  if tag == 3 and len(value) == 2 and type(value[1]) is list:
    result = {}
    for row in value[1]:
      key, child = _row(row, 2)
      if key in result:
        raise ValueError('duplicate replay dictionary key')
      result[key] = _unpack_operand(child, resolved, depth+1)
    return result
  if tag in (4, 5) and len(value) == 2 and type(value[1]) is str:
    name = value[1]
    # Device and dtype/layout symbols are immutable and often repeat across
    # thousands of instructions. Cache them only within this instruction table.
    key = tag, name
    result = resolved.get(key)
    if result is None:
      result = resolved[key] = _operand_symbol(tag, name)
    return result
  if tag == 6 and len(value) == 2 and type(value[1]) is str:
    return value[1]
  raise ValueError(f'invalid replay operand tag: {tag}')


def pack_instruction_rows(instructions):
  schemas, rows = {}, []
  for event,name,overload,schema,args,result,precision in instructions:
    key = (name,overload,schema)
    rows.append([schemas.setdefault(key,len(schemas)),event,_pack_operand(args),
                 _pack_operand(result),precision])
  return {'version':1,'schemas':list(schemas),'rows':rows}


def _row(value, length=None):
  if type(value) not in (list, tuple) or (length is not None and len(value) != length):
    raise ValueError('invalid compact replay row')
  return value


def _instruction_rows(instructions):
  if type(instructions) is not dict or type(instructions.get('version')) is not int or instructions['version'] != 1:
    raise ValueError('unsupported replay instruction rows')
  schemas = instructions['schemas']
  if _native_instruction_rows is not None:
    yield from _native_instruction_rows(instructions['rows'], schemas, _Ref, _operand_symbol)
    return
  schemas = [_row(schema, 3) for schema in _row(schemas)]
  resolved = {}
  for row in _row(instructions['rows']):
    operator,event,args,result,precision = _row(row, 5)
    if type(operator) is not int or not 0 <= operator < len(schemas):
      raise ValueError('invalid replay instruction schema index')
    name,overload,schema = schemas[operator]
    yield event,name,overload,schema,_unpack_operand(args, resolved),_unpack_operand(result, resolved),precision


def _input_sources(leaves):
  return {f'input:{i}': x for i, x in enumerate(leaves) if isinstance(x, torch.Tensor)}


def _state_sources(owner, result=None):
  from .state_contract import named_tensor_state

  result = {} if result is None else result
  for kind, name, value in named_tensor_state(owner):
    if kind == 'attribute':
      owner_name, _, attribute = name.rpartition('.')
      name = f'{owner_name}:{attribute}'
    result[f'{kind}:{name}'] = value
  return result


def sources(owner, args):
  leaves, _ = tree_flatten((args, {}))
  return _state_sources(owner, _input_sources(leaves))


def _alias_contract(tensors):
  """Canonical storage groups and overlap components in O(n log n)."""
  groups = {}
  for key, tensor in tensors.items():
    storage = tensor.untyped_storage()
    row = groups.setdefault(storage._cdata, [[], storage.data_ptr(), storage.nbytes()])
    row[0].append(key)
  rows = [(sorted(keys), start, length) for keys, start, length in groups.values()]
  identity_groups = sorted(keys for keys, _, _ in rows if len(keys) > 1)
  intervals = sorted((start, start+length, keys) for keys, start, length in rows if length)
  components, active, end = [], [], 0
  def flush():
    if len(active) > 1:
      base = active[0][0]
      components.append(sorted([[keys, start-base] for start, _, keys in active]))
  for row in intervals:
    if active and row[0] >= end:
      flush()
      active = []
    active.append(row)
    end = max(end, row[1]) if len(active) > 1 else row[1]
  flush()
  return {'storage_groups': identity_groups, 'overlaps': sorted(components)}


def _binding_key(tensor):
  return (tensor.untyped_storage()._cdata, tuple(tensor.shape), tuple(tensor.stride()),
          tensor.dtype, tensor.device, tensor.storage_offset(),
          tensor.untyped_storage().nbytes(), tensor.requires_grad)


def export_capture(capture, owner, args):
  tape = capture._torch_replay_tape
  planned_state = False
  graph = capture._torch_execution_graph
  available = sources(owner, args)
  by_identity = {id(value): name for name, value in available.items()}
  by_layout = {_binding_key(value): name for name, value in available.items()}
  storage_sources = {}
  for name, value in available.items():
    if value.is_contiguous():
      start = value.storage_offset()*value.element_size()
      storage_sources.setdefault(value.untyped_storage()._cdata, []).append(
          (name, value, start, start+value.numel()*value.element_size()))
  bindings = {}
  input_bindings = {ref.id: f'input:{i}' for i, ref in enumerate(tape.input_refs) if isinstance(ref, _Ref)}
  for identity, tensor in tape.tensors.items():
    match = input_bindings.get(identity) or by_identity.get(id(tensor)) or by_layout.get(_binding_key(tensor))
    if match is None:
      start = tensor.storage_offset()*tensor.element_size()
      end = start + (0 if not tensor.numel() else 1+sum((n-1)*stride for n,stride in zip(tensor.shape,tensor.stride())))*tensor.element_size()
      match = next((name for name, value, low, high in storage_sources.get(tensor.untyped_storage()._cdata, ())
                    if low <= start and end <= high), None)
    if match is None:
      target_storage = tensor.untyped_storage()
      low = target_storage.data_ptr()
      high = low+target_storage.nbytes()
      access_low, access_high = tape.tensor_spans[identity]
      for name, value in available.items():
        storage = value.untyped_storage()
        begin = storage.data_ptr()
        logical = begin+value.storage_offset()*value.element_size()
        if (value.is_contiguous() and begin <= low and high <= begin+storage.nbytes()
            and logical <= access_low and access_high <= logical+value.numel()*value.element_size()):
          match = name
          break
    if match is None:
      uses = [str(x.function._schema) for x in tape.instructions if identity in repr(x.arguments)][:2]
      info = graph.tensors[identity]
      raise TemplateUnsupported(f'unbound external tensor {identity} {tuple(tensor.shape)} name={info.name} kind={info.kind} uses={uses}')
    source = available[match]
    bindings[identity] = [match, tensor_binding_metadata(source), tensor_binding_metadata(tensor),
                         tensor.untyped_storage().data_ptr()-source.untyped_storage().data_ptr(),
                         tensor.untyped_storage()._cdata == source.untyped_storage()._cdata]
  from .torch_extension import _template_description

  instructions, collectives, publication_starts, operator_identities, transport_bindings = [], {}, {}, {}, {}
  for ordinal,x in enumerate(tape.instructions):
    schema = x.function._schema
    arguments = x.arguments
    if schema.name in {'vecops_comm::run','vecops_comm::consume'}:
      from vecops.distributed._template import describe
      collectives[str(ordinal)] = describe(schema.name, arguments[0])
      arguments = (None,*arguments[1:])
    elif schema.name in {'vecops_comm::start_publication','vecops_comm::wait_publication'}:
      from vecops.distributed._template import describe
      handle=arguments[-1]
      recipe=describe('vecops_comm::run',handle)
      recipe['operation']=schema.name
      if schema.name=='vecops_comm::start_publication':
        publication_starts[handle]=str(ordinal)
      else:
        recipe['publication_start']=publication_starts.pop(handle)
      collectives[str(ordinal)]=recipe
      arguments=(*arguments[:-1],None)
    else:
      if str(schema) not in operator_identities:
        operator_identities[str(schema)] = _operator_identity(
            x.function, allow_declared=getattr(tape, 'metadata_only', False))
      arguments, descriptor = _template_description(x.function, arguments)
      if descriptor is not None:
        transport_bindings[str(ordinal)] = encode(descriptor)
    instructions.append([x.event_id, schema.name, schema.overload_name, str(schema),
                         encode(arguments), encode(x.result), x.matmul_precision])
  # Only lengths are needed; logical starts follow IR storage offsets. Allocator
  # address reuse between distinct temporary lifetimes is not an alias proof.
  spans = {key: end-start for key, (start, end) in tape.tensor_spans.items()}
  return {'version': EFFECTS_VERSION, 'planned_state': planned_state, 'collectives': collectives,
              'operator_identities': operator_identities,
              'transport_bindings': transport_bindings,
              'pointwise_recipe':getattr(capture,'_pointwise_recipe',None),
              'graph': pack_graph(graph),
              'bindings': bindings,
              'aliases': _alias_contract(tape.tensors),
              'input_aliases': _alias_contract({k:v for k,v in available.items() if k.startswith('input:')}),
              'instructions': pack_instruction_rows(instructions),
              'input_refs': encode(tape.input_refs), 'input_spec': treespec_dumps(tape.input_spec),
              'output_leaves': encode(tape.output_leaves), 'output_spec': treespec_dumps(tape.output_spec),
              'spans': spans}


def restore_capture(capture, payload, owner, args):
  from .torch_extension import _template_rebind

  _check_context()
  if type(payload.get('version')) is not int or payload['version'] != EFFECTS_VERSION:
    raise ValueError('unsupported capture template version')
  session = None
  if bool(payload.get('planned_state')) != (session is not None):
    raise ValueError('template planner ownership context changed')
  graph = load_graph(payload['graph'])
  available = sources(owner, args)
  if _alias_contract({k:v for k,v in available.items() if k.startswith('input:')}) != payload['input_aliases']:
    raise ValueError('template input storage alias contract changed')
  tensors = {}
  storage_views = {}
  for identity, (name, source_meta, target_meta, delta, shared) in payload['bindings'].items():
    source = available[name]
    if tensor_binding_metadata(source) != source_meta:
      raise ValueError(f'template binding metadata changed: {name}')
    if shared and tensor_binding_metadata(source) == target_meta:
      value = source
    else:
      shape, stride, dtype, device, offset, capacity, requires_grad = target_meta
      dtype = getattr(torch, dtype.removeprefix('torch.'))
      storage = source.untyped_storage()
      if not shared:
        storage_id = graph.tensors[identity].storage_id
        if storage_id not in storage_views:
          if delta < 0 or delta+capacity > storage.nbytes():
            raise ValueError('template buffer view exceeds current source storage')
          # Recreate a distinct StorageImpl over the current allocation. NumPy
          # supplies the buffer protocol only; no tensor contents are copied,
          # hashed, persisted or used to decide capture structure.
          if capacity:
            raw = torch.empty(0, dtype=torch.uint8, device='cpu').set_(storage, 0, (storage.nbytes(),), (1,))
            view = memoryview(raw.numpy())[delta:delta+capacity]
            storage_views[storage_id] = torch.frombuffer(view, dtype=torch.uint8).untyped_storage()
          else:
            storage_views[storage_id] = torch.empty(0, dtype=torch.uint8, device='cpu').untyped_storage()
        storage = storage_views[storage_id]
      value = torch.empty(0, dtype=dtype, device=device, requires_grad=requires_grad)
      value.set_(storage, offset, shape, stride)
    if tensor_binding_metadata(value) != target_meta:
      raise ValueError(f'template view metadata changed: {name}')
    tensors[identity] = value
  if _alias_contract(tensors) != payload['aliases']:
    raise ValueError('template external storage alias contract changed')
  bases = {}
  for identity, value in tensors.items():
    storage = graph.tensors[identity].storage_id
    base = value.untyped_storage().data_ptr()
    if storage in bases and bases[storage] != base:
      raise ValueError('template storage binding changed')
    bases[storage] = base
  # Virtual spans for unbound temporaries are used only by conservative Python
  # alias analysis. Real executor addresses are allocated during lowering.
  virtual = 1 << 100
  for identity, storage in graph.storages.items():
    if identity not in bases:
      bases[identity] = virtual
      virtual += max(int(storage.bytes or 0), 1) + (1 << 40)
  tape = _Tape.__new__(_Tape)
  tape.capture = weakref.proxy(capture)
  tape.input_leaves, spec = tree_flatten((args, {}))
  tape.input_spec = treespec_loads(payload['input_spec'])
  if spec != tape.input_spec:
    raise ValueError('template input pytree changed')
  tape.input_refs = decode(payload['input_refs'])
  tape.output_spec = treespec_loads(payload['output_spec'])
  tape.output_leaves = decode(payload['output_leaves'])
  tape.tensors = tensors
  tape.storage_bindings = {k: x.detach() for k, x in tensors.items()}
  tape.tensor_spans = {}
  for identity, length in payload['spans'].items():
    tensor = graph.tensors[identity]
    start = bases[tensor.storage_id] + tensor.metadata.storage_offset * tensor.metadata.element_size
    tape.tensor_spans[identity] = (start, start + length)
  tape.instructions = []
  for ordinal, (event, name, overload, schema, arguments, result, precision) in enumerate(
      _instruction_rows(payload['instructions'])):
    namespace, op = name.split('::')
    function = getattr(getattr(getattr(torch.ops, namespace), op), overload or 'default')
    if str(ordinal) not in payload['collectives']:
      _bind_operator(function, schema, payload['operator_identities'])
    elif str(function._schema) != schema:
      raise ValueError(f'template collective schema changed: {name}')
    arguments = _template_rebind(function, arguments, decode(payload['transport_bindings'].get(str(ordinal))))
    tape.instructions.append(_Instruction(event, function, arguments, result, precision))
  tape.module_owner = owner
  tape.native_operators = {}
  # Acquire leases from the current plan, after the caller has rebound current
  # model state. The payload never contains an arena owner or a plan pointer.
  tape.session_owner = session
  tape.session_scopes = None if session is None else list(session._scope)
  tape.arena_leases = []
  tape.produced = set()
  tape.produced_storage_origins = {}
  tape._collective_relocations = payload.get('collectives',{})
  if tape._collective_relocations:
    from vecops.distributed._template import rebind
    rebind(tape, graph)
  capture._pointwise_recipe=payload.get('pointwise_recipe')
  capture._torch_replay_tape = tape
  capture._torch_execution_graph = graph
  capture._finished = True
  return capture


def export_output_layout(values, owner, args):
  """Persist post-lowering slot geometry, including aliases but no payloads."""
  leaves,spec=tree_flatten(values)
  available=sources(owner,args)
  storage_sources={x.untyped_storage()._cdata:name for name,x in available.items()}
  objects,storages={},{}
  result=[]
  for value in leaves:
    if not isinstance(value,torch.Tensor):
      result.append({'value':encode(value)})
      continue
    storage=value.untyped_storage()._cdata
    result.append(dict(metadata=tensor_binding_metadata(value),object=objects.setdefault(id(value),len(objects)),
        storage=storages.setdefault(storage,len(storages)),source=storage_sources.get(storage)))
  return dict(spec=treespec_dumps(spec),leaves=result)


def _restore_output_layout(layout, available, mode, prototype_storage=None):
  from torch._subclasses.fake_tensor import is_fake
  from torch.utils._pytree import tree_unflatten

  roots, objects = {}, {}
  result = []
  inference = torch.is_inference_mode_enabled()
  for row in layout['leaves']:
    if 'value' in row:
      result.append(decode(row['value']))
      continue
    identity, slot = row['object'], row['storage']
    if identity not in objects:
      shape, strides, dtype, device, offset, capacity, requires_grad = row['metadata']
      dtype = getattr(torch, dtype.removeprefix('torch.'))
      if slot not in roots:
        if row['source'] is not None:
          source = available[row['source']]
          bound = source if mode is None or is_fake(source) else mode.from_tensor(source)
          roots[slot] = bound.untyped_storage()
          if roots[slot].nbytes() != capacity:
            raise ValueError('metadata output source capacity changed')
        elif prototype_storage is not None:
          if torch.device(device).type != 'cpu':
            raise TemplateUnsupported('address-only template outputs require CPU storage')
          roots[slot] = prototype_storage(capacity)
        else:
          # Most fresh slots have precisely the output view's extent. One
          # factory can create both the storage and its first view.
          if inference and offset == 0 and not requires_grad:
            value = torch.empty_strided(shape, strides, dtype=dtype, device=device)
            storage = value.untyped_storage()
            if storage.nbytes() == capacity:
              roots[slot] = storage
              objects[identity] = value
              result.append(value)
              continue
          roots[slot] = torch.empty(capacity, dtype=torch.uint8, device=device).untyped_storage()
      objects[identity] = torch.empty(0, dtype=dtype, device=device, requires_grad=requires_grad).set_(
          roots[slot], offset, shape, strides)
    result.append(objects[identity])
  return tree_unflatten(result, treespec_loads(layout['spec']))


def _metadata_restorer(owner, *, inventory=None):
  """Restore related tapes against one model-state inventory.

  The caller keeps the model's attribute and registration bindings fixed
  during the batch. Each tape still checks its live tensor geometry, alias
  relationships and argument tree.
  """
  sources = None

  def restore(capture, payload, args, **options):
    nonlocal sources
    if sources is None:
      key = id(owner)
      if inventory is not None and key in inventory:
        sources = inventory[key]
      else:
        sources = _state_sources(owner)
        if inventory is not None:
          inventory[key] = sources
    return restore_metadata_capture(capture, payload, owner, args,
                                    _state_inventory=sources, **options)

  return restore


def restore_metadata_capture(capture, payload, owner, args, *, output_layout=None,
                             bind_sources=False, return_outputs=True, _state_inventory=None,
                             prototype_storage=None):
  """Restore an address-free tape without replay.

  Only shared StorageImpl views are currently supported. Exotic overlapping
  buffers and communication operators conservatively request a live capture.
  Real current-state and input bindings are checked later by bind_metadata.
  """
  from torch._guards import detect_fake_mode
  from torch._subclasses.fake_tensor import is_fake
  from ._metadata import is_template_prototype
  from .torch_extension import _template_rebind
  mode = detect_fake_mode()
  if prototype_storage is not None:
    if mode is not None or not bind_sources:
      raise ValueError('address-only template restore requires direct state bindings')
  elif mode is None or not getattr(mode, '_vecops_metadata_no_numeric', False):
    raise ValueError('metadata template requires strict metadata_mode()')
  if type(payload.get('version')) is not int or payload['version'] != EFFECTS_VERSION:
    raise ValueError('unsupported metadata template version')
  collectives = payload.get('collectives', {})
  if collectives:
    from vecops.distributed._template import COLLECTIVE_TEMPLATE_VERSION
    if any(recipe.get('version') != COLLECTIVE_TEMPLATE_VERSION for recipe in collectives.values()):
      raise ValueError('unsupported collective template contract')
  session = None
  if bool(payload.get('planned_state')) != (session is not None):
    raise ValueError('metadata template planner context changed')
  graph = load_graph(payload['graph'])
  state_sources = _state_sources(owner) if _state_inventory is None else _state_inventory
  # Inputs are fresh metadata prototypes, whose distinct allocations cannot
  # reproduce unrelated overlapping StorageImpl objects. Model-owned real
  # state can share a planner arena across dtypes: validate those exact relative
  # overlap components before constructing Fake views, without reading bytes.
  if payload['input_aliases']['overlaps']:
    raise TemplateUnsupported('metadata input storage overlap requires live capture')
  state={identity:state_sources[row[0]] for identity,row in payload['bindings'].items()
         if not row[0].startswith('input:')}
  selected=set(state)
  expected={'storage_groups':[], 'overlaps':[]}
  for group in payload['aliases']['storage_groups']:
    keys=sorted(selected.intersection(group))
    if len(keys)>1:expected['storage_groups'].append(keys)
  for component in payload['aliases']['overlaps']:
    rows=[(sorted(selected.intersection(keys)),offset)for keys,offset in component]
    rows=[(keys,offset)for keys,offset in rows if keys]
    if len(rows)>1:
      low=min(offset for _,offset in rows)
      expected['overlaps'].append(sorted([[keys,offset-low]for keys,offset in rows]))
  expected={key:sorted(value)for key,value in expected.items()}
  if _alias_contract(state)!=expected:
    raise ValueError('metadata template model-state physical alias contract changed')
  tensors = {}
  capture._metadata_sources = {}
  input_refs = decode(payload['input_refs'])
  input_ids = {ref.id for ref in input_refs if isinstance(ref, _Ref)}
  leaves, spec = tree_flatten((args, {}))
  input_spec = treespec_loads(payload['input_spec'])
  if spec != input_spec:
    raise ValueError('metadata template input pytree changed')
  inputs = _input_sources(leaves)
  groups = {}
  for identity, (name, source_meta, target_meta, delta, shared) in payload['bindings'].items():
    source = inputs[name] if name.startswith('input:') else state[identity]
    geometry = tensor_binding_metadata(source)
    if geometry != source_meta:
      raise ValueError(f'metadata template binding geometry changed: {name}')
    if not shared or delta:
      raise TemplateUnsupported('metadata template requires a shared storage view')
    source_is_fake = is_fake(source)
    source_is_symbolic = source_is_fake or is_template_prototype(source)
    bound = source if source_is_fake or bind_sources else mode.from_tensor(source)
    shape, stride, dtype, device, offset, capacity, requires_grad = target_meta
    if bound is not source:
      geometry = tensor_binding_metadata(bound)
    if geometry != target_meta:
      if capacity != bound.untyped_storage().nbytes() or str(bound.device) != device:
        raise ValueError('metadata template source storage capacity changed')
      def view():
        return torch.empty(0, dtype=getattr(torch, dtype.removeprefix('torch.')),
                           device=device, requires_grad=requires_grad).set_(
                               bound.untyped_storage(), offset, shape, stride)
      if bind_sources and not source_is_fake:
        # The app only consumes storage/geometry until it binds the plan.
        # Create a real alias without asking FakeTensor to copy state metadata.
        with torch._C._DisableTorchDispatch(), torch.no_grad():
          bound = view()
      else:
        bound = view()
    storage_id = bound.untyped_storage()._cdata
    if not source_is_symbolic:
      capture._metadata_sources[storage_id] = source
    elif identity not in input_ids:
      raise TemplateUnsupported('metadata template needs an explicit input view binding')
    tensors[identity] = bound
    groups.setdefault(storage_id, []).append(identity)
  if sorted(sorted(v) for v in groups.values() if len(v)>1) != payload['aliases']['storage_groups']:
    raise ValueError('metadata template external alias contract changed')
  input_groups = {}
  for name, tensor in inputs.items():
    input_groups.setdefault(tensor.untyped_storage()._cdata, []).append(name)
  if sorted(sorted(v) for v in input_groups.values() if len(v)>1) != payload['input_aliases']['storage_groups']:
    raise ValueError('metadata template input alias contract changed')
  tape = _Tape.__new__(_Tape)
  tape.capture = weakref.proxy(capture)
  tape.input_leaves, tape.input_spec, tape.input_refs = leaves, input_spec, input_refs
  tape.output_spec = treespec_loads(payload['output_spec'])
  tape.output_leaves = decode(payload['output_leaves'])
  tape.tensors = tensors
  tape.storage_bindings = {}
  tape.tensor_spans = {}
  bases = {key: (i+1)*(1<<100) for i,key in enumerate(graph.storages)}
  for identity, length in payload['spans'].items():
    info = graph.tensors[identity]
    start = bases[info.storage_id] + info.metadata.storage_offset*info.metadata.element_size
    tape.tensor_spans[identity] = (start, start+length)
  tape.instructions = []
  resolved = {}
  for ordinal, (event,name,overload,schema,arguments,result,precision) in enumerate(
      _instruction_rows(payload['instructions'])):
    recipe = collectives.get(str(ordinal))
    if recipe is not None:
      if name not in {'vecops_comm::run','vecops_comm::consume',
                      'vecops_comm::start_publication','vecops_comm::wait_publication'} or recipe.get('operation') != name:
        raise ValueError('metadata collective relocation schema changed')
    key = (name, overload, schema, recipe is not None)
    if (function := resolved.get(key)) is None:
      namespace,op = name.split('::')
      function = getattr(getattr(getattr(torch.ops,namespace),op),overload or 'default')
      if recipe is None:
        _bind_operator(function, schema, payload['operator_identities'])
      elif str(function._schema) != schema:
        raise ValueError(f'metadata collective schema changed: {name}')
      resolved[key] = function
    arguments = _template_rebind(function, arguments, decode(payload['transport_bindings'].get(str(ordinal))))
    tape.instructions.append(_Instruction(event,function,arguments,result,precision))
  tape.module_owner, tape.native_operators = owner, {}
  tape._collective_relocations = collectives
  tape.session_owner, tape.session_scopes = session, None if session is None else list(session._scope)
  tape.arena_leases = []
  tape.produced, tape.produced_storage_origins = set(), {}
  tape.metadata_only = True
  capture._torch_replay_tape, capture._torch_execution_graph = tape, graph
  capture._finished = True
  if not return_outputs:
    return None
  if output_layout is not None:
    # A lowered output slot can have more capacity than its logical Fake
    # intermediate. The steady tape consumes that actual initializer geometry.
    return _restore_output_layout(output_layout, ChainMap(inputs, state_sources), mode,
                                  prototype_storage)
  # Only metadata storage is constructed; initializer outputs carry explicit
  # slots and remain input-dependent computations at the first real replay.
  roots = {graph.tensors[k].storage_id:v.untyped_storage() for k,v in tensors.items()}
  def output(value):
    if not isinstance(value,_Ref):
      return value
    if value.id in tensors:
      return tensors[value.id]
    info = graph.tensors[value.id];m=info.metadata
    if info.storage_id not in roots:
      size = graph.storages[info.storage_id].bytes
      if prototype_storage is not None:
        if torch.device(m.device).type != 'cpu':
          raise TemplateUnsupported('address-only template outputs require CPU storage')
        roots[info.storage_id] = prototype_storage(size)
      else:
        roots[info.storage_id]=torch.empty(size,dtype=torch.uint8,device=m.device).untyped_storage()
    return torch.empty(0,dtype=getattr(torch,m.dtype.removeprefix('torch.')),device=m.device).set_(
        roots[info.storage_id],m.storage_offset,m.shape,m.strides)
  from torch.utils._pytree import tree_unflatten
  return tree_unflatten([output(x) for x in tape.output_leaves],tape.output_spec)
