# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Logical collective recipes; process-local handles never enter graph caches.

Only layout-only prepared run/consume plans are relocatable. Existing groups
must already exist; restoring a cache never creates a collective process group.
PageExchange has external mapping lifetime and deliberately remains unsupported.
"""
from dataclasses import replace
from functools import lru_cache
import hashlib
import json
import weakref

_plans = {}
COLLECTIVE_TEMPLATE_VERSION = 4


@lru_cache(maxsize=16)
def _template_context(tuning_context):
  signature = json.loads(tuning_context)
  # Keep the host partition while discarding its per-boot labels. The live
  # backend still validates locality and the job-local capacity authority.
  hosts = {}
  for member in signature['members']:
    member.pop('capacity_authority', None)
    if 'host' in member:
      host = member['host']
      member['host'] = hosts.setdefault(host, len(hosts))
  for runtime in signature['runtime']:
    runtime.pop('boot', None)
  return hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()


def group_contract(group=None, *, physical=False):
  """Logical membership/platform attestation without a process group address."""
  import torch.distributed as dist
  if not dist.is_initialized():
    return None
  group = group or dist.distributed_c10d._get_default_group()
  name = str(dist.get_backend(group)).lower()
  context = None
  relocatable = False
  if name == 'vecops':
    from . import backend
    from ._control import topology_digest_for_backend

    native = backend(group)
    context = None if physical else topology_digest_for_backend(native)
    if context is not None:
      relocatable = True
    else:
      revision, context, raw = native._template_context_snapshot()
      if context is None:
        context = _template_context(raw)
        native._remember_template_context(revision, context)
  return dict(ranks=dist.get_process_group_ranks(group), backend=name,
              default=group is dist.distributed_c10d._get_default_group(), context=context,
              relocatable=relocatable)


def remember(operation, handle, group, **recipe):
  import torch.distributed as dist
  group = group or dist.distributed_c10d._get_default_group()
  _plans[(operation, int(handle))] = (weakref.ref(group), recipe)


def forget(operation, handle):
  _plans.pop((operation, int(handle)), None)


def live_group(operation, handle):
  entry = _plans.get((operation, int(handle)))
  return entry[0]() if entry is not None else None


def publication_agreement(handle):
  """Return the live group and the rank-common publication contract."""
  entry = _plans.get(('vecops_comm::run', int(handle)))
  if entry is None or entry[0]() is None:
    return None, ()
  recipe = entry[1]
  options = recipe['options']
  receivers = options['gather_receivers']
  if receivers:
    return entry[0](), ('gather', tuple(receivers), tuple(options['output_splits']))
  return entry[0](), (recipe['kind'], options['root'])


def routing_for(operation, handle):
  """Read the live route planner and operation kind from the same plan."""
  entry = _plans.get((operation, int(handle)))
  group = entry[0]() if entry is not None else None
  if group is None:
    return None, None
  recipe = entry[1]
  if recipe.get('options', {}).get('gather_receivers'):
    # Placement tuning for replicas assumes every rank materializes each shard.
    return None, recipe['kind']
  from . import backend
  from ._routing import for_backend
  return for_backend(backend(group)), recipe.get('kind')


def describe(operation, handle):
  import torch.distributed as dist
  entry = _plans.get((operation, int(handle)))
  if entry is None or entry[0]() is None:
    raise ValueError('collective plan has no relocatable logical recipe')
  group = entry[0]()
  recipe = entry[1]
  # Explicit route modes are numbered against this backend's live cuts.
  routed = recipe.get('options', {}).get('copy_levels') is not None
  return dict(version=COLLECTIVE_TEMPLATE_VERSION, operation=operation,
              **group_contract(group, physical=routed), **recipe)


def _group_selector(recipe):
  if recipe.get('version') != COLLECTIVE_TEMPLATE_VERSION or recipe.get('backend') != 'vecops':
    raise ValueError('unsupported collective template contract')
  ranks = recipe['ranks']
  if not isinstance(ranks, list) or not ranks or any(type(x) is not int for x in ranks):
    raise ValueError('invalid collective template membership')
  context = recipe.get('context')
  if not isinstance(context, str):
    raise ValueError('collective template platform/runtime contract changed')
  routed = recipe.get('options', {}).get('copy_levels') is not None
  return tuple(ranks), recipe.get('default') is True, context, routed


def _group_for(selector):
  import torch.distributed as dist
  ranks, default, context, routed = selector
  matches = [group for group, membership in dist.distributed_c10d._world.pg_group_ranks.items()
             if tuple(rank for rank, _ in sorted(membership.items(), key=lambda x:x[1])) == ranks
             and str(dist.get_backend(group)).lower() == 'vecops']
  # Multiple groups with identical ranks can have different routing/epochs.
  # Default world is unambiguous; subgroups need a unique existing binding.
  world = dist.distributed_c10d._get_default_group()
  if default:
    if world not in matches:
      raise ValueError('collective template world membership changed')
    selected = world
  else:
    matches = [group for group in matches if group is not world]
    if len(matches) != 1:
      raise ValueError('collective template requires an unambiguous existing group')
    selected = matches[0]
  if group_contract(selected, physical=routed)['context'] != context:
    raise ValueError('collective template platform/runtime contract changed')
  return selected


def group_for(recipe):
  return _group_for(_group_selector(recipe))


def rebind(tape, execution):
  """Create local metadata plans, never submit a collective or inspect values."""
  import torch
  from . import backend, native_operators, load_communication
  from vecops import _schema_bridge
  from vecops.graph._replay import _Ref

  # Native prepare reads shape, stride and dtype and resolves the live route.
  # Share the metadata-only stand-ins, then call prepare for every site.
  geometries = {}

  def meta(value):
    if not isinstance(value, _Ref):
      raise ValueError('collective template tensor reference changed')
    m = execution.tensors[value.id].metadata
    geometry = (m.shape, m.strides, m.dtype)
    try:
      cached = geometries.get(geometry)
    except TypeError:
      # Symbolic/nonhashable geometry takes the ordinary validation path.
      return torch.empty_strided(m.shape, m.strides, dtype=getattr(torch,m.dtype.removeprefix('torch.')),
                                 device='meta')
    if cached is None:
      cached = torch.empty_strided(m.shape, m.strides,
          dtype=getattr(torch,m.dtype.removeprefix('torch.')), device='meta')
      if len(geometries) < 256:
        geometries[geometry] = cached
    return cached

  relocations = []
  seen = set()
  for ordinal, recipe in getattr(tape, '_collective_relocations', {}).items():
    index = int(ordinal)
    if (str(index) != str(ordinal) or not 0 <= index < len(tape.instructions)
        or index in seen):
      raise ValueError('invalid collective relocation instruction index')
    seen.add(index)
    instruction = tape.instructions[index]
    operation = instruction.function._schema.name
    split = operation in {'vecops_comm::start_publication','vecops_comm::wait_publication'}
    if operation != recipe['operation'] or instruction.arguments[-1 if split else 0] is not None:
      raise ValueError('collective relocation instruction changed')
    relocations.append((index, recipe))
  # Canonical JSON sorts string keys ("10" before "2"). Preparing in that
  # order changes native descriptor/allocation order relative to live capture.
  # Validate indices before creating any plan, then follow instruction order.
  # A tape can contain hundreds of sites on the same communicator. Keep the
  # resolution local to this rebind so later calls check the live groups again.
  groups = {}
  publications = {}
  for index, recipe in sorted(relocations, key=lambda item: item[0]):
    instruction = tape.instructions[index]
    operation = instruction.function._schema.name
    selector = _group_selector(recipe)
    group = groups.get(selector)
    if group is None:
      group = groups[selector] = _group_for(selector)
    arguments = instruction.arguments
    split = operation in {'vecops_comm::start_publication','vecops_comm::wait_publication'}
    if operation in {'vecops_comm::run','vecops_comm::start_publication'}:
      out, inp = arguments[:2] if split else arguments[1:3]
      outputs, inputs = [meta(x) for x in out], [meta(x) for x in inp]
      options = dict(recipe['options'])
      levels = options.pop('copy_levels')
      if levels is None:
        handle = backend(group).prepare(recipe['kind'], outputs, inputs,
            options['output_splits'], options['input_splits'], options['root'], options['gather_receivers'],
            graph_backing=True)
      else:
        handle = backend(group).prepare_routed(recipe['kind'], outputs, inputs, levels, graph_backing=True)
      remember('vecops_comm::run', handle, group, kind=recipe['kind'], options=recipe['options'])
      if split:
        publications[str(index)] = (handle, group)
    elif operation == 'vecops_comm::wait_publication':
      handle, owner = publications.pop(recipe['publication_start'])
      if owner is not group:
        raise ValueError('collective publication changed its bound group')
    elif operation == 'vecops_comm::consume':
      name = recipe['operator_name']
      registration = _schema_bridge._registrations.get(tuple(name.split('::',1)))
      if registration is None or not registration.materialized:
        raise ValueError('collective consumer native registration is unavailable')
      handle = backend(group).prepare_consumer(meta(arguments[2]), meta(arguments[1]),
                                               name, recipe['specs'], recipe.get('read_passes', 0),
                                               graph_backing=True)
      remember(operation, handle, group, operator_name=name, specs=recipe['specs'],
               read_passes=recipe.get('read_passes', 0))
      tape.native_operators[operation] = (load_communication(), group, registration)
    else:
      raise ValueError('unsupported collective relocation operation')
    tape.native_operators.update({k:v for k,v in native_operators(group).items()
                                  if k not in tape.native_operators})
    relocated = (*arguments[:-1], handle) if split else (handle,*arguments[1:])
    tape.instructions[index] = replace(instruction, arguments=relocated)
  if publications:
    raise ValueError('collective publication template is missing a wait')
  tape._collective_relocations = {}


def record_deferred_consumer(source, output, operator_name, specs, group, owners, read_passes):
  """Collect a consumer kernel and logical effect before its DSO is published."""
  from .. import _precompile, _schema_bridge
  from ..graph import current_capture, AccessKind
  capture = current_capture()
  tape = getattr(capture, '_torch_replay_tape', None) if capture is not None else None
  if (_precompile.current_collector() is None
      or not getattr(tape, '_region_projection', False)):
    return False
  import torch
  import torch.distributed as dist
  from .. import TensorMeta
  from ..graph.torch import register_tensor
  group = group or dist.distributed_c10d._get_default_group()
  contract = group_contract(group)
  if not contract or contract['backend'] != 'vecops':
    raise ValueError('deferred consumer requires an initialized native group')
  registration = _schema_bridge._registrations.get(tuple(operator_name.split('::',1)))
  if registration is None or len(registration.kernel_def.inputs) != 2:
    raise ValueError('deferred consumer has no validated two-tensor declaration')
  symbols = _schema_bridge._ordered_values(registration.kernel_def, registration.spec_order)
  if len(symbols) != len(specs):
    raise ValueError('deferred consumer specialization contract changed')
  addresses = TensorMeta((len(contract['ranks']),), dtype='int64')
  target = TensorMeta(tuple(output.shape), strides=tuple(output.stride()), dtype=output.dtype)
  # Compiler work is not part of either semantic/executable model view.
  from ..graph._discovery import _compiler_bookkeeping
  with _compiler_bookkeeping():
    from .. import _C
    values={key:_C.DType(value) if registration.kernel_def.values[key]==_C.DTypeValue else value
            for key,value in zip(symbols,specs)}
    _precompile.maybe_collect_call(registration.operator, registration.kernel_def,
        (addresses,target), values, name=operator_name, source=registration.source)
  for tensor in (source,output):
    try:capture.tensor_id(tensor)
    except KeyError:register_tensor(capture,tensor,kind='external',external=True)
  from . import load_communication
  function = torch.ops.vecops_comm.consume.default
  event = capture.record_operator(function._schema.name,
      inputs=[(output,AccessKind.read_write,'output'),(source,AccessKind.read,'input')],outputs=[],
      attributes={'schema':str(function._schema),'deferred_collective':True})
  ordinal = len(tape.instructions)
  tape.record(function,(None,output,source),{},None,event)
  relocations = getattr(tape,'_collective_relocations',None)
  if relocations is None:relocations=tape._collective_relocations={}
  relocations[str(ordinal)] = dict(version=COLLECTIVE_TEMPLATE_VERSION, operation=function._schema.name,
      **contract, operator_name=operator_name, specs=list(specs), read_passes=read_passes)
  tape.native_operators[function._schema.name] = (load_communication(),group,tuple(owners))
  return True
