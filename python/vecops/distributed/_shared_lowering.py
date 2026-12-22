# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Cold shared-page lowering for private graph collectives."""
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import statistics


_OPERATION = 'vecops_comm::run'
_BORROWED = 'vecops_comm::consume'
_WAIT_PUBLICATION = 'vecops_comm::wait_publication'
_VIEW = {
    'aten::alias', 'aten::detach', 'aten::view', 'aten::_unsafe_view',
    'aten::reshape', 'aten::reshape_as', 'aten::slice', 'aten::narrow',
    'aten::select', 'aten::split', 'aten::split_with_sizes', 'aten::unbind',
    'aten::unsqueeze', 'aten::squeeze', 'aten::transpose', 'aten::permute',
    'aten::flatten', 'aten::unflatten', 'aten::movedim',
}


def _json(value):
  return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def profile_manifest(path):
  """Read once at group construction, then attest the same bytes on all ranks."""
  if path is None:
    return {}, None
  from .shared_calibration import PROFILE_SCHEMA
  data = path.read_bytes()
  obj = json.loads(data)
  if obj.get('schema') != PROFILE_SCHEMA or not isinstance(obj.get('cases'), dict):
    raise ValueError('invalid shared-page calibration profile')
  return obj['cases'], hashlib.sha256(data).hexdigest()


def _choose(samples, operation, minimum_gain):
  if not isinstance(samples, dict):
    return None
  def elapsed(name):
    row = samples.get(name)
    if (not isinstance(row, list) or len(row) < 3 or
        any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0 for x in row)):
      return None
    return row
  if not (base := elapsed('copy')):
    return None
  choices = []
  for name in ('source', 'destination') if operation == 'all_to_all' else ('source',):
    if (row := elapsed(name)) and len(row) == len(base):
      # All batches must confirm the requested gain. A lucky median cannot
      # admit a route whose slowest batch overlaps the copy baseline.
      if max(row) < min(base)*(1-minimum_gain):
        choices.append((statistics.median(row), name))
  return min(choices)[1] if choices else None


def _refs(value):
  from vecops.graph._replay import _Ref
  if isinstance(value, _Ref):
    yield value
  elif isinstance(value, (list, tuple)):
    for item in value:
      yield from _refs(item)
  elif isinstance(value, dict):
    for item in value.values():
      yield from _refs(item)


@dataclass(frozen=True)
class _Candidate:
  operation: str
  ordinal: int
  first: int
  last: int
  source: str
  target: str
  block_bytes: int
  dtype: str
  stripe_layout: tuple[int,bool,bool]
  references: tuple
  contract: dict


def _kernel_identity(name, registration):
  """Identify a DSL entry within its measured image, independent of installation.

  A dispatcher token includes the SDK path. A single native image can also
  contain many entries. Pair the declared name with the exact image hashes,
  ABI arguments, workspace and placements recorded by the caller.
  """
  if name.startswith('vecops_language::k_'):
    return ('vecops_language', registration.kernel_def.name)
  return name


def _artifact_hash(path):
  from ._routing import _binary_hashes
  path = Path(path).resolve()
  stat = path.stat()
  receipt = str(path),stat.st_ino,stat.st_size,stat.st_mtime_ns
  if receipt not in _binary_hashes:
    with path.open('rb') as stream:
      _binary_hashes[receipt] = hashlib.file_digest(stream,'sha256').hexdigest()
  return _binary_hashes[receipt]


def _candidate(plan, ordinal, collective, recipe, page, prepared_endpoints, workspaces, uses, ordinals,
               alias_nodes, reject):
  import torch
  from vecops import _schema_bridge
  from vecops.graph._pointwise import contiguous_layout
  from vecops.graph._replay import _Ref, _is_identity_tensor_instruction
  tape = plan.capture._torch_replay_tape
  execution = plan.execution
  item = tape.instructions[ordinal]
  outputs, inputs = item.arguments[1:3]
  kind = recipe['kind']
  world = len(recipe['ranks'])
  options = recipe['options']
  if world < 2 or options['copy_levels'] is not None or options['root']:
    return reject('group or explicit collective options')
  borrowed = kind == 'borrowed_all_gather'
  if borrowed:
    outputs, inputs = (), (inputs,)
    operation = 'borrowed_all_gather'
  else:
    operation = 'all_to_all' if kind.startswith('all_to_all') else 'all_gather'
  if (not inputs or (not borrowed and not outputs) or
      not all(isinstance(x, _Ref) for x in (*inputs, *outputs))):
    return reject('tensor arity')

  def blocks(refs, count, splits=()):
    rows = [execution.tensors[ref.id] for ref in refs]
    root = rows[0].storage_id
    metadata = [row.metadata for row in rows]
    if any(row.storage_id != root for row in rows):
      return
    if any(m.dtype != metadata[0].dtype or m.device != 'cpu' or m.requires_grad or
           m.layout != 'torch.strided' or type(m.logical_bytes) is not int or not m.logical_bytes or
           not all(type(n) is int for n in (*m.shape,*m.strides,m.storage_offset,m.element_size))
           for m in metadata):
      return
    total = sum(m.logical_bytes for m in metadata)
    if total % count:
      return
    block = total//count
    if block % page or execution.storages[root].bytes != total:
      return
    stripe = 0
    if len(rows) == count:
      if all(contiguous_layout(m.shape,m.strides) for m in metadata):
        if any(m.logical_bytes != block or m.storage_offset*m.element_size != i*block
               for i,m in enumerate(metadata)):
          return
      else:
        # Exact partition of a dense [outer, peers, inner] storage.
        # A peer view selects one page-aligned run from each outer row.
        first = metadata[0]
        suffix, inner = len(first.shape), 1
        while suffix and (first.shape[suffix-1] == 1 or first.strides[suffix-1] == inner):
          inner *= first.shape[suffix-1]
          suffix -= 1
        stripe = inner*first.element_size
        pitch = inner*count
        if count == 1 or not suffix or stripe % page:
          return
        for length,stride in reversed(tuple(zip(first.shape[:suffix],first.strides[:suffix]))):
          if length != 1 and stride != pitch:
            return
          pitch *= length
        if any(m.shape != first.shape or m.strides != first.strides or m.logical_bytes != block
               or m.storage_offset != i*inner for i,m in enumerate(metadata)):
          return
    elif len(rows) != 1 or metadata[0].storage_offset or not contiguous_layout(metadata[0].shape,metadata[0].strides):
      return
    if splits:
      m = metadata[0]
      unit = m.element_size if kind == 'all_gatherv' else math.prod(m.shape[1:])*m.element_size
      if len(splits) != count or any(value*unit != block for value in splits):
        return
    return root, block, metadata[0].dtype, stripe

  source = blocks(inputs, world if operation == 'all_to_all' else 1, options['input_splits'])
  target = blocks(outputs, world, options['output_splits']) if not borrowed else None
  if source is None or (not borrowed and (
      target is None or source[1:3] != target[1:3] or source[0] == target[0])):
    return reject('rank blocks do not partition distinct page-aligned storages')
  target_stripe = target[3] if target else 0
  if source[3] and target_stripe and source[3] != target_stripe:
    return reject('incompatible interleaved stripe sizes')
  src, block_bytes, dtype, source_stripe = source
  dst = target[0] if target else src
  stripe_layout = (source_stripe or target_stripe,bool(source_stripe),bool(target_stripe))
  for storage_id in ((src,) if borrowed else (src,dst)):
    storage = execution.storages[storage_id]
    if (storage.external or storage.persistent or storage_id not in plan._owned_storages or
        any(execution.tensors[x].escapes or x in plan.replacements for x in storage.tensors)):
      return reject('collective storage is not private and graph-owned')

  start = plan.synchronous_publications.get(ordinal)
  if pair := plan.graph_action_phases.get(ordinal):
    _, start=pair
  src_uses = [(n,u) for n,u in uses[src] if n not in (start,ordinal)]
  dst_uses = [(n,u) for n,u in uses[dst] if n not in (start,ordinal)] if not borrowed else ()
  writers = [(n,u) for n,u in src_uses if u.access.writes]
  if (len(writers) != 1 or (not borrowed and not dst_uses) or
      any(n <= ordinal or u.access.value != 'read' for n,u in dst_uses)):
    return reject('requires one producer and invocation-local read-only consumers')
  last = ordinal if borrowed else max(n for n,_ in dst_uses)
  first, writer = writers[0]
  if any(not first <= n < ordinal for n,_ in src_uses):
    return reject('collective source accessed outside its write lease')
  m = execution.tensors[writer.tensor_id].metadata
  if (first >= ordinal or m.storage_offset or
      m.logical_bytes != execution.storages[src].bytes or not contiguous_layout(m.shape,m.strides)):
    return reject('producer does not define the full contiguous storage')

  # Require recorded native effects between the producer and last consumer.
  # View-only instructions are allowed and preserve the captured byte geometry.
  # Only native effects on the same resident team can run with an open lease.
  # Opaque dispatch could fail without notifying the waiting peers.
  source_placement = [prepared_endpoints(ref) for ref in inputs]
  target_placement = [prepared_endpoints(ref) for ref in outputs]
  interval, references, addresses = [], set(), [collective.abi_address]
  for index in range(first,last+1):
    if index == start:
      continue
    if index == ordinal:
      interval.append({'collective':kind})
      if borrowed:
        lease = collective
        consumer = lease.consumer
        workspace = workspaces(ordinal,lease)
        endpoints = [prepared_endpoints(item.arguments[1]),source_placement[0]]
        if consumer is None or lease.consumer_contract is None or workspace is None or not all(endpoints):
          return reject('borrowed consumer placement or native contract unavailable')
        addresses.append(consumer[0].abi_address)
        interval[-1].update(consumer=lease.consumer_contract,workspace=workspace,
                            arguments=[{'placement':endpoint} for endpoint in endpoints],
                            kernel='borrowed consumer')
        references.add(inputs[0].id)
      continue
    instruction = tape.instructions[index]
    name = instruction.function._schema.name
    args = plan.native_rewrites.get(index,instruction.arguments)
    if plan.options['native_pointwise'] and _is_identity_tensor_instruction(instruction):
      continue
    if index in plan.pointwise:
      compiled,a,b,result,alpha = plan.pointwise[index]
      function,specs = compiled.explicit_torch_binding()
      name,args = function._schema.name,(a,b,result,alpha,*specs)
    elif index in ordinals and index not in alias_nodes:
      return reject('runtime view interrupts the resident interval: '+name)
    elif index in alias_nodes or (name in {'aten::empty','aten::empty_strided','aten::empty_like'}
        and (result := tuple(_refs(instruction.result)))
        and all(ref.id in plan.static_factories for ref in result)):
      continue
    elif name.startswith('aten::') or instruction.function._schema.returns:
      return reject('unfused operator in producer-consumer interval: '+name)
    prepared = plan.prepared_cache.get(index)
    registration = _schema_bridge._registrations.get(tuple(name.split('::',1)))
    if prepared is not None and name in {_OPERATION,_BORROWED}:
      if any(execution.tensors[ref.id].storage_id in (src,dst) for ref in _refs(args)):
        return reject('intervening collective uses shared storage')
      addresses.append(prepared[0].abi_address)
      interval.append({'kernel':name,'route':list(prepared[0].native.route_modes)})
      continue
    if prepared is None or registration is None or not registration.materialized:
      return reject('operator has no native plan in producer-consumer interval: '+name)
    addresses.append(prepared[0].abi_address)
    if index == first:
      # A write-only out parameter is the producer's complete data definition.
      if not any(isinstance(ref,_Ref) and ref.id == writer.tensor_id and flag == 2
                 for ref,flag in zip(args,prepared[1])):
        return reject('producer lacks a write-only ABI operand')
    if not borrowed and any(isinstance(ref,_Ref) and execution.tensors[ref.id].storage_id == dst and flag != 1
           for ref,flag in zip(args,prepared[1])):
      return reject('consumer ABI does not grant read-only access')
    workspace = workspaces(index,prepared[0])
    if workspace is None:
      return reject('native workspace placement unavailable')
    unobserved_read_bytes = 0
    def contract(arg, flag):
      nonlocal unobserved_read_bytes
      if isinstance(arg,_Ref):
        tensor = execution.tensors[arg.id]
        m = tensor.metadata
        role = 'source' if tensor.storage_id == src else 'target' if tensor.storage_id == dst else 'other'
        if role != 'other':
          if (m.dtype != dtype or m.requires_grad or not all(
              type(n) is int and n >= 0 for n in (*m.shape,*m.strides,m.storage_offset,m.element_size))):
            raise ValueError('incompatible shared tensor alias')
          span = (0 if 0 in m.shape else 1+sum((n-1)*s for n,s in zip(m.shape,m.strides)))
          if (m.storage_offset+span)*m.element_size > execution.storages[tensor.storage_id].bytes:
            raise ValueError('shared tensor alias extends beyond its storage')
        references.add(arg.id)
        endpoint = prepared_endpoints(arg)
        # An invocation input can have no durable NUMA identity. Permit at most
        # one page worth of unchanged read operands per kernel in the measured
        # interval. All rebound tensors and large operands require placement.
        if endpoint is None and role == 'other' and flag == 1 and type(m.logical_bytes) is int:
          unobserved_read_bytes += m.logical_bytes
          if 0 < m.logical_bytes and unobserved_read_bytes <= page and contiguous_layout(m.shape,m.strides):
            endpoint = {'unchanged_read_bytes':m.logical_bytes}
        return {'tensor':[m.shape,m.strides,m.dtype,m.storage_offset], 'role':role,
                'placement':endpoint}
      if arg is None or type(arg) in (bool,int,str) or (type(arg) is float and math.isfinite(arg)):
        return arg
      if isinstance(arg, torch.dtype):
        return ('torch.dtype',str(arg))
      raise ValueError('non-static native operand in shared-page candidate')
    try:
      identity = _kernel_identity(name, registration)
      interval.append({'kernel':identity,'bridge_binary':_artifact_hash(registration.adapter.artifact),
                       'kernel_binary':_artifact_hash(prepared[0].artifact_path),
                       'workspace':workspace,
                       'arguments':[contract(arg,prepared[1][i] if i < len(prepared[1]) else None)
                                    for i,arg in enumerate(args)]})
    except (ValueError,OSError):
      return reject('non-static kernel arguments')

  from . import load_communication
  artifacts = load_communication().shared_exchange_artifacts(addresses)
  if not artifacts:
    return reject('producer and consumers do not share one resident execution team')
  try:
    for entry,path in zip((entry for entry in interval if 'kernel' in entry),artifacts[1:],strict=True):
      entry['provider_binary'] = _artifact_hash(path)
  except OSError:
    return reject('native artifact could not be identified')
  copy_route = list(collective.native.route_modes)
  if ordinal in plan.graph_action_phases:
    active = plan.prepared_cache[ordinal][0]
    copy_route = [row['data_action'] for row in active.graph_action_metadata]
  return _Candidate(operation,ordinal,first,last,src,dst,block_bytes,dtype,stripe_layout,tuple(sorted(references)),
      {'kind':kind,'operation':operation,'bytes':block_bytes,'dtype':dtype,
       'source_placement':source_placement,'target_placement':target_placement,
       'interval':interval,'stripe_layout':stripe_layout,
       'copy_route':copy_route})


def enabled():
  from ._routing import has_shared_routes
  return has_shared_routes()


@dataclass(frozen=True)
class _MixedProducerCandidate:
  submit: int
  await_: int
  storage: str
  page: int


@dataclass(frozen=True)
class _MixedProducer:
  submit: int
  await_: int
  storage: str
  pools: tuple[str, ...]
  page: int


def discover_mixed_producers(plan, eligible):
  """Agree on which sites may configure a graph-owned source allocation."""
  from vecops.graph._pointwise import contiguous_layout
  from vecops.graph._replay import _Ref, _replay_operands
  from ._resident import _TransferAction

  tape = plan.capture._torch_replay_tape
  execution = plan.execution
  candidates = []
  uses = defaultdict(list)
  for await_,(phase,submit) in sorted(plan.graph_action_phases.items()):
    if phase != 'await':
      continue
    action = plan.prepared_cache[submit][0]
    if not isinstance(action,_TransferAction) or (geometry := action.native.producer_geometry) is None:
      continue
    inputs = tape.instructions[submit].arguments[1]
    if len(inputs)!=1 or not isinstance(inputs[0],_Ref):
      candidates.append((submit,await_,action.native,None,None,*geometry))
      continue
    source = inputs[0]
    storage = execution.tensors[source.id].storage_id
    candidates.append((submit,await_,action.native,source,storage,*geometry))
    if storage in eligible:
      uses.setdefault(storage,[])
  if not candidates:
    return ()
  if uses:
    events = {event.id:event for event in execution.events}
    for ordinal,instruction in enumerate(tape.instructions):
      for use in events[instruction.event_id].uses:
        storage = execution.tensors[use.tensor_id].storage_id
        if storage in uses and use.access.value not in {'allocate','alias'}:
          uses[storage].append((ordinal,use))

  def complete(metadata, size):
    return (metadata.device=='cpu' and metadata.layout=='torch.strided' and
            not metadata.storage_offset and not metadata.requires_grad and
            metadata.logical_bytes==size and contiguous_layout(metadata.shape,metadata.strides))

  def candidate(submit,await_,source,storage,size,page):
    if not size or not page or size%page or storage not in uses:
      return None
    row=execution.storages[storage]
    if (row.external or row.persistent or row.bytes!=size or
        any(execution.tensors[ref].escapes or ref in plan.replacements for ref in row.tensors) or
        not complete(execution.tensors[source.id].metadata,size)):
      return None
    accesses=[(ordinal,use) for ordinal,use in uses[storage] if ordinal not in (submit,await_)]
    writers=[(ordinal,use) for ordinal,use in accesses if use.access.writes]
    if len(writers)!=1:
      return None
    first,writer=writers[0]
    if (first>=submit or any(ordinal<first for ordinal,_ in accesses) or
        not complete(execution.tensors[writer.tensor_id].metadata,size)):
      return None
    prepared=plan.prepared_cache.get(first)
    if prepared is None:
      return None
    lease,flags,_,outputs=prepared
    if outputs or getattr(lease,'graph_action_name',None):
      return None
    original=tape.instructions[first]
    args=plan.native_rewrites.get(first,original.arguments)
    if first in plan.pointwise:
      compiled,a,b,output,alpha=plan.pointwise[first]
      _,specs=compiled.explicit_torch_binding()
      args=(a,b,output,alpha,*specs)
    elif original.function._schema.returns:
      return None
    operands=_replay_operands(args,getattr(lease,'argument_paths',None))
    # Ordinary source kernels advertise native operand flags for a prefix.
    # Concrete specialization constants follow it in the dispatcher schema.
    if len(operands)<len(flags) or any(_refs(operands[len(flags):])):
      return None
    relevant=[(ref.id,flag) for ref,flag in zip(operands,flags)
              if isinstance(ref,_Ref) and execution.tensors[ref.id].storage_id==storage]
    if relevant!=[(writer.tensor_id,2)]:
      return None
    return _MixedProducerCandidate(submit,await_,storage,page)

  selected = []
  for submit,await_,native,source,storage,size,page in candidates:
    proposed = candidate(submit,await_,source,storage,size,page)
    if native.producer_consensus(proposed is not None):
      selected.append(proposed)
  return tuple(selected)


def prepare_mixed_producers(plan, eligible, candidates):
  selected, used = [], set()
  for site in plan.mixed_producer_candidates:
    native=plan.prepared_cache[site.submit][0].native
    allowed = tuple(native.producer_pools(candidates if site.storage in eligible-used else ()))
    if allowed:
      selected.append(_MixedProducer(site.submit,site.await_,site.storage,allowed,site.page))
      used.add(site.storage)
  return tuple(selected)


def bind_mixed_producers(plan, program, bindings):
  import torch
  from ._workspace import export_range

  for site in plan.mixed_producers:
    native=plan.prepared_cache[site.submit][0].native
    key=bindings.get(site.storage,site.storage)
    try:
      backing=export_range(program, key)
      address=program.tensor(key,(1,),torch.uint8).data_ptr()
    except (RuntimeError,ValueError,KeyError):
      # Join native setup even on local failure, so no peer waits for an
      # export which this rank cannot provide.
      backing,address=(),0
    native.bind_producer(backing,address)


@dataclass(frozen=True)
class _SharedSite:
  candidate: _Candidate
  group: object
  route: str
  case: str
  owner: str
  last_reader: int
  existing_fence: bool
  page: int
  pool: str
  audit: dict
  rank: int

  @property
  def storages(self):
    return {self.candidate.source, self.candidate.target}


def _exchange_candidates(planner, records):
  """One store publication per cohort, independent of local eligibility."""
  if planner.shared_profile or planner.shared_audit:
    key = f'vecops/shared-lowering/{planner.shared_ordinal}/'
    planner.shared_ordinal += len(records)
    planner.store.set(key+str(planner.rank), _json(records))
    peers = [json.loads(planner.store.get(key+str(rank))) for rank in range(planner.size)]
  else:
    peers = [records]
  if any(len(peer) != len(records) for peer in peers):
    raise ValueError('shared-page collective preparation count differs between ranks')
  for column in zip(*peers):
    if len({r['kind'] for r in column}) != 1 or len({r['site'] for r in column if r['site']}) > 1:
      raise ValueError('shared-page collective preparation order differs between ranks')
  return peers


def prepare(plan, placement, workspaces, eligible):
  """Select and describe physical owner, borrowed aliases and last-reader edge."""
  from . import backend
  from ._routing import for_backend
  from ._template import live_group
  from .tuning import _shared_case
  from vecops.graph._replay import _is_identity_tensor_instruction
  audit = os.environ.get('VECOPS_SHARED_PAGE_AUDIT')
  tape = plan.capture._torch_replay_tape
  execution = plan.execution
  indexed = []
  for index, instruction in enumerate(tape.instructions):
    name = instruction.function._schema.name
    if name in {_OPERATION,_BORROWED}:
      indexed.append((index,instruction,name,instruction.arguments[0]))
    elif name == _WAIT_PUBLICATION:
      indexed.append((index,instruction,_OPERATION,instruction.arguments[-1]))
  if not indexed:
    return (), {}
  groups = {handle:live_group(name,handle) for _,_,name,handle in indexed}
  groups = {handle:(group,backend(group)) for handle,group in groups.items() if group is not None}
  planners = {handle:for_backend(native) for handle,(_,native) in groups.items()}
  if not audit and not any(p and p.shared_profile for p in planners.values()):
    return (), {}
  view_ordinals, alias_nodes, uses = set(), set(), defaultdict(list)
  anchors = defaultdict(list)
  for identity in (*plan.bound_order, *plan.static_factories,
                  *(ref.id for ref in tape.input_refs if hasattr(ref,'id')),
                  *(descriptor[3].id for ordinal,descriptor in plan.pointwise.items()
                    if ordinal not in plan.pointwise_inplace)):
    tensor = execution.tensors[identity]
    anchors[tensor.storage_id].append(identity)
  events = {event.id:event for event in execution.events}
  for index,instruction in enumerate(tape.instructions):
    if plan.options['native_pointwise'] and _is_identity_tensor_instruction(instruction):
      continue
    event = events[instruction.event_id]
    if instruction.function._schema.name in {'aten::empty','aten::empty_strided','aten::empty_like'}:
      outputs = tuple(_refs(instruction.result))
      if outputs and all(ref.id in plan.static_factories for ref in outputs):
        continue
    if (instruction.function._schema.name in _VIEW and
        (instruction.function._schema.name == 'aten::reshape_as' or not tuple(_refs(instruction.arguments[1:])))):
      inputs = {execution.tensors[ref.id].storage_id for ref in _refs(instruction.arguments[:1])}
      outputs = tuple(_refs(instruction.result))
      if (outputs and all(execution.tensors[ref.id].storage_id in inputs for ref in outputs) and
          not any(use.access.writes for use in event.uses)):
        view_ordinals.add(index)
        if all(any(execution.tensors[root].metadata.dtype == execution.tensors[ref.id].metadata.dtype
                   and plan.tensor_spans[root][0] <= plan.tensor_spans[ref.id][0]
                   and plan.tensor_spans[ref.id][1] <= plan.tensor_spans[root][1]
                   for root in anchors[execution.tensors[ref.id].storage_id]) for ref in outputs):
          alias_nodes.add(index)
        continue
    for use in event.uses:
      if use.access.value not in {'allocate','alias'}:
        uses[execution.tensors[use.tensor_id].storage_id].append((index,use))
  from ._template import _plans
  barriers = []
  for index,_,name,handle in indexed:
    if name == _OPERATION and _plans[(_OPERATION,handle)][1]['kind'] == 'barrier':
      entry = plan.prepared_cache.get(index)
      if entry is not None:
        barriers.append((index, entry[0]))
  proposals = []
  for ordinal,instruction,name,handle in indexed:
    planner = planners.get(handle)
    prepared = plan.prepared_cache.get(ordinal)
    collective = plan.shared_page_candidates.get(ordinal)
    if collective is None and prepared is not None and ordinal not in plan.graph_action_phases:
      collective=prepared[0]
    if planner is None:
      continue
    if name == _BORROWED:
      recipe = dict(kind='borrowed_all_gather',
                    options=dict(input_splits=(),output_splits=(),root=0,copy_levels=None))
    else:
      recipe = _plans[(_OPERATION,handle)][1]
    recipe = {**recipe,'ranks':range(planner.size)}
    if recipe['kind'] not in {'all_gather','all_gather_into_tensor','all_gatherv','all_to_all',
                              'all_to_all_single','borrowed_all_gather'}:
      continue
    group,native = groups[handle]
    reasons = []
    candidate = (_candidate(plan,ordinal,collective,recipe,native.payload_page,placement,workspaces,uses,
                            view_ordinals,alias_nodes,reasons.append)
                 if collective is not None else None)
    row = None
    fence, fence_site = None, 0
    if candidate is not None and {candidate.source,candidate.target} <= eligible:
      for index,lease in barriers:
        if index > candidate.last and lease.capacity_provider_id == collective.capacity_provider_id:
          fence, fence_site = index, lease.logical_site
          break
      row = {**candidate.contract, 'payload_pool':native.payload_pool}
      scopes = [scope.removeprefix('vecops.calibration:')
                for scope in events[instruction.event_id].scope
                if scope.startswith('vecops.calibration:')]
      if scopes:
        row['calibration_scope'] = scopes
    record = dict(kind=recipe['kind'], site=collective.logical_site if collective is not None else 0,
                  candidate=row, fence=fence_site, first=candidate.first if row else -1,
                  last=candidate.last if row else -1)
    proposals.append((planner, record, ordinal, candidate, fence, group, native, reasons))

  # Overlapping groups must agree on the preceding local decisions before
  # their next vote. Within one cohort, every rank can replay the same greedy
  # selector using the per-rank interval endpoints in the published table.
  from itertools import groupby
  selected, measurements, last = [], {}, -1
  for planner, wave in groupby(proposals, key=lambda p: p[0]):
    batch = list(wave)
    records = [p[1] for p in batch]
    for record in records:
      if record['first'] <= last:
        record['candidate'] = None
        record['fence'] = 0
    peers = _exchange_candidates(planner, records)
    limits = [-1] * len(peers)
    for proposal, column in zip(batch, zip(*peers), strict=True):
      _, recipe, ordinal, candidate, fence, group, native, reasons = proposal
      rows = [entry['candidate'] if entry['first'] > end else None
              for entry, end in zip(column, limits)]
      if not all(rows) or not recipe['fence'] or any(r['fence'] != recipe['fence'] for r in column):
        fence = None
      complete = (all(rows) and len({(r['bytes'],r['dtype'],tuple(r['stripe_layout'])) for r in rows}) == 1 and
                  all(all(arg.get('placement') is not None for entry in r['interval'] for arg in entry.get('arguments',[])
                          if isinstance(arg,dict)) for r in rows))
      case = _shared_case(planner, rows, fence is not None) if complete else None
      route = (_choose(planner.shared_profile.get(case),candidate.operation,
                       planner.policy.get('minimum_gain',.05)) if case is not None else None)
      measure = planner.shared_measure
      recording = bool(measure and case and
          (not planner.shared_kinds or candidate.operation in planner.shared_kinds) and
          (not planner.shared_cases or case in planner.shared_cases))
      if recording:
        route = measure if measure in {'source','destination'} and (
            measure == 'source' or candidate.operation == 'all_to_all') else None
        measurements[ordinal] = (candidate,case,'copy',planner.rank,planner.size,
            candidate.last if fence is None else fence)
        last = candidate.last
        limits = [entry['last'] for entry in column]
      if route:
        owner = 'source_placement' if route == 'source' else 'target_placement'
        if not all(row[owner] and all(endpoint and set(endpoint)=={row['payload_pool']}
                                      for endpoint in row[owner]) for row in rows):
          reasons.append('shared backing would change the owning endpoint placement')
          route = None
      audit_row = dict(graph=plan.capture.name,ordinal=ordinal,kind=recipe['kind'],
          local_candidate=candidate is not None,case=case,rows=rows,selected=route,
          observed_shared_pages=None,shared_backing=None,reasons=reasons,
          last_reader_barrier=fence is not None)
      if route is None:
        _record(audit_row,planner.rank)
        continue
      if recording:
        measurements[ordinal] = (candidate,case,route,planner.rank,planner.size,
            candidate.last if fence is None else fence)
      owner = candidate.source if route == 'source' else candidate.target
      selected.append(_SharedSite(candidate,group,route,case,owner,
          candidate.last if fence is None else fence,fence is not None,native.payload_page,
          native.payload_pool,audit_row,planner.rank))
      last = candidate.last
      limits = [entry['last'] for entry in column]
  return selected, measurements


def _record(row, rank):
  if audit := os.environ.get('VECOPS_SHARED_PAGE_AUDIT'):
    with open(f'{audit}.{rank}.jsonl','a') as stream:
      print(_json(row),file=stream)


def bind(plan, program, bindings):
  """Import graph-planned backing and bind private logical tensors to its views."""
  from . import PageExchange
  from ._workspace import export_range
  import torch

  aliases, regions = {}, []
  for site in plan.shared_sites:
    candidate = site.candidate
    dtype = getattr(torch,candidate.dtype.removeprefix('torch.'))
    operation = 'all_gather' if candidate.operation == 'borrowed_all_gather' else candidate.operation
    backing = export_range(program, bindings.get(site.owner,site.owner))
    region = PageExchange((candidate.block_bytes//torch.empty((),dtype=dtype).element_size(),),
        dtype,group=site.group,operation=operation,placement=site.route,
        _stripe_layout=candidate.stripe_layout,_backing=backing)
    program.retain_binding(region)
    roots = {candidate.source:region.producer()}
    if candidate.operation != 'borrowed_all_gather':
      roots[candidate.target] = region.consumer()
    for storage, root in roots.items():
      for identity in plan.execution.storages[storage].tensors:
        meta = plan.execution.tensors[identity].metadata
        aliases[identity] = root.as_strided(meta.shape,meta.strides,meta.storage_offset)
    if os.environ.get('VECOPS_SHARED_PAGE_AUDIT'):
      slot = program.program.bindings[bindings.get(site.owner,site.owner)]
      _record(site.audit | dict(observed_shared_pages=_observe_pages(program.runtime,program.view,region),
                               shared_backing=[slot.slot,slot.view_offset_bytes]),site.rank)
    regions.append((site,region))
  return aliases, regions


def _observe_pages(runtime, view, region):
  from vecops.memory import native
  result = {}
  for role,tensor in (('producer',region.producer()),('consumer',region.consumer())):
    address = native.VirtualAddress()
    address.address_space, address.value = 'host', tensor.data_ptr()
    external = native.ExternalMemoryView('shared-page-audit-'+role,address,
        tensor.untyped_storage().nbytes(),tensor,None,role == 'consumer')
    try:
      observation = runtime.observe_external(view,external)
    except (RuntimeError,ValueError):
      result[role] = None
      continue
    result[role] = ([[segment.pool,segment.size_bytes] for segment in observation.observed_placement]
                    if observation.complete else None)
  return result
