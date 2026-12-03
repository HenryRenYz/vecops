# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Cold collective-to-kernel-plan adapter; graph replay contains no Python."""
from dataclasses import dataclass
from types import SimpleNamespace


@dataclass
class _Lease:
  native: object
  argument_paths: tuple[str, ...]
  consumer: object = None
  route_planner: object = None
  kind: str = 'all_gather'
  input_bytes: int = 0
  output_paths: tuple[str,...] = ()
  input_paths: tuple[str,...] = ()
  routing: object = None
  consumer_contract: object = None
  logical_site: int = 0
  publication_ticket: object = None

  @property
  def placement_paths(self):
    return self.argument_paths if self.route_planner is not None else ()

  def set_logical_site(self,graph,scope,ordinal,operation):
    from hashlib import sha256
    import json
    if self.publication_ticket is not None:
      operation='vecops_comm::run'
    encoded=json.dumps([graph,scope,ordinal,operation],separators=(',',':')).encode()
    self.logical_site=int.from_bytes(sha256(encoded).digest()[:8],'big') or 1
    self.native.set_logical_site(self.logical_site)

  def configure_tensor_placements(self,endpoints):
    if self.route_planner is not None:
      self.routing=self.route_planner.configure(self.native,kind=self.kind,
          inputs=[endpoints.get(path) for path in self.input_paths],
          outputs=[endpoints.get(path) for path in self.output_paths],input_bytes=self.input_bytes,
          consumer=self.consumer_contract,previous=self.routing,logical_site=self.logical_site)

  @property
  def collective_workspace_provider(self):
    return self.native

  @property
  def capacity_provider_id(self):
    return self.native.capacity_provider_id

  def provision_capacity(self, *, allow_growth=True):
    """Collectively provision this provider after all local plans are registered.

    The native adapter drains queued work and releases the GIL for the cold
    stopped/remap handshake. Return is any-rank root growth, or the need for
    growth if allocation was deferred by the caller.
    """
    return self.native.provision_capacity(allow_growth)

  def preparation_consensus(self,local_success):
    """Cold all-rank AND; false does not poison a valid preparation group."""
    return self.native.preparation_consensus(local_success)

  @property
  def buffer_requirements(self):
    return self.consumer[0].buffer_requirements if self.consumer is not None else []

  def activate_buffers(self, bindings, owner):
    if self.consumer is not None:
      self.consumer[0].activate_buffers(bindings, owner)
    elif bindings:
      raise ValueError('collective without a nested consumer has no kernel buffers')

  def suspend_buffers(self):
    if self.consumer is not None:
      self.consumer[0].suspend_buffers()

  @property
  def abi_address(self):
    return self.native.abi_address


@dataclass
class _ExchangeLease:
  native: object
  argument_paths = ('3:0', '3:1')
  buffer_requirements = ()

  @property
  def abi_address(self):
    return self.native.abi_address

  def activate_buffers(self, bindings, owner):
    if bindings:
      raise ValueError('page exchange synchronization has no workspace')

  def suspend_buffers(self):
    pass


@dataclass
class _TransferAction:
  native: object
  argument_paths: tuple[str, ...]
  graph_action_name: str
  code: object
  workspace_owner: object = None

  @property
  def buffer_requirements(self):
    size = self.native.workspace_bytes
    if not size:
      return ()
    return (dict(name='transfer', bytes=size, replicas=1, replica_stride=size,
                 alignment=self.native.workspace_alignment, domain='global', retained=True),)

  @property
  def abi_address(self):
    return self.native.abi_address

  @property
  def graph_action_metadata(self):
    return self.native.receipt

  def activate_buffers(self, bindings, owner):
    if not self.native.workspace_bytes:
      if bindings:
        raise ValueError('collective action has no graph workspace')
      return
    if set(bindings) != {'transfer'}:
      raise ValueError('collective graph workspace is missing')
    entry = bindings['transfer']
    self.native.bind_workspace(entry['address'], entry['bytes'])
    self.workspace_owner = owner

  def suspend_buffers(self):
    if self.workspace_owner is not None:
      self.native.bind_workspace(0, 0)
      self.workspace_owner = None

  def bind_graph_action_aliases(self, relations):
    if self.graph_action_name == 'comm.submit':
      self.native.check_aliases(relations)


def validate_exchange_leases(execution, phases, boundary_tensors):
  """Verify phase order and storage permissions before preparing native plans."""
  if not phases:
    return
  storages = {}
  slots = {}
  for handle, _phase, slot, tensors in phases.values():
    key = (handle, slot)
    pair = tuple(execution.tensors[ref.id].storage_id for ref in tensors)
    if len(pair) != 2 or pair[0] == pair[1] or slots.setdefault(key, pair) != pair:
      raise ValueError('page exchange slot must use a fixed pair of storage bindings')
    for index, storage in enumerate(pair):
      if storages.setdefault(storage, (key, index)) != (key, index):
        raise ValueError('page exchange slots must have distinct storage bindings')
  if any(execution.tensors[ref.id].storage_id in storages
         for ref in boundary_tensors if hasattr(ref, 'id')):
    raise ValueError('page exchange aliases must stay within the graph invocation')

  state = dict.fromkeys(slots, 0)
  for event in execution.events:
    if event.id in phases:
      handle, phase, slot, _tensors = phases[event.id]
      key = (handle, slot)
      if state[key] != phase:
        raise ValueError('page exchange requires begin, publish and retire in order')
      state[key] = (phase+1) % 3
      continue
    for use in event.uses:
      access = use.access.value
      binding = storages.get(execution.tensors[use.tensor_id].storage_id)
      if binding is None or access in {'alias', 'allocate'}:
        continue
      key, index = binding
      if index == 1 and use.access.writes:
        raise ValueError('page exchange consumer storage is read-only')
      if state[key] != index+1:
        raise ValueError('page exchange storage used outside its lease')
  if any(state.values()):
    raise ValueError('page exchange lease must be retired before graph exit')


def install(module):
  from vecops import _schema_bridge
  from ._graph_contracts import register_tensor_transfer
  from ._reduction_resident import prepare as prepare_reduction
  register_tensor_transfer('vecops_comm::start_publication', 'vecops_comm::wait_publication', match_binding=True)

  def prepare_publication_pair(start, wait, describe, *, describe_only=False):
    out, inputs, identity = start
    _, wait_out, wait_inputs, wait_id = wait
    if identity != wait_id or tuple(out) != tuple(wait_out) or tuple(inputs) != tuple(wait_inputs):
      raise ValueError('graph transfer submit and await operands differ')
    if any(output in inputs for output in out):
      return None
    workers = module.graph_publication_workers(identity)
    if not workers:
      return None
    import torch
    from vecops._dtype import normalize_dtype
    from vecops.graph._output_transfer import prepare_byte_copy_lane

    def meta(ref):
      tensor = describe(ref)
      if str(tensor.device) != 'cpu':
        raise ValueError('resident communication requires captured CPU metadata')
      return torch.empty_strided(
          tensor.shape, tensor.strides, device='meta',
          dtype=getattr(torch, tensor.dtype.removeprefix('torch.')))

    out_meta, in_meta = [meta(ref) for ref in out], [meta(ref) for ref in inputs]
    if any(value.is_complex() for value in out_meta + in_meta):
      return None
    types = [int(normalize_dtype(str(t.dtype).removeprefix('torch.'))) for t in out_meta + in_meta]
    address, code = prepare_byte_copy_lane(workers)
    actions = module.resident_publication_actions(identity, out_meta, in_meta, types, address)
    if actions is None:
      return None
    result = []
    for index, name in enumerate(('comm.submit', 'comm.await')):
      paths = tuple(f'{i}:{j}' for i, refs in enumerate((out, inputs), index)
                    for j in range(len(refs)))
      result.append((_TransferAction(actions[index], paths, name, code),
                     [2] * len(out) + [1] * len(inputs), [0] * len(types), []))
    return tuple(result)

  _schema_bridge.register_replay_action_pair(
      'vecops_comm::start_publication', 'vecops_comm::wait_publication', prepare_publication_pair)

  def prepare(function, arguments, describe, *, describe_only=False):
    import torch
    from vecops._dtype import normalize_dtype
    def meta(ref):
      m = describe(ref)
      if str(m.device) != 'cpu':
        raise ValueError('resident communication requires captured CPU metadata')
      return torch.empty_strided(m.shape, m.strides, device='meta',
                                 dtype=getattr(torch, m.dtype.removeprefix('torch.')))

    name = function._schema.name
    if name == 'vecops_comm::run':
      identity, outputs, inputs = arguments
      reduction = prepare_reduction(module, identity, outputs, inputs, describe)
      if reduction is not None:
        return reduction
    if name == 'vecops_comm::exchange':
      identity, phase, slot, storage = arguments
      native = module.resident_exchange(identity, phase, slot, [meta(ref) for ref in storage])
      return _ExchangeLease(native), [2, 2], [0, 0], []

    borrowed = name == 'vecops_comm::consume'
    ticket = None
    if name == 'vecops_comm::wait_publication':
      ticket, outputs, inputs, identity = arguments
      name = 'vecops_comm::run'
    else:
      identity = arguments[0]
      outputs = [arguments[1]] if borrowed else arguments[1]
      inputs = [arguments[2]] if borrowed else arguments[2]
    out_meta, in_meta = [meta(x) for x in outputs], [meta(x) for x in inputs]
    # Opaque-byte complex collectives remain legal via the ordinary native op.
    if any(t.is_complex() for t in out_meta+in_meta):
      return None
    types = [int(normalize_dtype(str(t.dtype).removeprefix('torch.'))) for t in out_meta+in_meta]
    nested = None
    if borrowed:
      name, addresses, specs = module.resident_consumer_info(identity)
      namespace, operator = name.split('::', 1)
      operation = getattr(getattr(torch.ops, namespace), operator).default

      def consumer_meta(ref):
        if ref is addresses:
          return SimpleNamespace(shape=tuple(addresses.shape), strides=tuple(addresses.stride()),
                                 dtype=str(addresses.dtype), device='cpu')
        return describe(ref)

      nested = _schema_bridge.prepare_replay_plan(operation,
          (addresses, outputs[0], *specs), consumer_meta, describe_only=describe_only)
      if nested is None:
        return None
    native = module.resident_plan(identity, out_meta, in_meta, types,
                                  nested[0].abi_address if nested else 0)
    if native is None:
      return None
    paths = ('1', '2') if borrowed else tuple(
        f'{argument}:{i}' for argument, values in ((1, outputs), (2, inputs))
        for i in range(len(values)))
    from ._template import routing_for
    planner, recorded_kind = routing_for('vecops_comm::consume' if borrowed else name, identity)
    kind='borrowed-consumer' if borrowed else None
    if planner is not None and not borrowed:
      kind=recorded_kind
      if kind not in {'all_gather','all_gather_into_tensor','all_gatherv'}:planner=None
    output_paths=('1',) if borrowed else tuple(f'1:{i}' for i in range(len(outputs)))
    input_paths=('2',) if borrowed else tuple(f'2:{i}' for i in range(len(inputs)))
    lease = _Lease(native, paths, nested,planner,kind or 'all_gather',
        in_meta[0].numel()*in_meta[0].element_size() if len(in_meta)==1 else 0,output_paths,input_paths)
    lease.publication_ticket = ticket
    if borrowed:
      from ._routing import consumer_contract
      lease.consumer_contract=consumer_contract(name,in_meta[0],out_meta[0],specs)
    # A borrowed consumer may read-modify-write its owned destination. Keep
    # its declared access so graph planning cannot treat prior contents as dead.
    output_access = [nested[1][1]] if borrowed else [2]*len(outputs)
    return lease, output_access+[1]*len(inputs), [0]*len(types), []

  for name in ('vecops_comm::run', 'vecops_comm::consume', 'vecops_comm::exchange', 'vecops_comm::wait_publication'):
    _schema_bridge.register_replay_plan_provider(name, prepare)


def deferred_publications(instructions, prepared):
  """Pick sites with useful overlap that preserve the order of peer waits."""
  from bisect import bisect_right
  from collections import defaultdict
  from ._graph_contracts import may_wait_for_peer

  waits = {}
  sites = defaultdict(list)
  for ordinal, item in sorted(prepared.items()):
    if item is None or getattr(item[0], 'collective_workspace_provider', None) is None:
      continue
    lease = item[0]
    sites[lease.capacity_provider_id].append(ordinal)
    if lease.publication_ticket is not None:
      waits[lease.publication_ticket.id] = (ordinal, lease)
  pairs = {}
  if not waits:
    return pairs
  for begin, instruction in enumerate(instructions):
    result = instruction.result
    if not hasattr(result, 'id') or result.id not in waits:
      continue
    end, lease = waits.pop(result.id)
    group_sites = sites[lease.capacity_provider_id]
    no_conflict = group_sites[bisect_right(group_sites, begin)] == end
    interval = [op.function for op in instructions[begin+1:end]]
    # Publication can rendezvous with peers. Moving that rendezvous ahead of
    # a wait in another transport can strand a peer before its publication.
    # Nonblocking submissions and local work may still share the window.
    enabled = (no_conflict
               and not any(may_wait_for_peer(op._schema.name) for op in interval)
               and any(not op.is_view for op in interval))
    if enabled:
      lease.native.enable_deferred()
    pairs[end] = (begin, enabled)
  if waits:
    raise ValueError('collective publication is missing its captured start')
  return pairs
