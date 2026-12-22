# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Cold graph-placement handshake; repeated native replay never enters Python."""
import json
import hashlib
import statistics

_registry={}
_binary_hashes={}


def consumer_contract(operator,source,output,specs):
  """Consumer build identity and framework adapter attestation, without addresses."""
  from vecops import _schema_bridge
  registration=_schema_bridge._registrations.get(tuple(operator.split('::',1)))
  if registration is None or not registration.materialized:
    return None
  declaration = registration.declaration
  if declaration is None:
    return None
  path = registration.adapter.artifact.resolve()
  stat=path.stat();receipt=(str(path),stat.st_ino,stat.st_size,stat.st_mtime_ns)
  if receipt not in _binary_hashes:
    with path.open('rb') as stream:
      _binary_hashes[receipt]=hashlib.file_digest(stream,'sha256').hexdigest()
  def metadata(tensor):
    return dict(shape=list(tensor.shape),strides=list(tensor.stride()),dtype=str(tensor.dtype),device=str(tensor.device.type))
  # Meta tensors stand for CPU payloads during graph preparation.
  result=dict(operator=operator,specs=list(specs),source=metadata(source),output=metadata(output),
              adapter_sha256=_binary_hashes[receipt], source_identity=declaration._source_identity,
              build_identity=declaration._build_identity)
  result['source']['device']=result['output']['device']='cpu'
  return result


def install_profiles(backend,routes):
  """Install the different collective schedules from the same matched context."""
  backend.configure_routes(
      {key:value for key,value in routes.items() if not key.startswith('sum/')},
      {int(key.removeprefix('sum/')):value for key,value in routes.items() if key.startswith('sum/')})


def has_shared_routes():
  """Cheap capture prefilter. Selection still checks the site's actual group."""
  return any(p.lifetime.alive and (p.shared_audit or p.shared_profile)
             for p in list(_registry.values()))


def for_backend(backend):
  # c10d may reconstruct the Python wrapper around its intrusive C++ Backend.
  # Neither Python object identity nor wrapper attributes are lifetime receipts.
  for identity,planner in list(_registry.items()):
    if not planner.lifetime.alive and not planner.publication.roots:del _registry[identity]
  return _registry.get(backend._routing_id)


class RoutePlanner:
  def __init__(self, backend, compiler, store, rank, size, policy, synchronization, *, authority, page):
    self.lifetime=backend._routing_lifetime
    self.compiler,self.store,self.rank,self.size=compiler,store,rank,size
    self.policy,self.synchronization=policy,synchronization
    self.ordinal=0
    self.records=[]
    self.shared_profile={}
    self.shared_ordinal=0
    from ._publication import PublicationState
    from ._metadata_broadcast import MetadataBroadcast
    self.publication=PublicationState(compiler,store,rank,size,authority,page)
    self.metadata=MetadataBroadcast(store,rank,size)
    self.shared_audit=False
    self.shared_measure=None
    self.shared_cases=()
    self.shared_kinds=frozenset()

  def configure_batch(self, leases):
    """Validate one ordered graph segment with a single exchange per group.

    Transfer plans already own route selection. The advisory classification
    only consumes the site, operation and maximum local payload. Physical
    endpoint and consumer proofs belong to shared-page lowering.
    """
    topology = self.compiler.topology
    pending = []
    for lease in leases:
      if lease.native.route_modes:
        lease.routing = dict(source='explicit-or-calibrated', modes=list(lease.native.route_modes))
      elif self.policy.get('algorithm', 'auto') == 'flat' or not topology.partitions:
        lease.routing = dict(source='flat', quality=topology.quality, missing_facts=list(topology.missing_facts))
      else:
        pending.append(lease)
    if not pending:
      return
    prefix = f'vecops/route-compile/{self.ordinal}/'
    self.ordinal += 1
    local = [[lease.kind, lease.logical_site, lease.input_bytes] for lease in pending]
    self.store.set(prefix + str(self.rank), json.dumps(local, separators=(',', ':')))
    peers = [json.loads(self.store.get(prefix + str(rank))) for rank in range(self.size)]
    for rank, rows in enumerate(peers):
      if len(rows) != len(local):
        raise ValueError(f'collective route count differs on rank {rank}: {len(rows)} vs {len(local)}')
      for index, row in enumerate(rows):
        if row[:2] != local[index][:2]:
          raise ValueError(f'collective placement compilation order differs on rank {rank} at site {index}')
    threshold = self.policy.get('relay_threshold_bytes', 1 << 20)
    for lease, rows in zip(pending, zip(*peers, strict=True), strict=True):
      result = dict(source='native-transfer-plan', quality='reference', modes=None)
      if lease.kind == 'borrowed-consumer' and max(row[2] for row in rows) >= threshold:
        result.update(quality='incomplete', missing_facts=['fused consumer access/compute schedule is not described'])
      lease.routing = result
      self.records.append(result)


def install(backend,compiler,store,rank,size,policy,*,authority,page):
  synchronization=None
  if compiler.topology.partitions and compiler.stage_us is None and policy.get('algorithm','auto')=='auto':
    warmup,rounds=policy.get('sync_warmup',3),policy.get('sync_rounds',7)
    samples=backend.measure_barriers(warmup,rounds)
    prefix='vecops/route-synchronization/'
    store.set(prefix+str(rank),json.dumps(samples))
    rows=[json.loads(store.get(prefix+str(peer)).decode()) for peer in range(size)]
    maxima=[max(row[index] for row in rows) for index in range(rounds)]
    compiler.stage_us=statistics.median(maxima)
    synchronization={'source':'cold-native-barrier','unit':'us','warmup':warmup,
                     'max_rank_samples':maxima,'estimate_us':compiler.stage_us}
  elif compiler.stage_us is not None:
    synchronization={'source':'policy.stage_us','unit':'us','estimate_us':compiler.stage_us}
  for_backend(backend)  # prune stopped groups before retaining another cold store
  _registry[backend._routing_id]=RoutePlanner(backend,compiler,store,rank,size,policy,synchronization,authority=authority,page=page)
