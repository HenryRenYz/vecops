# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Optional CPU c10d backend and prepared collective graph integration.

Importing the configuration types does not
import Torch. Call register_backend
before init_process_group('vecops'). No dependency on another communication
library is required. Transport progress is cooperative and ordered at wait().
"""
from contextlib import contextmanager

from .config import Hints, Options, Policy
from ._mpi_session import initialize_mpi
from ._p2p_replay import compile_recv, compile_recv_into, compile_send
from ._template import group_contract


def _payload_runtime(placement=None):
  """Select a payload pool through the shared host placement policy."""
  from vecops import memory
  from vecops.memory._placement import single_pool_candidates
  from vecops.memory.placement import default_working_pools
  runtime = memory.current_runtime() or memory.default_runtime()
  grant = default_working_pools(runtime) if placement is None else None
  choices = single_pool_candidates(runtime, placement,
      mode=memory.native.BackingMode.shareable_remappable, grant=grant)
  if not choices:
    raise ValueError('no runtime pool supports shared communication page aliases')
  pool, page, space = choices[0]
  fallback = [name for name, quantum, address_space in choices[1:]
              if page % quantum == 0 and space == address_space]
  return runtime, pool, page, fallback


def register_backend():
  import torch.distributed as dist
  from ._build import load
  if 'vecops' not in dist.Backend.backend_list:
    load()
    dist.Backend.register_backend('vecops', _create, extended_api=True, devices=['cpu'])


def _create(dist_options, pg_options=None):
  import json
  import os
  import torch
  from vecops import _C
  from ._build import load
  options = pg_options or Options()
  if not isinstance(options, Options):
    raise TypeError('vecops backend expects vecops.distributed.Options')
  platform = Policy.load(options.config)
  runtime,payload_pool,payload_page,payload_fallbacks=_payload_runtime(options.payload_placement)
  rank, size = dist_options.group_rank, dist_options.group_size
  store = dist_options.store
  extension = load()
  pool_threads = options.threads or int(os.environ.get('VECOPS_NUM_THREADS', torch.get_num_threads()))
  if pool_threads < 1:
    raise ValueError('vecops communication threads must be positive')
  threads=pool_threads
  # Use the same executor as resident kernels. Capture placement from its
  # worker masks before exchanging route facts. Unstable external teams do
  # not certify a compute socket for borrowed snapshots.
  if os.environ.get("VECOPS_THREAD_POOL", "native").strip().lower() == "torch-resident":
    from vecops._torch_pool import address
    pool_address = int(address().value)
    compute_cpus = []
    # Torch teams are not a long-lived routing proof. Observe this team only
    # for the graph recipe's restricted same-NUMA contract.
    topology_cpus = extension._native_team_affinity(pool_address, pool_threads)
  else:
    pool_address = int(_C.native_thread_pool_address(pool_threads))
    compute_cpus = extension._native_team_affinity(pool_address, pool_threads)
    topology_cpus = compute_cpus
  policy = platform.communication
  from .tuning import context, load_profile, runtime_signature, _local_performance_placement
  from .compiler import rank_facts, CommunicationCompiler
  from ._shared_lowering import profile_manifest
  from ._progress import communication_cpu, progress_context
  from ._host_facts import observe_host, read_observation
  from ._mpi_session import _boot_id, collect_group_members, is_host_local_group
  from ._transfer_topology import local_transfer_facts, transfer_model_inputs
  from vecops.memory.topology import rank_topology
  comm_cpu = communication_cpu(options.comm_cpu)
  host = _boot_id()
  local_group = is_host_local_group(dist_options)
  resources = rank_facts(runtime, payload_pool, threads)
  resources['compute_cpus'] = compute_cpus
  observation, machine = observe_host(
      store, host, resources['topology'], local_group=local_group)
  try:
    shared_profile, shared_digest = profile_manifest(platform.profile_path('shared_page_profile'))
    shared_error = None
  except (OSError, ValueError, TypeError, AttributeError) as error:
    shared_profile, shared_digest, shared_error = {}, None, str(error)
  local = {'resources':resources, 'host':host,
           'platform': platform.fingerprint, 'binary': extension.build_id,
           'threads':threads, 'runtime':runtime_signature(host=host, frequency_policy=machine['frequency_policy']),
           'packing_vectors': list(_C.current_thread_vector_lengths()),
           'communication_cpu':comm_cpu,
           'payload_pool':payload_pool,'payload_page':payload_page,
           'topology':rank_topology(runtime, threads, worker_cpus=topology_cpus,
                                    communication_cpu=comm_cpu),
           'accessible_payload_pools':list(runtime.view().accessible_pools),
           'capacity_authority':runtime.native.capacity_authority(),
           'calibration':bool(policy.get('calibration')),
           'shared_page_profile':shared_digest,'shared_page_error':shared_error,
           'shared_page_audit':bool(os.environ.get('VECOPS_SHARED_PAGE_AUDIT')),
           'shared_page_measure':os.environ.get('VECOPS_SHARED_PAGE_CALIBRATE'),
           'shared_page_measure_kinds':os.environ.get('VECOPS_SHARED_PAGE_CALIBRATE_KINDS'),
           'shared_page_filter':os.environ.get('VECOPS_SHARED_PAGE_CALIBRATE_CASES')}
  local['transfer'] = local_transfer_facts(
      comm_cpu, resources, inventory=(dict(machine['locations']), dict(machine['cpus']), machine['ports']))
  del resources['topology']
  if local_group:
    local['host_observation'] = observation
    local['performance_placement'] = _local_performance_placement(runtime, threads)
    if observation is None:
      local['performance_placement']['hardware'] = machine['hardware']
  timeout = options.operation_timeout_ms(platform, default=int(dist_options.timeout.total_seconds() * 1000))
  members, local_exchange, remote = collect_group_members(dist_options, local, timeout)
  if any(not member['host'] for member in members):
    raise ValueError('VecOps host identity is required for every participant')
  local_indices = [i for i, member in enumerate(members) if member['host'] == local['host']]
  local_members = [members[i] for i in local_indices]
  payload_fallbacks = [pool for pool in payload_fallbacks
      if all(pool in member['accessible_payload_pools'] for member in local_members)]
  host_count = len({member['host'] for member in members})
  if len(local_members)>1 and (any(x['capacity_authority'] is None for x in local_members)
                 or len({x['capacity_authority'] for x in local_members})!=1):
    raise ValueError('host-local ranks require one shared MemoryRuntime capacity authority; '
                     'configure a job-local capacity_directory for those ranks')
  locations, resources, paths = transfer_model_inputs(members)
  if host_count > 1 and remote is None:
    raise RuntimeError('a cross-host VecOps group requires its MPI session')
  if len({x['platform'] for x in members}) != 1:
    raise ValueError('vecops platform configurations differ across ranks')
  if len({x['binary'] for x in members}) != 1:
    raise ValueError('vecops communication binaries differ across ranks')
  if len({x['calibration'] for x in members}) != 1:
    raise ValueError('communication calibration enablement differs across ranks')
  if len({x['payload_page'] for x in local_members}) != 1:
    raise ValueError('communication participants require a common runtime page quantum')
  if any(x['shared_page_error'] for x in members):
    raise ValueError('invalid shared-page profile: '+str([x['shared_page_error'] for x in members]))
  if len({x['shared_page_profile'] for x in members}) != 1:
    raise ValueError('shared-page profiles differ across ranks')
  for key in ('shared_page_audit','shared_page_measure','shared_page_measure_kinds','shared_page_filter'):
    if len({x[key] for x in members}) != 1:
      raise ValueError('shared-page measurement options differ across ranks')
  if local['shared_page_measure'] is not None and (
      not local['shared_page_audit'] or local['shared_page_measure'] not in {'copy','source','destination'}):
    raise ValueError('shared-page calibration requires an audit path and copy, source or destination')
  compiler=CommunicationCompiler([member['resources'] for member in local_members],
      stage_us=policy.get('stage_us'))
  groups=list(range(len(local_members)))
  levels=[list(level) for level in compiler.topology.partitions]
  modes=[0]*len(levels)
  sdma_min_bytes = policy.get('sdma_min_bytes')
  sdma_configured = sdma_min_bytes != 0 and any(
      binding.backend == 'linux_sdma' and binding.object in runtime.view().executable_agents
      for binding in runtime.native.describe_bindings())
  progress = progress_context(comm_cpu) if comm_cpu >= 0 or sdma_configured or remote else None
  band = policy.get('small_copy')
  small_copy = None if band is None else (band['max_bytes'], band['chunk_bytes'])
  all_to_all = policy.get('all_to_all')
  backend = extension.Backend(local_exchange, rank, size, timeout, threads,
      pool_address, runtime.native.export_bridge(), payload_pool, groups,
      int(policy.get('initial_capacity_bytes', 1 << 20)),
      int(policy.get('relay_threshold_bytes', 1 << 20)),
      int(policy.get('chunk_bytes', 256 << 10)),
      bool(levels),
      levels, modes,
      policy.get('copy_schedule','auto')!='peer', bool(policy.get('early_snapshot',False)),
      sdma_min_bytes, policy.get('sdma_min_strided_run_bytes'),
      progress, policy.get('sdma_cross_engine_only', True),
      policy.get('sdma_numa_nodes', ()), None if all_to_all is None else dict(all_to_all),
      locations=locations, resources=resources, paths=paths,
      remote_transport=remote, minimum_gain=policy.get('minimum_gain', .05),
      minimum_domain_traffic_bytes=(1 << 64)-1 if policy.get('algorithm') == 'flat' else
          policy.get('relay_threshold_bytes', 1 << 20),
      small_copy=small_copy, payload_fallback_pools=payload_fallbacks)
  from . import _control
  _control.install(backend, dist_options, members, timeout,
                   policy=platform.fingerprint, binary=extension.build_id)
  backend.payload_page=payload_page
  if host_count == 1:
    from ._routing import install, for_backend
    install(backend,compiler,local_exchange,rank,size,policy,authority=local["capacity_authority"],page=payload_page)
    backend.set_native_stage_cost(compiler.stage_us)
    shared_planner=for_backend(backend)
    team_contracts = {(member['threads'], tuple(member['packing_vectors'])) for member in members}
    shared_planner.packing_team_width = next(iter(team_contracts))[0] if len(team_contracts) == 1 else None
    shared_planner.shared_profile=shared_profile
    shared_planner.shared_audit=local['shared_page_audit']
    shared_planner.shared_measure=local['shared_page_measure']
    shared_planner.shared_cases=tuple(filter(None,(local['shared_page_filter'] or '').split(',')))
    shared_planner.shared_kinds=frozenset(filter(None,(local['shared_page_measure_kinds'] or '').split(',')))
  signature = context(platform, members, threads, extension.build_id)
  backend.tuning_context = json.dumps(signature, sort_keys=True)
  # Performance portability must not weaken this full live authority context.
  from .tuning import bind_profile_context, profile_context
  if host_count == 1:
    facts = None
    if local_group:
      hardware_by_observation = {observation: machine['hardware']}
      facts = []
      for member in members:
        key = member['host_observation']
        placement = member['performance_placement']
        if key is None:
          facts.append(placement)
          continue
        if key not in hardware_by_observation:
          hardware_by_observation[key] = read_observation(store, key)['hardware']
        facts.append({'hardware': hardware_by_observation[key], **placement})
    bind_profile_context(backend, signature, runtime, facts=facts)
  if host_count == 1 and (path := platform.profile_path('calibration')):
    import hashlib
    try:
      routes, digest = load_profile(path, profile_context(backend))
      if any(len(route)!=(len(levels) or 1) for key,route in routes.items() if not key.startswith('sum/')):
        raise ValueError('calibrated route level count differs from generated resource partitions')
      status = {'digest':digest, 'routes':hashlib.sha256(
          json.dumps(routes,sort_keys=True).encode()).hexdigest(), 'error':None}
    except Exception as error:
      routes = {}
      status = {'digest':None, 'routes':None, 'error':str(error)}
    store.set(f'vecops/calibration/{rank}',json.dumps(status))
    statuses=[json.loads(store.get(f'vecops/calibration/{r}').decode()) for r in range(size)]
    if any(row['error'] is not None for row in statuses):
      backend.abort()
      raise ValueError('communication calibration failed: '+str([row['error'] for row in statuses]))
    if len({row['digest'] for row in statuses})!=1:
      backend.abort()
      raise ValueError('communication calibration profiles differ across ranks')
    if len({row['routes'] for row in statuses})!=1:
      # A profile is usable by the entire collective or by nobody. Never let
      # one rank enter a replica stage while another silently falls back.
      import warnings
      warnings.warn('calibration applicability differs across ranks; retaining resource-model routing',RuntimeWarning)
      routes={}
    from ._routing import install_profiles
    install_profiles(backend,routes)
  return backend


def backend(group=None):
  import torch
  import torch.distributed as dist
  group = group or dist.distributed_c10d._get_default_group()
  if str(dist.get_backend(group)).lower() != 'vecops':
    raise ValueError('process group is not a vecops communicator')
  return group._get_backend(torch.device('cpu'))


def host_groups(group=None):
  """Partition world ranks in communicator order by their verified physical host."""
  import torch.distributed as dist
  from . import _mpi_session
  native = backend(group)
  ranks = tuple(dist.get_process_group_ranks(group or dist.distributed_c10d._get_default_group()))
  if native.is_local:
    return (ranks,)
  return _mpi_session.host_groups(ranks)


def local_team_width(group=None):
  """Return the attested host-local width when all packing vector states agree."""
  from ._routing import for_backend

  native = backend(group)
  planner = for_backend(native)
  return planner.packing_team_width if planner is not None else None


def statistics(group=None):
  native=backend(group)
  result=native.statistics()
  result['payload_pool']=native.payload_pool
  result['payload_page_bytes']=native.payload_page
  from ._routing import for_backend
  if compiler:=for_backend(native):
    result['routing']={'partitions':[list(p) for p in compiler.compiler.topology.partitions],
      'quality':compiler.compiler.topology.quality,'missing_facts':list(compiler.compiler.topology.missing_facts),
      'synchronization':compiler.synchronization,'plans':compiler.records}
    if compiler.publication.last is not None:
      result['read_only_publication']=dict(compiler.publication.last)
  return result


def prepare_point_to_point(max_payload_bytes, slots, *, group=None):
  """Collectively reserve this rank's bounded tagged-send staging."""
  backend(group).prepare_point_to_point(max_payload_bytes, slots)


def prepare_point_to_point_edges(edges, *, group=None, graph_payloads=False):
  """Pair ordered (source, destination, tag, byte count, dtype) descriptors.

  This is collective across the group. Endpoints are group-relative and
  both peers must describe matching cross-host edges. A prepared edge fixes
  the dtype and byte count for subsequent sends and receives at that tag.
  Pass an empty edge list collectively to remove the prepared contracts.
  Enable graph payloads to bind producer and read-only consumer graphs.
  Finish previous requests before changing the list.
  """
  backend(group).prepare_point_to_point_edges(list(edges), graph_payloads)


class _PointToPointRequest:
  def __init__(self, work, tensor):
    self._work = work
    self._tensor = tensor

  def is_completed(self):
    """Test completion and advance caller-owned work without waiting."""
    return self._work.is_completed()

  def wait(self):
    self._work.wait()
    return self._tensor


def send(tensor, dst, *, tag=0, group=None, async_op=False):
  """Snapshot a CPU tensor in logical element order and submit it to a group-relative peer."""
  work = _PointToPointRequest(backend(group).point_to_point([tensor], dst, tag, True), tensor)
  return work if async_op else work.wait()


def recv(tensor, src, *, tag=0, group=None, async_op=False):
  """Receive into a disjoint CPU tensor view with the wire dtype and byte count.

  A dynamic cross-host dtype or size mismatch is reported at wait without
  modifying the destination. Rejection drains at most 64 MiB. The MPI group
  stops if draining would exceed this limit.
  """
  work = _PointToPointRequest(backend(group).point_to_point([tensor], src, tag, False), tensor)
  return work if async_op else work.wait()


def seal(group=None):
  """Freeze transport capacity and new plans after graph/model preparation."""
  backend(group).seal()


class _GraphOperatorOwners(dict):
  """Operator owners plus the caller-declared collective preparation group."""

  def __init__(self, group, owners):
    super().__init__(owners)
    self.preparation_group = group


def native_operators(group=None):
  """Return native operator owners for a declared graph preparation group.

  Pass this mapping directly to graph compilation when all members compile
  together. The group also coordinates cold binding failures and must contain
  every collective group captured by that graph.
  """
  from ._build import load
  import torch.distributed as dist
  group = group or dist.distributed_c10d._get_default_group()
  if str(dist.get_backend(group)).lower() != 'vecops':
    import torch
    return {name:(torch._C, group) for name in (
        '_c10d_functional::all_gather_into_tensor',
        '_c10d_functional::all_to_all_single', '_c10d_functional::wait_tensor')}
  return _GraphOperatorOwners(group,{f'vecops_comm::{name}': (load(), group) for name in (
      'run', 'consume', 'exchange', 'start_publication', 'wait_publication')})


def launch(kind, outputs, inputs, *, output=None, output_splits=(), input_splits=(), root=0,
           group=None, async_op=False, copy_levels=None, publish_source=False, gather_receivers=()):
  """Capture a prebound native plan and, when eligible, a separate publication.

  Used by a graph adapter only. Preparing the handle allocates layout state but
  does not communicate or inspect Tensor addresses (including FakeTensor).
  Replay executes the native operator without Python/c10d Work allocation.
  A source publication can precede peer readiness on host CPU AllGather.
  """
  import torch
  gather_receivers = tuple(sorted(set(gather_receivers)))
  if gather_receivers and kind not in {'all_gather', 'all_gather_into_tensor', 'all_gatherv'}:
    raise ValueError('gather receivers require a Gather operation')
  if publish_source and (not async_op or kind != 'all_gather'):
    raise ValueError('source publication requires asynchronous list AllGather')
  if copy_levels is not None:
    if kind != 'all_gather' or root or output_splits or input_splits or gather_receivers:
      raise ValueError('per-operation replica hints currently require list AllGather')
    handle = backend(group).prepare_routed(kind, list(outputs), list(inputs), list(copy_levels),
                                           graph_backing=True)
  else:
    handle = backend(group).prepare(kind, list(outputs), list(inputs),
        list(output_splits or ()), list(input_splits or ()), root, list(gather_receivers), graph_backing=True)
  from ._template import remember
  remember('vecops_comm::run', handle, group, kind=kind,
      options=dict(output_splits=list(output_splits or ()), input_splits=list(input_splits or ()),
                   root=root, copy_levels=None if copy_levels is None else list(copy_levels),
                   gather_receivers=list(gather_receivers)))
  from vecops.graph.capture import current_capture
  capture = current_capture()
  if capture is not None:
    tape = getattr(capture, '_torch_replay_tape', None)
    if tape is not None:
      tape.native_operators.update(native_operators(group))
  ticket = None
  if (async_op and capture is not None and tape is not None
      and kind in {'all_to_all', 'all_to_all_single', 'all_gather', 'all_gather_into_tensor', 'all_gatherv', 'scatter'}):
    from vecops.graph._output_transfer import collect_byte_copy_dependency

    collect_byte_copy_dependency()
    ticket = torch.ops.vecops_comm.start_publication.default(list(outputs), list(inputs), handle)
  class Work:
    def __init__(self):
      self.complete = False
    def wait(self):
      if not self.complete:
        if ticket is None:
          torch.ops.vecops_comm.run.default(handle, list(outputs), list(inputs))
        else:
          torch.ops.vecops_comm.wait_publication.default(ticket, list(outputs), list(inputs), handle)
        self.complete = True
      return output
  work = Work()
  return work if async_op else work.wait()


def all_gatherv_into_tensor(output, input, counts, *, group=None, async_op=False):
  work = backend(group).gatherv(output, input, list(counts))
  if async_op:
    return work
  work.wait()
  return output


def all_gatherv_to(output, input, counts, receivers, *, group=None, async_op=False):
  """Gather shards on group-relative receivers into a joined tensor or a list.

  Nonreceivers pass ``None`` and may still contribute an input shard.
  A strided joined tensor is one-dimensional. Each tensor in a list can
  describe its shard with an independent shape and strides.
  """
  receivers = tuple(sorted(set(receivers)))
  if not receivers:
    raise ValueError('directed gather requires at least one receiver')
  work = backend(group).gatherv_to([] if output is None else output, input, list(counts), list(receivers))
  if async_op:
    return work
  work.wait()
  return output


def broadcast_metadata(value, *, src=0, group=None):
  """Rendezvous for small JSON metadata, parking readers until it is ready.

  Every member calls with the same source and order. The source may return
  before its readers finish, with at most one live publication per source.
  Tensor data uses the ordinary transport.
  """
  from ._routing import for_backend

  planner = for_backend(backend(group))
  if planner is not None:
    return planner.metadata.broadcast(value, src)
  from ._control import for_backend as control_for
  control = control_for(backend(group))
  if type(src) is not int or not 0 <= src < control.size:
    raise ValueError('metadata source is outside the communicator')
  return control.gather(('broadcast', src), value if src == control.rank else None)[src]


class Group:
  """Materialized collective values; other backends ignore performance hints.

  Source/target axes describe logical sharding, never hardware locations.
  Capture uses native effects, including when falling back to c10d functional
  operators. An ordinary c10d call must never silently disappear from replay.
  """
  def __init__(self, process_group=None):
    import torch.distributed as dist
    self.process_group = process_group or dist.distributed_c10d._get_default_group()

  def all_gather(self, tensor, dim=0, *, hints=None):
    from .._shape_trace import tracing
    if tracing((tensor,)):
      from ._symbolic import transfer
      return transfer(tensor, self.process_group, dim)
    import torch
    import torch.distributed as dist
    if tensor.ndim == 0:
      raise ValueError('all_gather value API requires a nonscalar tensor')
    dim %= tensor.ndim
    world = dist.get_world_size(self.process_group)
    if str(dist.get_backend(self.process_group)).lower() == 'vecops':
      shape = list(tensor.shape)
      shape[dim] *= world
      result = torch.empty(shape, dtype=tensor.dtype, device=tensor.device)
      parts = [result.narrow(dim, peer*tensor.size(dim), tensor.size(dim)) for peer in range(world)]
      modes = hints.copy_levels if hints is not None else None
      if self._capturing() or modes is not None:
        return launch('all_gather', parts, [tensor], output=result, group=self.process_group, copy_levels=modes)
      dist.all_gather(parts, tensor, group=self.process_group)
      return result
    if self._capturing():
      self._register_functionals()
      source = tensor.contiguous().reshape(-1)
      gathered = torch.ops._c10d_functional.all_gather_into_tensor.default(
          source, world, dist.distributed_c10d._get_process_group_name(self.process_group))
      ready = torch.ops._c10d_functional.wait_tensor.default(gathered)
      return torch.cat(list(ready.reshape(world, *tensor.shape).unbind(0)), dim=dim)
    parts = [torch.empty_like(tensor) for _ in range(dist.get_world_size(self.process_group))]
    dist.all_gather(parts, tensor, group=self.process_group)
    return torch.cat(parts, dim=dim)

  def reshard(self, tensor, source_axis=0, target_axis=1, *, hints=None):
    """Gather the current sharded axis and evenly shard target_axis."""
    from .._shape_trace import tracing
    if tracing((tensor,)):
      from ._symbolic import transfer
      return transfer(tensor, self.process_group, source_axis, target_axis)
    import torch
    import torch.distributed as dist
    world = dist.get_world_size(self.process_group)
    source_axis %= tensor.ndim
    target_axis %= tensor.ndim
    if source_axis == target_axis or tensor.size(target_axis) % world:
      raise ValueError('reshard requires distinct axes and an evenly divisible target axis')
    local = tensor.size(target_axis)//world
    inputs = [tensor.narrow(target_axis, r*local, local) for r in range(world)]
    if str(dist.get_backend(self.process_group)).lower() == 'vecops':
      shape = list(tensor.shape)
      shape[source_axis] *= world
      shape[target_axis] = local
      result = torch.empty(shape, dtype=tensor.dtype, device=tensor.device)
      outputs = [result.narrow(source_axis, r*tensor.size(source_axis), tensor.size(source_axis)) for r in range(world)]
      if self._capturing():
        return launch('all_to_all', outputs, inputs, output=result, group=self.process_group)
      dist.all_to_all(outputs, inputs, group=self.process_group)
      return result
    packed = torch.cat([part.contiguous().reshape(-1) for part in inputs])
    counts = [inputs[0].numel()]*world
    if self._capturing():
      self._register_functionals()
      received = torch.ops._c10d_functional.all_to_all_single.default(
          packed, counts, counts, dist.distributed_c10d._get_process_group_name(self.process_group))
      received = torch.ops._c10d_functional.wait_tensor.default(received)
    else:
      received = torch.empty_like(packed)
      dist.all_to_all_single(received, packed, counts, counts, group=self.process_group)
    parts = received.reshape(world, *inputs[0].shape).unbind(0)
    return torch.cat(list(parts), dim=source_axis)

  @staticmethod
  def _capturing():
    from vecops.graph.capture import current_capture
    capture = current_capture()
    return capture is not None and getattr(capture, '_torch_replay_tape', None) is not None

  def _register_functionals(self):
    from vecops.graph.capture import current_capture
    current_capture()._torch_replay_tape.native_operators.update(native_operators(self.process_group))


def group(process_group=None):
  return Group(process_group)


__all__ = ['Hints', 'initialize_mpi', 'Options', 'Policy', 'all_gatherv_into_tensor', 'all_gatherv_to', 'backend', 'local_team_width',
           'broadcast_metadata', 'group',
           'prepare_point_to_point', 'prepare_point_to_point_edges', 'compile_send', 'compile_recv', 'compile_recv_into',
           'send', 'recv',
           'launch', 'native_operators', 'register_backend', 'seal', 'statistics']


def consume_all_gather(source, output, operator_name, specs=(), *, group=None, owners=(),
                       read_passes=0):
  """Publish contiguous rank snapshots and run one synchronous native consumer.

  The registered CPU operator receives an int64 address table and mutable output,
  followed by integer specialization values. It must finish all source reads
  before returning and must not retain addresses or communicate recursively.
  Only output escapes this effect. Caller retains all compiled operator owners
  for the graph lifetime. This explicit API grants borrowing. When the
  registered kernel has a known number of full reads per shard, pass that
  number to let the planner compare read-only views with local copies. Zero
  leaves the consumption cost unknown.
  """
  import torch
  from ._template import record_deferred_consumer
  from vecops.graph.capture import current_capture
  if type(read_passes) is not int or not 0 <= read_passes < 2**32:
    raise ValueError('read_passes must be a nonnegative 32-bit count')
  if record_deferred_consumer(source,output,operator_name,specs,group,owners,read_passes):
    return output
  capture = current_capture()
  # Preparing owns an internal address table, not part of the captured program.
  # Do not let its allocation become a graph factory or inspect its storage
  # through the capture's TorchFunction escape guard.
  with torch._C.DisableTorchFunction(), torch._C._DisableTorchDispatch():
    handle = backend(group).prepare_consumer(source, output, operator_name, list(specs), read_passes,
                                             graph_backing=capture is not None)
  from ._template import remember
  remember('vecops_comm::consume', handle, group, operator_name=operator_name, specs=list(specs),
           read_passes=read_passes)
  tape = getattr(capture, '_torch_replay_tape', None) if capture else None
  if tape is not None:
    tape.native_operators.update(native_operators(group))
    # Keep the consumer DSO/compiler and communicator alive with its effect.
    retained = getattr(tape, '_communication_consumer_owners', None)
    if retained is None:
      retained = tape._communication_consumer_owners = {}
    for owner in owners:
      retained[id(owner)] = owner
    tape.native_operators['vecops_comm::consume'] = (load_communication(), group, tuple(retained.values()))
  torch.ops.vecops_comm.consume.default(handle, output, source)
  return output


def load_communication():
  from ._build import load
  return load()

__all__ += ['consume_all_gather']


@contextmanager
def calibration_scope(name: str):
  """Distinguish otherwise identical collective cases in different graph regions.

  Stable, reusable names distinguish performance contexts and compiled
  collective sites. A scope grants no mapping permissions.
  """
  from vecops.graph.capture import current_capture
  capture = current_capture()
  if capture is None:
    yield
    return
  if not name or '/' in name:
    raise ValueError('calibration scope requires a nonempty name without slashes')
  capture.enter_scope('vecops.calibration:' + name, kind='communication')
  try:
    yield
  finally:
    capture.leave_scope(kind='communication')


__all__ += ['calibration_scope']


class PageExchange:
  """Fixed-layout zero-copy AllToAll or AllGather storage, prepared collectively.

  Construct before capture. Each slot has a peer-major producer Tensor and
  source-major read-only consumer Tensor for AllToAll. AllGather uses a single
  source-owned producer block of shape block_shape per rank. Rank-major
  tensors include page padding in their first stride. Producers must write
  directly into producer(slot) between begin and
  publish. Consumers must finish before retire. Keep tensors within the region
  lifetime and never mutate consumer storage (the mapping is OS read-only).
  Use private clone/copy for an independently writable or retained result.
  Slots are bounded versions, not dynamically allocated replay state.
  Process-group shutdown ends this region's access permission and removes its
  aliases. All producer/consumer readers must finish before shutdown.
  """
  def __init__(self, block_shape, dtype, *, slots=1, placement=None, group=None,
               operation='all_to_all', _stripe_layout=(0,False,False),
               _backing=()):
    import torch.distributed as dist
    from vecops.graph.capture import current_capture
    if current_capture() is not None:
      raise RuntimeError('prepare PageExchange before graph capture')
    if placement is None:
      placement = 'source' if operation == 'all_gather' else 'destination'
    self.group = group or dist.distributed_c10d._get_default_group()
    self.handle, self.producers, self.consumers, self._binding = backend(self.group).prepare_exchange(
        list(block_shape), dtype, slots, placement, operation, *_stripe_layout,
        _backing)
    from ._template import remember
    remember('vecops_comm::exchange', self.handle, self.group)

  def close(self):
    """Collectively unbind shared aliases owned by a stopped graph."""
    if self._binding is not None:
      load_communication().close_exchange(self.handle)
      from ._template import forget
      forget('vecops_comm::exchange', self.handle)
      self._binding = None

  def producer(self, slot=0):
    return self.producers[slot]

  def consumer(self, slot=0):
    return self.consumers[slot]

  def _phase(self, phase, slot):
    import torch
    from vecops.graph.capture import current_capture
    capture = current_capture()
    tape = getattr(capture, '_torch_replay_tape', None) if capture else None
    if tape is not None:
      tape.native_operators.update(native_operators(self.group))
      from vecops.graph import mark_retained
      mark_retained((self.producers[slot], self.consumers[slot]), reason='page exchange external shared aliases')
    torch.ops.vecops_comm.exchange.default(self.handle, phase, slot,
        [self.producers[slot], self.consumers[slot]])

  def begin(self, slot=0):
    self._phase(0, slot)

  def publish(self, slot=0):
    self._phase(1, slot)

  def retire(self, slot=0):
    self._phase(2, slot)

  def push_from(self, tensor, slot=0, *, logical_site=0):
    """Copy packed input into a destination lease and publish it.

    Read consumer(slot), then retire the lease after its last reader.
    """
    from vecops.graph.capture import current_capture
    if current_capture() is not None:
      raise RuntimeError('packed push requires an eager resident submission')
    load_communication().copy_exchange(self.handle, True, slot, tensor, logical_site)

  def pull_into(self, tensor, slot=0):
    """Publish a filled source lease, copy into packed output and retire it."""
    from vecops.graph.capture import current_capture
    if current_capture() is not None:
      raise RuntimeError('packed pull requires an eager resident submission')
    load_communication().copy_exchange(self.handle, False, slot, tensor, 0)

  def abort(self):
    """Poison this storage after a failed producer/consumer; wake peer waiters."""
    load_communication().abort_exchange(self.handle)

__all__ += ['PageExchange']

from ._publication import (publish_readonly, publish_readonly_allocation,
                           publish_readonly_chunks, publish_readonly_tensors, reap_readonly_publications)

__all__ += ["publish_readonly", "publish_readonly_allocation", "publish_readonly_chunks",
            "publish_readonly_tensors", "reap_readonly_publications"]

from ._publication_domains import readonly_domain_page_bytes

__all__ += ['group_contract', 'host_groups', 'readonly_domain_page_bytes']
