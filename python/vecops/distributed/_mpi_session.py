# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Host-local rendezvous and MPI exchanges with one representative per host."""

import hashlib
import json
import os
from pathlib import Path
import stat


_session = None
_rank_hosts = ()


def _boot_id():
  host = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
  if not host:
    raise RuntimeError('VecOps requires a local physical host identity')
  return host


def _launcher_hosts(size):
  """Read verified rank-to-host facts supplied by the job launcher."""
  manifest = os.environ.get('VECOPS_COMM_RANK_HOSTS')
  if manifest:
    hosts = json.loads(Path(manifest).read_text())
    if (not isinstance(hosts, list) or len(hosts) != size
        or any(not isinstance(host, str) or not host for host in hosts)):
      raise ValueError('the rank host manifest must contain one boot identity per MPI rank')
    return tuple(hosts)
  local_size = next((int(os.environ[name]) for name in (
      'LOCAL_WORLD_SIZE', 'OMPI_COMM_WORLD_LOCAL_SIZE', 'MPI_LOCALNRANKS')
      if name in os.environ), 0)
  if size == 1 or local_size == size:
    return (_boot_id(),) * size
  raise RuntimeError('multi-host MPI requires VECOPS_COMM_RANK_HOSTS from the launcher')


def _file_store(dist, size):
  identity = next((os.environ[name] for name in (
      'VECOPS_COMM_JOB_ID', 'PMIX_NAMESPACE', 'PMI_JOBID')
      if os.environ.get(name)), None)
  if identity is None:
    raise RuntimeError('MPI bootstrap needs a launcher job identifier (VECOPS_COMM_JOB_ID)')
  directory = Path('/dev/shm') / f'vecops-{os.geteuid()}'
  directory.mkdir(mode=0o700, exist_ok=True)
  info = directory.lstat()
  if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077:
    raise RuntimeError('VecOps bootstrap requires a private host-local directory')
  digest = hashlib.sha256(identity.encode()).hexdigest()
  path = directory / f'job-{digest}'
  # FileStore opens the same inode on every host-local rank. Keep the store
  # private even when the launcher supplied a permissive umask.
  fd = os.open(path, os.O_CREAT | os.O_NOFOLLOW | os.O_RDWR, 0o600)
  try:
    info = os.fstat(fd)
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077:
      raise RuntimeError('invalid VecOps host-local rendezvous file')
  finally:
    os.close(fd)
  return dist.FileStore(str(path), size)


def initialize_mpi(*, rank=None, world_size=None, options=None):
  """Initialize a launcher-provided MPI world under the single VecOps backend.

  Multi-host jobs provide a JSON list of Linux boot IDs in MPI rank order.
  The launcher also supplies a unique per-job key or PMIx/PMI namespace.
  C10d's optional global Store barrier is replaced by VecOps group setup.
  Mixed groups use the ordinary globally ordered c10d group creation API.
  """
  import torch.distributed as dist
  from . import register_backend
  from ._build import load
  from ._progress import communication_cpu, progress_context
  from .config import Options

  global _session, _rank_hosts
  if dist.is_initialized() or _session is not None:
    raise RuntimeError('initialize the VecOps MPI world once before creating communication groups')
  if os.environ.get('TORCH_DIST_INIT_BARRIER', '0') != '0':
    raise ValueError('VecOps with MPI uses a host-local Store; TORCH_DIST_INIT_BARRIER must be 0')
  module = load()
  if not hasattr(module, 'MpiSession'):
    raise RuntimeError('the VecOps build does not include its MPI transport')
  session = module.MpiSession(progress_context(communication_cpu()))
  try:
    if ((rank is not None and rank != session.rank)
        or (world_size is not None and world_size != session.size)):
      raise ValueError(f'MPI rank/world {session.rank}/{session.size} differs from {rank}/{world_size}')
    hosts = _launcher_hosts(session.size)
    host = _boot_id()
    if hosts[session.rank] != host:
      raise ValueError('launcher rank identity disagrees with this physical host')
    options, timeout = (options if options is not None else Options()).for_world_group()
    store = dist.HashStore() if session.size == 1 else _file_store(dist, hosts.count(host))
    store.set_timeout(timeout)
    session.bind_rank_hosts(hosts)
    _session, _rank_hosts = session, hosts
    register_backend()
    dist.init_process_group('vecops', store=store, rank=session.rank, world_size=session.size,
                            pg_options=options, timeout=timeout)
  except BaseException:
    import traceback
    traceback.print_exc()
    session.abort()
    raise
  return session


def _context_tags(group_id):
  # Reserve two MPI creation tags per c10d group. Early host-local participants
  # can enter data-group creation before the remote metadata exchange retires.
  name = str(group_id)
  if not name.isascii() or not name.isdecimal() or str(int(name)) != name:
    raise ValueError('mixed VecOps groups require ordered c10d creation with numeric group IDs')
  metadata = 2 * int(name)
  data = metadata + 1
  if data > _session.context_limit:
    raise ValueError(f'VecOps group {name} requires two creation tags within MPI_TAG_UB')
  return metadata, data


def _member_ranks(options):
  members = list(options.global_ranks_in_group) or list(range(_session.size))
  if (len(members) != options.group_size or len(set(members)) != len(members)
      or not 0 <= options.group_rank < len(members)
      or any(not 0 <= rank < _session.size for rank in members)
      or members[options.group_rank] != _session.rank):
    raise ValueError('c10d group membership disagrees with the VecOps MPI world')
  return members


def _host_indices(members):
  groups = {}
  for index, world_rank in enumerate(members):
    groups.setdefault(_rank_hosts[world_rank], []).append(index)
  return groups


def host_groups(ranks):
  """Use the MPI session's attested world mapping, including noncontiguous ranks."""
  if _session is None:
    raise RuntimeError('multi-host membership requires a live MPI session')
  return tuple(tuple(ranks[i] for i in indices) for indices in _host_indices(ranks).values())


def is_host_local_group(options):
  """Whether the validated MPI roster proves that this group is local."""
  return _session is not None and len({_rank_hosts[rank] for rank in _member_ranks(options)}) == 1


def collect_group_members(options, local, timeout_ms):
  """Return agreed rank facts, the local Store, and the remote peer adapter.

  Only representatives exchange metadata across hosts. Each rank reads and
  publishes records for its own peers through the same host-local Store.
  The group recipe order and boot identity are validated before any data plan
  or MPI data matching context is built.
  """
  store = options.store
  rank, size = options.group_rank, options.group_size
  prefix = 'vecops/identity/'
  store.set(f'{prefix}{rank}', json.dumps(local))
  if _session is None:
    return ([json.loads(store.get(f'{prefix}{index}')) for index in range(size)],
            store, None)

  members = _member_ranks(options)
  host_members = _host_indices(members)
  local_indices = host_members[local['host']]
  if rank not in local_indices:
    raise ValueError('VecOps topology differs from the launcher host roster')
  if len(host_members) == 1:
    records = [json.loads(store.get(f'{prefix}{index}')) for index in local_indices]
    if any(record['host'] != local['host'] for record in records):
      raise ValueError('inconsistent host-local VecOps record')
    return records, store, None

  _, data_tag = _context_tags(options.group_id)
  if rank == local_indices[0]:
    block = [json.loads(store.get(f'{prefix}{index}')) for index in local_indices]
    exchange = metadata_exchange(options, [_rank_hosts[r] for r in members], timeout_ms)
    blocks = exchange(json.dumps(block))
    records = [None] * size
    for (host, indices), record_block in zip(host_members.items(), blocks, strict=True):
      rows = json.loads(record_block)
      if len(rows) != len(indices) or any(row['host'] != host for row in rows):
        raise ValueError('VecOps representative reported inconsistent host records')
      for index, row in zip(indices, rows, strict=True):
        records[index] = row
    store.set(prefix + 'agreed', json.dumps(records))
  else:
    records = json.loads(store.get(prefix + 'agreed'))
  remote = _session.group(members, rank, data_tag, timeout_ms)
  return records, store, remote


def metadata_exchange(options, hosts, timeout_ms):
  """Reuse the group's ordered metadata context, separate from the data group."""
  if _session is None or len(set(hosts)) == 1:
    return None
  members = _member_ranks(options)
  tag, _ = _context_tags(options.group_id)
  leaders = [members[hosts.index(host)] for host in dict.fromkeys(hosts)]
  rank = list(dict.fromkeys(hosts)).index(hosts[options.group_rank])
  session = _session
  return lambda record: session.exchange_host_records(leaders, rank, tag, record, timeout_ms)
