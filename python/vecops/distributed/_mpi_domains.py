# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Certified host-local rank subsets of an MPI world."""

import json
from pathlib import Path


class SharedDomains:
  def __init__(self):
    import torch.distributed as dist
    from vecops.memory import current_runtime
    from . import _payload_runtime, register_backend
    from .config import Policy

    self.rank = dist.get_rank()
    self.size = dist.get_world_size()
    self.policy = Policy.load().communication
    store = dist.distributed_c10d._get_default_store()
    authority = None
    if (runtime := current_runtime()) is not None:
      authority = runtime.native.capacity_authority()
      if authority is not None:
        try:
          _payload_runtime()
        except (RuntimeError, ValueError):
          authority = None
    collective_policy = {
        key: self.policy.get(key, default)
        for key, default in (('mpi_broadcast_relay', None), ('mpi_hybrid_min_bytes', 0),
                             ('mpi_hybrid_shm_workers', 0), ('mpi_compute_reduce_min_bytes', 0))
    }
    local = {'boot': Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
             'authority': authority, 'collective_policy': collective_policy}
    prefix = 'vecops-mpi/shared-domains/'
    store.set(prefix + str(self.rank), json.dumps(local))
    members = [json.loads(store.get(prefix + str(rank))) for rank in range(self.size)]
    if any(row['collective_policy'] != collective_policy for row in members):
      raise ValueError('MPI collective routing policies differ across ranks')
    candidates = {}
    for rank, row in enumerate(members):
      candidates.setdefault(row['boot'], []).append(rank)
    self.hosts = tuple(tuple(ranks) for ranks in candidates.values())
    self.shareable = tuple(
        ranks for ranks in self.hosts
        if len(ranks) > 1 and members[ranks[0]]['authority'] is not None
        and all(members[rank]['authority'] == members[ranks[0]]['authority'] for rank in ranks)
    )
    if self.shareable:
      register_backend()

  def can_share(self, ranks):
    return len(ranks) > 1 and any(set(ranks).issubset(host) for host in self.shareable)

  def local_subsets(self, ranks):
    return tuple(
        local for host in self.shareable
        if len(local := tuple(rank for rank in ranks if rank in host)) > 1
    )

  def open(self, ranks, timeout, *, workers=0):
    """All world ranks call in a common order."""
    import torch.distributed as dist
    from .config import Options

    ranks = tuple(ranks)
    if not self.can_share(ranks):
      raise ValueError('SHM communicator lacks a common local allocation authority')
    options = Options(_team_thread_limit=workers)
    return dist.new_group(list(ranks), backend='vecops', timeout=timeout, pg_options=options)

  def configure_broadcast(self, group, members):
    """Bind the measured broadcast policy to this group's actual domains."""
    policy = self.policy.get('mpi_broadcast_relay')
    if not policy or self.rank not in members:
      return
    domains = {rank: index for index, host in enumerate(self.hosts) for rank in host}
    layout = [domains[rank] for rank in members]
    from collections import Counter
    counts = sorted(Counter(layout).values())
    if not any(counts == sorted(item) for item in policy['layouts']):
      return
    import torch
    backend = group._get_backend(torch.device('cpu'))
    backend.configure_broadcast_relay(layout, [(band['min_bytes'], band['chunk_bytes'])
                                               for band in policy['bands']], policy['window'])

  def open_all_to_all_overlay(self, members, timeout):
    minimum = self.policy.get('mpi_hybrid_min_bytes')
    if not minimum:
      return (), None
    subsets = self.local_subsets(members)
    if not subsets or any(part == members for part in subsets):
      return (), None
    groups = []
    local_members, local_group = (), None
    workers = self.policy.get('mpi_hybrid_shm_workers', 0)
    for subset in subsets:
      group = self.open(subset, timeout, workers=workers)
      groups.append(group)
      if self.rank in subset:
        local_members, local_group = subset, group
    route = (HybridAllToAll(members, local_members, local_group, minimum)
             if self.rank in members else None)
    return groups, route

  def use_compute_sum(self, group, tensor):
    import torch
    import torch.distributed as dist
    from .mpi import BACKEND

    threshold = self.policy.get('mpi_compute_reduce_min_bytes')
    return (bool(threshold) and tensor.dtype == torch.float32 and tensor.nbytes >= threshold
            and str(dist.get_backend(group)).lower() == BACKEND)


class HybridAllToAll:
  """One direct remote phase concurrent with one topology-aware local phase."""

  def __init__(self, members, local_members, local_group, minimum):
    self.peers = len(members)
    local = set(local_members)
    self.local_indices = tuple(index for index, rank in enumerate(members) if rank in local)
    self.local_group = local_group
    self.minimum = minimum

  def split(self, output, input):
    """Apply a common decision to uniform plans with implicit equal splits."""
    import torch

    if (not input.ndim or not output.ndim or input.shape[0] % self.peers
        or output.shape[0] % self.peers):
      return None
    if input.numel() * input.element_size() // self.peers < self.minimum:
      return None
    inputs = input.tensor_split(self.peers, dim=0)
    outputs = output.tensor_split(self.peers, dim=0)
    local_in = [inputs[index] for index in self.local_indices]
    local_out = [outputs[index] for index in self.local_indices]
    remote_in, remote_out = list(inputs), list(outputs)
    if self.local_indices:
      empty = torch.empty((0,), dtype=input.dtype, device=input.device)
      for index in self.local_indices:
        remote_in[index] = remote_out[index] = empty
    return (remote_out, remote_in), (local_out, local_in)
