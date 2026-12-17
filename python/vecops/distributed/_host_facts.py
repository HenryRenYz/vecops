# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Job-local machine observations shared through a process group's Store."""

import hashlib
import json
import os
from pathlib import Path

from ._transfer_topology import _physical_topology
from .tuning import _frequency_policy, _hardware_identity


def _view_identity(include_network):
  paths = ['/proc/self/ns/mnt', '/proc', '/sys']
  if include_network:
    paths.append('/proc/self/ns/net')
  try:
    stats = [os.stat(path) for path in paths]
  except OSError:
    return None
  return (os.geteuid(), os.getegid(), sorted(os.getgroups()),
          [(entry.st_dev, entry.st_ino) for entry in stats])


def read_observation(store, key):
  status = json.loads(store.get(key))
  if 'error' in status:
    raise RuntimeError(f"VecOps host discovery failed: {status['error']}")
  return status['facts']


def observe_host(store, host, topology_template, *, local_group):
  """Collect once per comparable sysfs view, scoped to the current group."""
  def collect():
    locations, cpus, ports = _physical_topology(
        Path('/sys'), topology_template, include_network=not local_group)
    return {'locations': list(locations.items()), 'cpus': list(cpus.items()), 'ports': ports,
            'frequency_policy': _frequency_policy(),
            'hardware': _hardware_identity() if local_group else None}

  view = _view_identity(not local_group)
  if view is None:
    return None, collect()
  identity = (host, view, topology_template, local_group)
  digest = hashlib.sha256(repr(identity).encode()).hexdigest()
  key = f'vecops/host-observation/{digest}'
  if store.add(key + '/observers', 1) != 1:
    return key, read_observation(store, key)
  try:
    facts = collect()
    record = json.dumps({'facts': facts})
  except Exception as error:
    store.set(key, json.dumps({'error': str(error)}))
    raise
  store.set(key, record)
  return key, facts
