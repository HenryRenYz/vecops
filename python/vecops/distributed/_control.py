# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Small host records for cold decisions, independent of tensor allocation and queues."""
from datetime import timedelta
import json
import threading


class GroupControl:
  """An ordered control stream per process group, with one writer per rank.
  Stores may be host-local. Only the first member of each host enters the
  bootstrap metadata communicator. A vote never drains an outstanding
  collective and does not certify completion of a data transfer.
  """

  def __init__(self, store, rank, hosts, timeout_ms, exchange=None):
    self.store = store
    self.rank = rank
    self.size = len(hosts)
    self.timeout = timedelta(milliseconds=timeout_ms)
    self.exchange = exchange
    self.lock = threading.Lock()
    self.epoch = 0
    self.previous = ()
    self.groups = {}
    for i, host in enumerate(hosts):
      self.groups.setdefault(host, []).append(i)
    self.local = self.groups[hosts[rank]] if exchange else list(range(self.size))

  def agree(self, stage, success):
    return all(self.gather(stage, success))

  def gather(self, stage, value):
    """Return one JSON value per group rank or fail on a stage mismatch."""
    if self.size == 1:
      return [value]
    with self.lock:
      self.epoch += 1
      prefix = f'vecops/control/{self.epoch}/'
      key = prefix + str(self.rank)
      tag = repr(stage)
      owned = [key]
      self.store.set(key, json.dumps([self.epoch, tag, value]))
      keys = [prefix + str(i) for i in self.local]
      try:
        if self.exchange is None or self.rank == self.local[0]:
          self.store.wait(keys, self.timeout)
          rows = [json.loads(self.store.get(k)) for k in keys]
          if self.exchange is not None:
            blocks = self.exchange(json.dumps(rows))
            rows = [None] * self.size
            for indices, block in zip(self.groups.values(), blocks, strict=True):
              for i, row in zip(indices, json.loads(block), strict=True):
                rows[i] = row
            self.store.set(prefix + 'all', json.dumps(rows))
            owned.append(prefix + 'all')
        else:
          self.store.wait([prefix + 'all'], self.timeout)
          rows = json.loads(self.store.get(prefix + 'all'))
      except Exception as error:
        missing = [i for i, k in zip(self.local, keys) if not self.store.check([k])]
        raise RuntimeError(f'control exchange failed at {tag}, epoch {self.epoch}, '
                           f'rank {self.rank}, missing local ranks {missing}') from error
      # Every peer has now published the next epoch and therefore read
      # the preceding result. Reclaim only keys this rank published.
      for old in self.previous:
        self.store.delete_key(old)
      self.previous = owned
      for i, (epoch, peer, _) in enumerate(rows):
        if epoch != self.epoch or peer != tag:
          raise RuntimeError(f'control order mismatch at epoch {self.epoch}: '
                             f'rank {self.rank} entered {tag}, rank {i} entered {peer}')
      return [row[2] for row in rows]


# c10d can recreate a Python wrapper. Use the backend's native lifetime.
_controls = {}


def install(backend, options, members, timeout_ms):
  from ._mpi_session import metadata_exchange
  hosts = [m['host'] for m in members]
  group = GroupControl(options.store, options.group_rank, hosts, timeout_ms,
                       metadata_exchange(options, hosts, timeout_ms))
  for identity, (lifetime, _) in list(_controls.items()):
    if not lifetime.alive:
      del _controls[identity]
  _controls[backend._routing_id] = backend._routing_lifetime, group


def for_backend(backend):
  return _controls[backend._routing_id][1]
