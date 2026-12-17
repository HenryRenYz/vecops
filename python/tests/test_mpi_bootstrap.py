# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
from datetime import timedelta
import json
from types import SimpleNamespace

import pytest

from vecops.distributed import _mpi_session as bootstrap


class Store:
  def __init__(self, rows=()):
    self.values = {f'vecops/identity/{rank}': json.dumps(row) for rank, row in rows}
    self.reads = []

  def set(self, key, value):
    self.values[key] = value

  def get(self, key):
    self.reads.append(key)
    return self.values[key]


def test_representative_comes_from_subgroup_and_uses_only_local_store(monkeypatch):
  hosts = ('a', 'b', 'a', 'c', 'b', 'c')
  group = (2, 3, 4, 5)
  rows = [{'host': hosts[world_rank], 'rank': world_rank} for world_rank in group]
  calls = []

  def exchange(representatives, rank, context, records, timeout):
    calls.append(('exchange', representatives, rank, context, json.loads(records), timeout))
    return [json.dumps([rows[0]]), json.dumps([rows[1], rows[3]]), json.dumps([rows[2]])]

  def adapter(members, rank, context, timeout):
    calls.append(('adapter', members, rank, context, timeout))
    return object()

  session = SimpleNamespace(rank=3, size=len(hosts), context_limit=32767,
                            exchange_host_records=exchange, group=adapter)
  monkeypatch.setattr(bootstrap, '_session', session)
  monkeypatch.setattr(bootstrap, '_rank_hosts', hosts)
  assert bootstrap.host_groups(group) == ((2,), (3, 5), (4,))
  store = Store([(3, rows[3])])
  options = SimpleNamespace(store=store, group_rank=1, group_size=len(group),
                            global_ranks_in_group=group, group_id='2')
  records, local, transport = bootstrap.collect_group_members(options, rows[1], 3000)
  assert records == rows
  assert local is store and transport is not None
  assert store.reads == ['vecops/identity/1', 'vecops/identity/3']
  assert calls == [
      ('exchange', [2, 3, 4], 1, 4, [rows[1], rows[3]], 3000),
      ('adapter', list(group), 1, 5, 3000)]

  # Another rank of host c enters the same subgroup but does not take part
  # in the representatives' MPI exchange.
  calls.clear()
  store.reads.clear()
  session.rank = 5
  options.group_rank = 3
  records, local, transport = bootstrap.collect_group_members(options, rows[3], 3000)
  assert records == rows and local is store and transport is not None
  assert store.reads == ['vecops/identity/agreed']
  assert calls == [('adapter', list(group), 3, 5, 3000)]


def test_local_subgroup_never_calls_mpi(monkeypatch):
  def unexpected(*args):
    pytest.fail('local group entered MPI')

  monkeypatch.setattr(bootstrap, '_session', SimpleNamespace(
      rank=2, size=4, exchange_host_records=unexpected, group=unexpected))
  monkeypatch.setattr(bootstrap, '_rank_hosts', ('a', 'b', 'a', 'b'))
  rows = [{'host': 'a', 'rank': 0}, {'host': 'a', 'rank': 2}]
  store = Store([(0, rows[0])])
  options = SimpleNamespace(store=store, group_rank=1, group_size=2, global_ranks_in_group=(0, 2))
  assert bootstrap.is_host_local_group(options)
  assert bootstrap.collect_group_members(options, rows[1], 3000) == (rows, store, None)


def test_host_observation_reuses_only_the_same_host_and_visibility(monkeypatch):
  from torch.distributed import HashStore
  from vecops.distributed import _host_facts

  calls = []
  view = [1]
  monkeypatch.setattr(_host_facts, '_view_identity', lambda network: tuple(view))

  def topology(sysfs, template, *, include_network):
    calls.append(include_network)
    return {2: (0, 0, 2)}, {2: (6, 7)}, []

  monkeypatch.setattr(_host_facts, '_physical_topology', topology)
  monkeypatch.setattr(_host_facts, '_frequency_policy', lambda: {'policy0': {'scaling_min_freq': '10'}})
  monkeypatch.setattr(_host_facts, '_hardware_identity', lambda: {'architecture': 'test'})
  store = HashStore()
  first_key, first = _host_facts.observe_host(store, 'node-a', ((), ()), local_group=True)
  peer_key, peer = _host_facts.observe_host(store, 'node-a', ((), ()), local_group=True)
  assert peer_key == first_key and dict(peer['cpus']) == {2: [6, 7]}
  assert peer['hardware'] == first['hardware'] == {'architecture': 'test'}
  assert calls == [False]

  view[0] = 2
  assert _host_facts.observe_host(store, 'node-a', ((), ()), local_group=True)[0] != first_key
  view[0] = 1
  assert _host_facts.observe_host(store, 'node-b', ((), ()), local_group=True)[0] != first_key
  assert _host_facts.observe_host(store, 'node-a', ((), ()), local_group=False)[0] != first_key
  assert calls == [False, False, False, True]


def test_creation_tag_requires_exact_group_identity(monkeypatch):
  monkeypatch.setattr(bootstrap, '_session', SimpleNamespace(context_limit=5))
  assert [bootstrap._context_tags(str(group)) for group in range(3)] == [(0, 1), (2, 3), (4, 5)]
  with pytest.raises(ValueError, match='MPI_TAG_UB'):
    bootstrap._context_tags('3')
  for invalid in ('556b5ae6', '-1', '01'):
    with pytest.raises(ValueError, match='numeric group IDs'):
      bootstrap._context_tags(invalid)


def test_world_operation_and_store_deadlines_share_the_communication_policy(tmp_path):
  from vecops.distributed.config import Options

  path = tmp_path / 'comm.toml'
  path.write_text('[communication]\ntimeout_ms = 25000\n')
  native, store = Options(config=str(path)).for_world_group()
  assert native.timeout_ms == 25000 and store == timedelta(seconds=85)
  native, store = Options(config=str(path), timeout_ms=4000).for_world_group()
  assert native.timeout_ms == 4000 and store == timedelta(seconds=64)


def test_launcher_requires_manifest_without_local_world_proof(monkeypatch, tmp_path):
  for name in ('VECOPS_COMM_RANK_HOSTS', 'LOCAL_WORLD_SIZE',
               'OMPI_COMM_WORLD_LOCAL_SIZE', 'MPI_LOCALNRANKS'):
    monkeypatch.delenv(name, raising=False)
  with pytest.raises(RuntimeError, match='VECOPS_COMM_RANK_HOSTS'):
    bootstrap._launcher_hosts(2)

  manifest = tmp_path / 'hosts.json'
  manifest.write_text('["a", "b"]')
  monkeypatch.setenv('VECOPS_COMM_RANK_HOSTS', str(manifest))
  assert bootstrap._launcher_hosts(2) == ('a', 'b')
  with pytest.raises(ValueError, match='one boot identity'):
    bootstrap._launcher_hosts(3)
