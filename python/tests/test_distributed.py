# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Real multi-process tests: strided/ragged traffic, queue ordering and replay."""
import os
from pathlib import Path
import pytest


def _worker(rank, size, rendezvous):
  os.environ['VECOPS_NUM_THREADS'] = '2'
  if lists := os.environ.get('VECOPS_TEST_CPU_LISTS'):
    import json
    os.sched_setaffinity(0, json.loads(lists)[rank])
  import torch
  import torch.distributed as dist
  import vecops.distributed as vd
  torch.set_num_threads(2)
  vd.register_backend()
  dist.init_process_group('vecops', init_method='file://'+rendezvous,
                          rank=rank, world_size=size)
  try:
    for dtype in (torch.uint8, torch.float32, torch.bfloat16, torch.int64):
      # Ragged, strided producer and strided destination with untouched padding.
      source = (torch.arange(3*(rank+1)).reshape(3,rank+1).t()+rank*70).to(dtype)
      backing = [torch.full((r+1, 6), 99, dtype=dtype) for r in range(size)]
      outputs = [x[:, ::2] for x in backing]
      dist.all_gather(outputs, source)
      for r, out in enumerate(outputs):
        expected=(torch.arange(3*(r+1)).reshape(3,r+1).t()+r*70).to(dtype)
        assert torch.equal(out, expected)
        assert (backing[r][:, 1::2] == 99).all()
    sends = [torch.full(((rank+r)%3, 3), 10*rank+r, dtype=torch.float32) for r in range(size)]
    receives = [torch.empty(((r+rank)%3, 6))[:, ::2] for r in range(size)]
    dist.all_to_all(receives, sends)
    for r, result in enumerate(receives):
      assert torch.equal(result, torch.full_like(result, 10*r+rank))
    value = torch.tensor([rank+1.])
    one, two = torch.empty(size), torch.empty(size)
    first = dist.all_gather_into_tensor(one, value, async_op=True)
    second = dist.all_gather_into_tensor(two, value, async_op=True)
    second.wait()  # Must progress the earlier submission first.
    first.wait()
    assert torch.equal(one, torch.arange(1., size+1))
    assert torch.equal(one, two)
    dist.all_reduce(value)
    assert value.item() == size*(size+1)/2
    b = torch.tensor([rank], dtype=torch.int64)
    dist.broadcast(b, src=size-1)
    assert b.item() == size-1
    large=torch.arange(300003,dtype=torch.float32)+rank*1000000
    joined=torch.empty(size*large.numel())
    dist.all_gather_into_tensor(joined,large)
    for peer,part in enumerate(joined.view(size,-1)):
      assert torch.equal(part,torch.arange(300003,dtype=torch.float32)+peer*1000000)
    # Native prepared node, varying pointers but fixed metadata.
    handle = vd.backend().prepare('all_gather_into_tensor', [one], [value], [], [], 0)
    torch.ops.vecops_comm.run.default(handle, [one], [value])
    from vecops.graph import GraphCapture
    class Gather(torch.nn.Module):
      def forward(self, x):
        result = torch.empty((size,), dtype=x.dtype)
        return vd.launch('all_gather_into_tensor', [result], [x], output=result)
    capture = GraphCapture('communication')
    capture.capture_torch(Gather(), value)
    executable = capture.compile_torch(native_operators=vd.native_operators())
    for i in range(2):
      result = executable(torch.tensor([rank+i+1.]))
      assert torch.equal(result, torch.arange(1., size+1)+i)
    dist.barrier()  # Prepare its descriptor before freezing the communicator.
    vd.seal()
    before = vd.statistics()
    for i in range(3):
      x = torch.tensor([rank+i+1.])
      torch.ops.vecops_comm.run.default(handle, [one], [x])
      assert torch.equal(one, torch.arange(1., size+1)+i)
    after = vd.statistics()
    assert after['capacity_growths'] == before['capacity_growths']
    assert after['plans'] == before['plans']
    dist.barrier()
  finally:
    dist.destroy_process_group()


@pytest.mark.parametrize('size', [1, 3])
def test_real_collectives(tmp_path, size):
  import torch.multiprocessing as mp
  from vecops.distributed._build import load
  load()  # Build once before spawning; workers use the content-addressed DSO.
  mp.spawn(_worker, args=(size, str(tmp_path/'store')), nprocs=size, join=True)



def test_single_rank_all_to_all_respects_alias_and_layout(tmp_path):
  import torch
  import torch.distributed as dist
  from vecops import distributed

  distributed.register_backend()
  dist.init_process_group('vecops', init_method='file://'+str(tmp_path/'store'),
                          rank=0, world_size=1, pg_options=distributed.Options(threads=2))
  try:
    def exchange(output, source, copies):
      expected = source.clone()
      before = distributed.statistics()['copy_bytes']
      dist.all_to_all([output], [source])
      assert torch.equal(output, expected)
      assert distributed.statistics()['copy_bytes']-before == copies*source.nbytes

    source = torch.arange(97, dtype=torch.int32)
    exchange(torch.empty_like(source), source, 1)
    exchange(source, source, 0)
    for shift in (-1, 1):
      backing = torch.arange(98, dtype=torch.int32)
      source = backing[1:] if shift < 0 else backing[:-1]
      destination = backing[:-1] if shift < 0 else backing[1:]
      sentinel = -1 if shift < 0 else 0
      saved = backing[sentinel].item()
      exchange(destination, source, 2)
      assert backing[sentinel].item() == saved
    backing = torch.full((97, 2), -7, dtype=torch.int32)
    exchange(backing[:, 0], torch.arange(194, dtype=torch.int32)[1::2], 2)
    assert (backing[:, 1] == -7).all()
  finally:
    dist.destroy_process_group()


def test_native_template_context_invalidates_when_reassigned(tmp_path):
  import json
  import torch.distributed as dist
  from vecops import distributed
  from vecops.distributed._template import group_contract

  distributed.register_backend()
  dist.init_process_group('vecops', init_method='file://'+str(tmp_path/'store'),
                          rank=0, world_size=1)
  try:
    native = distributed.backend()
    contract = group_contract()
    revision, digest, raw = native._template_context_snapshot()
    assert digest == contract['context'] and raw is None

    context = json.loads(native.tuning_context)
    context['members'][0]['host'] += '-different'
    native.tuning_context = json.dumps(context)
    native._remember_template_context(revision, digest)
    next_revision, digest, raw = native._template_context_snapshot()
    assert next_revision != revision and digest is None and raw == native.tuning_context
    assert group_contract()['context'] != contract['context']
  finally:
    dist.destroy_process_group()


def test_policy_excludes_hardware_topology(tmp_path):
  from vecops.distributed import Policy
  path=tmp_path/'policy.toml'
  path.write_text('schema="communication-policy/0.1"\n[communication]\nalgorithm="auto"\n')
  assert Policy.load(path).communication['algorithm']=='auto'
  path.write_text('[topology]\nroot="arbitrary"\n')
  with pytest.raises(ValueError,match='hardware belongs to MemoryRuntime'):Policy.load(path)


@pytest.mark.parametrize('policy,match', [
  ('chunk_bytes=0', 'positive integer'),
  ('small_copy={max_bytes=1024}', 'small_copy requires'),
  ('small_copy={max_bytes=true,chunk_bytes=256}', 'small_copy requires'),
  ('small_copy={max_bytes=1024,chunk_bytes=0}', 'small_copy requires'),
  ('p2p_add={max_bytes=1024,chunk_bytes=false}', 'p2p_add requires'),
  ('p2p_add={max_bytes=1024,chunk_bytes=64,lanes=2}', 'p2p_add requires'),
  ('algorithm="borrowed"', 'unknown communication algorithm'),
  ('direction="push"', 'unsupported communication policy fields'),
  ('unknown_switch=true', 'unsupported communication policy fields'),
  ('mpi_hybrid_min_bytes=1024\nmpi_hybrid_shm_workers=true', 'positive 32-bit integer'),
  ('mpi_hybrid_min_bytes=1024\nmpi_hybrid_shm_workers=0', 'positive 32-bit integer'),
  ('mpi_hybrid_shm_workers=4', 'requires a positive mpi_hybrid_min_bytes'),
])
def test_policy_rejects_unimplemented_or_invalid_options(tmp_path, policy, match):
  from vecops.distributed import Policy
  path=tmp_path/'invalid.toml'
  path.write_text('[communication]\n'+policy+'\n')
  with pytest.raises(ValueError, match=match):
    Policy.load(path)


def test_mpi_hybrid_worker_cap_only_applies_to_overlay(tmp_path, monkeypatch):
  import torch.distributed as dist
  from vecops.distributed import Policy
  from vecops.distributed._mpi_domains import SharedDomains

  path = tmp_path / 'communication.toml'
  path.write_text('[communication]\nmpi_hybrid_min_bytes=1024\nmpi_hybrid_shm_workers=4\n')
  domains = SharedDomains.__new__(SharedDomains)
  domains.rank = 7
  domains.shareable = ((7, 3, 5), (2, 1))
  domains.policy = Policy.load(path).communication
  calls = []

  def new_group(ranks, *, backend, timeout, pg_options):
    assert backend == 'vecops'
    assert pg_options.threads == 0
    calls.append((tuple(ranks), pg_options._team_thread_limit))
    return tuple(ranks)

  monkeypatch.setattr(dist, 'new_group', new_group)
  domains.open((7, 5), None)
  groups, route = domains.open_all_to_all_overlay((7, 2, 3, 1, 5), None)
  assert calls == [((7, 5), 0), ((7, 3, 5), 4), ((2, 1), 4)]
  assert groups == [(7, 3, 5), (2, 1)]
  assert route.local_group == (7, 3, 5)
  assert route.local_indices == (0, 2, 4)


def test_mpi_collective_policy_mismatch_fails_before_group_creation(tmp_path, monkeypatch):
  import json
  import torch.distributed as dist
  from vecops import memory
  from vecops.distributed._mpi_domains import SharedDomains

  path = tmp_path / 'communication.toml'
  path.write_text('[communication]\nmpi_hybrid_min_bytes=1024\nmpi_hybrid_shm_workers=4\n')
  monkeypatch.setenv('VECOPS_COMM_CONFIG', str(path))
  monkeypatch.setattr(memory, 'current_runtime', lambda: None)
  monkeypatch.setattr(dist, 'get_rank', lambda: 0)
  monkeypatch.setattr(dist, 'get_world_size', lambda: 2)

  class Store:
    def set(self, key, value):
      self.local = json.loads(value)

    def get(self, key):
      row = self.local if key.endswith('/0') else {
          **self.local, 'collective_policy': {**self.local['collective_policy'], 'mpi_hybrid_shm_workers': 8}}
      return json.dumps(row).encode()

  monkeypatch.setattr(dist.distributed_c10d, '_get_default_store', Store)
  with pytest.raises(ValueError, match='collective routing policies differ'):
    SharedDomains()


def test_capped_shm_team_keeps_native_pool_budget(tmp_path, monkeypatch):
  import json
  import torch.distributed as dist
  from vecops import _C
  import vecops.distributed as vd

  monkeypatch.setenv('VECOPS_THREAD_POOL', 'native')
  monkeypatch.setenv('VECOPS_NUM_THREADS', '2')
  pool_address = _C.native_thread_pool_address
  pool_sizes = []

  def address(threads):
    pool_sizes.append(threads)
    return pool_address(threads)

  monkeypatch.setattr(_C, 'native_thread_pool_address', address)
  vd.register_backend()
  opts = vd.Options(_team_thread_limit=1)
  dist.init_process_group('vecops', init_method=(tmp_path / 'store').as_uri(),
                          rank=0, world_size=1, pg_options=opts)
  try:
    assert pool_sizes == [2]
    assert json.loads(vd.backend().tuning_context)['threads'] == [1]
  finally:
    dist.destroy_process_group()


def test_policy_fingerprints_small_copy_calibration(tmp_path):
  from vecops.distributed import Policy
  path = tmp_path / 'communication.toml'
  path.write_text('[communication]\nchunk_bytes=256\n')
  default = Policy.load(path)
  path.write_text('[communication]\nchunk_bytes=256\n[communication.small_copy]\nmax_bytes=1024\nchunk_bytes=64\n')
  calibrated = Policy.load(path)
  assert calibrated.communication['small_copy'] == {'max_bytes': 1024, 'chunk_bytes': 64}
  assert calibrated.fingerprint != default.fingerprint
