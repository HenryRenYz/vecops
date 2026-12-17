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


def _provider_cohort_worker(rank, rendezvous):
  from datetime import timedelta
  import torch
  import torch.distributed as dist
  from vecops import distributed as vd
  from vecops.distributed._workspace import run_provider_stages

  torch.set_num_threads(2)
  vd.register_backend()
  timeout = timedelta(seconds=30)
  dist.init_process_group('vecops', init_method='file://' + rendezvous, world_size=4, rank=rank,
                          timeout=timeout, pg_options=vd.Options(threads=2, timeout_ms=15000))
  try:
    specs = ((0, 1), (1, 2), (2, 3))
    groups = {members: dist.new_group(list(members), timeout=timeout,
              pg_options=vd.Options(threads=2, timeout_ms=15000)) for members in specs}
    local = [(groups[members], members, list(members)) for members in reversed(specs) if rank in members]
    calls = []

    def bind(members, *, fail):
      assert vd.backend(groups[members]).preparation_consensus(True)
      calls.append(members)
      if fail and rank == 1 and members == (1, 2):
        raise RuntimeError('injected provider bind failure')
      return members

    with pytest.raises(RuntimeError, match='injected provider bind failure|peer rejected'):
      run_provider_stages(local, dist.group.WORLD, 'failed-bind', lambda group: bind(group, fail=True))
    assert calls == [group for group in specs[:2] if rank in group]
    calls.clear()
    result = run_provider_stages(local, dist.group.WORLD, 'retry-bind', lambda group: bind(group, fail=False))
    assert calls == result == [group for group in specs if rank in group]
    value = torch.tensor([rank + 1.0])
    dist.all_reduce(value)
    assert value.item() == 10
  finally:
    dist.destroy_process_group()


def test_provider_cohort_stops_before_later_groups_after_one_rank_failure(tmp_path):
  import torch.multiprocessing as mp
  from vecops.distributed._build import load

  load()
  mp.spawn(_provider_cohort_worker, args=(str(tmp_path / 'provider-store'),), nprocs=4, join=True)


def _capacity_failure_worker(rank, rendezvous):
  from datetime import timedelta
  import torch
  import torch.distributed as dist
  from vecops import distributed, memory
  from vecops.graph._preparation import GraphPreparation
  from vecops.graph._resources import GraphMemoryPreparation
  from vecops.graph.prepared import _admit_framework_budget
  from vecops.planner import BufferRequirement, GraphMemoryCompiler, ProgramCall

  torch.set_num_threads(1)
  options = memory.native.LinuxRuntimeOptions()
  options.participant = f'capacity-test-{rank}'
  options.capacity_directory = rendezvous + '.capacity'
  runtime = memory.Runtime.discover(options=options)
  distributed.register_backend()
  timeout = timedelta(seconds=120)
  options = distributed.Options(threads=1, timeout_ms=90000)
  with memory.use_runtime(runtime):
    dist.init_process_group('vecops', init_method='file://' + rendezvous, rank=rank, world_size=3,
                            timeout=timeout, pg_options=options)
    try:
      framework_group = dist.new_group(
          [1, 2], timeout=timeout, pg_options=distributed.Options(threads=1, timeout_ms=90000))
      value = torch.tensor([rank + 1.0])
      dist.all_reduce(value)
      assert value.item() == 6
      view = runtime.view()
      for rejecting in ({2}, {1, 2}):
        compiler = GraphMemoryCompiler(runtime, view, runtime.snapshot(view))
        requirements = ([BufferRequirement(f'oversized-rank-{rank}', 1 << 55)]
                        if rank in rejecting else [])
        preparation = GraphMemoryPreparation(
            compiler, (), {'model': requirements}, (ProgramCall('model', 'model'),),
            cohort=dist.group.WORLD)
        origin = min(rejecting)
        with pytest.raises(MemoryError,
                           match=f'model capacity admission failed on global rank {origin}: .*oversized-rank-{origin}'):
          preparation.admit()
      def reserve():
        if rank == 2:
          raise MemoryError('requested 9 bytes from a pool with 8 bytes left')
        return object(), object()

      if rank in {1, 2}:
        cohort = GraphPreparation(framework_group, 'framework-capacity-test')
        consensus = distributed.backend(framework_group).preparation_consensus
        assert _admit_framework_budget(reserve, fallback_available=True, consensus=consensus,
                                       capacity_failure=cohort.capacity_failure) is None
        with pytest.raises(MemoryError, match='framework checkpoint failed on global rank 2: requested 9 bytes'):
          _admit_framework_budget(reserve, fallback_available=False, consensus=consensus,
                                  capacity_failure=cohort.capacity_failure, stage='framework checkpoint')
      value.fill_(rank + 1.0)
      dist.all_reduce(value)
      assert value.item() == 6
    finally:
      dist.destroy_process_group()


def test_model_capacity_failure_keeps_original_rank_and_request(tmp_path):
  import torch.multiprocessing as mp
  from vecops.distributed._build import load

  load()
  (tmp_path / 'capacity-store.capacity').mkdir(mode=0o700)
  mp.spawn(_capacity_failure_worker, args=(str(tmp_path / 'capacity-store'),), nprocs=3, join=True)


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
  from vecops.distributed import group_contract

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
    # Literal host labels are portable across boots. A changed effective team
    # alters routing and therefore must change the logical preparation key.
    assert group_contract()['context'] == contract['context']
    context['threads'][0] += 1
    native.tuning_context = json.dumps(context)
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
  ('algorithm="borrowed"', 'unknown communication algorithm'),
  ('direction="push"', 'unsupported communication policy fields'),
  ('unknown_switch=true', 'unsupported communication policy fields'),
])
def test_policy_rejects_unimplemented_or_invalid_options(tmp_path, policy, match):
  from vecops.distributed import Policy
  path=tmp_path/'invalid.toml'
  path.write_text('[communication]\n'+policy+'\n')
  with pytest.raises(ValueError, match=match):
    Policy.load(path)

def test_policy_fingerprints_small_copy_calibration(tmp_path):
  from vecops.distributed import Policy
  path = tmp_path / 'communication.toml'
  path.write_text('[communication]\nchunk_bytes=256\n')
  default = Policy.load(path)
  path.write_text('[communication]\nchunk_bytes=256\n[communication.small_copy]\nmax_bytes=1024\nchunk_bytes=64\n')
  calibrated = Policy.load(path)
  assert calibrated.communication['small_copy'] == {'max_bytes': 1024, 'chunk_bytes': 64}
  assert calibrated.fingerprint != default.fingerprint


def test_policy_freezes_nested_inputs_and_recomputes_workload_identity(tmp_path):
  from dataclasses import replace
  from vecops.distributed import Policy

  source = {'small_copy': {'max_bytes': 1024, 'chunk_bytes': 64},
            'sdma_numa_nodes': [0, 3], 'shared_page_profile': 'first.json'}
  policy = Policy(str(tmp_path / 'policy.toml'), source)
  source['small_copy']['chunk_bytes'] = 512
  source['sdma_numa_nodes'].append(7)
  assert policy.communication['small_copy']['chunk_bytes'] == 64
  assert policy.communication['sdma_numa_nodes'] == (0, 3)
  with pytest.raises(TypeError):
    policy.communication['small_copy']['chunk_bytes'] = 512
  described = policy.describe()['communication']
  described['shared_page_profile'] = 'second.json'
  new_profile = replace(policy, communication=described)
  assert new_profile.fingerprint == policy.fingerprint
  assert new_profile.profile_path('shared_page_profile') == tmp_path / 'second.json'
  described['small_copy']['chunk_bytes'] = 512
  assert replace(policy, communication=described).fingerprint != policy.fingerprint
