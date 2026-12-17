# SPDX-FileCopyrightText: 2026 HenryRenYz and af3-torchneo contributors
# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""Portable collective templates, bound to live processes and communicators."""

import functools
import json
import os
from pathlib import Path

import pytest
import torch


@functools.cache
def _peer_copy(world):
  import vecops.language as T

  @T.jit(out_idx=[1])
  def factory(peers, delay):
    Peers, Delay = peers, delay
    Count, Stride = T.dynamic(lower=0), T.dynamic(lower=0)

    @T.template(source=str(Path(__file__).with_name('ResidentPeerPack.cpp')))
    def copy(addresses: T.Tensor((Peers,), (1,), T.int64),
             out: T.Tensor((Peers, Count), (Stride, 1), T.float32)):
      Delay

    return copy

  return factory(world, 0)


class _CollectiveOwner(torch.nn.Module):
  def __init__(self, weight, world, borrowed):
    super().__init__()
    self.register_buffer('weight', torch.tensor(weight))
    self.world = world
    self.borrowed = borrowed

  def collective(self, value):
    import vecops.distributed as transport

    local = value * self.weight
    if self.borrowed:
      consumer = _peer_copy(self.world)
      op, specs = consumer.explicit_torch_binding()
      result = torch.empty((self.world, value.numel()), dtype=value.dtype)
      return transport.consume_all_gather(local, result, op._schema.name, specs, owners=(consumer,))
    parts = [torch.empty(peer + 1, dtype=value.dtype) for peer in range(self.world)]
    return torch.cat(transport.launch('all_gather', parts, [local], output=parts))

  def forward(self, value):
    from vecops.distributed import native_operators
    from vecops.graph.prepared import current_session

    return current_session().call(
        'collective', self, self.collective, value, native_operators=native_operators(),
        native_pointwise=True, borrow_outputs=True)


def _fresh_collective_process(rank, world, directory, hot, borrowed):
  from unittest.mock import patch

  import torch.distributed as dist
  import vecops
  from vecops import _C, distributed as transport, memory
  from vecops._prepare_cache import export_requests, restore_requests
  from vecops._schema_bridge import compile_pending_torch_bridges
  from vecops.graph import GraphCapture, _pointwise_plan, discover_pointwise_requests
  from vecops.graph._replay import TorchReplay
  from vecops.graph.prepared import PreparedSession
  from vecops.graph.template_cache import TemplateStore
  from vecops.graph.torch import metadata_mode

  cpus = sorted(os.sched_getaffinity(0))
  team = cpus[rank * 2:rank * 2 + 2] if len(cpus) >= world * 2 else cpus[:2]
  torch.set_num_threads(len(team))
  os.sched_setaffinity(0, team)
  os.environ.update(VECOPS_NUM_THREADS=str(len(team)), VECOPS_THREAD_POOL='native',
                    VECOPS_THREAD_POOL_CPU_LIST=','.join(map(str, team)))
  kind = 'warm' if hot else 'cold'
  root = Path(directory)
  authority = root / f'{kind}-authority'
  authority.mkdir(mode=0o700, exist_ok=True)
  transport.register_backend()
  options = _C.memory.LinuxRuntimeOptions()
  options.participant = f'rank-{rank}'
  options.capacity_directory = str(authority)
  with memory.use_runtime(memory.Runtime.discover(options=options)):
    dist.init_process_group('vecops', init_method=(root / f'{kind}-store').as_uri(),
                            rank=rank, world_size=world)
    cache = TemplateStore(root / 'templates', identity=f'collective-{world}-{rank}-{borrowed}')
    graphs = PreparedSession(cache)
    try:
      if hot:
        # Change the order of process-local registrations before rebinding.
        dummy = torch.empty(1)
        transport.backend().prepare('broadcast', [dummy], [dummy], [], [], 0)
      weight = 7. if hot else 2.
      owner = _CollectiveOwner(weight, world, borrowed)
      value = torch.full((3 if borrowed else rank + 1,), float(rank + 1))
      if borrowed:
        # Precompile the actual dispatcher schema that the borrowed call names.
        shape = (world, value.numel())
        vecops.precompile(_peer_copy(world).explicit_torch_function(),
                         torch.empty(world, dtype=torch.int64), torch.empty(shape), parallelism=2)
      packet = root / f'declarations-{rank}.json'
      with vecops.collect_compile_requests() as collector:
        if hot:
          restore_requests(collector, json.loads(packet.read_text()))
        else:
          collector.discover_graph_artifacts = True
          with torch.inference_mode(), metadata_mode() as mode:
            discover_pointwise_requests(owner.collective, mode.from_tensor(value), borrow_outputs=True)
          packet.write_text(json.dumps(export_requests(collector)))
      vecops.compile_batch(collector.requests, parallelism=2, execution_parallelism=2)
      compile_pending_torch_bridges()

      def forbidden(*_args, **_kwargs):
        pytest.fail('template preparation performed numerical replay or repeated warm discovery')

      with patch.object(TorchReplay, '__call__', forbidden), patch.object(TorchReplay, 'run_tensors', forbidden):
        if hot:
          with (patch.object(GraphCapture, 'capture_torch_metadata', forbidden),
                patch.object(_pointwise_plan, 'select_kernel', forbidden),
                graphs.scope(prepare=True)):
            graphs.prepare_metadata_model(owner, value)
        else:
          with graphs.scope(prepare=True):
            graphs.prepare_metadata_model(owner, value)
      assert (cache.hits, cache.writes) == ((1, 0) if hot else (0, 1)), cache.reason
      assert (graphs.captures == 0) is hot
      for delta in (0., 3.):
        value.fill_(rank + 1 + delta)
        with graphs.scope():
          actual = owner(value).clone()
        parts = [torch.full((3 if borrowed else peer + 1,), (peer + 1 + delta) * weight)
                 for peer in range(world)]
        wanted = torch.stack(parts) if borrowed else torch.cat(parts)
        torch.testing.assert_close(actual, wanted, rtol=0, atol=0)
    finally:
      graphs.close()
      dist.destroy_process_group()


@pytest.mark.parametrize(('world', 'borrowed'), [(1, False), (3, False), (3, True)])
def test_fresh_collective_process_restores_current_handles_and_weights(tmp_path, world, borrowed):
  from torch.multiprocessing import spawn
  from vecops.distributed import load_communication

  load_communication()
  for hot in (False, True):
    spawn(_fresh_collective_process, args=(world, str(tmp_path), hot, borrowed), nprocs=world)


def test_collective_template_identity_ignores_new_capacity_ledger(monkeypatch):
  from types import SimpleNamespace
  import torch.distributed as dist
  import vecops.distributed as vd
  from vecops.distributed import group_contract

  group=object()
  signature={'members':[{'capacity_authority':'old-lock','payload_pool':'local'}],
             'policy':'configured','threads':[4],'binary':'transport','runtime':[{}]}
  backend=SimpleNamespace(tuning_context=json.dumps(signature))
  backend._template_context_snapshot = lambda: (0, None, backend.tuning_context)
  backend._remember_template_context = lambda *_: None
  monkeypatch.setattr(dist,'is_initialized',lambda:True)
  monkeypatch.setattr(dist,'get_backend',lambda _: 'vecops')
  monkeypatch.setattr(dist,'get_process_group_ranks',lambda _: [0])
  monkeypatch.setattr(dist.distributed_c10d,'_get_default_group',lambda:group)
  monkeypatch.setattr(vd,'backend',lambda _:backend)

  original=group_contract(group)
  signature['members'][0]['capacity_authority']='new-lock'
  backend.tuning_context=json.dumps(signature)
  assert group_contract(group)==original
  assert json.loads(backend.tuning_context)['members'][0]['capacity_authority']=='new-lock'
  signature['members'][0]['payload_pool']='remote'
  backend.tuning_context=json.dumps(signature)
  assert group_contract(group)!=original


@pytest.mark.parametrize('local_miss', [False, True])
@pytest.mark.parametrize('address_only', [False, True])
def test_peer_region_miss_discards_partial_restore(monkeypatch, tmp_path, local_miss, address_only):
  from contextlib import contextmanager
  from types import SimpleNamespace
  import torch.distributed as dist
  import vecops.distributed as vd
  from vecops.graph.prepared import PreparedSession, _MetadataTemplateMiss
  from vecops.graph.template_cache import TemplateStore

  cache = TemplateStore(tmp_path, identity='model')
  session = PreparedSession(cache)
  decisions = []
  traces = []

  @contextmanager
  def trace(_workspace_requests):
    traces.append(True)
    yield

  monkeypatch.setattr(session, '_metadata_trace_context', trace)

  def reject(local):
    decisions.append(local)
    assert session.metadata_programs == ['tentative']
    return False

  monkeypatch.setattr(dist, 'is_initialized', lambda: True)
  monkeypatch.setattr(dist, 'get_backend', lambda: 'vecops')
  monkeypatch.setattr(vd, 'backend', lambda: SimpleNamespace(preparation_consensus=reject))

  def prepare(*, address_only=False):
    if session._restore_templates_only:
      assert session._address_only_restore is address_only
      session.metadata_programs.append('tentative')
      session.variants['region'] = ['tentative']
      cache.hits += 1
      if local_miss:
        raise _MetadataTemplateMiss('region')
    else:
      assert not address_only
      assert not session._address_only_restore
      assert session._skip_metadata_template_load
      assert not session.metadata_programs and not session.variants and cache.hits == 0
      session.metadata_programs.append('recorded')

  session._prepare_restored_regions(prepare, address_only=address_only)
  assert decisions == [not local_miss]
  assert len(traces) == int(address_only)
  assert session.metadata_programs == ['recorded']
  assert not session._restore_templates_only and not session._skip_metadata_template_load
