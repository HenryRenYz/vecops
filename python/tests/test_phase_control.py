# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Exercise phase decisions using real Stores, with no data transport."""
from concurrent.futures import ThreadPoolExecutor

import pytest

dist = pytest.importorskip('torch.distributed')
from vecops.distributed._control import GroupControl
from vecops.graph.metadata_regions import memory_phase
from vecops.graph.prepared import PreparedSession, _PhasedFrameworkArenaBudget


def run_group(fn, size=2):
  with ThreadPoolExecutor(max_workers=size) as executor:
    return list(executor.map(fn, range(size)))


def test_control_orders_epochs_and_rejects_mismatched_phase():
  store = dist.HashStore()
  def participant(rank):
    group = GroupControl(store, rank, ['node'] * 2, 3000)
    for i in range(10):
      assert group.gather('inputs', (rank, i)) == [[0, i], [1, i]]
    with pytest.raises(RuntimeError, match='control order mismatch'):
      group.agree(('trunk', 'enter' if rank else 'exit'), True)
  run_group(participant)
  assert store.num_keys() <= 2


def test_control_missing_peer_names_rank_and_phase():
  group = GroupControl(dist.HashStore(), 0, ['node'] * 2, 50)
  with pytest.raises(RuntimeError, match=r'trunk.*missing local ranks \[1\]'):
    group.agree('trunk', True)


def test_remote_failure_reaches_nonrepresentatives_in_group_order():
  local = [dist.HashStore(), dist.HashStore()]
  representatives = dist.HashStore()
  def participant(rank):
    node = rank % 2
    def exchange(payload):
      assert rank == node
      representatives.set(str(node), payload)
      return [representatives.get(str(peer)) for peer in range(2)]
    control = GroupControl(local[node], rank, ['a', 'b', 'a', 'b'], 3000, exchange)
    return control.gather('admit', 'out of capacity' if rank == 3 else None)
  assert run_group(participant, 4) == [[None, None, None, 'out of capacity']] * 4


@pytest.mark.parametrize('windows', [False, True])
@pytest.mark.parametrize('failure', ['activate', 'body', 'suspend'])
def test_failed_transition_stops_every_peer_and_preserves_cause(windows, failure):
  store = dist.HashStore()
  def participant(rank):
    def inject(action):
      if rank == 1 and action == failure:
        raise ValueError('injected ' + action)
    class Native:
      active = False
      def activate(self, memory):
        self.active = True
        inject('activate')
      def suspend(self):
        if self.active:
          self.active = False
          inject('suspend')
    scope = Native()
    control = GroupControl(store, rank, ['a', 'a'], 3000)
    session = PreparedSession()
    session._phase_order = session._checkpoints = ('shared',)
    session._phase_agree = control.agree
    session._scoped_native = [(scope, 0, 0)]
    if windows:
      session._framework_windows = _PhasedFrameworkArenaBudget(None, None, None, (),
          [dict(phase='shared', new_allocation_bytes=0)], [], checkpoints=('shared',),
          consensus=control.agree)
    with pytest.raises(ValueError if rank else RuntimeError,
                       match='injected ' + failure if rank else 'peer failed.*shared'):
      with session.scope():
        with memory_phase('shared'):
          inject('body')
    assert not scope.active
    assert session._active_phase is None
  run_group(participant)


def test_initial_budget_failure_refunds_the_other_rank():
  store = dist.HashStore()
  def participant(rank):
    class Arena:
      active = False
      def activate(self):
        if rank:
          raise MemoryError('first reservation')
        self.active = True
        return True, self
      def finish_budget(self):
        self.active = False
        return 0
    arena = Arena()
    session = PreparedSession()
    session._checkpoints = ('shared',)
    session._phase_agree = GroupControl(store, rank, ['a', 'a'], 3000).agree
    session._managed_framework_budget = arena
    with pytest.raises(MemoryError if rank else RuntimeError,
                       match='first reservation' if rank else 'peer failed.*invocation'):
      with session.scope():
        pytest.fail('peer passed a rejected activation')
    assert not arena.active
  run_group(participant)


def test_cleanup_does_not_replace_primary_failure():
  class Session:
    metadata_preparing = False
    def enter_phase(self, name):
      pass
    def fail_phase(self, name, error):
      pass
    def leave_phase(self, name, *, completed):
      assert not completed
      raise RuntimeError('suspension failed')
  with pytest.raises(ValueError, match='first error') as cause:
    with memory_phase('shared', session_provider=Session):
      raise ValueError('first error')
  assert any('suspension failed' in note for note in cause.value.__notes__)


def test_failure_interrupts_data_wait_before_exit_vote():
  from threading import Event
  store, blocked, stopped = dist.HashStore(), Event(), Event()

  class Transport:
    def abort(self):
      stopped.set()

  def participant(rank):
    session = PreparedSession()
    session._phase_order = session._checkpoints = ('shared',)
    session._phase_agree = GroupControl(store, rank, ['a', 'a'], 3000).agree
    session._phase_transports = (Transport(),)
    with pytest.raises(RuntimeError, match='first fault' if rank else 'cancelled'):
      with session.scope(), memory_phase('shared'):
        if rank:
          assert blocked.wait(2)
          raise RuntimeError('first fault')
        blocked.set()
        assert stopped.wait(2)
        raise RuntimeError('cancelled')
  run_group(participant)


def _pending_collective_worker(rank, rendezvous):
  from datetime import timedelta
  import time
  import torch
  from vecops import distributed, memory
  from vecops.distributed._control import for_backend

  torch.set_num_threads(1)
  distributed.register_backend()
  opts = memory.native.LinuxRuntimeOptions()
  opts.participant = f'phase-test-{rank}'
  opts.capacity_directory = rendezvous + '.capacity'
  with memory.use_runtime(memory.Runtime.discover(options=opts)):
    dist.init_process_group('vecops', init_method='file://' + rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=45),
                            pg_options=distributed.Options(threads=1, timeout_ms=30000))
    try:
      transport = distributed.backend()
      control = for_backend(transport)
      session = PreparedSession()
      session._phase_order = session._checkpoints = ('shared',)
      session._phase_agree = control.agree
      session._phase_transports = (transport,)
      value = torch.ones(1)
      dist.all_reduce(value)
      assert value.item() == 2
      # Measure posting through destruction. Setup (including the first
      # physical graph contract and the entry vote) precedes the fault.
      start = None
      with pytest.raises(RuntimeError) as failure:
        with session.scope(), memory_phase('shared'):
          start = time.monotonic()
          if rank:
            work = dist.all_reduce(value, async_op=True)
          assert control.agree('posted', True)
          if not rank:
            raise RuntimeError('data producer failed')
          work.wait()
          pytest.fail('unmatched all-reduce completed')
      assert start is not None, f'failed before collective injection: {failure.value}'
      if not rank:
        assert 'producer failed' in str(failure.value)
    finally:
      dist.destroy_process_group()
    # Failure propagation includes teardown. A peer unable to release
    # outstanding work must not make its siblings wait for their deadline.
    assert time.monotonic() - start < 15


def test_pending_native_collective_is_cancelled_before_its_deadline(tmp_path):
  import torch.multiprocessing as mp
  from vecops.distributed._build import load
  load()
  (tmp_path / 'phase.capacity').mkdir(mode=0o700)
  mp.spawn(_pending_collective_worker, args=(str(tmp_path / 'phase'),), nprocs=2)
