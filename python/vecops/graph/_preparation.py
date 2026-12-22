# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Cold rendezvous for an explicitly declared graph preparation cohort."""

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from hashlib import blake2b
from typing import Callable


@dataclass(frozen=True)
class ActionCandidate:
  """One local prepare decision and a deferred native lease constructor."""
  group: object
  signature: tuple
  ready: bool
  agree: Callable
  finish: Callable


class GraphPreparation:
  def __init__(self, group, site):
    import torch.distributed as dist
    from vecops.distributed import backend

    self.native = backend(group)
    self.group = group
    self.members = frozenset(dist.get_process_group_ranks(group))
    self.site = site
    self._groups = {}

  def at(self, site):
    child = object.__new__(type(self))
    child.native, child.members = self.native, self.members
    child.group = self.group
    child.site, child._groups = (self.site,site), self._groups
    return child

  def agree(self, stage, success):
    # The backend also checks its communicator epoch and drains this tagged
    # exchange. A retry of the same logical site cannot consume an old vote.
    value = repr((self.site,stage)).encode()
    signature = int.from_bytes(blake2b(value,digest_size=8,person=b'VecOpsGraphV1').digest(),'little') or 1
    return self.native.graph_preparation_consensus(signature,success)

  def check(self, stage, success=True):
    accepted = self.agree(stage, success)
    if accepted and not success:
      raise RuntimeError('invalid graph preparation consensus')
    if success and not accepted:
      raise RuntimeError(f'a peer rejected graph preparation or used a different cold stage: {stage}')

  def capacity_failure(self, stage, error):
    """Share the lowest communicator rank's failure after a terminal vote."""
    import torch.distributed as dist
    from vecops.distributed._control import for_backend

    if len(self.members) == 1:
      return None
    local = None if error is None else (isinstance(error, MemoryError), str(error))
    reports = for_backend(self.native).gather((self.site, stage), local)
    for source, report in enumerate(reports):
      if report is not None:
        origin = dist.get_global_rank(self.group, source)
        exception = MemoryError if report[0] else RuntimeError
        return exception(f'{stage} failed on global rank {origin}: {report[1]}')
    return None

  def agree_actions(self, candidates):
    """Agree an ordered vector of action decisions on the declared group."""
    import torch.distributed as dist
    from vecops.distributed import broadcast_metadata

    signatures = tuple(candidate.signature for candidate in candidates)
    if self.agree('action-batch-empty', not signatures):
      return ()
    # The same tagged vote validates the order and count before anyone
    # exchanges the vector. Local graph ordinals can legitimately differ.
    self.check(('action-batch-contract', signatures))
    local = [candidate.ready for candidate in candidates]
    if self.agree('action-batch-ready', all(local)):
      return (True,) * len(local)
    size, rank = len(self.members), dist.get_rank(self.group)
    accepted = local.copy()
    for source in range(size):
      flags = broadcast_metadata(local if source == rank else None, src=source, group=self.group)
      if not isinstance(flags, list) or len(flags) != len(local) or any(type(x) is not bool for x in flags):
        raise RuntimeError('graph action readiness did not match its agreed contract')
      accepted = [left and right for left, right in zip(accepted, flags)]
    return tuple(accepted)

  def verify_groups(self, tape):
    import torch.distributed as dist
    from vecops.distributed._template import live_group

    for instruction in tape.instructions:
      name = instruction.function._schema.name
      if name in {'vecops_comm::start_publication','vecops_comm::wait_publication'}:
        name,handle = 'vecops_comm::run',instruction.arguments[-1]
      elif name in {'vecops_comm::run','vecops_comm::consume','vecops_comm::exchange'}:
        handle = instruction.arguments[0]
      else:
        continue
      group = live_group(name,handle)
      if group is None:
        raise ValueError('graph preparation needs a live process group for every collective')
      if group not in self._groups:
        self._groups[group] = frozenset(dist.get_process_group_ranks(group))
      if not self._groups[group] <= self.members:
        raise ValueError('graph collective lies outside its declared preparation group')

  def transports(self):
    """Local cancellation targets for the declared group and its actual consumers."""
    from vecops.distributed import backend
    yield self.native
    for group in self._groups:
      if group is not self.group:
        yield backend(group)

  @contextmanager
  def phase(self, stage):
    try:
      yield
    except BaseException as error:
      try:
        self.check(stage,False)
      except BaseException as consensus_error:
        raise error from consensus_error
      raise
    else:
      self.check(stage)


def preparation_phase(scope, stage):
  return nullcontext() if scope is None else scope.phase(stage)


class BindingCohorts:
  """One ordered binding schedule and transport registry per preparation."""

  def __init__(self, entries):
    import torch.distributed as dist
    self.backend = self.world = self.root = None
    self.scopes = {}
    self.counts = {}
    if dist.is_initialized() and str(dist.get_backend()).lower() == 'vecops':
      from vecops.distributed import backend
      self.backend = backend()
      self.world = dist.group.WORLD
      if self.world is not None:
        self.root = self._scope(self.world)
        # Receiver-only captures may differ. Agree only the world sequence.
        schedule = tuple((e['name'], len(e['captures'])) for e in entries
                         if self._group(e) is self.world)
        self.root.at(schedule).check('binding-schedule')

  @staticmethod
  def _group(entry):
    return getattr(entry['options'].get('native_operators'), 'preparation_group', None)

  def _scope(self, group):
    if group not in self.scopes:
      self.scopes[group] = GraphPreparation(group, ('prepared-model',))
    return self.scopes[group]

  def site(self, entry):
    group = self._group(entry)
    if group is None:
      return None
    key = group, entry['name']
    occurrence = self.counts.get(key, 0)
    self.counts[key] = occurrence + 1
    return self._scope(group).at((entry['name'], occurrence))

  def transports(self):
    return tuple({t._routing_id: t for scope in self.scopes.values()
                  for t in scope.transports()}.values())
