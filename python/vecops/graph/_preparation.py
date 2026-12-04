# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Cold rendezvous for an explicitly declared graph preparation cohort."""

from contextlib import contextmanager, nullcontext
from hashlib import blake2b


class GraphPreparation:
  def __init__(self, group, site):
    import torch.distributed as dist
    from vecops.distributed import backend

    self.native = backend(group)
    self.members = frozenset(dist.get_process_group_ranks(group))
    self.site = site
    self._groups = {}

  def at(self, site):
    child = object.__new__(type(self))
    child.native, child.members = self.native, self.members
    child.site, child._groups = (self.site,site), self._groups
    return child

  def check(self, stage, success=True):
    # The backend also checks its communicator epoch and drains this tagged
    # exchange. A retry of the same logical site cannot consume an old vote.
    value = repr((self.site,stage)).encode()
    signature = int.from_bytes(blake2b(value,digest_size=8,person=b'VecOpsGraphV1').digest(),'little') or 1
    accepted = self.native.graph_preparation_consensus(signature,success)
    if accepted and not success:
      raise RuntimeError('invalid graph preparation consensus')
    if success and not accepted:
      raise RuntimeError(f'a peer rejected graph preparation or used a different cold stage: {stage}')

  def verify_groups(self, tape):
    import torch.distributed as dist
    from vecops.distributed._template import live_group

    for instruction in tape.instructions:
      name = instruction.function._schema.name
      if name in {'vecops_comm::start_publication','vecops_comm::wait_publication'}:
        name,handle = 'vecops_comm::run',instruction.arguments[-1]
      elif name in {'vecops_comm::run','vecops_comm::consume'}:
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

  @contextmanager
  def phase(self, stage):
    try:
      yield
    except Exception as error:
      try:
        self.check(stage,False)
      except Exception as consensus_error:
        raise error from consensus_error
      raise
    else:
      self.check(stage)


def preparation_phase(scope, stage):
  return nullcontext() if scope is None else scope.phase(stage)
