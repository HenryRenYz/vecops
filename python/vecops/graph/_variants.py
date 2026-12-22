# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Worker-local, ordered variants. Contracts may include unhashable trees."""
from dataclasses import dataclass


def admit_after_release(acquire, candidates):
  """Retry a capacity refusal only after a finite release iterator made progress."""
  from vecops.planner.compiler import admission_failure
  while True:
    try:
      return acquire()
    except (MemoryError, RuntimeError) as error:
      if not (isinstance(error, MemoryError) or admission_failure(error)):
        raise
      if next(candidates, None) is None:
        raise
    # Leave the handler before retrying so the failed frame cannot pin pages.


@dataclass(eq=False)
class Variant:
  contract: dict
  program: object
  state: object = None
  handle: object = None
  extents: dict | None = None

  def park(self):
    self.program._set_parked(True)
    if self.state is not None:
      self.state.park(reclaim=False)

  def reclaim(self, *, replicas=True):
    released = self.program._set_parked(True, reclaim=True)
    if replicas and self.state is not None:
      released = self.state.reclaim() or released
    return released

  def reserve(self, *, repair=False):
    # The state image has a fixed placement. Hold it before choosing
    # flexible scratch ranges so that a repair cannot consume its last pages.
    if self.state is not None:
      self.state.reserve()
    memory = self.program.memory_program
    if memory is not None:
      if repair:
        memory._reserve_scratch(repair=True)
      else:
        memory._reserve_scratch()

  def bound_capacity(self):
    memory = self.program.memory_program
    if memory is not None:
      yield memory.bound_capacity()
    if self.state is not None and self.state.prepared is not None:
      yield self.state.prepared.bound_capacity()

  def resume(self):
    self.program._set_parked(False)
    if self.state is not None:
      self.state.resume()

  def close(self):
    self.program.close()
    if self.state is not None:
      self.state.close()


class Variants:
  """Most recent first. All members of a cohort must use the same order."""
  def __init__(self, capacity):
    if type(capacity) is not int or capacity < 1:
      raise ValueError('max_variants must be a positive integer')
    self.capacity = capacity
    self.entries = []

  def match(self, inputs, extents=None):
    return next((i for i, v in enumerate(self.entries)
                 if v.extents == extents and v.contract['inputs'] == inputs), None)

  def take(self, index):
    return self.entries.pop(index)

  def retain(self, variant):
    self.entries.insert(0, variant)
    while len(self.entries) >= self.capacity:
      self.entries.pop().close()

  def _retire_oldest(self):
    while self.entries:
      self.entries.pop().close()
      yield 'retired'

  def admit(self, lower):
    plan = None
    def attempt():
      nonlocal plan
      if plan is None:
        plan = lower()
      return plan.compile()
    return admit_after_release(attempt, self._retire_oldest())

  def close(self):
    while self.entries:
      self.entries.pop().close()


class SessionVariants(Variants):
  """Cohort selection for workers with immutable weights and owned outputs.

  Switching can never enter collective discovery while a peer is executing.
  Every successful transition commits the same LRU permutation on all ranks.
  """
  def __init__(self, capacity):
    super().__init__(capacity)
    self.active = Variant(None, None)
    self.metadata_families = {}

  def metadata_invocation(self, key, owner):
    from ._metadata_program import MetadataFamily
    family = self.metadata_families.pop(key, None)
    if family is None:
      if len(self.metadata_families) >= self.capacity:
        self.metadata_families.pop(next(iter(self.metadata_families)))
      family = MetadataFamily(capacity=self.capacity)
    self.metadata_families[key] = family
    return family.start(owner, signature=key)

  def close(self):
    self.metadata_families.clear()
    if self.active.program is not None:
      self.active.close()
    elif self.active.state is not None:
      self.active.state.close()
    self.active = Variant(None, None)
    super().close()

  def prepare(self, program, model, example, observe, *, regions=None, immutable=False):
    """Install a selected worker variant transactionally, observing final storage."""
    import time
    from .._build_session import current_build_session
    if self.active.program is not None:
      raise RuntimeError('select an unloaded variant before preparing a program')
    started = time.perf_counter()
    self.active.program = program
    program.reclaim_scratch = immutable and self.capacity > 1
    try:
      if self.entries:
        program.release_idle = self._release_idle
        program.previous_layout = getattr(self.entries[0].program, 'resource_program', None)
      seed = program.policy.seed_position()
      try:
        with program.scope(prepare=True):
          program.prepare_metadata_model(model, example, regions=regions)
      finally:
        if self.entries:
          program.release_idle = None
          program.previous_layout = None
        program.policy.advance_seed(seed)
      # State placement may have changed the actual addresses.
      self.active.contract = observe(example)
      if session := current_build_session():
        if self.active.contract and immutable:
          session.pin_execution_generation()
        else:
          session.seal()
        session.record_timing('graph-prepare', started)
    except BaseException:
      self.close()
      raise
    return time.perf_counter() - started

  def _choice(self, observe, immutable, sizes):
    previous = self.active.contract
    if previous is None or self.active.program is None:
      return 'empty'
    current = observe(previous)
    if current is None:
      return 'unsupported'
    for key in previous:
      if key != 'inputs' and previous[key] != current[key]:
        return key
    if self.active.extents == sizes and current['inputs'] == previous['inputs']:
      return None
    if not immutable or self.capacity == 1:
      return 'inputs'
    index = self.match(current['inputs'], sizes)
    return 'new' if index is None else index

  def _reclaim(self, *, replicas=True):
    released = False
    for variant in reversed(self.entries):
      released |= bool(variant.reclaim(replicas=replicas))
    return released

  def _release_idle(self, incoming):
    released = False
    for variant in reversed(self.entries):
      memory = variant.program.memory_program
      if memory is not None:
        released |= memory._park_scratch(selective=incoming is not None,
                                         incoming=incoming)
    return released

  def _release_candidates(self):
    # Scratch is cheaper to recreate than a replica. Within each class
    # release the coldest mappings first. Each grant is visited at most once.
    for variant in reversed(self.entries):
      if variant.reclaim(replicas=False):
        yield 'scratch'
    for variant in reversed(self.entries):
      if variant.state is not None and variant.state.reclaim():
        yield 'replica'

  def _resume(self):
    from vecops.planner.compiler import admission_failure
    candidates = self._release_candidates()
    admit_after_release(self.active.resume, candidates)
    # Flexible framework credit is optional. Do not evict another variant
    # to retry an identical fixed mapping when nothing has been released.
    try:
      if self.active.program._reserve_resume_budget():
        return
    except (MemoryError, RuntimeError) as error:
      if not (isinstance(error, MemoryError) or admission_failure(error)):
        raise
    for _ in candidates:
      pass

  def _reclaim_group(self, group):
    released = False
    for variant in reversed(self.entries):
      memory = variant.program.memory_program
      if memory is not None:
        released |= memory._park_scratch(group=group)
      state = variant.state
      if state is not None and state.prepared is not None and group in state.prepared.bound_capacity():
        released |= state.reclaim()
    return released

  def _reserve(self):
    from vecops.planner.compiler import admission_failure, reservation_shortfall
    from vecops.planner._residency import ScratchRefusal
    # Hold successful exact grants. Recover every affected pool before a
    # repair can displace traffic into an unrelated capacity group.
    attempted = set()
    repair = False
    while True:
      try:
        self.active.reserve(repair=repair)
        return
      except (MemoryError, RuntimeError) as error:
        refusal = admission_failure(error)
        if not (isinstance(error, MemoryError) or refusal):
          raise
        gap = reservation_shortfall(error)
        groups = (gap[0],) if gap else ()
        if isinstance(error, ScratchRefusal):
          groups = () if error.unknown else error.groups
        if repair or not groups:
          # An alternate pool or shared cut can be blocked by unrelated
          # grants. Only retry if there was progress or a new repair option.
          if not self._reclaim() and (repair or not refusal):
            raise
          break
      released = False
      for group in groups:
        if group not in attempted:
          released |= self._reclaim_group(group)
          attempted.add(group)
      repair = not released
    self.active.reserve(repair=refusal)

  def _can_recover(self, exchange, deficit):
    """Estimate the entire cohort's retirement opportunity after a refusal."""
    from collections import Counter
    available = Counter()
    failure = None
    try:
      for variant in self.entries:
        for amounts in variant.bound_capacity():
          available.update(amounts)
    except Exception as error:
      failure = error
    records = self._votes(exchange, 'graph.recovery', [deficit, dict(available)], failure)
    total = Counter()
    for _, amounts in records:
      total.update(amounts)
    # Samples can differ across ranks and the same free bytes may appear
    # in many samples. Never add free samples or use them as a grant.
    return all(not gap or gap[1] <= total[gap[0]] for gap, _ in records)

  def _votes(self, exchange, phase, value, failure):
    votes = exchange(phase, 'error' if failure is not None else value)
    if failure is not None or 'error' in votes:
      self.close()
      raise failure or RuntimeError(f'peer failed during {phase}')
    return votes

  def _agree(self, exchange, phase, value, failure):
    return all(v == value for v in self._votes(exchange, phase, value, failure))

  def check_extents(self, sizes):
    if self.active.extents != sizes:
      raise ValueError('graph input extents changed after collective preparation')

  def bind_extents(self, shape, exchange, *, replay=False):
    """Agree before shape-dependent group creation or replay, even on local errors."""
    sizes = failure = None
    try:
      sizes = shape()
      if replay:
        self.check_extents(sizes)
    except Exception as error:
      failure = error
    phase = 'graph.replay' if replay else 'graph.shape'
    if not self._agree(exchange, phase, sizes, failure):
      self.close()
      raise ValueError('peer graph input extents disagree before transport binding')
    return sizes

  def select(self, observe, exchange, *, immutable=False, shape=None, prepare_groups=None):
    sizes = self.bind_extents(shape, exchange) if shape is not None else None
    reason = failure = None
    try:
      if prepare_groups is not None:
        prepare_groups()
      reason = self._choice(observe, immutable, sizes)
    except Exception as error:
      failure = error
    if not self._agree(exchange, 'graph.select', reason, failure):
      reason = 'peer'
    if reason != 'new' and type(reason) is not int:
      if reason is not None:
        self.close()
        self.active.extents = sizes
      else:
        self.check_extents(sizes)
      return reason
    try:
      old = self.active
      old.park()
      self.active = Variant(None, None, extents=sizes) if reason == 'new' else self.take(reason)
      self.retain(old)
      self.check_extents(sizes)
      if reason == 'new':
        for variant in self.entries:
          memory = variant.program.memory_program
          if memory is not None:
            memory._park_scratch(selective=True)
          if variant.state is not None:
            variant.state.reclaim()
    except Exception as error:
      failure = error
    self._agree(exchange, 'graph.park', 'stopped', failure)
    if reason == 'new':
      return reason
    from vecops.planner.compiler import admission_failure, reservation_shortfall
    # A peer can decline a fixed mapping before any rank maps or copies data.
    # Both pending leases remain owned by the selected instance until commit
    # or close. The park barrier above protects old remote readers.
    phase = 'graph.reserve'
    while True:
      status = 'ready'
      deficit = None
      try:
        if phase == 'graph.reserve':
          self._reserve()
        else:
          self._resume()
          if observe(self.active.contract) != self.active.contract:
            status = 'guard'
      except Exception as error:
        if isinstance(error, MemoryError) or admission_failure(error):
          status = 'capacity'
          deficit = reservation_shortfall(error)
        else:
          failure = error
      votes = self._votes(exchange, phase, status, failure)
      if all(v == 'ready' for v in votes):
        if phase == 'graph.resume':
          return None
        phase = 'graph.resume'
        continue
      if phase != 'graph.reserve' or not self.entries or any(
          v not in ('capacity', 'ready') for v in votes):
        break
      if not self._can_recover(exchange, deficit):
        break
      # All peers are stopped and have voted on the same LRU permutation.
      # Scratch reclamation leaves transport roots and remote mappings alive.
      # Retire one complete ownership group before sacrificing the selected
      # executor. Successful partial reservations remain pinned across retries.
      try:
        self.entries.pop().close()
      except Exception as error:
        failure = error
      self._agree(exchange, 'graph.retire', 'stopped', failure)
    if all(v in ('ready', 'capacity') for v in votes):
      # A local or remote capacity refusal invalidates just this mapping.
      # Return every rank to its checkpoint before attempting a new layout.
      self.active.close()
      self.active = Variant(None, None)
      self._reclaim()
    else:
      self.close()
    self.active.extents = sizes
    return 'readmission'
