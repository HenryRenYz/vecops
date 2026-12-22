# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Share ready build work within an agreed cache filesystem."""

from collections import defaultdict
from contextvars import copy_context
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from time import monotonic, sleep

from ._build_cost import source_costs
from ._build_session import build_frontier
import os
import shutil
from ._operator import DeferredOperator, declaration_for


_SOURCE_POLL_INTERVAL = 0.05
_NATIVE_BATCH_WAIT = 0.5


def _ready_batch(groups, ready_since, slots, now, costs=None):
  """Keep one compiler policy per invocation and let freshly lowered work accumulate."""
  costs = costs or {}
  best = []
  best_cost = 0
  for group in groups:
    remaining = list(group)
    ready = [key for key in remaining if key in ready_since]
    if not ready:
      continue
    ready = ready[:slots]
    if len(ready) < slots and len(ready) < len(remaining):
      if now - min(ready_since[key] for key in ready) < _NATIVE_BATCH_WAIT:
        continue
    load = sum(costs.get(key, 0) for key in ready)
    if (len(ready), load) > (len(best), best_cost):
      best, best_cost = ready, load
  return best


class PreparationQueue:
  """An ephemeral queue of claims. Artifacts are independently published."""

  def __init__(self, root, token, requests):
    self.path = Path(root) / ".prepare-queues" / token
    self.paths = set()
    self.owned = set()
    self._join(self.path)
    self.deadline = monotonic() + 3300
    self.requests = requests
    self.lowering = {}
    self.dependencies = {}
    for key, aliases in requests.items():
      operator = aliases[0].operator
      if isinstance(operator, DeferredOperator) and operator._resolved is None:
        operator.lowering.identify()
        directory = operator.lowering.directory
        self.lowering.setdefault(directory, aliases[0])
        self.dependencies[key] = directory
        self._join(directory.parent / ".prepare-queues" / token)

  def _join(self, path):
    if path in self.paths:
      return
    self.paths.add(path)
    try:
      path.mkdir(parents=True)
    except FileExistsError:
      return
    self.owned.add(path)

  def cleanup(self):
    for path in self.owned:
      shutil.rmtree(path, ignore_errors=True)

  def fail(self):
    for path in self.paths:
      (path / "failed").touch()

  def check(self):
    if monotonic() >= self.deadline:
      raise TimeoutError(f"preparation timed out: {self.path}")
    for path in tuple(self.paths):
      if (path / "failed").exists():
        raise RuntimeError(f"a worker failed in the shared preparation queue: {path}")

  def _claim(self, stage, select, path=None):
    self.check()
    path = path or self.path
    prefix = stage + "-"
    claimed = {name[len(prefix):] for name in os.listdir(path) if name.startswith(prefix)}
    batch = []
    for key in select(claimed):
      try:
        (path / (prefix + key)).touch(exist_ok=False)
      except FileExistsError:
        claimed.add(key)
      else:
        batch.append(key)
    return batch, claimed

  def lower(self, parallelism, materialize):
    _, missing = materialize(self.lowering.values(), 1, cache_only=True)
    groups = defaultdict(dict)
    for request in missing:
      directory = request.operator.lowering.directory
      groups[directory.parent][directory.name] = request
    def lower_batch(batch, requests):
      with build_frontier("native-queue-lowering", validate=False,
                          source_keys=batch, workers=len(requests)):
        materialize(requests, parallelism)

    # Two independently published windows can keep all permits occupied
    # while one slow source delays the rest of its batch.
    widths = (parallelism // 2, (parallelism + 1) // 2) if parallelism > 1 else (1,)
    with ThreadPoolExecutor(max_workers=len(widths), thread_name_prefix="vecops-source") as executor:
      for root, pending in groups.items():
        # Source visibility can differ from native artifact visibility.
        path = root / ".prepare-queues" / self.path.name
        self._join(path)
        active = {}
        available = list(widths)
        while pending or active:
          while pending and available:
            width = available.pop()
            batch, claimed = self._claim("lowering", lambda done: [
                key for key in pending if key not in done][:width], path)
            for key in claimed:
              pending.pop(key, None)
            if batch:
              requests = [pending.pop(key) for key in batch]
              future = executor.submit(copy_context().run, lower_batch, batch, requests)
              active[future] = width
            else:
              available.append(width)
          if active:
            complete, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in complete:
              future.result()
              available.append(active.pop(future))

  def build(self, parallelism, materialize, build):
    pending = dict(self.requests)
    estimate = source_costs()
    costs = {}
    groups = defaultdict(list)
    for key, aliases in pending.items():
      compiler = declaration_for(aliases[0].operator).compiler
      policy = (compiler.cc, compiler.cxx, compiler.cmake, compiler.generator, compiler.pch,
                compiler._kernel_target_options(), tuple(sorted(compiler.environment.items())),
                compiler.include_dirs, compiler.library_dirs, compiler.libraries, compiler.ldflags)
      groups[policy].append(key)

    checked_sources = {}

    def ready(key, observed):
      path = self.dependencies.get(key)
      if path is None:
        return True
      if path not in observed:
        try:
          stamp = (path / "sources.json").stat()
        except FileNotFoundError:
          observed[path] = False
        else:
          identity = (stamp.st_ino, stamp.st_mtime_ns, stamp.st_ctime_ns, stamp.st_size)
          previous = checked_sources.get(path)
          if previous is None or previous[0] != identity:
            previous = (identity, pending[key][0].operator.lowering._cached() is not None)
            checked_sources[path] = previous
          observed[path] = previous[1]
      return observed[path]

    ready_since = {}
    elapsed_sleep = 0.
    while pending:
      now = monotonic()

      def select(claimed):
        # A lowering publishes one source manifest for all its native
        # specializations. Read its readiness once per pass, and only when
        # at least one of the remaining specializations is still unclaimed.
        observed = {}
        for key in pending.keys() - claimed - ready_since.keys():
          if ready(key, observed):
            ready_since[key] = now
            directory = self.dependencies.get(key)
            source = directory / "kernel.cpp" if directory is not None else pending[key][0].source
            costs[key] = estimate(source)
        available = (sorted((key for key in group if key in pending and key not in claimed),
                            key=lambda key: costs.get(key, 0), reverse=True)
                     for group in groups.values())
        return _ready_batch(available, ready_since, parallelism, now, costs)

      batch, claimed = self._claim("native", select)
      for key in claimed:
        pending.pop(key, None)
      if batch:
        requests = [request for key in batch for request in pending.pop(key)]
        with build_frontier("native-queue-build", validate=False,
                            artifact_keys=batch, requests=len(requests),
                            estimated_costs=[costs[key] for key in batch],
                            ready_seconds=[now - ready_since[key] for key in batch],
                            poll_seconds=elapsed_sleep, remaining=len(pending)):
          elapsed_sleep = 0.
          runnable, missing = materialize(requests, 1, cache_only=True)
          if missing:
            raise RuntimeError("published DSL source is missing or invalid")
          build(runnable)
      elif pending:
        # The remaining work depends on a lowering worker. Poll only between
        # batches, with no compiler permit held while waiting.
        started = monotonic()
        sleep(_SOURCE_POLL_INTERVAL)
        elapsed_sleep += monotonic() - started


def drain_queues(queues, *, parallelism, lowering_workers, materialize, build):
  if not queues:
    return

  def lower():
    for queue in queues:
      queue.lower(lowering_workers, materialize)

  def compile_ready():
    for queue in queues:
      queue.build(parallelism, materialize, build)

  def guarded(function):
    try:
      return function()
    except BaseException:
      for queue in queues:
        queue.fail()
      raise

  with ThreadPoolExecutor(max_workers=2, thread_name_prefix="vecops-prepare") as pool:
    lowering = pool.submit(copy_context().run, guarded, lower)
    try:
      guarded(compile_ready)
    finally:
      lowering.result()
