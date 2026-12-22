# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Compilation policy and content snapshots shared by preparation frontiers.

This context is deliberately separate from compile-request collection: real
graph capture can execute bootstrap kernels while later requests are planned.
Independent frontiers may overlap. Compiler/linker launchers share one
cross-process budget, including the graph executor. No Tensor or executable
binding is cached here.
"""

from __future__ import annotations

import atexit
import json
import os
import shutil
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar, copy_context
from dataclasses import dataclass
from itertools import count
from pathlib import Path

_current = ContextVar("vecops_build_session", default=None)
_build_lock = threading.RLock()
_process_session_guard = threading.Lock()
_process_route_path = None
_route_lock = threading.Lock()
_binding_lock = threading.Lock()
_binding_serial = count(1)

_binding_generation = 'vecops-binding-0'


def invalidate_kernel_bindings():
  """Advance the process-local guard used by eager and traced bindings."""
  global _binding_generation
  with _binding_lock:
    _binding_generation = f'vecops-binding-{next(_binding_serial)}'


def _new_kernel_binding_scope():
  with _binding_lock:
    return f'vecops-session-{next(_binding_serial)}'


def kernel_binding_scope():
  session = current_build_session()
  return (_binding_generation, session._kernel_binding_scope if session is not None else None)


def _process_route():
  """CMake launchers outlive sessions. Never put their route in a shared cache."""
  global _process_route_path
  pid = os.getpid()
  with _route_lock:
    if _process_route_path is None or _process_route_path.name != f"process-{pid}.json":
      parent = Path("/dev/shm")
      directory = Path(tempfile.mkdtemp(prefix="vecops-", dir=parent if os.access(parent, os.W_OK) else None))
      atexit.register(lambda: os.getpid() == pid and shutil.rmtree(directory, ignore_errors=True))
      route = directory / f"process-{pid}.json"
      route.write_text('{"root": null}')
      _process_route_path = route
    return _process_route_path


def _publish_budget(root=None, jobs=None):
  route = _process_route()
  temporary = route.with_suffix(".new")
  temporary.write_text(json.dumps({"root": str(root) if root else None, "jobs": jobs}))
  temporary.replace(route)


def budgeted_command(command):
  session = current_build_session()
  return session.launcher_command() + command if session and session.concurrent else command


def compiler_launcher_command():
  return [sys.executable, str(Path(__file__).with_name("_build_launcher.py")), str(_process_route())]


def compiler_launcher_environment(environment=None):
  if not sys.platform.startswith("linux"):
    return {}
  command = ";".join(compiler_launcher_command())
  result = {}
  for language in ("C", "CXX"):
    for phase in ("COMPILER", "LINKER"):
      name = f"CMAKE_{language}_{phase}_LAUNCHER"
      existing = (environment or {}).get(name, os.environ.get(name, ""))
      result[name] = command + (";" + existing if existing else "")
  return result


def current_build_session():
  return _current.get()


def _configured_compiler_ranges():
  variable = "VECOPS_BUILD_CPU_LIST"
  configured = os.environ.get(variable)
  if not configured:
    return ()
  ranges = []
  for part in configured.split(","):
    ends = part.strip().split("-")
    if len(ends) not in (1, 2) or any(not end.isascii() or not end.isdigit() for end in ends):
      raise ValueError(f"invalid {variable}")
    first, last = int(ends[0]), int(ends[-1])
    if last < first:
      raise ValueError(f"invalid {variable}")
    ranges.append((first, last))

  merged = []
  for first, last in sorted(ranges):
    if merged and first <= merged[-1][1] + 1:
      previous_first, previous_last = merged[-1]
      merged[-1] = (previous_first, max(last, previous_last))
    else:
      merged.append((first, last))
  return merged


def build_parallelism(explicit=None):
  """Bound compiler jobs by the configured pool, which can exceed caller affinity."""
  session = current_build_session()
  if explicit is None and session is not None:
    return session.parallelism
  ranges = _configured_compiler_ranges()
  width = sum(last - first + 1 for first, last in ranges)
  if explicit is None:
    available = width or (len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1)
    explicit = min(8, available)
  if isinstance(explicit, bool) or not isinstance(explicit, int) or explicit < 1:
    raise ValueError("build parallelism must be a positive integer")
  jobs = min(explicit, width) if ranges else explicit
  if session is not None and jobs > session.parallelism:
    raise ValueError("build parallelism exceeds the active session budget")
  return jobs


def snapshot_value(kind, key, compute, *, leaf=False, share_during_validation=False,
                   late_observation=False):
  """Snapshot a value, optionally sharing a fresh observation per checkpoint.

  A shared observation is a dependency of a validated leaf. It resamples on
  every checkpoint, so overlapping leaves can reuse the same filesystem fact.
  A late observation may add a read-only lookup to a sealed input snapshot.
  Its validator must recheck the lookup and the content it depends on.
  """
  session = current_build_session()
  if session is None:
    return compute()
  with session._snapshot_lock:
    if session._validating:
      if share_during_validation:
        token = (kind, key)
        if token not in session._validation_observations:
          session._validation_observations[token] = compute()
        return session._validation_observations[token]
      return compute()
    return session._value(kind, key, compute, leaf, late_observation)


@contextmanager
def build_frontier(kind, *, validate=True, **attributes):
  """Run a ready build frontier, retaining real capture/binding dependencies."""
  session = current_build_session()
  lock = nullcontext() if session is not None and session.concurrent else _build_lock
  preparation = session._preparation() if session is not None else nullcontext()
  with preparation, lock:
    if session is not None and validate:
      session.checkpoint()
    started = time.perf_counter()
    try:
      yield
    finally:
      if session is not None:
        session.events.append(dict(kind=kind, start_seconds=started-session._started,
            seconds=time.perf_counter() - started, thread=threading.current_thread().name, **attributes))
        if validate:
          session.checkpoint()


@contextmanager
def profile_phase(kind, name):
  """Opt-in Python attribution outside executable capture's escape guard.

  Profiled samples are diagnostic and must not be used as unprofiled timing.
  Real capture retains its existing rejection of active C profilers.
  """
  session = current_build_session()
  configured = session.profile_directory if session else None
  if not configured:
    yield
    return
  import cProfile
  import pstats
  import re

  directory = Path(configured).expanduser()
  directory.mkdir(parents=True, exist_ok=True)
  label = re.sub(r"[^A-Za-z0-9_.-]", "_", str(name))[:100]
  target = directory / f"{kind}-{label}-{os.getpid()}-{time.perf_counter_ns()}"
  profiler = cProfile.Profile()
  try:
    with profiler:
      yield
  finally:
    profiler.dump_stats(str(target) + '.prof')
    with Path(str(target) + '.txt').open('w') as stream:
      pstats.Stats(profiler, stream=stream).sort_stats('cumulative').print_stats(60)


@dataclass(frozen=True, slots=True)
class RuntimeFingerprint:
  identity: tuple
  installation: tuple | None


class BuildSession:
  """One bounded preparation session with byte-validated input snapshots.

  Source/toolchain inputs must remain unchanged during preparation. Repeated
  identity lookups reuse their immutable values; actual cold builds and the preparation seal
  re-read the actual bytes and directory inventories, including new headers.
  A mismatch rejects the session. This is not an mtime or process-global cache.
  Existing artifact providers retain their publication locks and validators.
  """

  @staticmethod
  def current():
    """Return the active preparation session, if any."""
    return current_build_session()

  @staticmethod
  def application_fingerprint(root, *, suffixes, excluded_roots=()):
    """Attest an application's relative source inventory and current bytes."""
    from ._identity import digest, file_identity

    root = Path(root).resolve()
    suffixes, excluded_roots = frozenset(suffixes), frozenset(excluded_roots)
    key = root, suffixes, excluded_roots

    def inventory():
      return tuple(path.relative_to(root) for path in sorted(root.rglob('*'))
                   if path.suffix in suffixes and path.relative_to(root).parts[0] not in excluded_roots
                   and path.is_file())

    paths = snapshot_value('application-inventory', key, inventory, leaf=True)

    def attest():
      entries = tuple((str(path), file_identity(root / path)[1]) for path in paths)
      if any(len(checksum) != 64 for _, checksum in entries):
        raise ValueError('application source changed or could not be read')
      return digest(entries)

    return snapshot_value('application-source', key, attest)

  @staticmethod
  def runtime_fingerprint(torch):
    """Describe the installation generation or the active execution ABI."""
    from ._compiler import Compiler
    from ._identity import compiler_identity, digest, file_identity, implementation_identity
    from ._installation import runtime_cache_identity, runtime_target
    from ._installed_torch import torch_runtime_identity

    def attest():
      if (installed := runtime_cache_identity()) is not None:
        return RuntimeFingerprint(installed, installed)
      # This fingerprint keys execution recipes. Torch extension builders
      # attest their own header search trees at lookup and publication.
      dependencies = ('vecops-build-runtime-v2', implementation_identity(), compiler_identity(Compiler().snapshot()),
                      digest(torch_runtime_identity(torch)), file_identity(torch._C.__file__))
      return RuntimeFingerprint(dependencies, None)

    return snapshot_value('runtime-fingerprint', (str(torch._C.__file__), runtime_target()), attest)

  @staticmethod
  def function_code_fingerprint(function):
    """Fingerprint Python code while its owner accounts for live model state."""
    from ._identity import _code_digest

    return _code_digest(function.__code__)

  def __init__(self, *, parallelism=None, report_path=None, reuse_sdk=True, concurrent=True,
               profile_directory=None, graph_directory=None):
    self.profile_directory = Path(profile_directory).expanduser().resolve() if profile_directory else None
    self.graph_directory = Path(graph_directory).expanduser().resolve() if graph_directory else None
    self.parallelism = build_parallelism(parallelism)
    self.report_path = Path(report_path).expanduser().resolve() if report_path else None
    self.reuse_sdk = reuse_sdk
    self.concurrent = concurrent and sys.platform.startswith("linux")
    self._snapshot_lock = threading.RLock()
    self._thread_state = threading.local()
    self._executor = None
    self._lowering_pool = None
    self._launch_cpus = None
    self._futures = []
    self._budget_root = None
    self.validation_events = []
    self.costs = {}
    self.events = []
    self.manifest_implementation = None
    self._values = {}
    self._kernel_bindings = {}
    self._leaves = {}
    self._generation = None
    self._dependencies = {}
    self._sealed = False
    self._late_observations = set()
    self._active_frontiers = 0
    self._validating = False
    self._validation_observations = {}
    self._validation_file_digests = {}
    self.artifact_proofs = {}
    self.artifact_verifications = []
    self.hits = self.misses = 0
    self.validation_seconds = 0.0
    self._publication_check_required = False
    self._native_validation_required = False

  @contextmanager
  def publication_scope(self):
    """Limit a native batch's checks to its transitive build input leaves."""
    local = self._thread_state
    previous = getattr(local, "dependencies", None)
    if previous is not None:
      yield
      return
    local.dependencies = set()
    try:
      yield
    finally:
      local.dependencies = previous

  def validate_publication(self):
    """Recheck once after a native subprocess, before provider publication."""
    if self._publication_check_required or self._native_validation_required:
      self._unseal()
      self._generation = None
      self.checkpoint(getattr(self._thread_state, "dependencies", None))
      self._publication_check_required = False
      self._native_validation_required = False

  def pin_execution_generation(self):
    """Fix a sealed worker's imported code and resident providers.

    This is an explicit process-lifetime immutable-source contract. A build
    still validates its complete dependency closure before publication. New
    inputs are checked at seal, even when first observed in a lookup.
    """
    with self._snapshot_lock:
      self.seal()
      self._generation = frozenset(self._leaves)

  def _unseal(self):
    with self._snapshot_lock:
      self._sealed = False

  @contextmanager
  def _preparation(self):
    with self._snapshot_lock:
      self._sealed = False
      self._active_frontiers += 1
    try:
      yield
    finally:
      with self._snapshot_lock:
        self._active_frontiers -= 1

  def seal(self):
    """Validate completed preparation before running the bound executables.

    The caller must have joined its preparation work. New preparation,
    publication or input leaves reopen the session. Read-only lookups into
    already sealed inputs can validate their own observations separately.
    """
    with self._snapshot_lock:
      if self._validating or self._active_frontiers or any(not future.done() for future in self._futures):
        raise RuntimeError("join all preparation work before sealing a BuildSession")
      if self._sealed and not self._late_observations:
        return
      for future in self._futures:
        future.result()
      pending = self._late_observations if self._sealed else None
      if self._generation is not None:
        pending = self._leaves.keys() - self._generation
      if pending is None or pending:
        self.checkpoint(pending)
      if self._generation is not None:
        self._generation = frozenset(self._leaves)
      self._late_observations.clear()
      self._sealed = True

  def _value(self, kind, key, compute, leaf, late_observation):
    token = (kind, key)
    local = self._thread_state
    parent = getattr(local, "dependencies", None)
    if token in self._values:
      self.hits += 1
      if parent is not None:
        parent.update(self._dependencies[token])
      return self._values[token]
    self.misses += 1
    dependencies = {token} if leaf else set()
    local.dependencies = dependencies
    try:
      value = compute()
    finally:
      local.dependencies = parent
    if parent is not None:
      parent.update(dependencies)
    self._values[token] = value
    self._dependencies[token] = dependencies
    if leaf:
      self._leaves[token] = compute
      if self._sealed and late_observation:
        self._late_observations.add(token)
      else:
        self._sealed = False
    return value

  @property
  def _publication_check_required(self):
    return getattr(self._thread_state, "publication", False)

  @_publication_check_required.setter
  def _publication_check_required(self, value):
    self._thread_state.publication = value

  @property
  def _native_validation_required(self):
    return getattr(self._thread_state, "native", False)

  @_native_validation_required.setter
  def _native_validation_required(self, value):
    self._thread_state.native = value

  def checkpoint(self, dependencies=None):
    with self._snapshot_lock:
      if self._validating:
        return
      started = time.perf_counter()
      rows = []
      self._validating = True
      try:
        leaves = self._leaves if dependencies is None else {
          token: self._leaves[token] for token in dependencies if token in self._leaves
        }
        for token, compute in tuple(leaves.items()):
          leaf_start = time.perf_counter()
          current = compute()
          rows.append({"kind": token[0], "key": str(token[1]), "seconds": time.perf_counter()-leaf_start})
          if current != self._values[token]:
            raise RuntimeError(f"build inputs changed during preparation: {token!r}; start a new BuildSession")
      except BaseException:
        self._sealed = False
        raise
      finally:
        self._validation_observations.clear()
        self._validation_file_digests.clear()
        self._validating = False
        seconds = time.perf_counter() - started
        self.validation_seconds += seconds
        self.validation_events.append({"start_seconds": started-self._started, "seconds": seconds,
            "thread": threading.current_thread().name, "leaves": rows})

  def hash_cpus(self):
    ranges = _configured_compiler_ranges()
    if ranges:
      return {cpu for first, last in ranges for cpu in range(first, last + 1)}
    return os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else None

  def launcher_command(self):
    return compiler_launcher_command()

  def compiler_environment(self, environment=None):
    result = compiler_launcher_environment(environment) if self.concurrent else {}
    return result

  def submit(self, kind, function, *args, **kwargs):
    context = copy_context()
    from ._precompile import _collector
    context.run(_collector.set, None)
    def run():
      with build_frontier(kind, validate=False):
        return function(*args, **kwargs)
    with self._snapshot_lock:
      self._sealed = False
      if self._executor is None:
        self._executor = ThreadPoolExecutor(max_workers=3, thread_name_prefix="vecops-build")
      future = self._executor.submit(context.run, run)
      self._futures.append(future)
      return future

  def prepare_graph_executor(self):
    """Submit the native graph executor build to the active frontier."""
    from .graph._replay import _load_executor

    return self.submit('graph-executor', _load_executor)

  def record_timing(self, kind, started):
    """Record duration and session-relative start for an application phase."""
    self.events.append({'kind': kind, 'start_seconds': started - self._started,
                        'seconds': time.perf_counter() - started})

  def run_tasks(self, tasks):
    if not self.concurrent:
      with self._preparation():
        return [function() for _, function in tasks]
    futures = [self.submit(kind, function) for kind, function in tasks]
    # Join every ready frontier even when one fails. No background compiler
    # may outlive a failed session or publish after its snapshot is discarded.
    error = None
    results = []
    for future in futures:
      try:
        results.append(future.result())
      except BaseException as caught:  # noqa: BLE001 - drain sibling futures before propagating interruption
        error = error or caught
    if error is not None:
      raise error
    return results

  def lowering_pool(self):
    from .language._compiler._lowering_pool import LoweringPool

    with self._snapshot_lock:
      self._sealed = False
      if self._lowering_pool is None:
        cpus = self.hash_cpus()
        count = min(self.parallelism, 8, len(cpus) if cpus else self.parallelism)
        budget = (self._budget_root, self.parallelism) if self._budget_root is not None else None
        self._lowering_pool = LoweringPool(count, sorted(cpus) if cpus else None, budget,
                                           grant=self._launch_cpus)
      return self._lowering_pool

  def __enter__(self):
    if current_build_session() is not None:
      raise RuntimeError("BuildSession contexts cannot be nested")
    if not _process_session_guard.acquire(blocking=False):
      raise RuntimeError("only one independent BuildSession may be active per process")
    try:
      self._launch_cpus = frozenset(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
      self._started = time.perf_counter()
      self._generation = None
      self._sealed = False
      self._late_observations.clear()
      if self.concurrent:
        self._budget_root = Path(tempfile.mkdtemp(prefix="session-", dir=_process_route().parent))
        _publish_budget(self._budget_root, self.parallelism)
    except BaseException:
      _process_session_guard.release()
      raise
    self._token = _current.set(self)
    self._kernel_binding_scope = _new_kernel_binding_scope()
    return self

  def __exit__(self, error_type, error, traceback):
    completed = False
    try:
      if self._executor is not None:
        self._executor.shutdown(wait=True, cancel_futures=error_type is not None)
      if error_type is None:
        self.seal()
        completed = True
        from ._build_cost import save_observed_costs
        save_observed_costs(self.costs)
    finally:
      if self._lowering_pool is not None:
        self._lowering_pool.close()
      self._kernel_bindings.clear()
      self._futures.clear()
      _current.reset(self._token)
      try:
        if self.report_path:
          self.report_path.parent.mkdir(parents=True, exist_ok=True)
          self.report_path.write_text(
            json.dumps(
              {
                "parallelism": self.parallelism,
                "seconds": time.perf_counter() - self._started,
                "snapshot_hits": self.hits,
                "snapshot_misses": self.misses,
                "validation_seconds": self.validation_seconds,
                "validation_events": self.validation_events,
                "artifact_verifications": self.artifact_verifications,
                "concurrent": self.concurrent,
                "observed_source_costs": self.costs,
                "lowering_slots": [json.loads(path.read_text()) for path in
                    sorted(self._budget_root.glob("lower-*.json"))] if self._budget_root else [],
                "compiler_commands": [json.loads(path.read_text()) for path in
                    sorted(self._budget_root.glob("command-*.json"))] if self._budget_root else [],
                "frontiers": self.events,
                "completed": completed,
              },
              indent=2,
            )
            + "\n"
          )
      finally:
        try:
          if self._budget_root is not None:
            _publish_budget()
        finally:
          _process_session_guard.release()
          if self._budget_root is not None:
            shutil.rmtree(self._budget_root)
          self._values.clear()
          self._leaves.clear()
