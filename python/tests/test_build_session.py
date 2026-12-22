# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Build budgets survive execution pinning; snapshots reject byte changes."""

import mmap
import os
import shutil
import subprocess
from types import SimpleNamespace

import pytest
from vecops import BuildSession
from vecops._build_session import build_frontier, build_parallelism
from vecops._identity import file_identity, include_roots, tree_identity


def test_torch_execution_recipes_attest_libraries_without_scanning_headers(tmp_path, monkeypatch):
  import torch
  from torch.utils import cpp_extension
  from vecops import _identity, _installation

  monkeypatch.setattr(_installation, 'runtime_cache_identity', lambda: None)
  monkeypatch.setattr(_identity, 'implementation_identity', lambda: 'vecops')
  monkeypatch.setattr(_identity, 'compiler_identity', lambda _: 'compiler')
  monkeypatch.setattr(cpp_extension, 'include_paths', lambda _: pytest.fail('runtime resolved Torch headers'))
  monkeypatch.setattr(cpp_extension, 'library_paths', lambda _: [str(tmp_path)])
  library = tmp_path / 'libtorch_cpu.so'
  library.write_bytes(b'AAAA')

  with BuildSession(concurrent=False) as session:
    before = session.runtime_fingerprint(torch)
  with pytest.raises(RuntimeError, match='build inputs changed'), BuildSession(concurrent=False) as session:
    assert session.runtime_fingerprint(torch) == before
    library.write_bytes(b'BBBB')
    session.seal()
  with BuildSession(concurrent=False) as session:
    assert session.runtime_fingerprint(torch) != before


@pytest.mark.parametrize('change', ['mmap', 'shadow'])
def test_torch_extension_identity_still_checks_header_bytes_and_inventory(tmp_path, monkeypatch, change):
  import torch
  from torch.utils import cpp_extension
  from vecops._installed_torch import torch_installation

  headers = tmp_path / 'include'
  headers.mkdir()
  library_root = tmp_path / 'lib'
  library_root.mkdir()
  header = headers / 'tensor.h'
  header.write_bytes(b'AAAA')
  monkeypatch.setattr(cpp_extension, 'include_paths', lambda _: [str(headers)])
  monkeypatch.setattr(cpp_extension, 'library_paths', lambda _: [str(library_root)])

  before = torch_installation(torch)[-1]
  with pytest.raises(RuntimeError, match='build inputs changed'), BuildSession(concurrent=False) as session:
    assert torch_installation(torch)[-1] == before
    if change == 'mmap':
      with header.open('r+b') as stream, mmap.mmap(stream.fileno(), 0) as mapping:
        info = header.stat()
        mapping[:] = b'BBBB'
        os.utime(header, ns=(info.st_atime_ns, info.st_mtime_ns))
        session.seal()
    else:
      (headers / 'optional.h').write_bytes(b'#define USE_OPTIONAL')
      session.seal()
  assert torch_installation(torch)[-1] != before


def test_resident_preprocessing_follows_actual_include_selection(tmp_path):
  from vecops._torch_pool import _preprocess

  compiler = shutil.which('g++')
  if compiler is None:
    pytest.skip('g++ is required')
  early, late = tmp_path / 'early', tmp_path / 'late'
  early.mkdir()
  late.mkdir()
  source = tmp_path / 'source.cpp'
  source.write_text('#include <tensor.h>\n#if __has_include(<optional.h>)\n'
                    '#include <optional.h>\n#else\n#define EXTRA 0\n#endif\n'
                    'extern "C" int selected() { return VALUE + EXTRA; }\n')
  header = late / 'tensor.h'
  header.write_text('#define VALUE 11\n')
  env = dict(os.environ)
  args = [compiler, '-std=c++20', '-shared', '-fPIC', '-I'+str(early), '-I'+str(late)]
  original = _preprocess(args, source, env)
  (late / 'unreferenced.h').write_text('#error unused\n')
  assert _preprocess(args, source, env) == original
  with header.open('r+b') as stream, mmap.mmap(stream.fileno(), 0) as mapping:
    info = header.stat()
    mapping[:] = b'#define VALUE 21\n'
    os.utime(header, ns=(info.st_atime_ns, info.st_mtime_ns))
    changed = _preprocess(args, source, env)
  assert changed != original
  (early / 'tensor.h').write_text('#define VALUE 30\n')
  shadowed = _preprocess(args, source, env)
  assert shadowed != changed
  (early / 'optional.h').write_text('#define EXTRA 12\n')
  preprocessed, library = tmp_path / 'source.ii', tmp_path / 'source.so'
  proof = _preprocess(args, source, env, output=preprocessed)
  assert proof != shadowed and proof == _preprocess(args, source, env)
  subprocess.run([*args, str(preprocessed), '-o', str(library)], env=env, check=True)
  import ctypes

  assert ctypes.CDLL(str(library)).selected() == 42


@pytest.mark.parametrize('edited', [False, True])
def test_resident_preprocessing_revalidates_under_execution_affinity(tmp_path, monkeypatch, edited):
  from vecops._build_session import snapshot_value
  from vecops._torch_pool import _preprocess

  if not hasattr(os, 'sched_getaffinity') or len(cpus := sorted(os.sched_getaffinity(0))) < 2:
    pytest.skip('two CPUs in the Linux launch grant are required')
  compiler = shutil.which('g++')
  if compiler is None:
    pytest.skip('g++ is required')
  monkeypatch.setenv('VECOPS_BUILD_CPU_LIST', ','.join(map(str, cpus[:2])))
  source = tmp_path / 'source.cpp'
  source.write_text('int resident() { return 42; }\n')
  environment = dict(os.environ)
  with BuildSession() as session:
    try:
      snapshot_value('torch-resident-source', str(source), lambda: _preprocess([compiler], source, environment),
                     leaf=True)
      session.seal()
      # Another ordinary observation reopens the session, as can happen
      # before the worker's final publication check after inference.
      file_identity(tmp_path / 'another-input')
      if edited:
        source.write_text('int resident() { return 43; }\n')
      os.sched_setaffinity(0, {cpus[0]})
      if edited:
        with pytest.raises(RuntimeError, match='build inputs changed'):
          session.seal()
        source.write_text('int resident() { return 42; }\n')
      session.seal()
      assert os.sched_getaffinity(0) == {cpus[0]}
    finally:
      os.sched_setaffinity(0, cpus)


def test_build_cpu_list_survives_main_thread_pinning(monkeypatch):
  monkeypatch.setenv("VECOPS_BUILD_CPU_LIST", "0-55")
  monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0})
  assert build_parallelism() == 8
  with BuildSession(parallelism=16, reuse_sdk=False):
    assert build_parallelism() == 16
    assert build_parallelism(4) == 4
    with pytest.raises(ValueError, match="budget"):
      build_parallelism(32)


@pytest.mark.parametrize(("precompile", "expected"), [(None, 36), ("8-11,10-11", 4)])
def test_requested_build_budget_is_capped_by_configuration(monkeypatch, precompile, expected):
  monkeypatch.setenv("VECOPS_BUILD_CPU_LIST", "0-35")
  if precompile is not None:
    monkeypatch.setenv("VECOPS_BUILD_CPU_LIST", precompile)
  monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0})
  assert build_parallelism() == min(8, expected)
  assert build_parallelism(2) == 2
  assert build_parallelism(128) == expected
  with BuildSession(parallelism=128, reuse_sdk=False, concurrent=False) as session:
    assert session.parallelism == build_parallelism() == build_parallelism(128) == expected
    assert len(session.hash_cpus()) == expected


def test_explicit_build_budget_without_cpu_pool_keeps_requested_ceiling(monkeypatch):
  monkeypatch.delenv("VECOPS_BUILD_CPU_LIST", raising=False)
  monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0})
  assert build_parallelism() == 1
  assert build_parallelism(128) == 128


@pytest.mark.parametrize("change", ["mmap", "shadow", "replace"])
def test_session_revalidates_bytes_and_inventory_before_build(tmp_path, change):
  source = tmp_path / "a.h"
  source.write_bytes(b"AAAA")
  entered = []
  with pytest.raises(RuntimeError, match="build inputs changed"), BuildSession(reuse_sdk=False):
    original = file_identity(source), tree_identity(tmp_path)
    assert original == (file_identity(source), tree_identity(tmp_path))
    metadata = source.stat()
    if change == "mmap":
      with source.open("r+b") as stream, mmap.mmap(stream.fileno(), 0) as mapping:
        mapping[:] = b"BBBB"
        mapping.flush()
    elif change == "replace":
      source.unlink()
      source.write_bytes(b"BBBB")
      os.utime(source, ns=(metadata.st_atime_ns, metadata.st_mtime_ns))
    else:
      (tmp_path / "shadow.h").write_bytes(b"NEW")
    with build_frontier("must-not-start"):
      entered.append(True)
  assert not entered


def test_compiler_include_roots_share_policy_and_recheck_symlink_targets(tmp_path):
  first = tmp_path / "first"
  second = tmp_path / "second"
  first.mkdir()
  second.mkdir()
  link = tmp_path / "include"
  link.symlink_to(first, target_is_directory=True)
  environment = dict(CXXFLAGS="", CPATH="include", CPLUS_INCLUDE_PATH="", C_INCLUDE_PATH="")
  compiler = SimpleNamespace(definition_cwd=tmp_path, include_dirs=(), cflags=("-I", "include"),
                             environment=environment)
  equivalent = SimpleNamespace(**vars(compiler))
  with pytest.raises(RuntimeError, match="include-roots"), BuildSession(reuse_sdk=False) as session:
    roots = include_roots(compiler)
    assert roots == (first,)
    assert include_roots(equivalent) is roots
    link.unlink()
    link.symlink_to(second, target_is_directory=True)
    session.checkpoint()
  assert include_roots(compiler) == (second,)


def test_pointwise_artifact_contract_reuses_extents_and_outer_strides():
  from vecops.graph._pointwise import kernel

  with BuildSession(reuse_sdk=False):

    def copy(shape, strides):
      return kernel(0, shape, strides, "float32", shape, strides, "float32", shape, strides, "float32", 1, ())

    assert copy((4, 8), (8, 1)) is copy((17, 32), (32, 1))
    assert copy((1, 8), (8, 1)) is copy((17, 32), (32, 1))
    assert copy((4, 8), (16, 1)) is copy((17, 32), (64, 1))
    assert copy((4, 8), (8, 1)) is not copy((4, 8), (16, 1))


def test_publication_revalidates_snapshot_before_provider_can_publish(tmp_path):
  source = tmp_path / "kernel.cpp"
  source.write_text("old")
  with pytest.raises(RuntimeError, match="build inputs changed"), BuildSession(reuse_sdk=False) as session:
    file_identity(source)
    source.write_text("new")
    session._publication_check_required = True
    session.validate_publication()


def test_seal_does_not_repeat_validation_at_exit(tmp_path):
  source = tmp_path / "kernel.cpp"
  source.write_text("original")
  with BuildSession(reuse_sdk=False, concurrent=False) as session:
    identity = file_identity(source)
    session.seal()
    assert file_identity(source) == identity
    session.seal()
  assert len(session.validation_events) == 1


@pytest.mark.parametrize("reopen", ["new-input", "frontier", "native-publication", "template-save"])
def test_preparation_after_seal_revalidates_existing_inputs(tmp_path, reopen):
  source = tmp_path / "kernel.cpp"
  source.write_text("original")
  with pytest.raises(RuntimeError, match="build inputs changed"), BuildSession(reuse_sdk=False) as session:
    file_identity(source)
    session.seal()
    if reopen == "new-input":
      file_identity(tmp_path / "added.h")
    elif reopen == "frontier":
      with build_frontier("next-batch", validate=False):
        pass
    elif reopen == "native-publication":
      session._native_validation_required = True
      session.validate_publication()
    else:
      from vecops.graph.template_cache import TemplateStore

      TemplateStore(tmp_path / "graphs").save("a" * 64, {})
    source.write_text("changed")


def test_seal_requires_completed_frontiers():
  from threading import Event

  release = Event()
  with BuildSession(reuse_sdk=False, concurrent=False) as session:
    future = session.submit("pending", release.wait, 10)
    try:
      with pytest.raises(RuntimeError, match="join all preparation work"):
        session.seal()
    finally:
      release.set()
    assert future.result()
    session.seal()
  assert len(session.validation_events) == 1


def test_lowering_pool_notifies_every_worker_before_joining(monkeypatch):
  from subprocess import TimeoutExpired
  from vecops.language._compiler import _lowering_pool

  inputs = []
  now = 0

  def monotonic():
    return now

  class Worker:
    def __init__(self, index):
      self.index = index
      self.killed = False
      self.waited = False
      self.stdin = SimpleNamespace(close=lambda: inputs.append(index))
      self.stdout = SimpleNamespace(close=lambda: None)

    def wait(self, timeout=None):
      nonlocal now
      assert inputs == [0, 1]
      if not self.killed:
        now += timeout
        raise TimeoutExpired("worker", timeout)
      self.waited = True

    def kill(self):
      self.killed = True

  monkeypatch.setattr(_lowering_pool.time, "monotonic", monotonic)
  pool = _lowering_pool.LoweringPool(2)
  workers = [Worker(0), Worker(1)]
  pool._processes.extend(workers)
  pool.close()
  assert all(worker.waited for worker in workers)
  assert now == 5


def test_cached_factory_rechecks_source_at_session_boundary(tmp_path):
  import vecops.language as T

  source = tmp_path / "entry.cpp"
  source.write_text("void __kernel__(auto x, auto y) { y(0) = x(0); }\n")

  @T.jit(out_idx=[1])
  def factory():
    @T.template(source=str(source))
    def entry(x: T.Tensor((1,), (1,), T.float32), y: T.Tensor((1,), (1,), T.float32)):
      pass
    return entry

  with pytest.raises(RuntimeError, match="build inputs changed"), BuildSession(reuse_sdk=False) as session:
    factory()
    factory()
    source.write_text("void __kernel__(auto x, auto y) { y(0) = -x(0); }\n")
    session.checkpoint()


@pytest.mark.parametrize("concurrent", [False, True])
def test_native_batch_rejects_mid_build_edit_before_publication(tmp_path, monkeypatch, concurrent):
  import vecops
  import vecops.language as T

  source = tmp_path / "kernel.cpp"
  source.write_text('#include "vecops/Kernel.h"\nvoid __kernel__(auto x, auto y) { y(0) = x(0); }\n')
  compiler = vecops.Compiler(
    target="Scalar",
    cc="/usr/bin/gcc",
    cxx="/usr/bin/g++",
    cache_dir=tmp_path / "artifacts",
    build_dir=tmp_path / "builds",
    jobs=2,
  )
  original = vecops.Compiler._observe_build
  mutated = []

  def observe(self, event):
    original(self, event)
    if event.state == "finished" and event.phase.startswith("kernels: build"):
      source.write_text(source.read_text() + "// concurrent edit\n")
      mutated.append(True)

  monkeypatch.setattr(vecops.Compiler, "_observe_build", observe)
  with pytest.raises(RuntimeError, match="build inputs changed"), BuildSession(parallelism=2, reuse_sdk=False):

    @T.jit(out_idx=[1], compiler=compiler)
    def factory():
      @T.template(source=str(source))
      def entry(x: T.Tensor((1,), (1,), T.float32), y: T.Tensor((1,), (1,), T.float32)):
        pass

      return entry

    kernel = factory()
    with vecops.collect_compile_requests() as requests:
      kernel(vecops.TensorMeta((1,), dtype="float32"), vecops.TensorMeta((1,), dtype="float32"))
    if concurrent:
      from vecops._build_session import current_build_session
      current_build_session().run_tasks([
          ('native-test', lambda: vecops.compile_batch(requests.requests, execution_parallelism=1)),
          ('independent-ready', lambda: None),
      ])
    else:
      vecops.compile_batch(requests.requests, execution_parallelism=1)
  assert mutated
  assert not list(compiler.cache_dir.rglob("*.so"))


@pytest.mark.parametrize("using_explicit_pool", [False, True])
def test_ready_frontiers_share_cross_process_budget(tmp_path, monkeypatch, using_explicit_pool):
  import json
  import subprocess
  import sys
  from concurrent.futures import ThreadPoolExecutor

  monkeypatch.delenv('VECOPS_BUILD_CPU_LIST', raising=False)
  cpus = None
  if using_explicit_pool:
    cpus = sorted(os.sched_getaffinity(0))[:2] if hasattr(os, 'sched_getaffinity') else []
    if len(cpus) < 2:
      pytest.skip('two CPUs in the test process grant are required')
    monkeypatch.setenv('VECOPS_BUILD_CPU_LIST', ','.join(map(str, cpus)))

  with BuildSession(parallelism=128 if cpus else 2, report_path=tmp_path / 'session.json') as session:
    assert session.parallelism == 2
    environment = {**os.environ, **session.compiler_environment()}

    def run_command():
      subprocess.run(session.launcher_command() + [sys.executable, '-S', '-c',
          'import time; time.sleep(0.1)'], env=environment, check=True)

    with ThreadPoolExecutor(max_workers=7) as pool:
      list(pool.map(lambda _: run_command(), range(7)))
  report = json.loads((tmp_path / 'session.json').read_text())
  commands = report['compiler_commands']
  events = sorted([(c['started_ns'], 1) for c in commands] +
                  [(c['ended_ns'], -1) for c in commands])
  active = peak = 0
  for _, delta in events:
    active += delta
    peak = max(peak, active)
  assert peak == 2
  assert len(commands) == 7
  if cpus is not None:
    assert set(command['assigned_cpu'] for command in commands) == set(cpus)
    for cpu in cpus:
      intervals = sorted((c['started_ns'], c['ended_ns']) for c in commands if c['assigned_cpu'] == cpu)
      assert all(left[1] <= right[0] for left, right in zip(intervals, intervals[1:]))


def _standalone_launcher(tmp_path, *, jobs=2, active=True):
  import json
  import sys
  from pathlib import Path

  root = tmp_path / 'slots'
  root.mkdir()
  route = tmp_path / 'route.json'
  route.write_text(json.dumps({'root': str(root) if active else None, 'jobs': jobs}))
  return [sys.executable, str(Path(__file__).parents[1] / 'vecops/_build_launcher.py'), str(route)], root


@pytest.mark.skipif(not hasattr(os, 'sched_getaffinity'), reason='Linux CPU affinity required')
def test_launcher_slots_bind_real_concurrent_children_to_different_cpus(tmp_path):
  import json
  import subprocess
  import sys
  import time

  allowed = sorted(os.sched_getaffinity(0))
  if len(allowed) < 2:
    pytest.skip('two CPUs in the test process grant are required')
  command, root = _standalone_launcher(tmp_path)
  # Each child holds its slot until both children have reported their real OS
  # mask. This proves simultaneous, distinct slot assignment, without a build.
  script = ('import json,os,pathlib,sys,time; '
      'pathlib.Path(sys.argv[1]).write_text(json.dumps(sorted(os.sched_getaffinity(0)))); '
      'deadline=time.monotonic()+10\n'
      'while not pathlib.Path(sys.argv[2]).exists():\n'
      ' if time.monotonic()>deadline: raise TimeoutError("test rendezvous")\n'
      ' time.sleep(0.01)\n')
  environment = dict(os.environ, VECOPS_BUILD_CPU_LIST=','.join(map(str, allowed[:2])))
  release = tmp_path / 'release'
  outputs = [tmp_path / f'child-{index}.json' for index in range(2)]
  children = []
  try:
    for output in outputs:
      children.append(subprocess.Popen(command + [sys.executable, '-S', '-c', script,
          str(output), str(release)], env=environment, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True))
    deadline = time.monotonic() + 10
    while not all(output.exists() for output in outputs):
      assert all(child.poll() is None for child in children), 'launcher exited before rendezvous'
      assert time.monotonic() < deadline, 'launchers did not acquire two distinct slots'
      time.sleep(0.01)
    assert {tuple(json.loads(output.read_text())) for output in outputs} == {(cpu,) for cpu in allowed[:2]}
  finally:
    release.touch()
    for child in children:
      try:
        stdout, stderr = child.communicate(timeout=12)
      except subprocess.TimeoutExpired:
        child.kill()
        child.communicate()
        raise
      assert child.returncode == 0, (stdout, stderr)
  traces = [json.loads(path.read_text()) for path in root.glob('command-*.json')]
  assert len(traces) == 2
  assert {trace['slot'] for trace in traces} == {0, 1}
  for trace in traces:
    assert trace['allowed_cpus'] == trace['cpus'] == allowed
    assert trace['requested_cpus'] == allowed[:2]
    assert trace['assigned_cpu'] == allowed[trace['slot']]
    assert trace['bound_cpus'] == trace['child_cpus_after_spawn'] == [trace['assigned_cpu']]
    assert trace['child_affinity_verified'] is True


@pytest.mark.skipif(not hasattr(os, 'sched_getaffinity'), reason='Linux CPU affinity required')
@pytest.mark.parametrize('active', [False, True])
def test_launcher_without_cpu_list_keeps_real_child_grant(tmp_path, active):
  import json
  import subprocess
  import sys

  allowed = sorted(os.sched_getaffinity(0))
  command, root = _standalone_launcher(tmp_path, active=active)
  environment = dict(os.environ)
  environment.pop('VECOPS_BUILD_CPU_LIST', None)
  result = subprocess.run(command + [sys.executable, '-S', '-c',
      'import json,os; print(json.dumps(sorted(os.sched_getaffinity(0))))'],
      env=environment, check=True, capture_output=True, text=True, timeout=10)
  assert json.loads(result.stdout) == allowed
  traces = [json.loads(path.read_text()) for path in root.glob('command-*.json')]
  if active:
    assert len(traces) == 1
    assert traces[0]['allowed_cpus'] == traces[0]['bound_cpus'] == allowed
    assert traces[0]['assigned_cpu'] is None
    assert traces[0]['requested_cpus'] is None
  else:
    assert not traces


@pytest.mark.skipif(not hasattr(os, 'sched_getaffinity'), reason='Linux CPU affinity required')
@pytest.mark.parametrize('cpu_list', ['', '-1', '1-', '1-2-3', '2-1', '1,,2', 'not-a-cpu', '0-9999999999999'])
def test_launcher_rejects_invalid_cpu_list_before_starting_child(tmp_path, cpu_list):
  import subprocess
  import sys

  command, root = _standalone_launcher(tmp_path)
  marker = tmp_path / 'must-not-run'
  result = subprocess.run(command + [sys.executable, '-S', '-c',
      'import pathlib,sys; pathlib.Path(sys.argv[1]).touch()', str(marker)],
      env=dict(os.environ, VECOPS_BUILD_CPU_LIST=cpu_list), capture_output=True, text=True, timeout=10)
  assert result.returncode != 0
  assert 'VECOPS_BUILD_CPU_LIST' in result.stderr
  assert not marker.exists()
  assert not list(root.glob('command-*.json'))


@pytest.mark.skipif(not hasattr(os, 'sched_getaffinity'), reason='Linux CPU affinity required')
def test_launcher_rejects_cpu_outside_its_actual_grant(tmp_path):
  import subprocess
  import sys

  allowed = sorted(os.sched_getaffinity(0))
  if len(allowed) < 2:
    pytest.skip('two CPUs in the test process grant are required')
  command, root = _standalone_launcher(tmp_path)
  marker = tmp_path / 'must-not-run'
  # The second CPU is legal for the parent but absent from the launcher's
  # narrower grant. An environment variable cannot authorize widening it.
  wrapper = ('import os,sys; os.sched_setaffinity(0,{int(sys.argv[1])}); '
      'os.execv(sys.argv[2],sys.argv[2:])')
  result = subprocess.run([sys.executable, '-S', '-c', wrapper, str(allowed[0])] + command +
      [sys.executable, '-S', '-c', 'import pathlib,sys; pathlib.Path(sys.argv[1]).touch()', str(marker)],
      env=dict(os.environ, VECOPS_BUILD_CPU_LIST=','.join(map(str, allowed[:2]))),
      capture_output=True, text=True, timeout=10)
  assert result.returncode != 0
  assert 'outside the launcher affinity grant' in result.stderr
  assert not marker.exists()
  assert not list(root.glob('command-*.json'))


@pytest.mark.skipif(not hasattr(os, 'sched_getaffinity'), reason='Linux CPU affinity required')
@pytest.mark.parametrize('active', [False, True])
def test_launcher_explicit_range_requires_active_budget_for_pinning(tmp_path, active):
  import json
  import subprocess
  import sys

  allowed = sorted(os.sched_getaffinity(0))
  command, root = _standalone_launcher(tmp_path, active=active)
  cpu = allowed[0]
  result = subprocess.run(command + [sys.executable, '-S', '-c',
      'import json,os; print(json.dumps(sorted(os.sched_getaffinity(0))))'],
      env=dict(os.environ, VECOPS_BUILD_CPU_LIST=f'{cpu}-{cpu}'),
      capture_output=True, text=True, check=True, timeout=10)
  assert json.loads(result.stdout) == ([cpu] if active else allowed)
  traces = [json.loads(path.read_text()) for path in root.glob('command-*.json')]
  if active:
    assert len(traces) == 1
    assert traces[0]['requested_cpus'] == traces[0]['bound_cpus'] == [cpu]
  else:
    assert not traces


def test_parallel_frontiers_keep_context_and_join_on_error(tmp_path):
  import threading
  from vecops._build_session import current_build_session

  rendezvous = threading.Barrier(2, timeout=5)
  done = []
  with pytest.raises(ValueError, match='failed frontier'):
    with BuildSession(parallelism=2, report_path=tmp_path / 'session.json') as session:
      def fail():
        assert current_build_session() is session
        rendezvous.wait()
        raise ValueError('failed frontier')
      def succeed():
        assert build_parallelism() == 2
        rendezvous.wait()
        done.append(True)
      session.run_tasks([('fails', fail), ('succeeds', succeed)])
  assert done == [True]


def test_snapshot_is_shared_once_across_frontiers(tmp_path):
  import threading
  from vecops._build_session import snapshot_value

  calls = []
  rendezvous = threading.Barrier(2, timeout=5)
  with BuildSession(parallelism=2, report_path=tmp_path / 'session.json') as session:
    def read():
      rendezvous.wait()
      return snapshot_value('test', 'shared', lambda: calls.append(True) or 7)
    assert session.run_tasks([('one', read), ('two', read)]) == [7, 7]
  assert calls == [True]


def test_request_order_uses_cost_hints_without_dropping_requests(tmp_path, monkeypatch):
  import json
  from types import SimpleNamespace
  from vecops._build_cost import order_requests

  profile = tmp_path / 'costs.json'
  profile.write_text(json.dumps({'small.cpp': 20, 'large.cpp': 3}))
  monkeypatch.setenv('VECOPS_BUILD_COST_PROFILE', str(profile))
  requests = [SimpleNamespace(source='large.cpp'), SimpleNamespace(source='small.cpp'),
              SimpleNamespace(source='small.cpp')]
  ordered = order_requests(requests)
  assert list(ordered) == [requests[1], requests[2], requests[0]]


def test_request_order_estimates_included_local_implementation(tmp_path, monkeypatch):
  from types import SimpleNamespace
  from vecops._build_cost import order_requests

  monkeypatch.setenv('VECOPS_BUILD_COST_PROFILE', str(tmp_path / 'absent.json'))
  wrapper = tmp_path / 'wrapper.cpp'
  implementation = tmp_path / 'impl.h'
  short = tmp_path / 'short.cpp'
  long = tmp_path / 'long.cpp'
  wrapper.write_text('#include "impl.h"\n#include "./impl.h"\n')
  implementation.write_text('#include "wrapper.cpp"\n' + ' ' * 400)
  short.write_text(' ' * 180)
  long.write_text(' ' * 650)
  requests = [SimpleNamespace(source=str(path)) for path in (short, wrapper, long)]
  assert list(order_requests(requests)) == [requests[2], requests[1], requests[0]]


def test_launcher_preserves_explicit_compiler_launcher(tmp_path):
  with BuildSession(parallelism=2, report_path=tmp_path / 'session.json') as session:
    environment = session.compiler_environment({'CMAKE_CXX_COMPILER_LAUNCHER': 'ccache;--verbose'})
    assert environment['CMAKE_CXX_COMPILER_LAUNCHER'].endswith(';ccache;--verbose')


def test_cached_launcher_route_follows_next_session(tmp_path):
  import json
  import subprocess
  import sys

  with BuildSession(parallelism=1, report_path=tmp_path / 'first.json') as first:
    cached_command = first.launcher_command()
  # A retained native compiler uses the same command in another session.
  with BuildSession(parallelism=2, report_path=tmp_path / 'second.json') as second:
    assert cached_command == second.launcher_command()
    subprocess.run(cached_command + [sys.executable, '-c', 'pass'], check=True)
  assert len(json.loads((tmp_path / 'second.json').read_text())['compiler_commands']) == 1
  # The same retained compiler is also usable outside any session.
  subprocess.run(cached_command + [sys.executable, '-c', 'pass'], check=True)


def test_report_failure_releases_process_session_guard(tmp_path):
  with pytest.raises(IsADirectoryError), BuildSession(report_path=tmp_path):
    pass
  with BuildSession(reuse_sdk=False):
    pass


def test_setup_failure_releases_process_session_guard(tmp_path):
  parent = tmp_path / 'file'
  parent.write_text('not a directory')
  with pytest.raises(FileExistsError), BuildSession(report_path=parent / 'report.json'):
    pass
  with BuildSession(reuse_sdk=False):
    pass


def test_cached_include_closure_rejects_new_local_shadow_without_parent_inventory(tmp_path):
  from vecops._identity import source_inputs

  source = tmp_path / 'source' / 'kernel.cpp'
  source.parent.mkdir()
  source.write_text('#include "local.h"\n')
  includes = tmp_path / 'includes'
  includes.mkdir()
  (includes / 'local.h').write_text('original header')
  with pytest.raises(RuntimeError, match='build inputs changed'), BuildSession(reuse_sdk=False) as session:
    original = source_inputs(source, (includes,))
    # Generated files in the source directory are not an include dependency.
    (source.parent / 'artifact.o').write_bytes(b'not an input')
    session.checkpoint()
    (source.parent / 'local.h').write_text('new earlier header')
    assert source_inputs(source, (includes,)) is original
    session.checkpoint()


def test_cached_include_resolution_rejects_retargeted_header_symlink(tmp_path):
  from vecops._identity import source_inputs

  source = tmp_path / 'kernel.cpp'
  source.write_text('#include "local.h"\n')
  first, second = tmp_path / 'first.h', tmp_path / 'second.h'
  first.write_text('same content')
  second.write_text('same content')
  link = tmp_path / 'local.h'
  link.symlink_to(first)
  with pytest.raises(RuntimeError, match='build inputs changed'), BuildSession(reuse_sdk=False) as session:
    source_inputs(source)
    link.unlink()
    link.symlink_to(second)
    session.checkpoint()


def test_include_searches_share_fresh_path_observations_per_checkpoint(tmp_path, monkeypatch):
  from vecops import _identity

  includes = tmp_path / 'includes'
  includes.mkdir()
  header = includes / 'shared.h'
  header.write_text('original header')
  sources = []
  for name in ('left', 'right'):
    directory = tmp_path / name
    directory.mkdir()
    source = directory / 'kernel.cpp'
    source.write_text('#include "shared.h"\n')
    sources.append(source)

  checked = []
  observe = _identity._include_candidate

  def record(path):
    checked.append(path)
    return observe(path)

  monkeypatch.setattr(_identity, '_include_candidate', record)
  with pytest.raises(RuntimeError, match='build inputs changed'), BuildSession(reuse_sdk=False) as session:
    for source in sources:
      _identity.source_inputs(source, (includes,))
    assert checked.count(header) == 1
    session.checkpoint()
    assert checked.count(header) == 2
    (sources[1].parent / header.name).write_text('new earlier header')
    session.checkpoint()


def test_cached_include_structure_rechecks_mmap_bytes_at_next_checkpoint(tmp_path):
  from vecops._identity import source_inputs

  source = tmp_path / 'kernel.cpp'
  source.write_bytes(b'// AAAA\n')
  with pytest.raises(RuntimeError, match='build inputs changed'), BuildSession(reuse_sdk=False) as session:
    source_inputs(source)
    session.checkpoint()
    with source.open('r+b') as stream, mmap.mmap(stream.fileno(), 0) as mapping:
      mapping[:] = b'// BBBB\n'
      mapping.flush()
    session.checkpoint()


def test_file_and_tree_share_reads_within_each_checkpoint(tmp_path, monkeypatch):
  from vecops import _watch

  source = tmp_path / 'kernel.cpp'
  source.write_bytes(b'// AAAA\n')
  observed = []
  read = _watch.content_hash

  def count(path, **kwargs):
    observed.append(path)
    return read(path, **kwargs)

  monkeypatch.setattr(_watch, 'content_hash', count)
  with pytest.raises(RuntimeError, match='build inputs changed'), BuildSession(reuse_sdk=False) as session:
    file_identity(source)
    tree_identity(tmp_path, {'.cpp'})
    observed.clear()
    session.checkpoint()
    assert observed == [source]
    with source.open('r+b') as stream, mmap.mmap(stream.fileno(), 0) as mapping:
      mapping[:] = b'// BBBB\n'
    session.checkpoint()


def test_parallel_library_hash_matches_serial_and_rechecks_mmap_bytes(tmp_path):
  from vecops._watch import tree_hash

  payload = b'a' * (17 << 20)
  (tmp_path / 'a.so').write_bytes(payload)
  (tmp_path / 'b.so').write_bytes(payload)
  cpus = os.sched_getaffinity(0) if hasattr(os, 'sched_getaffinity') else None
  first = tree_hash(tmp_path, parallelism=2, cpus=cpus)
  assert first == tree_hash(tmp_path)
  with (tmp_path / 'a.so').open('r+b') as stream, mmap.mmap(stream.fileno(), 0) as mapping:
    mapping[:4] = b'bbbb'
    mapping.flush()
  assert tree_hash(tmp_path, parallelism=2, cpus=cpus) != first
  assert tree_hash(tmp_path, parallelism=2, cpus=cpus) == tree_hash(tmp_path)


def test_process_route_is_private_even_with_same_pid(tmp_path, monkeypatch):
  import json
  from vecops import _build_session as build
  monkeypatch.setenv('XDG_CACHE_HOME', str(tmp_path))
  monkeypatch.setattr(build, '_process_route_path', None)
  first = build._process_route()
  first.write_text('{"root": "another-session"}')
  monkeypatch.setattr(build, '_process_route_path', None)
  second = build._process_route()
  assert first != second == build._process_route()
  assert second.parent.stat().st_mode & 0o777 == 0o700
  assert json.loads(first.read_text())['root'] == 'another-session'
  assert not list(tmp_path.iterdir())


def test_publication_does_not_require_waiting_for_writer_release(tmp_path):
  from concurrent.futures import ThreadPoolExecutor
  from threading import Event
  from vecops._cache_lock import file_lock

  lock = tmp_path / 'writer.lock'
  receipt = tmp_path / 'ok'
  missed = Event()
  def reader():
    def ready():
      if receipt.is_file():
        return True
      missed.set()
      return False
    with file_lock(lock, ready=ready, timeout=1) as write:
      return write
  with ThreadPoolExecutor(max_workers=1) as pool:
    with file_lock(lock):
      task = pool.submit(reader)
      assert missed.wait(timeout=2)
      receipt.touch()
      assert task.result(timeout=2) is False
  lock.unlink()
  assert reader() is False and not lock.exists()


def test_library_writer_rejects_corruption_and_interruption(tmp_path):
  from vecops._cache_lock import library_writer
  library = tmp_path / 'provider.so'
  with pytest.raises(OSError), library_writer(library) as temporary:
    temporary.write_bytes(b'partial')
    raise OSError('disk full')
  assert not library.exists()
  with library_writer(library) as temporary:
    temporary.write_bytes(b'valid')
  with library_writer(library) as temporary:
    assert temporary is None
  library.write_bytes(b'wrong')
  with library_writer(library) as temporary:
    temporary.write_bytes(b'repaired')
  assert library.read_bytes() == b'repaired'


@pytest.mark.parametrize('fail_slow', [False, True])
def test_ready_source_can_be_built_while_independent_lowering_is_pending(monkeypatch, fail_slow):
  from concurrent.futures import ThreadPoolExecutor
  from threading import Event, Lock
  from vecops.language._compiler.driver import _lower_missing

  published = Event()
  built = []
  def lower(name):
    if name == 'slow':
      assert published.wait(5), 'ready source blocked on the slow worker'
      if fail_slow:
        raise RuntimeError('failed lowering')
    return name, SimpleNamespace(lowering_cpu_seconds=0), 0

  def bind(op, *, output):
    assert output[0] == op.kernel_def.name
    built.append(output[0])
    published.set()

  def request(name):
    return SimpleNamespace(
        kernel_def=SimpleNamespace(name=name), _resolved=None, _lock=Lock(),
        lowering=SimpleNamespace(shareable=True, inputs=lambda: name, bind=bind))

  with ThreadPoolExecutor(max_workers=2) as pool, BuildSession(parallelism=2) as session:
    worker = SimpleNamespace(submit=lambda inputs, gate: pool.submit(lower, inputs))
    monkeypatch.setattr(session, 'lowering_pool', lambda: worker)
    ops = [request('slow'), request('ready')]
    if fail_slow:
      with pytest.raises(RuntimeError, match='failed lowering'):
        _lower_missing(ops, 2, lower)
      assert built == ['ready']
    else:
      _lower_missing(ops, 2, lower)
      assert built == ['ready', 'slow']


@pytest.mark.skipif(not hasattr(os, 'sched_getaffinity'), reason='Linux CPU affinity required')
def test_lowering_pool_keeps_owner_grant_when_submitter_is_pinned(monkeypatch):
  from vecops.language._compiler._lowering_pool import LoweringPool, _worker_environment

  allowed = os.sched_getaffinity(0)
  if len(allowed) < 2:
    pytest.skip("need two allowed CPUs")
  grant = sorted(allowed)[:2]
  for key in ("OMP_PLACES", "KMP_AFFINITY", "GOMP_CPU_AFFINITY"):
    monkeypatch.setenv(key, "parent")
  monkeypatch.setenv("OMP_PROC_BIND", "close")
  pool = LoweringPool(1, grant)
  try:
    os.sched_setaffinity(0, {grant[0]})
    mask = pool._executor.submit(os.sched_getaffinity, 0).result()
    assert mask == set(grant)
    assert os.sched_getaffinity(0) == {grant[0]}
    env = _worker_environment()
    assert env["OMP_PROC_BIND"] == "false"
    assert not {"OMP_PLACES", "KMP_AFFINITY", "GOMP_CPU_AFFINITY"} & env.keys()
    assert os.environ["OMP_PROC_BIND"] == "close"
  finally:
    os.sched_setaffinity(0, allowed)
    pool.close()


@pytest.mark.skipif(not hasattr(os, 'sched_getaffinity'), reason='Linux CPU affinity required')
def test_lowering_session_retains_grant_before_lazy_pool_creation(monkeypatch):
  allowed = os.sched_getaffinity(0)
  if len(allowed) < 2:
    pytest.skip("need two allowed CPUs")
  grant = sorted(allowed)[:2]
  monkeypatch.setenv("VECOPS_BUILD_CPU_LIST", ",".join(map(str, grant)))
  with BuildSession(parallelism=2) as session:
    try:
      os.sched_setaffinity(0, {grant[0]})
      pool = session.lowering_pool()
      assert pool._executor.submit(os.sched_getaffinity, 0).result() == set(grant)
      assert os.sched_getaffinity(0) == {grant[0]}
    finally:
      os.sched_setaffinity(0, allowed)


def test_execution_generation_checks_new_inputs_and_actual_publication():
  from vecops._build_session import BuildSession, snapshot_value
  values = [1, 2]
  calls = []
  def observe(index):
    calls.append(index)
    return values[index]
  with BuildSession(concurrent=False) as worker:
    snapshot_value('input', 0, lambda: observe(0), leaf=True)
    worker.pin_execution_generation()
    calls.clear()
    with worker._preparation():
      snapshot_value('input', 1, lambda: observe(1), leaf=True)
    worker.seal()
    assert calls == [1, 1]
    with worker.publication_scope():
      snapshot_value('input', 0, lambda: observe(0), leaf=True)
      worker._publication_check_required = True
      values[0] += 1
      with pytest.raises(RuntimeError, match='build inputs changed'):
        worker.validate_publication()
      values[0] -= 1
