# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Native cold-batch deduplication without weakening per-call validation."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
import textwrap
from pathlib import Path

import numpy as np
import pytest
import vecops

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "tests/runtime/NamedDynamicKernel.cpp"


def _definition(*, dynamic_workers=True):
  return vecops.KernelDef(
    "test::batch-artifact-dynamic",
    [
      vecops.TensorDef("input", ("B", "D"), ("D", 1), dtype=vecops.float32),
      vecops.TensorDef(
        "output",
        ("B", "D"),
        ("D", 1),
        dtype=vecops.float32,
        access=vecops.TensorAccess.output,
      ),
    ],
    symbols={"B": vecops.Dynamic(lower=0, upper=1024)},
    # This source never specializes on worker count. Match cold preparation
    # and ordinary invocation despite the latter attaching the process pool.
    runtime_parallelism=dynamic_workers,
  )._native()


def _compiler(directory, *, configuration_cache=None, installed_configuration_cache=None):
  # Use the installed SDK when available, including when a fresh extension is
  # loaded from a separate build directory for isolated regression testing.
  sdk_path = Path(os.environ.get("VECOPS_TEST_BATCH_SDK", Path(vecops._C.__file__).parent / "_sdk"))
  sdk = vecops._C.SdkSpec()
  if (sdk_path / "lib/cmake/Vecops/VecopsConfig.cmake").is_file():
    sdk.path = sdk_path
    sdk.layout = vecops._C.SdkLayout.package
  else:
    from vecops._compiler import _sdk

    sdk.path, sdk.layout = _sdk()
  tools = vecops._C.ToolchainSpec()
  tools.cmake_program = shutil.which("cmake")
  tools.c_compiler = shutil.which(os.environ.get("CC", "gcc"))
  tools.cxx_compiler = shutil.which(os.environ.get("CXX", "g++"))
  tools.parallel_jobs = 2
  tools.configuration_cache = configuration_cache or directory / "toolchains"
  if installed_configuration_cache is not None:
    tools.installed_configuration_cache = installed_configuration_cache
  tools.generator = "Ninja" if shutil.which("ninja") else "Unix Makefiles"
  config = vecops._C.KernelCompilerConfig()
  config.sdk = sdk
  config.toolchain = tools
  config.work_directory = directory / "build"
  config.target_arch = "Scalar"
  return vecops._C.Compiler(config)


def _operator(compiler, cache, namespace="batch", validate=None, mode=None, *, dynamic_workers=True):
  kwargs = {} if validate is None else {"validate_inputs": validate}
  return vecops._C.Operator(
    SOURCE,
    _definition(dynamic_workers=dynamic_workers),
    compiler=compiler,
    cache_mode=mode or vecops._C.ArtifactCacheMode.read_write,
    cache_directory=cache,
    namespace_key=namespace,
    recipe_id="batch-artifact-test",
    **kwargs,
  )


def _metadata_call(rows, columns=4, *, output_rows=None):
  return vecops._C.KernelCall(
    [
      vecops.TensorMeta((rows, columns), dtype=vecops.float32)._native(),
      vecops.TensorMeta(
        (rows if output_rows is None else output_rows, columns),
        dtype=vecops.float32,
        access=vecops.TensorAccess.output,
      )._native(),
    ]
  )


def _targets(directory):
  return tuple((directory / "build").glob("kernel-batch-*/tasks/*/input/vecops_adapter.cpp"))


def _assert_executes(operator, rows, columns=4):
  source = np.arange(rows * columns, dtype=np.float32).reshape(rows, columns)
  output = np.empty_like(source)
  operator(source, output)
  np.testing.assert_array_equal(output, source + 1)


def test_artifact_lookup_uses_the_prepared_team_under_a_smaller_local_budget(tmp_path):
  operator = _operator(_compiler(tmp_path), tmp_path / "cache", dynamic_workers=False)
  call = _metadata_call(2)
  vecops._C.prepare_batch([(operator, call)], execution_parallelism=2)
  with vecops.cpu_thread_limit(1), vecops.cached_artifact_execution():
    artifact = operator._resolve_artifact(call, 2)
    assert artifact.artifact_path
    with pytest.raises(ImportError, match="cache-only"):
      operator._resolve_artifact(call, 1)


def test_dynamic_observations_have_one_bound_artifact_identity():
  definition = _definition()
  first = vecops._C.bind_kernel_call(definition, _metadata_call(2))
  second = vecops._C.bind_kernel_call(definition, _metadata_call(19))
  other = vecops._C.bind_kernel_call(definition, _metadata_call(19, 8))
  assert first["specialization_key"] == second["specialization_key"]
  assert first["specialization_key"] != other["specialization_key"]


@pytest.mark.parametrize("lane", ("copy", "ordered-sum"))
def test_raw_lane_builds_once_in_shared_cache_across_interpreters(tmp_path, lane):
  worker = """
import sys
import time
from pathlib import Path

start = Path(sys.argv[1])
start.with_suffix('.' + sys.argv[2]).touch()
while not start.exists():
    time.sleep(0.01)
if sys.argv[3] == 'copy':
    from vecops._byte_transfer import prepare_byte_copy_lane
    address, (artifact, library) = prepare_byte_copy_lane()
else:
    from vecops._arm_vector_state import get_vector_state
    from vecops.graph._ordered_sum import prepare_ordered_sum_lane
    address, (artifact, library) = prepare_ordered_sum_lane(1, get_vector_state().env_token)
    assert library.vecops_graph_fold_float32_partials_lane_v1
assert address
print('ARTIFACT', artifact.artifact_path)
"""
  start = tmp_path / "start"
  cache = tmp_path / "cache"
  environment = dict(os.environ, VECOPS_CACHE_DIR=str(cache), OMP_NUM_THREADS="1")
  children = [subprocess.Popen([sys.executable, "-c", worker, str(start), str(rank), lane],
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                               env=environment) for rank in range(3)]
  try:
    deadline = time.monotonic() + 60
    while not all(start.with_suffix(f".{rank}").exists() for rank in range(len(children))):
      if time.monotonic() >= deadline or any(child.poll() is not None for child in children):
        pytest.fail(f"raw {lane} lane contenders did not reach their shared start")
      time.sleep(0.01)
    start.touch()
    output = []
    for child in children:
      stdout, _ = child.communicate(timeout=180)
      assert child.returncode == 0, stdout
      output.append(stdout)
  finally:
    for child in children:
      if child.poll() is None:
        child.kill()
      child.communicate()
  paths = [next(row.split(" ", 1)[1] for row in text.splitlines() if row.startswith("ARTIFACT "))
           for text in output]
  builds = [text.count("kernels: build 1 module(s)...") for text in output]
  assert len(set(paths)) == 1
  assert sum(builds) == 1, output
  assert Path(paths[0]).is_file()
  # A fresh interpreter must be able to consume the published artifact
  # without a compiler, irrespective of where the writer lease lives.
  check = "import vecops\nwith vecops.cached_artifact_execution():\n" + textwrap.indent(worker, "  ")
  result = subprocess.run([sys.executable, "-c", check, str(start), "reader", lane],
                          capture_output=True, text=True, timeout=90, env=environment)
  assert result.returncode == 0, result.stderr
  assert f"ARTIFACT {paths[0]}" in result.stdout


def test_native_batch_compiles_dynamic_aliases_only_once(tmp_path):
  operator = _operator(_compiler(tmp_path), tmp_path / "cache")
  calls = [_metadata_call(rows) for rows in (2, 19, 23)]
  requests = [
    vecops.CompileRequest(operator, call, (rows,), "test::batch-artifact-dynamic")
    for rows, call in zip((2, 19, 23), calls, strict=True)
  ]
  result = vecops.compile_batch(requests, parallelism=2, execution_parallelism=1)
  assert result.collected == result.prepared == 3
  assert len(_targets(tmp_path)) == 1
  for rows in (2, 19, 23):
    _assert_executes(operator, rows)
  assert vecops.compile_batch(requests, parallelism=2, execution_parallelism=1).prepared == 3
  assert len(_targets(tmp_path)) == 1  # Warm calls perform no new compilation.


def test_native_batch_checks_one_operator_once_per_boundary_and_fresh_batch(tmp_path):
  checks = 0

  def validate():
    nonlocal checks
    checks += 1
    return True

  compiler = _compiler(tmp_path)

  def requests_for(operator):
    return [
      vecops.CompileRequest(operator, _metadata_call(rows), (rows,), "test::batch-artifact-dynamic")
      for rows in range(1, 43)
    ]

  operator = _operator(compiler, tmp_path / "cache", validate=validate)
  requests = requests_for(operator)
  result = vecops.compile_batch(requests, parallelism=2, execution_parallelism=1)
  assert result.collected == result.prepared == 42
  assert len(_targets(tmp_path)) == 1
  assert checks == 2  # One fresh check before building and one before publication.
  for rows in range(1, 43):
    _assert_executes(operator, rows)
  assert vecops.compile_batch(requests, parallelism=2, execution_parallelism=1).prepared == 42
  assert checks == 2  # Warm preparation and invocation do not run cold validators.
  assert len(_targets(tmp_path)) == 1

  # A separate cache forces a genuinely new batch; no previous boundary's
  # validation result may survive, even with the same Python callback/compiler.
  independent = _operator(compiler, tmp_path / "fresh-cache", validate=validate)
  fresh = vecops.compile_batch(requests_for(independent), parallelism=2, execution_parallelism=1)
  assert fresh.collected == fresh.prepared == 42
  assert len(_targets(tmp_path)) == 2
  assert checks == 4
  for rows in range(1, 43):
    _assert_executes(independent, rows)
  assert checks == 4


def test_configured_rules_are_reused_by_new_batches(tmp_path):
  cache = tmp_path / "toolchains"
  first_dir, second_dir = tmp_path / "first", tmp_path / "second"
  first = _compiler(first_dir, configuration_cache=cache)
  second = _compiler(second_dir, configuration_cache=cache)

  first.prepare()
  ready, = cache.glob("*/ready")
  configured = ready.stat().st_mtime_ns
  for compiler, directory, columns in ((first, first_dir, 4), (second, second_dir, 8)):
    operator = _operator(compiler, directory / "artifacts")
    _assert_executes(operator, 2, columns)
    assert len(_targets(directory)) == 1
    assert next((directory / "build").glob("*/build/build.ninja")).is_file()
    assert ready.stat().st_mtime_ns == configured
  assert list(cache.glob("*/ready")) == [ready]


def test_equivalent_compilers_share_the_session_attestation(tmp_path, monkeypatch):
  monkeypatch.setenv("VECOPS_CACHE_DIR", str(tmp_path))
  first = vecops.Compiler(target="Scalar").snapshot()
  second = vecops.Compiler(target="Scalar").snapshot()
  with vecops.BuildSession():
    first.prepare()
    second.build_backend.prepare()
  assert len(list((tmp_path / "kernel-toolchains-v1").glob("*/ready"))) == 1


def test_configured_rules_normalize_duplicate_path_entries(tmp_path, monkeypatch):
  cache = tmp_path / "toolchains"
  writable = tmp_path / "jit"
  driver = shutil.which(os.environ.get("CXX", "g++"))
  common_headers = "clang" in subprocess.check_output([driver, "--version"], text=True).lower()
  path = os.environ["PATH"]
  first, second = (tmp_path / name for name in ("first", "second"))
  first.mkdir()
  second.mkdir()
  monkeypatch.setenv("PATH", os.pathsep.join((str(first), str(second), path)))
  _compiler(tmp_path / "prepare", configuration_cache=cache).prepare(common_headers=common_headers)
  (rules,) = cache.glob("*/ready")
  configured = rules.stat().st_mtime_ns

  monkeypatch.setenv("PATH", os.pathsep.join((str(first), str(first), str(second), path)))
  _compiler(
    tmp_path / "reuse", configuration_cache=writable, installed_configuration_cache=cache
  ).prepare(common_headers=common_headers)
  assert not list(writable.glob("*/ready"))
  assert not list(writable.rglob("prefix.pch"))
  assert list(cache.glob("*/ready")) == [rules]
  assert rules.stat().st_mtime_ns == configured

  monkeypatch.setenv("PATH", os.pathsep.join((str(second), str(first), path)))
  _compiler(
    tmp_path / "reconfigure", configuration_cache=writable, installed_configuration_cache=cache
  ).prepare()
  assert len(list(writable.glob("*/ready"))) == 1


def test_native_batch_keeps_distinct_constant_specializations(tmp_path):
  operator = _operator(_compiler(tmp_path), tmp_path / "cache")
  calls = [_metadata_call(2), _metadata_call(19, 8), _metadata_call(23)]
  vecops._C.prepare_batch([(operator, call) for call in calls], parallel_jobs=2)
  assert len(_targets(tmp_path)) == 2
  _assert_executes(operator, 2)
  _assert_executes(operator, 19, 8)
  _assert_executes(operator, 23)


def test_native_cache_probe_loads_hits_and_repairs_only_the_missing_library(tmp_path):
  compiler = _compiler(tmp_path)
  cache = tmp_path / 'cache'
  hot, missing = _metadata_call(2, 4), _metadata_call(2, 8)
  prepare = vecops._C.prepare_batch
  builder = _operator(compiler, cache)
  prepare([(builder, missing)], parallel_jobs=2)
  artifact, = cache.glob('*/*/kernel.*')
  manifest = artifact.with_name('vecops-cache-identity.txt')
  identity = manifest.read_bytes()
  prepare([(builder, hot)], parallel_jobs=2)
  artifact.unlink()

  reader = _operator(compiler, cache)
  reads = [(reader, hot), (reader, missing)]
  assert prepare(reads, cache_probe=True) == [1]
  assert len(_targets(tmp_path)) == 2 and not artifact.exists()
  _assert_executes(reader, 2)

  owner = _operator(compiler, cache)
  prepare([(owner, missing)], parallel_jobs=2)
  assert len(_targets(tmp_path)) == 3 and artifact.is_file()
  assert manifest.read_bytes() == identity
  assert prepare(reads, cache_probe=True) == []
  _assert_executes(reader, 2, 8)


@pytest.mark.parametrize("independent_roots", [False, True])
def test_native_batch_adopts_all_providers_and_validates_each_alias(tmp_path, independent_roots):
  compiler = _compiler(tmp_path)
  caches = [tmp_path / "cache", tmp_path / ("other-cache" if independent_roots else "cache")]
  counts = [0, 0]

  def validator(index):
    def validate():
      counts[index] += 1
      return True

    return validate

  operators = [_operator(compiler, caches[index], f"namespace-{index}", validator(index)) for index in range(2)]
  requests = [(operator, _metadata_call(rows)) for operator, rows in zip(operators, (2, 19), strict=True)]
  vecops._C.prepare_batch(requests, parallel_jobs=2)
  assert len(_targets(tmp_path)) == 1
  assert counts == [2, 2]  # Each alias is validated before build and publication.
  assert not tuple((tmp_path / "build").glob("kernel-batch-*/artifacts/*/*.so"))
  manifests = {path for cache in caches for path in cache.rglob("vecops-cache-identity.txt")}
  assert len(manifests) == 2
  for index, rows in enumerate((2, 19)):
    _assert_executes(operators[index], rows)
    # An independent cache-only provider must find the published alias too.
    cached = _operator(None, caches[index], f"namespace-{index}", mode=vecops._C.ArtifactCacheMode.cache_only)
    _assert_executes(cached, rows)
  vecops._C.prepare_batch(requests, parallel_jobs=2)
  assert counts == [2, 2]
  assert len(_targets(tmp_path)) == 1


def test_native_batch_keeps_work_output_when_an_alias_is_compile_only(tmp_path):
  compiler = _compiler(tmp_path)
  persisted = _operator(compiler, tmp_path / "cache")
  local = _operator(compiler, tmp_path / "compile-only-cache", mode=vecops._C.ArtifactCacheMode.compile_only)
  vecops._C.prepare_batch([(persisted, _metadata_call(2)), (local, _metadata_call(19))], parallel_jobs=2)
  assert len(_targets(tmp_path)) == 1
  assert len(tuple((tmp_path / "build").glob("kernel-batch-*/artifacts/*/*.so"))) == 1
  assert not (tmp_path / "compile-only-cache").exists()
  _assert_executes(persisted, 2)
  _assert_executes(local, 19)


def test_native_batch_rejects_unavailable_writer_before_compilation(tmp_path):
  compiler = _compiler(tmp_path)
  first = _operator(compiler, tmp_path / "cache")
  blocked = tmp_path / "unavailable-cache"
  blocked.write_text("not a directory")
  second = _operator(compiler, blocked)
  requests = [(first, _metadata_call(2)), (second, _metadata_call(19))]
  with pytest.raises(RuntimeError, match="cannot create cache namespace"):
    vecops._C.prepare_batch(requests, parallel_jobs=2)
  assert not _targets(tmp_path)
  assert blocked.read_text() == "not a directory"


def test_native_batch_preserves_work_output_after_a_later_publish_fails(tmp_path):
  compiler = _compiler(tmp_path)
  first = _operator(compiler, tmp_path / "cache")
  blocked = tmp_path / "unavailable-cache"

  def interrupt_publication():
    # Make the directory unavailable only once the compiler produced a
    # module. Failing earlier exercises writer acquisition instead.
    if any((tmp_path / "build").rglob("*.so")) and blocked.is_dir():
      blocked.rename(tmp_path / "moved-cache")
      blocked.write_text("not a directory")
    return True

  second = _operator(compiler, blocked, validate=interrupt_publication)
  requests = [(first, _metadata_call(2)), (second, _metadata_call(19))]
  with pytest.raises(RuntimeError, match="cannot create cache namespace"):
    vecops._C.prepare_batch(requests, parallel_jobs=2)
  assert len(_targets(tmp_path)) == 1
  assert len(tuple((tmp_path / "build").glob("kernel-batch-*/artifacts/*/*.so"))) == 1
  assert blocked.read_text() == "not a directory"
  cached = _operator(None, tmp_path / "cache", mode=vecops._C.ArtifactCacheMode.cache_only)
  _assert_executes(cached, 2)


@pytest.mark.parametrize("failure_phase", ["before", "after"])
def test_native_batch_rejects_changed_alias_and_never_publishes(tmp_path, failure_phase):
  compiler = _compiler(tmp_path)
  counts = [0, 0]

  def valid():
    counts[0] += 1
    return True

  def changed():
    counts[1] += 1
    return failure_phase == "after" and counts[1] == 1

  cache = tmp_path / "cache"
  operators = [_operator(compiler, cache, "first", valid), _operator(compiler, cache, "second", changed)]
  requests = [(operator, _metadata_call(rows)) for operator, rows in zip(operators, (2, 19), strict=True)]
  with pytest.raises(ValueError, match="kernel build inputs changed"):
    vecops._C.prepare_batch(requests, parallel_jobs=2)
  expected = 1 if failure_phase == "before" else 2
  assert counts == [expected, expected]
  assert len(_targets(tmp_path)) == (0 if failure_phase == "before" else 1)
  if failure_phase == "after":
    assert tuple((tmp_path / "build").glob("kernel-batch-*/artifacts/*/*"))
  assert not tuple(cache.rglob("vecops-cache-identity.txt"))


def test_native_batch_still_checks_every_dynamic_relation_before_cache_lookup(tmp_path):
  operator = _operator(_compiler(tmp_path), tmp_path / "cache")
  valid = _metadata_call(2)
  invalid = _metadata_call(19, output_rows=23)
  with pytest.raises(ValueError, match="runtime dimension 'B' is 19.*observed 23"):
    vecops._C.prepare_batch([(operator, valid), (operator, invalid)], parallel_jobs=2)
  assert not _targets(tmp_path)
  vecops._C.prepare_batch([(operator, valid)], parallel_jobs=2)
  with pytest.raises(ValueError, match="runtime dimension 'B' is 19.*observed 23"):
    vecops._C.prepare_batch([(operator, valid), (operator, invalid)], parallel_jobs=2)
  assert len(_targets(tmp_path)) == 1
