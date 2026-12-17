# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Probe scalable-vector sinking and retain its exact build/cache policy."""
from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

SINK_OPTION = "-mllvm=-simplifycfg-sink-common=false"
_VERSION_TIMEOUT = 30
_PROBE_TIMEOUT = 100  # Two bounded 45-second compiler invocations.


def _probe_files():
  from . import _C
  from ._compiler import _sdk

  sdk, layout = _sdk()
  directory = sdk / 'cmake' if layout == _C.SdkLayout.source_tree else sdk / 'lib/cmake/Vecops'
  return (directory / 'VecopsScalableSinkProbe.cmake', directory / 'VecopsScalableSinkProbe.cpp')


def scalable_sink_flags(compiler) -> tuple[str, ...]:
  """Use the workaround only after this executable fails the exact probe.

  Both the original failure and the successful narrowly modified compilation
  are required. A BuildSession reuses each complete effective policy once;
  wrapper and reported installed-driver bytes are rechecked at checkpoints.
  Outside a session each snapshot rechecks the tool. Offline readers replay an attestation without finding tools.
  The selected option becomes an ordinary compiler flag before artifact keys
  are computed; it applies equally to generated DSL and source-C++ kernels.
  Clang crash reproducer files are disabled for this deliberate failure;
  its stderr remains in the attestation. Kernel compiler flags are unchanged.
  """
  from . import _C
  from ._compiler import _tool
  from ._identity import digest, file_identity
  from ._build_session import current_build_session, snapshot_value

  if compiler.target.lower() == "scalar" or compiler.vector_state.sve_bytes is None:
    return ()
  if SINK_OPTION in compiler.cflags:
    return ()
  environment = compiler._effective_environment()
  runner, source = _probe_files()
  probe_identity = (file_identity(runner)[1], file_identity(source)[1])
  policy = ("scalable-sink-v4", tuple((key, environment.get(key)) for key in
            ("CXXFLAGS", "CPATH", "CPLUS_INCLUDE_PATH", "C_INCLUDE_PATH", "SDKROOT")),
             compiler.target, str(compiler.cxx), compiler.cflags,
            tuple(sorted(compiler.environment.items())), compiler.vector_state.env_token, probe_identity)
  directory = compiler.cache_dir / "identities"
  path = directory / f"scalable-sink-{digest(policy)}.json"
  cache_only = compiler.cache_mode == _C.ArtifactCacheMode.cache_only
  session = current_build_session()
  if cache_only or (session is not None and session.manifest_implementation is not None):
    if path.is_file():
      records = json.loads(path.read_text())
      choices = {_checked_flags(record) for record in records}
      if len(choices) == 1 and choices <= {(), (SINK_OPTION,)}:
        return next(iter(choices))
      if cache_only:
        raise ImportError("cache-only scalable-sinking policy is ambiguous; select a unique cache namespace")
    elif cache_only:
      raise ImportError("cache-only ARM execution has no matching scalable-sinking policy attestation")
  tool = _tool(compiler.cxx, "CXX", ("clang++", "g++"), environ=environment)
  cmake = _tool(compiler.cmake, "CMAKE", ("cmake",), environ=environment)
  # The full effective environment is hashed, not logged. Wrapper routing,
  # loaders and user instrumentation may all affect the resolved toolchain.
  key = (policy, str(tool), str(cmake), str(compiler.definition_cwd), str(path),
         digest(tuple(sorted(environment.items()))))
  return snapshot_value("scalable-sink-policy", key,
                        lambda: _probe_flags(compiler, tool, cmake, runner, environment, directory, path))


def _probe_flags(compiler, tool, cmake, runner, environment, directory, path):
  from ._build_session import current_build_session
  started = time.perf_counter()
  timings = dict.fromkeys(("version_seconds", "wrapper_identity_seconds", "driver_identity_seconds",
                          "lock_open_seconds", "lock_wait_seconds", "receipt_read_seconds",
                          "compile_seconds", "publish_seconds"), 0.0)
  try:
    return _probe_flags_uncached(compiler, tool, cmake, runner, environment, directory, path, timings)
  finally:
    if (session := current_build_session()) is not None:
      session.events.append(dict(kind="toolchain-probe", probe="scalable-sink",
          start_seconds=started-session._started, seconds=time.perf_counter()-started,
          version_queries=1, **timings))


@contextmanager
def _measure(timings, key):
  started = time.perf_counter()
  try:
    yield
  finally:
    timings[key] += time.perf_counter() - started


def _probe_flags_uncached(compiler, tool, cmake, runner, environment, directory, path, timings):
  from ._cache_lock import file_lock
  from ._identity import digest, file_identity

  with _measure(timings, "version_seconds"):
    version = subprocess.run([str(tool), "--version"], capture_output=True, text=True,
                             timeout=_VERSION_TIMEOUT, check=True, env=environment, cwd=compiler.definition_cwd).stdout
  # A private wrapper may remain unchanged when its underlying Clang changes.
  # Attest the driver's reported installed binary as well as wrapper content.
  match = re.search(r"^InstalledDir:\s*(.+)$", version, re.MULTILINE)
  installed = Path(match.group(1).strip()) / "clang" if match else None
  with _measure(timings, "wrapper_identity_seconds"):
    wrapper_identity = file_identity(tool)
    cmake_identity = file_identity(cmake)
  with _measure(timings, "driver_identity_seconds"):
    driver_identity = file_identity(installed) if installed is not None else None
  identity = digest((wrapper_identity, version, driver_identity, cmake_identity))
  directory.mkdir(parents=True, exist_ok=True)
  records = []
  flags = None

  def ready():
    nonlocal records, flags
    with _measure(timings, "receipt_read_seconds"):
      records = json.loads(path.read_text()) if path.is_file() else []
    for record in records:
      if record["identity"] == identity:
        flags = _checked_flags(record)
        return True
    return False

  with file_lock(path.with_suffix(".lock"), timings=timings, ready=ready) as write:
    if not write:
      return flags
    with tempfile.TemporaryDirectory(prefix="scalable-sink-", dir=directory) as temporary:
      clang_driver = 'ON' if re.search(r"\bclang version\b", version) else 'OFF'
      command = [str(cmake), '-P', str(runner), '--', temporary, 'armv8-a+sve', clang_driver,
                 str(tool), *shlex.split(environment.get('CXXFLAGS', '')), *compiler.cflags]
      with _measure(timings, "compile_seconds"):
        probe = subprocess.run(command, capture_output=True, text=True, timeout=_PROBE_TIMEOUT,
                               env=environment, cwd=compiler.definition_cwd)
      if probe.returncode:
        raise RuntimeError(probe.stderr.strip())
      record = json.loads((Path(temporary) / 'result.json').read_text())
      record.update(identity=identity, base_stderr=(Path(temporary) / 'base.stderr').read_text())
      flags = _checked_flags(record)
    records.append(record)
    with _measure(timings, "publish_seconds"):
      descriptor, temporary = tempfile.mkstemp(prefix="scalable-sink-policy-", dir=directory)
      try:
        with os.fdopen(descriptor, "w") as stream:
          json.dump(records, stream)
        os.replace(temporary, path)
      finally:
        Path(temporary).unlink(missing_ok=True)
    return flags


def _checked_flags(record):
  flags = tuple(record["flags"])
  if not flags and record["base_exit"] == 0:
    return flags
  if (flags == (SINK_OPTION,) and record["base_exit"] and record["fixed_exit"] == 0
      and "Invalid size request on a scalable vector" in record["base_stderr"]):
    return flags
  raise ImportError("invalid scalable-sinking attestation")
