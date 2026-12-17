# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Real native eager and batch misses coordinate on the same writer key."""

import os
import shutil
import subprocess
import sys

import pytest


_WORKER = """
import os
from pathlib import Path
import time

import numpy as np
import vecops
from vecops._identity import compiler_identity

root = Path(os.environ["WORK"])
mode = os.environ["MODE"]
rank = int(os.environ.get("WORK_RANK", "0"))
np_args = np.arange(4, dtype=np.float32), np.empty(4, dtype=np.float32)
definition = vecops.KernelDef("single_writer", [
    vecops.TensorDef("x", [4], [1], dtype=vecops.float32),
    vecops.TensorDef("y", [4], [1], dtype=vecops.float32, access=vecops.TensorAccess.output)], runtime_parallelism=True)

def declaration(build):
    compiler = vecops.Compiler(target="Scalar", cache_dir=root/"cache", build_dir=root/build, jobs=1)
    if mode == "attest":
        (root/"identity").write_text(compiler_identity(compiler))
        return
    identity = (root/"identity").read_text()
    return vecops.Operator(root/"copy.cpp", definition, compiler, build_identity=identity)

op = declaration(f"build-{rank}")
if mode == "attest":
    raise SystemExit()
if mode == "blocked":
    with vecops.cached_artifact_execution():
        try:
            op(*np_args)
        except ImportError as error:
            words = str(error)
            assert "cache-only" in words and "single_writer" in words
            assert "shape=[4]" in words and "source=" in words and "inputs=" in words
            raise SystemExit()
        raise AssertionError("cold artifact unexpectedly ran")
if mode == "read":
    deadline = time.monotonic() + 60
    (root/f"ready-{rank}").touch()
    while not (root/"start").exists():
        if time.monotonic() > deadline:
            raise TimeoutError("ranks did not rendezvous")
        time.sleep(.01)
if rank % 2 == 0:
    operators = [op, declaration(f"other-build-{rank}")]
    with vecops.collect_compile_requests() as collector:
        for item in operators:
            item(*np_args)
    vecops.compile_batch(collector.requests, parallelism=1)
result = op(*np_args)
np.testing.assert_array_equal(result, np_args[0])
"""


def test_batch_and_eager_processes_share_one_cache_writer(tmp_path):
  gcc, cxx, cmake = (shutil.which(tool) for tool in ("gcc", "g++", "cmake"))
  if not all((gcc, cxx, cmake)):
    pytest.skip("requires a native compiler")
  worker = tmp_path / "worker.py"
  worker.write_text(_WORKER)
  (tmp_path / "copy.cpp").write_text(
      "void __kernel__(auto x, auto y) { for (int i = 0; i < 4; ++i) y.data()[i] = x.data()[i]; }")
  environment = dict(os.environ, CC=gcc, CXX=cxx, CMAKE=cmake, WORK=str(tmp_path), OPENBLAS_NUM_THREADS="1",
                     CMAKE_CXX_COMPILER_LAUNCHER="timeout;-k;60s;2400s",
                     CMAKE_C_COMPILER_LAUNCHER="timeout;-k;60s;2400s")

  def command(mode, rank=0):
    return [sys.executable, worker], {**environment, "MODE": mode, "WORK_RANK": str(rank)}

  argv, env = command("attest")
  subprocess.run(argv, env=env, check=True, timeout=2400)
  argv, env = command("blocked")
  subprocess.run(argv, env=env, check=True, timeout=60)
  def writers():
    return [path for path in (tmp_path / "cache").glob("*/*.lock") if path.parent.name != "identities"]

  assert not list(tmp_path.glob("*build-*"))
  assert not writers()
  ranks = []
  try:
    for rank in range(8):
      argv, env = command("read", rank)
      ranks.append(subprocess.Popen(argv, env=env))
    import time
    deadline = time.monotonic() + 60
    while len(list(tmp_path.glob("ready-*"))) != len(ranks):
      assert time.monotonic() < deadline and all(rank.poll() is None for rank in ranks)
      time.sleep(.02)
    (tmp_path / "start").touch()
    assert [rank.wait(timeout=2400) for rank in ranks] == [0] * 8
  finally:
    for rank in ranks:
      if rank.poll() is None:
        rank.kill()
        rank.wait()
  attempts = list(tmp_path.glob("*build-*/kernel-batch-*"))
  assert len(attempts) == 1, attempts
  writer, = writers()
  library, = (tmp_path / "cache").glob("*/*/kernel.so")
  assert writer == library.parent.with_suffix(".lock")

  # A dead writer leaves its stable lease file in place. A contender must
  # acquire that same inode and repair the now missing persistent artifact.
  library.unlink()
  hold = (
    "import fcntl, sys, time; f=open(sys.argv[1], 'r+b'); "
    "fcntl.flock(f, fcntl.LOCK_EX); print('locked', flush=True); time.sleep(2400)")
  owner = subprocess.Popen([sys.executable, "-c", hold, writer], stdout=subprocess.PIPE, text=True)
  try:
    assert owner.stdout.readline().strip() == "locked"
    argv, env = command("recover", 9)
    contender = subprocess.Popen(argv, env=env)
    try:
      time.sleep(.2)
      assert contender.poll() is None
      owner.kill()
      owner.wait(timeout=60)
      assert contender.wait(timeout=2400) == 0
    finally:
      if contender.poll() is None:
        contender.kill()
        contender.wait()
  finally:
    if owner.poll() is None:
      owner.kill()
      owner.wait()
    owner.stdout.close()
  assert library.is_file()
  assert len(list(tmp_path.glob("*build-*/kernel-batch-*"))) == 2
