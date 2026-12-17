# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Session-owned processes for CPU-bound DSL lowering."""

import os
import pickle
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress

from ._worker import encode


class LoweringPool:
  def __init__(self, workers, cpus=None, budget=None):
    self.workers = workers
    self._executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="vecops-lower")
    self._processes = []
    self._lock = threading.Lock()
    self._slots = threading.local()
    self._cpus = tuple(cpus or ())
    self._budget = budget

  def submit(self, inputs, gate):
    return self._executor.submit(self._run, encode((self._budget, self._cpus, inputs)), gate)

  def _run(self, payload, gate):
    with gate:
      return self._exchange(payload)

  def _exchange(self, payload):
    process = getattr(self._slots, "process", None)
    if process is None:
      with self._lock:
        entry = "from vecops.language._compiler._worker import main; main()"
        environment = {**os.environ, "PYTHONPATH": os.pathsep.join(str(path) for path in sys.path),
                       "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
        process = subprocess.Popen([sys.executable, "-c", entry], env=environment,
                                   stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self._processes.append(process)
        self._slots.process = process
    try:
      process.stdin.write(payload)
      process.stdin.flush()
      ok, result = pickle.load(process.stdout)
    except (EOFError, OSError, pickle.UnpicklingError) as error:
      self._slots.process = None
      if process.poll() is None:
        process.terminate()
      process.wait()
      raise RuntimeError(f"DSL lowering worker exited with status {process.returncode}") from error
    if not ok:
      raise RuntimeError(f"DSL lowering worker failed:\n{result}")
    return result

  def close(self):
    self._executor.shutdown(wait=True, cancel_futures=True)
    for process in self._processes:
      with suppress(BrokenPipeError):
        process.stdin.close()
      process.stdout.close()
    # Once exchange tasks are drained, let all workers exit concurrently.
    deadline = time.monotonic() + 5
    for process in self._processes:
      try:
        process.wait(timeout=max(0, deadline - time.monotonic()))
      except subprocess.TimeoutExpired:
        process.kill()
    for process in self._processes:
      process.wait()
