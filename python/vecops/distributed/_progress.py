# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""The process's rank-wide communication owner, shared by transport groups."""
import os
import threading
from functools import partial


_lock = threading.Lock()
_context = None
_identity = None


def communication_cpu(configured=None):
  placement = os.environ.get('VECOPS_COMM_CPU')
  cpu = int(placement) if placement is not None else configured
  if cpu is not None and (type(cpu) is not int or cpu < -1):
    raise ValueError('communication CPU must be -1 or a nonnegative CPU id')
  if placement is not None and configured is not None and configured != cpu:
    raise ValueError('communication CPU conflicts with launcher placement')
  return -1 if cpu is None else cpu


def progress_context(cpu):
  from ._build import load

  global _context, _identity
  identity = os.getpid(), cpu
  with _lock:
    if _identity is not None and _identity != identity:
      raise RuntimeError('the rank communication owner is already configured for another placement or process')
    if _context is None:
      _context = load().ProgressExecutor(cpu)
      _identity = identity
    return _context


def replay_runner(run):
  context = _context
  if context is None or not context.dedicated:
    return run
  return partial(context.run_replay, run)


def replay_progress():
  context = _context
  return context, (0, 0) if context is None else context.cooperative_hook()
