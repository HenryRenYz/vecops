# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Cross-process writer locks for local POSIX artifact caches."""

from contextlib import contextmanager
from time import perf_counter


@contextmanager
def file_lock(path, *, timings=None):
  import fcntl

  if timings is not None:
    started = perf_counter()
  with path.open("a+b") as stream:
    if timings is not None:
      opened = perf_counter()
      timings["lock_open_seconds"] = opened - started
    fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
    try:
      if timings is not None:
        timings["lock_wait_seconds"] = perf_counter() - opened
      yield
    finally:
      fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
