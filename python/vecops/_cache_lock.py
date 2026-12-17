# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Cross-process writer locks for local POSIX artifact caches."""

from contextlib import contextmanager
from time import perf_counter, sleep


@contextmanager
def file_lock(path, *, timings=None, ready=None, timeout=3600):
  import fcntl

  started = perf_counter()
  if ready is not None and ready():
    yield False
    return
  with path.open("a+b") as stream:
    opened = perf_counter()
    if timings is not None:
      timings["lock_open_seconds"] = opened - started
    delay = .01
    while True:
      try:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        break
      except BlockingIOError:
        if ready is not None and ready():
          if timings is not None:
            timings["lock_wait_seconds"] = perf_counter() - opened
          yield False
          return
        if perf_counter() - started >= timeout:
          raise TimeoutError(f"writer lock timeout: {path}")
        sleep(delay)
        delay = min(delay * 1.5, .5)
    try:
      if timings is not None:
        timings["lock_wait_seconds"] = perf_counter() - opened
      yield ready is None or not ready()
    finally:
      fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


@contextmanager
def library_writer(library):
  """Only new or damaged artifacts need a writer. Commit the checksum last."""
  import hashlib
  import tempfile

  receipt = library.with_suffix(".sha256")

  def checksum():
    with library.open("rb") as stream:
      return hashlib.file_digest(stream, "sha256").hexdigest()

  def valid():
    try:
      return receipt.read_text() == checksum()
    except (OSError, UnicodeError):
      return False

  with file_lock(library.with_suffix(".lock"), ready=valid) as write:
    if not write:
      yield None
      return
    with tempfile.TemporaryDirectory(dir=library.parent) as work:
      staging = library.parent / work / library.name
      yield staging
      staging.replace(library)
      pending = staging.with_suffix(".sha256")
      pending.write_text(checksum())
      pending.replace(receipt)
      if not valid():
        raise RuntimeError(f"invalid shared library publication: {library}")
