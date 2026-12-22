# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Verification of an artifact version during native preparation."""

import hashlib
import os
import stat
import struct
import sys
import time
from dataclasses import dataclass


def _version(info):
  return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _verity(stream):
  if sys.platform != 'linux':
    return None
  import fcntl

  # FS_IOC_MEASURE_VERITY returns a digest only for a kernel-protected file.
  # It binds the opened object's bytes, independent of any pathname or stat.
  digest = bytearray(4 + 64)
  struct.pack_into('=HH', digest, 0, 0, 64)
  try:
    fcntl.ioctl(stream, 0xc0046686, digest, True)
  except OSError:
    return None
  algorithm, size = struct.unpack_from('=HH', digest)
  if 0 < size <= 64:
    return algorithm, bytes(digest[4:4+size]).hex()
  return None


def verity_identity(path):
  try:
    with open(path, 'rb', opener=_open_regular) as stream:
      return _verity(stream)
  except OSError:
    return None


@dataclass(frozen=True)
class ArtifactProof:
  checksum: str
  version: tuple
  executable: object = None

  def check_path(self, path):
    if _version(path.stat()) != self.version:
      raise ValueError(f'native artifact replaced during preparation: {path}')


def verify(path, expected=None, *, shared=None, required_verity=None):
  """Hash one opened file, or accept a peer proof bound by filesystem verity."""
  started = time.perf_counter()
  hashed = None
  with open(path, 'rb', opener=_open_regular) as stream:
    info = os.fstat(stream.fileno())
    if not stat.S_ISREG(info.st_mode):
      raise ValueError(f'native artifact is not a regular file: {path}')
    version = _version(info)
    identity = _verity(stream) if shared is not None or required_verity is not None else None
    if required_verity is not None and identity != required_verity:
      raise ValueError(f'native artifact protection changed while being verified: {path}')
    if expected is not None and shared is not None and identity == shared:
      checksum = expected
    else:
      checksum = hashlib.file_digest(stream, 'sha256').hexdigest()
      hashed = info.st_size
    if _version(os.fstat(stream.fileno())) != version:
      raise ValueError(f'native artifact changed while being verified: {path}')
  proof = ArtifactProof(checksum, version)
  proof.check_path(path)
  if expected is not None and checksum != expected:
    raise ValueError(f'native manifest artifact changed: {path}')
  record_observation('hash' if hashed is not None else 'shared', hashed or 0, time.perf_counter()-started)
  return proof


def _open_regular(name, flags):
  return os.open(name, flags | getattr(os, 'O_NONBLOCK', 0))


def record_observation(kind, count=0, seconds=0.0):
  from ._build_session import current_build_session

  session = current_build_session()
  if session is not None:
    session.artifact_verifications.append((kind, count, seconds))


def preparation_proofs():
  from ._build_session import current_build_session

  session = current_build_session()
  return {} if session is None else session.artifact_proofs


def verify_batch(root, entries, proofs, shared):
  """Validate the entire requested subset before loading any new executable."""
  from concurrent.futures import ThreadPoolExecutor
  from contextvars import copy_context
  from ._identity import reader_budget

  pending, resolved = {}, {}
  for relative, checksum in entries:
    if relative not in resolved:
      path = (root / relative).resolve()
      if not path.is_relative_to(root):
        raise ValueError('native manifest contains an artifact outside its cache')
      resolved[relative] = path
    path = resolved[relative]
    if path in proofs:
      if proofs[path].checksum != checksum:
        raise ValueError(f'native manifest artifact identity changed: {relative}')
      record_observation('load-reuse')
    elif pending.setdefault(path, (relative, checksum))[1] != checksum:
      raise ValueError(f'inconsistent native manifest digests: {relative}')

  def check(path):
    relative, checksum = pending[path]
    return verify(path, checksum, shared=shared.get((relative, checksum)))

  width, cpus = reader_budget()
  count = min(width, len(cpus or ()), len(pending))
  if count <= 1:
    checked = {path: check(path) for path in pending}
  else:
    # Only independent descriptor reads run concurrently. The caller owns all
    # proof publication, dlopen, schema validation and registration.
    def initialize():
      if hasattr(os, 'sched_setaffinity'):
        os.sched_setaffinity(0, cpus)
    with ThreadPoolExecutor(count, initializer=initialize, thread_name_prefix='vecops-verify') as pool:
      tasks = {path: pool.submit(copy_context().run, check, path) for path in pending}
      checked = {path: task.result() for path, task in tasks.items()}
  proofs.update(checked)
  return resolved
