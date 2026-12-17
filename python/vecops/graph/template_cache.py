# SPDX-FileCopyrightText: 2026 HenryRenYz and af3-torchneo contributors
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""Address-free graph templates and their digest-bound lowering recipes."""
import gzip
import hashlib
import json
import os
import tempfile
import zlib
from pathlib import Path


def _digest(value):
  return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


class TemplateStore:
  """Checksummed, atomic storage for an already validated template identity."""

  format_magic = b'VECOPS-CACHE-2\n'

  def __init__(self, root, *, identity=None):
    self.root = Path(root)
    self.identity = identity
    self.reason = None
    self.hits = self.misses = self.writes = 0
    self.loaded_entry = None
    self.read_status = None

  def _path(self, key):
    if not isinstance(key, str) or not key or '/' in key or '\\' in key or key in {'.', '..'}:
      raise ValueError('invalid graph template key')
    return self.root / f'{key}.json.gz'

  def key(self, name, spec, metadata, static, policies):
    if self.identity is None:
      return None
    from torch.utils._pytree import treespec_dumps
    from ._template import encode
    return _digest([self.identity, name, treespec_dumps(spec), encode((metadata, static, policies))])

  def load(self, key):
    self.loaded_entry = None
    self.read_status = None
    if key is None:
      return None
    try:
      data, digest = self._read(key)
      self.loaded_entry = (key, digest)
      self.read_status = 'hit'
      return data
    except FileNotFoundError:
      self.read_status = 'missing'
    except (EOFError, ValueError, KeyError, TypeError, zlib.error, gzip.BadGzipFile):
      self.read_status = 'invalid'
    except OSError:
      self.read_status = 'unreadable'
    self.misses += 1
    return None

  def _read(self, key):
    raw = gzip.decompress(self._path(key).read_bytes())
    if not raw.startswith(self.format_magic):
      raise ValueError('unsupported capture cache format')
    _, header, body = raw.split(b'\n', 2)
    envelope = json.loads(header)
    digest = hashlib.sha256(body).hexdigest()
    if envelope['key'] != key or envelope['digest'] != digest:
      raise ValueError('capture cache checksum mismatch')
    return json.loads(body), digest

  def load_pointwise(self, entry):
    return self._load_recipes(entry, 'pointwise')

  def save_pointwise(self, entry, recipes):
    self._save_recipes(entry, 'pointwise', recipes)

  def load_executor(self, entry):
    return self._load_recipes(entry, 'executor')

  def save_executor(self, entry, recipes):
    self._save_recipes(entry, 'executor', recipes)

  def _load_recipes(self, entry, family):
    key, digest = entry
    try:
      payload, _ = self._read(f'{key}-{family}-v1')
      if payload['parent'] == digest and isinstance(payload['recipes'], dict):
        return payload['recipes']
    except (OSError, EOFError, ValueError, KeyError, TypeError, zlib.error):
      pass
    return {}

  def _save_recipes(self, entry, family, recipes):
    key, digest = entry
    self.save(f'{key}-{family}-v1', {'parent': digest, 'recipes': recipes})

  def save(self, key, payload, *, content_addressed=False):
    if key is None or getattr(self, "read_only", False):
      return
    from vecops._build_session import current_build_session

    if session := current_build_session():
      session._unseal()
    # Atomic replace makes readers and concurrent writers independent; complete
    # immutable entries need no coarse lock around expensive capture/lowering.
    temporary = None
    try:
      self.root.mkdir(parents=True, exist_ok=True)
      body=json.dumps(payload,separators=(',',':'),allow_nan=False).encode()
      digest = hashlib.sha256(body).hexdigest()
      if content_addressed:
        key = f"{key}-{digest}"
      destination = self._path(key)
      header=json.dumps(dict(key=key,digest=digest),separators=(',',':')).encode()
      data=self.format_magic+header+b'\n'+body
      with tempfile.NamedTemporaryFile(mode='wb', dir=self.root, prefix='.capture-', delete=False) as stream:
        temporary = stream.name
        stream.write(gzip.compress(data, compresslevel=1, mtime=0))
        stream.flush()
        os.fsync(stream.fileno())
      os.replace(temporary, destination)
      self.writes += 1
      return key
    except (OSError, ValueError, TypeError):
      pass  # Read-only/full cache storage cannot change model semantics.
    finally:
      if temporary is not None:
        try:
          Path(temporary).unlink(missing_ok=True)
        except OSError:
          pass
