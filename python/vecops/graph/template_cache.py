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
    self.read_only = False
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
    return self._decode(key, self._path(key).read_bytes())

  def _decode(self, key, encoded):
    raw = gzip.decompress(encoded)
    if not raw.startswith(self.format_magic):
      raise ValueError('unsupported capture cache format')
    _, header, body = raw.split(b'\n', 2)
    envelope = json.loads(header)
    digest = hashlib.sha256(body).hexdigest()
    if envelope['key'] != key or envelope['digest'] != digest:
      raise ValueError('capture cache checksum mismatch')
    return json.loads(body), digest

  def load_recipes(self, entry):
    """All dependent lowering decisions use the same verified parent."""
    key, digest = entry
    try:
      payload, _ = self._read(f'{key}-lowering')
      if (isinstance(payload, dict) and payload.get('parent') == digest
          and isinstance(payload.get('recipes'), dict)
          and all(isinstance(row, dict) for row in payload['recipes'].values())):
        return payload['recipes']
    except (OSError, EOFError, ValueError, KeyError, TypeError, zlib.error):
      pass
    return {}

  def save_recipes(self, entry, recipes):
    key, digest = entry
    self.save(f'{key}-lowering', {'parent': digest, 'recipes': recipes})

  def publish_regions(self, keys):
    """Commit a portable set of projections only after every region is durable.

    Keep the canonical records compressed. Recovery can rebuild a lost
    derived entry without re-running Python or unpacking unrelated graphs.
    """
    import base64
    if not self.identity or not keys or self.read_only:
      return
    try:
      records = {k:base64.b64encode(self._path(k).read_bytes()).decode('ascii') for k in keys}
    except OSError:
      return
    self.save(self.identity+'-projections', records)

  def load_region(self, key):
    result = self.load(key)
    if result is not None or not self.identity:
      return result
    import base64
    try:
      records, _ = self._read(self.identity+'-projections')
      payload, digest = self._decode(key, base64.b64decode(records[key], validate=True))
    except (OSError, EOFError, ValueError, KeyError, TypeError, zlib.error):
      return None
    self.misses -= 1
    self.read_status = 'recovered'
    self.loaded_entry = key, digest
    self.save(key, payload)
    return payload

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


def program_digest(tape, execution):
  """Fingerprint actual instructions, including scalar literals and views."""
  def arguments(instruction, name):
    if name in {'vecops_comm::run','vecops_comm::consume'}:
      from vecops.distributed._template import describe
      return (describe(name,instruction.arguments[0]),*instruction.arguments[1:])
    if name in {'vecops_comm::start_publication', 'vecops_comm::wait_publication'}:
      from vecops.distributed._template import describe
      handle = instruction.arguments[-1]
      if name == 'vecops_comm::start_publication':
        publications[handle] = len(instructions)
        identity = describe('vecops_comm::run', handle)
      else:
        identity = publications.pop(handle)
      return (*instruction.arguments[:-1], identity)
    return instruction.arguments
  publications = {}
  schemas = {}
  instructions = []
  for instruction in tape.instructions:
    function = instruction.function
    if (row := schemas.get(function)) is None:
      schema = function._schema
      row = schemas[function] = (schema.name, str(schema))
    name, schema_text = row
    instructions.append((schema_text,arguments(instruction,name),instruction.result,instruction.matmul_precision))
  # Tape ordinals are significant. Tensor table insertion order is not, and
  # the persistent JSON envelope may sort those keys when saving a template.
  tensors=[(key,x.metadata.shape,x.metadata.strides,x.metadata.dtype,x.metadata.device,
            x.metadata.layout,x.metadata.storage_offset,x.storage_id,x.escapes)
           for key,x in sorted(execution.tensors.items())]
  return hashlib.sha256(repr((3, instructions, tensors)).encode()).hexdigest()

class RegionIndex:
  """Index individual stage lowerings, without cloning their IR or native manifests.

  Lookup requires a fresh tape. Only the current projected graph is authoritative
  for operands, state bindings, transport ownership and resource admission.
  """

  def __init__(self, store):
    self.store = store
    self._parent = None
    self.links = TemplateStore(store.root / "stage-index")
    self.links.read_only = store.read_only
    self.dataflow = TemplateStore(store.root / "dataflow")
    self.dataflow.read_only = store.read_only

  def lookup(self, capture, contract):
    from ._template_ir import pack_graph
    from ._template import encode
    tape = capture._torch_replay_tape
    capture._stage_key = None
    capture._stage_reason = 'unsupported-contract'
    try:
      graph = pack_graph(capture._torch_execution_graph)
      key = _digest([contract, graph, encode(tape.input_refs),
                                encode(tape.output_leaves), sorted(tape.tensors)])
      capture._stage_key = key
      capture._stage_reason = 'index'
      link, _ = self.links._read(key)
      parent, stage = link['parent'], link['stage']
      capture._stage_reason = 'parent'
      if self._parent is None or self._parent[0] != parent:
        payload, digest = self.store._read(parent)
        recipes = self.store.load_recipes((parent, digest))
        self._parent = parent, payload, recipes
      _, payload, recipes = self._parent
      capture._stage_reason = 'stage-contract'
      record = payload[stage]
      if record['stage_key'] != key:
        return
      extra = recipes.get(stage, {})
      candidates = {kind: extra.get(kind, record.get(kind + '_recipe'))
                    for kind in ('pointwise', 'logical', 'executor')}
      capture._stage_reason = None
      return candidates
    except FileNotFoundError:
      capture._stage_reason += '-absent'
    except (OSError, EOFError, ValueError, TypeError, KeyError, AttributeError, IndexError, zlib.error):
      capture._stage_reason += '-invalid'
      return

  def publish(self, parent, stage, row):
    if key := row.get('stage_key'):
      self.links.save(key, dict(parent=parent, stage=stage))
