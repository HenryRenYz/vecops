# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Address-free preparation requests; executable handles stay process local."""
from dataclasses import replace
import json
import os
from pathlib import Path
import fcntl
import sys
import tempfile
from contextlib import ExitStack, suppress

from . import _C
from ._identity import digest
from ._operator import DeferredOperator, declaration_for


def _definition_key(definition):
  if hasattr(definition,'_discovery_key'):
    return definition._discovery_key
  public = definition if hasattr(definition,'_native') else None
  if public is not None:definition=public._native()
  def bound(value):
    return ('symbol', value.symbol) if value.is_symbol else ('fixed', value.fixed_value)
  def dimension(value, expression=None):
    if value.kind == _C.DimensionKind.expression:
      if expression is None or not hasattr(expression,'canonical'):
        # Raw expert declarations do not expose their expression tree.
        raise ValueError('opaque dimension expression')
      return ('expression',expression.canonical())
    return (str(value.kind), value.symbol, value.fixed_value,
            bound(value.alignment), bound(value.lower_bound), bound(value.upper_bound))
  parameters = []
  for index,p in enumerate(definition.inputs):
    if isinstance(p, _C.TensorDef):
      original = None if public is None else public.parameters[index]
      def dimensions(values, attribute):
        originals = [None]*len(values) if original is None else getattr(original,attribute)
        return tuple(dimension(x,expression) for x,expression in zip(values,originals))
      parameters.append(('tensor', p.name, dimensions(p.shape,'shape'),
          dimensions(p.strides,'strides'), p.dtype.symbol,
          None if p.dtype.dtype is None else int(p.dtype.dtype), p.dtype.anonymous,
          str(p.access), p.optional, p.device_type, p.device_index))
    else:
      parameters.append(('scalar', p.name, int(p.dtype),
                         None if p.default is None else (int(p.default.dtype), p.default.value)))
  return (definition.name, parameters, sorted((k, str(v)) for k, v in definition.values.items()),
          definition.runtime_parallelism)


def operator_key(operator, *, cache_domain):
  declaration = declaration_for(operator)
  if declaration is None:
    return None
  try:
    identity = _artifact_declaration(declaration)
  except ValueError:
    return None
  compiler = declaration.compiler
  return digest(('prepare-operator-v2', cache_domain, *identity, str(compiler.cache_mode)))


def _cache_roots(declaration):
  artifact_root = str(declaration.compiler.cache_dir)
  if isinstance(declaration, DeferredOperator):
    return artifact_root, str(declaration.lowering.source_root)
  return (artifact_root,)


def _remove_witness(path):
  with suppress(OSError):
    path.unlink(missing_ok=True)


def shared_cache_domains(requests, rank, exchange):
  roots = {
      root for request in requests
      if (declaration := declaration_for(request.operator)) is not None
      and declaration.compiler.cache_mode == _C.ArtifactCacheMode.read_write
      for root in _cache_roots(declaration)
  }
  return shared_cache_roots(roots, rank, exchange)


def shared_cache_roots(roots, rank, exchange):
  """Group writable directories by symmetric visibility and actual exclusion.

  Tokens, not mount names, identify peer roots. Keep a separate lock on the
  published inode until every observer has tested it. No shared state survives
  the two exchanges.
  """
  with ExitStack() as witnesses:
    published = {}
    for root in sorted(roots):
      directory = Path(root)
      directory.mkdir(parents=True, exist_ok=True)
      token = os.urandom(16).hex()
      path = directory / ('.prepare-owner-' + token)
      witnesses.callback(_remove_witness, path)
      with tempfile.NamedTemporaryFile(dir=root, delete=False) as file:
        witnesses.callback(_remove_witness, Path(file.name))
        proof = os.urandom(16).hex()
        file.write(proof.encode())
      os.replace(file.name, path)
      lock = witnesses.enter_context(path.open('r+b'))
      fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
      published[root] = (token, proof)
    peers = exchange('compile.cache-domains.publish', list(published.values()))
    views = {}
    for root, (own, _) in published.items():
      visible = []
      for peer, entries in enumerate(peers):
        for token, proof in entries:
          if len(token) != 32 or not token.isalnum():
            raise ValueError('invalid cache witness name')
          try:
            with (Path(root) / ('.prepare-owner-' + token)).open('r+b') as stream:
              if stream.read(33) != proof.encode():
                raise RuntimeError(f'invalid publication under {root} from rank {peer}')
              try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
              except BlockingIOError:
                visible.append(token)
              else:
                raise RuntimeError(f'cache lacks writer exclusion: {root}, peer {peer}')
          except FileNotFoundError:
            continue
      views[own] = sorted(visible)
    agreed = exchange('compile.cache-domains.observe', views)

  results = {}
  for root, (own, _) in published.items():
    view = views[own]
    if own not in view or any((token in view or own in observed) and observed != view
                              for rows in agreed for token, observed in rows.items()):
      raise RuntimeError(f'inconsistent shared cache visibility for rank {rank}: {root}')
    members = tuple(i for i, rows in enumerate(agreed) if any(token in rows for token in view))
    if len(members) > 1:
      results[root] = ('shared-cache-v2', view[0], members)
  return results


def _artifact_declaration(declaration):
  definition = _definition_key(declaration.kernel_def)
  if isinstance(declaration, DeferredOperator):
    if not declaration.lowering.shareable:
      raise ValueError("custom DSL lowering stays in its declaring process")
    declaration.lowering.identify()
    return ("dsl", declaration.lowering.declaration_key, json.dumps(definition))
  physical_source = None if getattr(declaration, "_generated_sources", None) else str(declaration.source)
  return (physical_source, json.dumps(definition),
          declaration._build_identity, declaration._source_identity, declaration._recipe_id)


def _encode_argument(value):
  if value is None:
    return None
  if isinstance(value, _C.TensorMeta):
    return ('tensor', int(value.dtype), tuple(value.sizes), tuple(value.strides), value.writable)
  if isinstance(value, _C.Scalar):
    return ('scalar', int(value.dtype), value.value)
  raise ValueError('preparation exchange only accepts storage-free arguments')


def _specialization_key(declaration, call):
  definition = declaration.kernel_def
  if hasattr(definition, '_native'):
    definition = definition._native()
  return _C.bind_kernel_call(definition, call)['specialization_key']


def _decode_argument(value, signature):
  if value is None:
    return None
  if value[0] == 'tensor':
    _, dtype, shape, strides, writable = value
    flags = 3 if 'inout' in signature[4].lower() else 2 if writable else 1
    return _C.TensorMeta(_C.DType(dtype), shape, strides, flags, signature[5], signature[6])
  _, dtype, payload = value
  dtype = _C.DType(dtype)
  from ._precompile import _SIGNED_DTYPES, _UNSIGNED_DTYPES
  return (_C.Scalar.signed_integer(payload, dtype) if dtype in _SIGNED_DTYPES else
          _C.Scalar.unsigned_integer(payload, dtype) if dtype in _UNSIGNED_DTYPES else
          _C.Scalar.floating(payload, dtype))


def _cpu_namespace():
  return Path('/proc/sys/kernel/random/boot_id').read_text().strip()


def compiler_grant(session):
  """Advertise only a rank-local compiler pool validated by the launcher."""
  if session is None or not session.concurrent or not sys.platform.startswith('linux'):
    return None
  from ._build_launcher import compiler_cpus
  try:
    allowed = os.sched_getaffinity(0)
    cpus = compiler_cpus(allowed)
    if cpus is None:
      cpus = sorted(allowed)
    host = _cpu_namespace()
  except (OSError, ValueError):
    return None
  return dict(host=host, cpus=cpus, jobs=min(session.parallelism, len(cpus))) if cpus and host else None


def _parallel_build_sizes(gathered):
  sizes = [0] * len(gathered)
  owners = {}
  for rank, payload in enumerate(gathered):
    grant = payload.get('build_grant')
    if not isinstance(grant, dict):
      continue
    host, cpus, jobs = (grant.get(k) for k in ('host', 'cpus', 'jobs'))
    if (not isinstance(host, str) or not host or not isinstance(cpus, list)
        or any(type(cpu) is not int or cpu < 0 for cpu in cpus)
        or type(jobs) is not int or not 0 < jobs <= len(cpus) or len(set(cpus)) != len(cpus)):
      continue
    sizes[rank] = jobs
    for cpu in cpus:
      peer = owners.setdefault((host, cpu), rank)
      if peer != rank:
        sizes[peer] = sizes[rank] = 0
  return tuple(sizes)


def _assign_owners(gathered, build_sizes):
  eligible = {}
  for rank, payload in enumerate(gathered):
    if payload['version'] != 2:
      raise ValueError('incompatible preparation exchange version')
    for key in payload['operators']:
      eligible.setdefault((payload['parallelism'], key), []).append(rank)

  # Keep all shapes of an operator together. Different runtime shapes can
  # compile to the same specialization and are deduplicated by its provider.
  requests = {}
  for payload in gathered:
    for record in payload['requests']:
      token = payload['parallelism'], record['operator']
      requests.setdefault(token, set()).add(record['key'])
  loads = [0] * len(build_sizes)
  owners = {}
  # Keep encounter order for ties because artifact keys include local paths.
  ordered = sorted(eligible, key=lambda key: -len(requests.get(key, ())))
  for key in ordered:
    candidates = [rank for rank in eligible[key] if build_sizes[rank]]
    if not candidates:
      owners[key] = eligible[key][0]
      continue
    owner = min(candidates, key=lambda rank: (loads[rank] / build_sizes[rank], rank))
    owners[key] = owner
    loads[owner] += len(requests.get(key, ()))
  return owners


def exchange_requests(requests, rank, exchange, execution_parallelism, *, build_grant=None,
                      cache_domains=None, available=()):
  """Assign one builder per shared missing specialization.

  ``exchange`` must return one JSON-compatible record per rank in rank order.
  Uneven shapes are transferred only to a process with the exact same declared
  operator, build policy, cache namespace and execution parallelism. Unknown
  declarations are retained on their originating process. No tensor payload,
  native pointer, pickle of an Operator, or executable plan is exchanged.
  """
  from uuid import uuid4

  local = {}
  roots = {}
  records = []
  private = []
  cache_domains = cache_domains or {}
  for request in (*requests, *available):
    handle = request.operator._handle
    if handle not in local:
      declaration = declaration_for(request.operator)
      key = None
      if declaration is not None and declaration.compiler.cache_mode == _C.ArtifactCacheMode.read_write:
        root = str(declaration.compiler.cache_dir)
        domain = cache_domains.get(root)
        if 'VECOPS_BUILD_CPU_LIST' not in declaration.compiler.environment:
          key = operator_key(request.operator, cache_domain=domain or ('local', rank, root))
        if key is not None and domain:
          roots[key] = Path(root)
      local[handle] = (key, request)
  for request in requests:
    key, _ = local[request.operator._handle]
    if key is None:
      private.append(request)
      continue
    signature = request.key[1]
    values = [(name, ('dtype', int(value)) if isinstance(value, _C.DType) else ('int', value))
              for name, value in request.call.values.items()]
    arguments = tuple(_encode_argument(x) for x in request.call.arguments.values)
    record = dict(operator=key, signature=signature, values=values, arguments=arguments,
                  key=digest((key, signature, values)))
    if key in roots:
      declaration = declaration_for(request.operator)
      # Keep calls that can request the same native artifact in the same claim.
      # All calls still reach the provider for its authoritative binding checks.
      with suppress(ValueError, RuntimeError):
        record['specialization'] = _specialization_key(declaration, request.call)
    records.append(record)
  shared = {key: request for key, request in local.values() if key is not None}
  gathered = exchange('compile.requests', dict(version=2, parallelism=execution_parallelism,
                          operators=list(shared), requests=records, private=bool(private),
                          build_grant=build_grant, steal=list(roots),
                          queue_token=uuid4().hex if rank == 0 else None))
  if not gathered or not 0 <= rank < len(gathered):
    raise ValueError('invalid preparation exchange rank order')
  build_sizes = _parallel_build_sizes(gathered)
  owners = _assign_owners(gathered, build_sizes)
  selected = list(private)
  active = {r for r, payload in enumerate(gathered) if payload['private']}
  seen = set()
  queues = {}
  stealable = {(peer['parallelism'], key) for i, peer in enumerate(gathered)
               if build_sizes[i] for key in peer['steal']}
  queue_token = gathered[0].get('queue_token') if stealable else None
  if queue_token is not None and (len(queue_token) != 32 or not all(c in '0123456789abcdef' for c in queue_token)):
    raise ValueError('invalid preparation queue token')
  for payload in gathered:
    for record in payload['requests']:
      key = record['operator']
      owner = owners[(payload['parallelism'], key)]
      active.add(owner)
      token = (payload['parallelism'], record['key'])
      shared_queue = (payload["parallelism"], key) in stealable
      eligible = (build_sizes[rank] and key in roots and payload['parallelism'] == execution_parallelism
                  if shared_queue else owner == rank)
      if not eligible or token in seen:
        continue
      seen.add(token)
      prototype = shared[key]
      values = {k: _C.DType(v) if kind == 'dtype' else v for k, (kind, v) in record['values']}
      signature = tuple(tuple(x) for x in record['signature'])
      call = _C.KernelCall([_decode_argument(x, s) for x, s in zip(record['arguments'], signature)], values)
      request = replace(prototype, call=call, key=(prototype.operator._handle, record['key']))
      if shared_queue:
        batch_key = digest((payload['parallelism'], key, record.get('specialization', record['key'])))
        queues.setdefault(roots[key], {}).setdefault(batch_key, []).append(request)
      else:
        selected.append(request)
  return tuple(selected), tuple(sorted(active)), bool(stealable), queue_token, queues
