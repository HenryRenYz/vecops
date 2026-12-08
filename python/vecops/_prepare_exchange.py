# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Address-free preparation requests; executable handles stay process local."""
from dataclasses import replace
import json
import os
from pathlib import Path
import platform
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


def operator_key(operator, *, cache_domain=None):
  declaration = declaration_for(operator)
  if declaration is None:
    return None
  try:
    identity = _artifact_declaration(declaration)
  except ValueError:
    return None
  compiler = declaration.compiler
  return digest(('prepare-operator-v1', cache_domain or platform.node(), *identity,
      str(compiler.cache_dir), str(compiler.cache_mode)))


def _cache_roots(declaration):
  artifact_root = str(declaration.compiler.cache_dir)
  if isinstance(declaration, DeferredOperator):
    return artifact_root, str(declaration.lowering.source_root)
  return (artifact_root,)


def _remove_witness(path):
  with suppress(OSError):
    path.unlink(missing_ok=True)


def shared_cache_domains(requests, rank, exchange):
  """Prove shared artifact-directory visibility before moving work off host.

  A path string can name separate node-local storage. Every participant
  publishes a fresh file inside each cache root it can build into. Ranks may
  share ownership only when they see the same set of witnesses, including
  their own. The files exist only for these two collectives.
  """
  roots = set()
  for request in requests:
    declaration = declaration_for(request.operator)
    if declaration is not None and declaration.compiler.cache_mode == _C.ArtifactCacheMode.read_write:
      roots.update(_cache_roots(declaration))
  with ExitStack() as witnesses:
    published = {}
    for root in sorted(roots):
      try:
        Path(root).mkdir(parents=True, exist_ok=True)
        token = os.urandom(16).hex()
        with tempfile.NamedTemporaryFile(mode='wb', dir=root, prefix='.prepare-owner-', delete=False) as file:
          path = Path(file.name)
          witnesses.callback(_remove_witness, path)
          file.write(token.encode())
          file.flush()
          os.fsync(file.fileno())
        # Announce a closed file so a remote client can observe the bytes
        # under close-to-open consistency on network filesystems.
        published[root] = [path.name, token]
      except OSError:
        continue
    all_witnesses = exchange(published)
    observations = {}
    for root in published:
      visible = []
      for peer, entries in enumerate(all_witnesses):
        if root not in entries:
          continue
        name, token = entries[root]
        if not name.startswith('.prepare-owner-') or name != Path(name).name:
          continue
        with suppress(OSError):
          with (Path(root) / name).open('rb') as witness:
            if witness.read(33) == token.encode():
              visible.append(peer)
      if rank in visible:
        observations[root] = visible
    agreed = exchange(observations)

  return {root: ('shared-cache-v1', root, tuple(visible))
          for root, visible in observations.items()
          if any(peer != rank and agreed[peer].get(root) == visible for peer in visible)}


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


def _artifact_request_key(declaration, call):
  """Key for raw resolution, whose native execution context is always null."""
  specialization = _C.bind_kernel_call(declaration.kernel_def._native(), call)['specialization_key']
  return digest(('native-artifact-request-v1', _artifact_declaration(declaration), specialization))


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
    # BuildSession gives the explicit precompile pool precedence. It may
    # describe a rank-local or a shared pool. Check it against the actual
    # launch grant here and against every peer's grant during the exchange.
    cpus = compiler_cpus(os.sched_getaffinity(0),
                         configured=os.environ.get('VECOPS_PRECOMPILE_CPU_LIST') or None)
    host = _cpu_namespace()
  except (OSError, ValueError):
    return None
  return dict(host=host, cpus=cpus, jobs=min(session.parallelism, len(cpus))) if cpus and host else None


def _parallel_build_sizes(gathered):
  used_by_host = {}
  sizes = []
  for payload in gathered:
    grant = payload.get('build_grant')
    if not isinstance(grant, dict):
      return ()
    host, cpus, jobs = (grant.get(key) for key in ('host', 'cpus', 'jobs'))
    if not isinstance(host, str) or not host:
      return ()
    used = used_by_host.setdefault(host, set())
    if (not isinstance(cpus, list) or any(type(cpu) is not int or cpu < 0 for cpu in cpus)
        or type(jobs) is not int or not 0 < jobs <= len(cpus)
        or len(set(cpus)) != len(cpus) or not used.isdisjoint(cpus)):
      return ()
    used.update(cpus)
    sizes.append(jobs)
  return tuple(sizes) if len(sizes) > 1 else ()


def _assign_owners(gathered, build_sizes):
  eligible = {}
  for rank, payload in enumerate(gathered):
    if payload['version'] != 1:
      raise ValueError('incompatible preparation exchange version')
    for key in payload['operators']:
      eligible.setdefault((payload['parallelism'], key), []).append(rank)
  if not build_sizes:
    return {key: ranks[0] for key, ranks in eligible.items()}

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
    owner = min(eligible[key], key=lambda rank: (loads[rank] / build_sizes[rank], rank))
    owners[key] = owner
    loads[owner] += len(requests.get(key, ()))
  return owners


def exchange_requests(requests, rank, exchange, execution_parallelism, *, build_grant=None,
                      cache_domains=None):
  """Assign one builder per shared missing specialization.

  ``exchange`` must return one JSON-compatible record per rank in rank order.
  Uneven shapes are transferred only to a process with the exact same declared
  operator, build policy, cache namespace and execution parallelism. Unknown
  declarations are retained on their originating process. No tensor payload,
  native pointer, pickle of an Operator, or executable plan is exchanged.
  """
  local = {}
  records = []
  private = []
  cache_domains = cache_domains or {}
  for request in requests:
    handle = request.operator._handle
    if handle not in local:
      declaration = declaration_for(request.operator)
      key = None
      if declaration is not None and declaration.compiler.cache_mode == _C.ArtifactCacheMode.read_write:
        domains = tuple(cache_domains.get(root) for root in _cache_roots(declaration))
        key = operator_key(request.operator, cache_domain=domains if all(domains) else None)
      local[handle] = (key, request)
    key, _ = local[handle]
    if key is None:
      private.append(request)
      continue
    signature = request.key[1]
    values = [(name, ('dtype', int(value)) if isinstance(value, _C.DType) else ('int', value))
              for name, value in request.call.values.items()]
    arguments = tuple(_encode_argument(x) for x in request.call.arguments.values)
    records.append(dict(operator=key, signature=signature, values=values, arguments=arguments,
                        key=digest((key, signature, values))))
  shared = {key: request for key, request in local.values() if key is not None}
  if build_grant is not None:
    for key, request in local.values():
      declaration = declaration_for(request.operator)
      if key is None or declaration.compiler.cache_mode != _C.ArtifactCacheMode.read_write or (
          'VECOPS_BUILD_CPU_LIST' in declaration.compiler.environment):
        build_grant = None
        break
  gathered = exchange(dict(version=1, parallelism=execution_parallelism,
                          operators=list(shared), requests=records, private=bool(private),
                          build_grant=build_grant))
  if not gathered or not 0 <= rank < len(gathered):
    raise ValueError('invalid preparation exchange rank order')
  build_sizes = _parallel_build_sizes(gathered)
  owners = _assign_owners(gathered, build_sizes)
  selected = list(private)
  active = {r for r, payload in enumerate(gathered) if payload['private']}
  seen = set()
  for payload in gathered:
    for record in payload['requests']:
      owner = owners[(payload['parallelism'], record['operator'])]
      active.add(owner)
      token = (payload['parallelism'], record['key'])
      if owner != rank or token in seen:
        continue
      seen.add(token)
      prototype = shared[record['operator']]
      values = {k: _C.DType(v) if kind == 'dtype' else v for k, (kind, v) in record['values']}
      signature = tuple(tuple(x) for x in record['signature'])
      call = _C.KernelCall([_decode_argument(x, s) for x, s in zip(record['arguments'], signature)], values)
      selected.append(replace(prototype, call=call, key=(prototype.operator._handle, record['key'])))
  return tuple(selected), tuple(sorted(active)), bool(build_sizes)
