# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Conservative JSON recipes for an application's validated discovery cache.

This module does not decide whether model tracing can be skipped. Its caller
must attest model code, state structure, inputs and execution configuration.
Restoration validates the operator/compiler byte inputs at the job's cache root.
"""
import json
import re
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from . import _C
from ._compiler import Compiler, _CACHE_MODES
from ._generated_sources import GeneratedSources
from ._identity import compiler_identity
from ._operator import DeferredOperator, Operator, declaration_for
from ._prepare_exchange import _definition_key, _encode_argument, _decode_argument


_COMPILER_FIELDS = ('target','cc','cxx','cmake','generator','pch','jobs','output','environment',
                    'cache_namespace','include_dirs','cflags','library_dirs','libraries','ldflags')


def _compiler_record(compiler):
  result = {key:getattr(compiler,key) for key in _COMPILER_FIELDS}
  result.update(cache_mode=next(key for key,value in _CACHE_MODES.items() if value==compiler.cache_mode))
  for key in ('cc','cxx','cmake'):
    if result[key] is not None:result[key]=str(result[key])
  for key in ('include_dirs','library_dirs'):
    result[key]=list(map(str,result[key]))
  return dict(kwargs=result,cwd=str(compiler.definition_cwd),identity=compiler_identity(compiler),
              vector_state=compiler.vector_state.env_token, translation_flags=compiler._translation_unit_cflags,
              inventory_excludes=list(map(str,compiler._source_include_inventory_excludes)))


def export_requests(collector, *, native_only=False):
  from . import _schema_bridge as bridge
  from ._installed_kernels import installed_declaration
  operators,handles,requests = [],{},[]
  for request in collector.requests:
    handle=request.operator._handle
    if handle not in handles:
      declaration=declaration_for(request.operator)
      installed=installed_declaration(request.operator)
      if declaration is None and installed is None:
        raise ValueError('raw operator declaration is not persistently relocatable')
      if installed is not None:
        record=dict(installed_kernel=installed.key, installation=installed.installation, digest=installed.digest)
      else:
        if isinstance(declaration, DeferredOperator):
          if declaration._resolved is None:
            raise ValueError('cannot publish a discovery recipe before lowering')
          declaration=declaration._resolved
        record=dict(definition=_definition_key(declaration.kernel_def))
        if not native_only:
          record.update(compiler=_compiler_record(declaration.compiler), recipe_id=declaration._recipe_id,
                        dependencies=list(map(str,declaration._dependencies)), source_identity=declaration._source_identity)
          if bundle := declaration._generated_sources:
            record['generated'] = dict(location=bundle.location, files=bundle.files)
          else:
            record['source'] = str(declaration.source)
            record['translation_units'] = list(map(str, declaration._translation_units))
            record['relocatable'] = (declaration._source_is_absolute
                and declaration.compiler.definition_relocatable
                and all(Path(path).is_absolute() for path in declaration._dependencies))
      record['bridges'] = []
      for registration in bridge._registrations.values():
        if (registration.operator._handle != handle
            and registration.declaration is not request.operator
            and registration.preparation_operator is not request.operator):continue
        # Every entry here is attached to the validated, persistently
        # reconstructible source Operator above. Namespace spelling is not an
        # ownership proof (AF3 peer kernels have their own namespace).
        if registration.implementation is None:
          raise ValueError(f'Torch bridge implementation is process-local: {registration.library}::{registration.name}')
        record['bridges'].append(dict(library=registration.library,name=registration.name,
            spec_order=registration.spec_order, _implementation=registration.implementation))
      handles[handle]=len(operators);operators.append(record)
    if native_only:
      requests.append(dict(operator=handles[handle]))
      continue
    values=[(name,('dtype',int(value)) if isinstance(value,_C.DType) else ('int',value))
            for name,value in request.call.values.items()]
    requests.append(dict(operator=handles[handle],name=request.name,phase=request.phase,
        signature=request.key[1],values=values,
        arguments=[_encode_argument(x) for x in request.call.arguments.values]))
  return dict(version=8,operators=operators,requests=requests)


def export_native_manifest(collector, packet):
  """Record the exact DSOs accepted by normal preparation for this workload."""
  import torch

  from ._compiler import default_cache_dir, cached_artifact_execution
  from ._operator import native_operator
  from ._artifact_identity import preparation_proofs, record_observation, verify

  root = (default_cache_dir() / 'artifacts').resolve()
  operators = packet['operators']
  libraries = [{} for _ in operators]
  proofs = preparation_proofs()
  workers = torch.get_num_threads()
  with cached_artifact_execution():
    for request, row in zip(collector.requests, packet['requests'], strict=True):
      index = row['operator']
      record = operators[index]
      if not record['bridges']:
        # An unregistered eager consumer needs its original Python declaration.
        return None
      if 'installed_kernel' in record:
        continue
      artifact = native_operator(request.operator)._resolve_artifact(request.call, workers)
      path = artifact.artifact_path.resolve()
      if not path.is_relative_to(root):
        return None
      proof = proofs.get(path)
      if proof is None:
        proof = proofs[path] = verify(path)
      else:
        record_observation('export-reuse')
      proof.check_path(path)
      # Export the digest of the version we admitted. Hashing a replacement
      # would bless bytes that the already loaded executable never used.
      target = [str(path.relative_to(root)), proof.checksum]
      if libraries[index].setdefault(artifact.specialization_key, target) != target:
        return None
  return dict(version=1, workers=workers, libraries=libraries, requests=len(packet['requests']))


class NativeManifestInUse(ValueError):
  """Another prepared workload already owns a required Torch registration."""


def load_native_manifest(packet, manifest, *, required_bridges=None, shared_proofs=None):
  """Stage verified runtime owners without constructing compiler requests."""
  if packet.get('version') != 8:
    raise ValueError('unsupported native discovery recipe version')
  import torch

  from . import _schema_bridge as bridge
  from ._compiler import default_cache_dir
  from ._installed_kernels import installed_kernel
  from ._artifact_identity import preparation_proofs, record_observation, verify_batch

  if (manifest['version'] != 1 or manifest['workers'] != torch.get_num_threads()
      or manifest['requests'] != len(packet['requests'])):
    raise ValueError('native manifest execution contract changed')
  root = (default_cache_dir() / 'artifacts').resolve()
  registrations = {}
  files = preparation_proofs()
  from ._installation import runtime_cache_identity
  installation = runtime_cache_identity()
  selected_rows = []
  entries = []
  for record, libraries in zip(packet['operators'], manifest['libraries'], strict=True):
    bridges = [item for item in record['bridges'] if required_bridges is None
               or (item['library'], item['name']) in required_bridges]
    if bridges:
      selected_rows.append((record, libraries, bridges))
      if 'installed_kernel' not in record:
        entries.extend(libraries.values())
  resolved = verify_batch(root, entries, files, shared_proofs or {})
  for record, libraries, bridges in selected_rows:
    existing = {}
    for item in bridges:
      key = item['library'], item['name']
      if key in registrations or key in existing:
        raise ValueError(f'duplicate native manifest bridge {"::".join(key)}')
      previous = bridge._registrations.get(key)
      order = item['spec_order']
      if previous is not None and (previous.spec_order != (None if order is None else tuple(order))
                                   or previous.implementation != item['_implementation']):
        raise NativeManifestInUse(f'native manifest bridge contract changed for {"::".join(key)}')
      existing[key] = previous
    contract = None
    artifacts = ()
    if 'installed_kernel' in record:
      selected = installed_kernel(record['installed_kernel'])
      if (selected is None or selected.installation != record['installation']
          or selected.digest != record['digest']):
        raise ValueError('native manifest requires its original installed kernels')
      operator, definition, compiler = selected.operator, selected.definition, selected.compiler
      if any(old is not None and old.operator is not operator for old in existing.values()):
        raise NativeManifestInUse('native manifest cannot replace a live installed bridge')
    else:
      if not libraries:
        raise ValueError('native manifest is missing executable specializations')
      paths, verified = {}, {}
      for specialization, (relative, checksum) in libraries.items():
        path = resolved[relative]
        proof = files[path]
        proof.check_path(path)
        if checksum != proof.checksum:
          raise ValueError(f'native manifest artifact identity changed: {relative}')
        paths[specialization] = path
        verified[specialization] = proof
      # The content check above also applies to existing live dispatchers.
      # A subset may reuse an operator, but no specialization may be added
      # to or replaced on an active bridge.
      contract = (installation, manifest['workers'], json.dumps(record['definition'], sort_keys=True),
                  frozenset((name, paths[name], proof.checksum) for name, proof in verified.items()))
      live = None
      for key, previous in existing.items():
        if previous is None:
          continue
        prior = previous.manifest_contract
        if (not prior or prior[:-1] != contract[:-1] or not contract[-1] <= prior[-1]
            or not previous.manifest_artifacts):
          raise NativeManifestInUse(f'native manifest cannot replace live bridge {"::".join(key)}')
        live = previous
      if live is not None:
        operator, definition, compiler = live.operator, live.kernel_def, live.compiler
        artifacts = live.manifest_artifacts
        record_observation('operator-reuse')
      else:
        definition = _restore_definition(record['definition'])
        owners = []
        for specialization, proof in verified.items():
          path = paths[specialization]
          executable = proof.executable
          if executable is None:
            executable = _C.Executable.load(str(path))
            proof.check_path(path)
            files[path] = replace(proof, executable=executable)
          if executable.operator_name != definition.name or executable.specialization_key != specialization:
            raise ValueError(f'native manifest artifact identity changed: {path}')
          owners.append(executable)
        operator = _C.Operator._from_installed(definition, paths)
        compiler = SimpleNamespace(cache_mode=_C.ArtifactCacheMode.cache_only, cache_dir=root)
        artifacts = tuple(owners)
    for item in bridges:
      key = item['library'], item['name']
      registration = existing[key]
      if registration is None:
        registration = bridge._make_registration(
            *key, operator, definition, compiler, item['spec_order'], None, item['_implementation'])
        registration.manifest_artifacts = artifacts
        registration.manifest_contract = contract
      registrations[key] = registration
  if required_bridges is not None and registrations.keys() != required_bridges:
    raise ValueError('native manifest is missing required bridges')
  return registrations


def share_native_verification(manifest, rank, exchange):
  """Share content verification only for files protected by filesystem verity.

  Peers still measure the protected identity when opening the file and load
  their own executable. Mutable cache entries take the ordinary local path.
  """
  from ._artifact_identity import verify, verity_identity
  from ._compiler import default_cache_dir

  root = (default_cache_dir() / 'artifacts').resolve()
  candidates = {}
  if manifest is not None:
    try:
      for libraries in manifest['libraries']:
        for relative, checksum in libraries.values():
          key = relative, checksum
          if key in candidates:
            continue
          path = (root / relative).resolve()
          if not path.is_relative_to(root) or (identity := verity_identity(path)) is None:
            # A manifest with mixed or mutable storage is checked locally.
            raise ValueError('native manifest does not have a protected generation')
          candidates[key] = identity
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
      candidates.clear()
  presence = exchange('compile.verified-cache.presence', bool(candidates))
  if sum(presence) < 2:
    return {}
  # A measured verity digest proves content equality even across separate
  # read-only mounts. No writable cache witness is required.
  advertised = [[*key, *identity] for key, identity in sorted(candidates.items())]
  advertisements = exchange('compile.verified-cache.advertise', advertised)
  by_identity = {}
  for peer, rows in enumerate(advertisements):
    for row in rows:
      by_identity.setdefault(tuple(row), []).append(peer)
  verified = []
  assigned = 0
  for row, peers in sorted(by_identity.items()):
    if len(peers) < 2:
      continue
    owner = peers[assigned % len(peers)]
    assigned += 1
    if owner == rank:
      relative, checksum, algorithm, digest = row
      try:
        path = (root / relative).resolve()
        identity = algorithm, digest
        if not path.is_relative_to(root):
          continue
        verify(path, checksum, required_verity=identity)
        verified.append(row)
      except (OSError, ValueError):
        pass  # The consumers retry full local verification.
  shared = {}
  for peer, rows in enumerate(exchange('compile.verified-cache.proofs', verified)):
    for relative, checksum, algorithm, digest in rows:
      key, identity = (relative, checksum), (algorithm, digest)
      if candidates.get(key) == identity and peer in by_identity.get((*key, *identity), ()):
        shared[key] = identity
  return shared


def _restore_definition(record):
  name,parameters,values,runtime_parallelism=record
  def bound(value):return value[1]
  def expression(value):
    kind=value[0]
    if kind=='const':
      return _C.DimensionExpr.const_symbol(value[1]) if value[1] else _C.DimensionExpr.literal(value[3])
    if kind=='dynamic':
      if not value[1]:raise ValueError('persisted runtime expression needs a named symbol')
      return _C.DimensionExpr.runtime_symbol(value[1])
    method={'add':'add','sub':'sub','mul':'mul','floordiv':'floordiv','ceildiv':'ceildiv',
            'mod':'mod','min':'minimum','max':'maximum'}[kind]
    return getattr(_C.DimensionExpr,method)(expression(value[1]),expression(value[2]))
  def dimension(value):
    if value[0]=='expression':return _C.DimensionDef.expression(expression(value[1]))
    kind,symbol,fixed,alignment,low,high=value
    kind=kind.split('.')[-1]
    if kind=='fixed':return _C.DimensionDef(fixed)
    if kind=='symbol':return _C.DimensionDef(symbol)
    if kind=='const':return _C.DimensionDef.constant()
    if kind=='dynamic':
      return (_C.DimensionDef.named_dynamic(symbol,bound(alignment),bound(low),bound(high)) if symbol else
              _C.DimensionDef.dynamic(bound(alignment),bound(low),bound(high)))
    raise ValueError('unsupported persisted dimension expression')
  inputs=[]
  for parameter in parameters:
    if parameter[0]=='tensor':
      _,key,shape,strides,symbol,dtype,anonymous,access,optional,device,index=parameter
      inputs.append(_C.TensorDef(key,list(map(dimension,shape)),list(map(dimension,strides)),
          dtype=None if anonymous else symbol or _C.DType(dtype),optional=optional,
          access=getattr(_C.TensorAccess,access.split('.')[-1]),device_type=device,device_index=index))
    else:
      _,key,dtype,default=parameter
      inputs.append(_C.ValueDef(key,_C.DType(dtype),None if default is None else default[1]))
  definition=_C.KernelDef(name,inputs,{key:getattr(_C.SpecializationType,value.split('.')[-1])for key,value in values})
  definition.runtime_parallelism=runtime_parallelism
  definition.validate()
  return definition


class DeclarationPool:
  """Immutable parts of recipes restored during one discovery transaction."""

  def __init__(self):
    self.compilers = {}
    self.bundles = {}
    self.definitions = {}


def restore_requests(collector,payload,*,cache_dir=None,build_dir=None,staged=None,pool=None):
  """Recreate operators under the current byte attestation, without execution."""
  from ._installed_kernels import installed_kernel
  from ._precompile import CompileRequest
  from ._schema_bridge import register_torch_operator
  if payload.get('version')!=8:raise ValueError('unsupported discovery recipe version')
  declarations=[]
  operators=[]
  from ._arm_vector_state import get_vector_state
  from ._compiler import _toolchain_environment_key
  import os
  pool = pool or DeclarationPool()
  compilers, bundles, definitions = pool.compilers, pool.bundles, pool.definitions
  cwd = Path.cwd().resolve()
  context = (cwd, cache_dir, build_dir, get_vector_state(), _toolchain_environment_key(os.environ),
             tuple(os.environ.get(k) for k in ('CC', 'CXX', 'CMAKE', 'VECOPS_TARGET_ARCH',
                   'VECOPS_TOOLCHAIN_BASE', 'VECOPS_CACHE_DIR', 'VECOPS_BUILD_DIR', 'HOME')))
  for record in payload['operators']:
    if 'installed_kernel' in record:
      selected=installed_kernel(record['installed_kernel'])
      if (selected is None or selected.installation!=record['installation'] or selected.digest!=record['digest']):
        raise ValueError('discovery requires its original installed kernel artifacts')
      declarations.append(selected)
      operators.append((selected.operator,None))
      for registration in record['bridges']:
        register_torch_operator(operator=selected.operator,kernel_def=selected.definition,
                                compiler=selected.compiler,_staged=staged,**registration)
      continue
    policy=record['compiler']
    generated=record.get('generated')
    if generated is None and cwd != Path(policy['cwd']) and not record.get('relocatable'):
      raise ValueError('discovery request depends on its compiler definition directory')
    # A restored declaration owns an immutable snapshot. Only byte-identical
    # complete policies share it, within this restoration (never process-wide).
    policy_key=json.dumps((policy, generated is not None),sort_keys=True,separators=(',',':'),allow_nan=False)
    policy_key = context, policy_key
    compiler=compilers.get(policy_key)
    if compiler is None:
      compiler=Compiler(**policy['kwargs'],cache_dir=cache_dir,build_dir=build_dir).snapshot()
      compiler._translation_unit_cflags = tuple(policy['translation_flags'])
      compiler._source_include_inventory_excludes=tuple(
          cwd if generated is not None and Path(x)==Path(policy['cwd']) else Path(x)
          for x in policy['inventory_excludes'])
      if compiler.vector_state.env_token!=policy['vector_state'] or compiler_identity(compiler)!=policy['identity']:
        raise ValueError('discovery compiler input identity changed')
      compilers[policy_key]=compiler
    definition_key = json.dumps(record['definition'], separators=(',', ':'))
    definition = definitions.get(definition_key)
    if definition is None:
      native = _restore_definition(record['definition'])
      definition = SimpleNamespace(name=native.name, parameters=native.inputs,
          _native=lambda native=native:native, _discovery_key=record['definition'])
      definitions[definition_key] = definition
    native = definition._native()
    bundle=None
    if generated is not None:
      location=generated['location']
      if not re.fullmatch(r'[0-9a-f]{64}', location):
        raise ValueError('invalid generated source location in the discovery recipe')
      directory = compiler.cache_dir.parent / 'dsl-sources' / location
      if directory not in bundles:
        bundles[directory] = GeneratedSources.load(directory)
      bundle = bundles[directory]
      if bundle.files!=tuple(map(tuple,generated['files'])):
        raise ValueError('discovery generated source manifest changed')
      source,*units=bundle.paths
    else:
      source,units=record['source'],record['translation_units']
    declaration=Operator(source,definition,compiler,recipe_id=record['recipe_id'],
                         dependencies=record['dependencies'],translation_units=units,
                         build_identity=policy['identity'],_generated_sources=bundle)
    if declaration._source_identity!=record['source_identity']:
      raise ValueError('discovery operator source inputs changed')
    declarations.append(declaration)
    operators.append((declaration.native,str(declaration.source)))
    for registration in record['bridges']:
      register_torch_operator(operator=declaration.native,kernel_def=native,compiler=declaration.compiler,
                              source=str(declaration.source),_staged=staged,**registration)
  pending=[]
  for record in payload['requests']:
    operator,source=operators[record['operator']]
    values={key:_C.DType(value) if kind=='dtype' else value for key,(kind,value)in record['values']}
    def tuples(value):return tuple(map(tuples,value)) if isinstance(value,(list,tuple)) else value
    signature=tuples(record['signature'])
    # Runtime scalar payloads are not specialization keys, exactly as in live
    # collection; tensor argument geometry remains part of the request key.
    key=(operator._handle,signature,tuple((key,str(value))for key,value in values.items()))
    call=_C.KernelCall([_decode_argument(x,s)for x,s in zip(record['arguments'],signature)],values)
    pending.append(CompileRequest(operator,call,key,record['name'],source,record['phase']))
  collector._restored_declarations=declarations
  for request in pending:collector.add(request)
  return pending
