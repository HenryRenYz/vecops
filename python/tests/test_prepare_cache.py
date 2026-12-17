# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Discovery recipes round-trip schemas and reject modified byte dependencies."""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import vecops
import vecops.language as T
from vecops import _prepare_cache as cache
from vecops._prepare_exchange import _definition_key,operator_key
from vecops._precompile import CompileRequestCollector,maybe_collect_call,collect_compile_requests


def test_schema_expression_roundtrip_is_address_free():
  n=T.dynamic(lower=0);n.bind_name('N')
  definition=vecops.KernelDef('expression',[vecops.TensorDef('x',(n,3),(n*3,1),dtype='Type')])
  key=_definition_key(definition)
  restored=cache._restore_definition(json.loads(json.dumps(key)))
  assert restored.inputs[0].strides[0].kind==vecops._C.DimensionKind.expression
  assert restored.values==definition._native().values


@pytest.mark.parametrize('custom_namespace',[False,True])
def test_request_restore_preserves_metadata_and_rejects_header_edit(tmp_path,monkeypatch,custom_namespace):
  monkeypatch.setattr(cache,'compiler_identity',lambda _:'fixture-build')
  header=tmp_path/'dependency.h';header.write_text('before')
  source=tmp_path/'kernel.cpp';source.write_text('#include "dependency.h"\n')
  compiler=vecops.Compiler(target='Scalar',cache_mode='cache-only',cache_dir=tmp_path/'cache')
  definition=vecops.KernelDef('copy',[
      vecops.TensorDef('x',[vecops.Dynamic(1,0)],[1],dtype=vecops.float32),
      vecops.TensorDef('y',[vecops.Dynamic(1,0)],[1],dtype=vecops.float32,access=vecops.TensorAccess.output)])
  operator=vecops.Operator(source,definition,compiler,recipe_id='copy',build_identity='fixture-build')
  if custom_namespace:
    from vecops import _schema_bridge
    monkeypatch.setattr(_schema_bridge,'_registrations',{})
    _schema_bridge.register_torch_operator('vecops_test_restore_namespace','copy',
        operator.native,definition._native(),compiler=operator.compiler,source=str(source))
  with collect_compile_requests()as collector:
    maybe_collect_call(operator.native,definition._native(),
        [vecops.TensorMeta((7,),dtype='float32'),vecops.TensorMeta((7,),dtype='float32')],{},source=str(source))
  payload=json.loads(json.dumps(cache.export_requests(collector)))
  # Distinct operators can use one complete frozen compiler policy.
  second=json.loads(json.dumps(payload['operators'][0]))
  second['recipe_id']='copy-second'
  second['bridges']=[]
  payload['operators'].append(second)
  request=json.loads(json.dumps(payload['requests'][0]));request['operator']=1
  payload['requests'].append(request)
  constructors=[]
  original=cache.Compiler
  def construct(**kwargs):
    constructors.append(kwargs)
    return original(**kwargs)
  monkeypatch.setattr(cache,'Compiler',construct)
  restored=CompileRequestCollector();cache.restore_requests(restored,payload,cache_dir=compiler.cache_dir)
  assert len(constructors)==1
  assert restored._restored_declarations[0].compiler is restored._restored_declarations[1].compiler
  request=restored.requests[0]
  assert tuple(request.call.arguments.values[0].sizes)==(7,)
  assert request.call.arguments.values[1].writable
  assert operator_key(request.operator, cache_domain='local') == operator_key(operator.native, cache_domain='local')
  payload['operators'][1]['compiler']['kwargs']['cflags']=['-O1']
  constructors.clear()
  cache.restore_requests(CompileRequestCollector(),payload,cache_dir=compiler.cache_dir)
  assert len(constructors)==2
  header.write_text('changed same dependency')
  with pytest.raises(ValueError,match='source inputs changed'):
    cache.restore_requests(CompileRequestCollector(),payload,cache_dir=compiler.cache_dir)


def test_native_manifest_loads_artifacts_without_recreating_requests(tmp_path, monkeypatch):
  import torch
  from vecops import _schema_bridge
  from vecops._watch import content_hash

  monkeypatch.setenv('VECOPS_CACHE_DIR', str(tmp_path))
  monkeypatch.setattr(_schema_bridge, '_registrations', {})
  library = tmp_path / 'artifacts' / 'kernel.so'
  library.parent.mkdir()
  library.write_bytes(b'known library')
  definition = vecops.KernelDef('copy', [
      vecops.TensorDef('x', [4], [1], dtype=vecops.float32)])
  source = tmp_path / 'kernel.cpp'
  source.write_text('// source fixture\n')
  compiler = vecops.Compiler(target='Scalar', cache_mode='cache-only', cache_dir=tmp_path / 'artifacts')
  operator = vecops.Operator(source, definition, compiler, build_identity='fixture-build')
  _schema_bridge.register_torch_operator('vecops_test_manifest', 'copy', operator.native,
                                        definition._native(), compiler=operator.compiler)
  with collect_compile_requests() as collector:
    maybe_collect_call(operator.native, definition._native(), [vecops.TensorMeta((4,), dtype=vecops.float32)], {})
  packet = json.loads(json.dumps(cache.export_requests(collector, native_only=True)))
  _schema_bridge._registrations.clear()
  manifest = {'version': 1, 'workers': torch.get_num_threads(), 'requests': 1,
              'libraries': [{'spec': ['kernel.so', content_hash(library)]}]}
  loads = []

  def load(path):
    loads.append(Path(path))
    return SimpleNamespace(operator_name='copy', specialization_key='spec')

  def unexpected(*args, **kwargs):
    pytest.fail('warm manifest attempted to construct a compiler or build request')

  monkeypatch.setattr(cache, 'Compiler', unexpected)
  monkeypatch.setattr(cache, 'restore_requests', unexpected)
  monkeypatch.setattr(cache._C.Executable, 'load', staticmethod(load))
  for invalid in ({key: value for key, value in packet.items() if key != 'version'},
                  dict(packet, version=packet['version'] - 1)):
    with pytest.raises(ValueError, match='unsupported native discovery recipe version'):
      cache.load_native_manifest(invalid, manifest)
  assert not loads
  staged = cache.load_native_manifest(packet, manifest)
  assert loads == [library]
  assert not _schema_bridge._registrations
  _schema_bridge.publish_manifest_registrations(staged)
  assert _schema_bridge._registrations == staged
  library.write_bytes(b'changed artifact')
  with pytest.raises(ValueError, match='artifact changed'):
    cache.load_native_manifest(packet, manifest)
  assert loads == [library]


@pytest.mark.parametrize('replacement', ['rewrite', 'rename', 'symlink'])
def test_native_proof_rejects_replaced_file_version(tmp_path, replacement):
  from vecops._artifact_identity import verify

  path = tmp_path / 'kernel.so'
  target = tmp_path / 'first.so'
  target.write_bytes(b'first')
  if replacement == 'symlink':
    path.symlink_to(target)
  else:
    target.replace(path)
  proof = verify(path)
  original = path.stat()
  if replacement == 'rewrite':
    path.write_bytes(b'other')
  else:
    changed = tmp_path / 'second.so'
    changed.write_bytes(b'other')
    if replacement == 'rename':
      changed.replace(path)
    else:
      path.unlink()
      path.symlink_to(changed)
  os.utime(path, ns=(original.st_atime_ns, original.st_mtime_ns))
  with pytest.raises(ValueError, match='artifact replaced'):
    proof.check_path(path)
  with pytest.raises(ValueError, match='artifact changed'):
    verify(path, proof.checksum)


def test_shared_proof_requires_matching_protection_on_opened_file(tmp_path, monkeypatch):
  from vecops import _artifact_identity

  path = tmp_path / 'kernel.so'
  path.write_bytes(b'library')
  expected = _artifact_identity.verify(path).checksum
  protection = (1, 'known')
  monkeypatch.setattr(_artifact_identity, '_verity', lambda stream: protection)
  assert _artifact_identity.verify(path, expected, shared=protection).checksum == expected

  def other_protection(stream):
    assert stream.read() == b'changed'
    stream.seek(0)
    return (1, 'other')

  path.write_bytes(b'changed')
  monkeypatch.setattr(_artifact_identity, '_verity', other_protection)
  with pytest.raises(ValueError, match='artifact changed'):
    _artifact_identity.verify(path, expected, shared=protection)
  with pytest.raises(ValueError, match='protection changed'):
    _artifact_identity.verify(path, expected, required_verity=protection)


@pytest.mark.parametrize('visible', [True, False])
def test_native_proof_sharing_by_verity_without_writable_witness(tmp_path, monkeypatch, visible):
  from concurrent.futures import ThreadPoolExecutor
  from threading import Barrier, local

  from vecops import _artifact_identity

  stores = [tmp_path / 'first', tmp_path / ('first' if visible else 'second')]
  relative = 'kernel.so'
  contents = b'library'
  for store in set(stores):
    (store / 'artifacts').mkdir(parents=True)
    (store / 'artifacts' / relative).write_bytes(contents)
  protection = (1, 'protected')
  digest = _artifact_identity.verify(stores[0] / 'artifacts' / relative).checksum
  manifest = dict(libraries=[{'spec': (relative, digest)}])
  monkeypatch.setattr(_artifact_identity, '_verity', lambda _stream: protection)

  worker = local()
  monkeypatch.setattr('vecops._compiler.default_cache_dir', lambda: worker.store)
  exchanges = [None, None]
  barrier = Barrier(len(stores), timeout=5)

  def check(rank, store):
    worker.store = store

    def gather(_phase, value):
      exchanges[rank] = value
      barrier.wait()
      result = list(exchanges)
      barrier.wait()
      return result

    return cache.share_native_verification(manifest, rank, gather)

  with ThreadPoolExecutor(max_workers=2) as pool:
    pending = [pool.submit(check, rank, store) for rank, store in enumerate(stores)]
    result = [job.result() for job in pending]
  expected = {(relative, digest): protection}
  assert result == [expected, expected]


def test_pointwise_policy_uses_same_runtime_identity_before_and_after_manifest(monkeypatch):
  from vecops import _installation
  from vecops import BuildSession
  from vecops.graph import _pointwise_recipe

  # Cold recording would ordinarily compute a full source identity. After
  # the manifest binds, the session can use the narrower receipt identity.
  monkeypatch.setattr(_installation, 'runtime_cache_identity',
      lambda: ('format', 'installation', 'installed-runtime', 'generation'))
  with BuildSession(reuse_sdk=False) as session:
    cold = _pointwise_recipe._policy(8, 'vector-state', False, False, ('registry',))
    session.manifest_implementation = 'installed-runtime'
    warm = _pointwise_recipe._policy(8, 'vector-state', False, False, ('registry',))
  assert cold == warm
  assert cold[5] == 'installed-runtime'
