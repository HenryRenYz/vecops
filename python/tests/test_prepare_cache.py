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
  for variable in ('CFLAGS', 'CPPFLAGS', 'CXXFLAGS', 'LDFLAGS', 'CPATH', 'C_INCLUDE_PATH',
                   'CPLUS_INCLUDE_PATH', 'LIBRARY_PATH', 'LD_LIBRARY_PATH', 'COMPILER_PATH',
                   'PKG_CONFIG_PATH', 'CMAKE_TOOLCHAIN_FILE'):
    monkeypatch.delenv(variable, raising=False)
  monkeypatch.setenv('PATH', os.defpath)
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
  elsewhere = tmp_path / 'submission'
  elsewhere.mkdir()
  monkeypatch.chdir(elsewhere)
  assert all(record['relocatable'] for record in payload['operators'])
  if custom_namespace:
    # A peer may reject its restore after this one has reconstructed all
    # source requests. No registration may escape until the group accepts.
    _schema_bridge._registrations.clear()
    staged = {}
    cache.restore_requests(CompileRequestCollector(), payload, cache_dir=compiler.cache_dir, staged=staged)
    assert not _schema_bridge._registrations
    _schema_bridge.publish_restored_registrations(staged)
    assert set(_schema_bridge._registrations) == {('vecops_test_restore_namespace', 'copy')}
  else:
    cache.restore_requests(CompileRequestCollector(), payload, cache_dir=compiler.cache_dir)
  payload['operators'][0]['relocatable'] = False
  with pytest.raises(ValueError, match='compiler definition directory'):
    cache.restore_requests(CompileRequestCollector(), payload, cache_dir=compiler.cache_dir)
  payload['operators'][0]['relocatable'] = True
  monkeypatch.chdir(payload['operators'][0]['compiler']['cwd'])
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
  monkeypatch.setattr(_schema_bridge, '_materialize', lambda rows, build: (0, ()))
  _schema_bridge.bind_manifest_registrations(staged)
  assert _schema_bridge._registrations == staged
  assert cache.load_native_manifest(packet, manifest) == staged
  key = next(iter(staged))
  clone = json.loads(json.dumps(packet))
  bridges = clone['operators'][0]['bridges']
  bridges.append(dict(bridges[0], name='another'))
  mixed = cache.load_native_manifest(clone, manifest)
  assert mixed[key] is staged[key]
  assert mixed[key[0], 'another'].operator is staged[key].operator
  assert loads == [library]
  bridges[0]['_implementation'] = 'conflicting'
  with pytest.raises(cache.NativeManifestInUse):
    cache.load_native_manifest(clone, manifest)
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


def _make_binding_example():
  @T.jit(out_idx=[1])
  def factory(n):
    def copy(x: T.Tensor((n,), (1,), T.float32),
             y: T.Tensor((n,), (1,), T.float32, access='output')):
      T.store(y[:], T.load(x[:]))
    return T.template(copy)
  return factory


def test_discovery_reuses_only_verified_explicit_dsl_calls(tmp_path, monkeypatch):
  import torch
  from vecops import _precompile, _schema_bridge
  from vecops.graph.template_cache import TemplateStore
  from vecops.language._binding_recipe import DiscoveryBindings

  monkeypatch.setattr(_schema_bridge, '_registrations', {})
  store = TemplateStore(tmp_path / 'templates')
  store.runtime_installation = ('test-generation',)
  def collect(n):
    with collect_compile_requests() as collector:
      collector.bindings = DiscoveryBindings(store)
      _make_binding_example()._explicit_binding((n,))(torch.empty(n), torch.empty(n))
    assert len(collector) == 1
    return collector
  first = collect(32)
  assert first.factory_calls == 1
  _precompile._materialize_requests(first.requests, 1)
  first.bindings.publish(cache.export_requests(first))
  assert store.writes == 1
  _schema_bridge._registrations.clear()
  again = collect(32)
  assert again.factory_calls == 0 and again.bindings.hits == 1
  assert again.requests[0].key[1:] == first.requests[0].key[1:]
  assert collect(64).factory_calls == 1
  store.runtime_installation = ('other-generation',)
  assert collect(32).factory_calls == 1


def test_manifest_batch_verification_is_transactional(tmp_path, monkeypatch):
  from vecops import _artifact_identity as artifacts, _identity
  from vecops._watch import content_hash

  files = [tmp_path / name for name in ('a.so', 'b.so')]
  for path in files:
    path.write_bytes(path.name.encode())
  entries = [(p.name, content_hash(p)) for p in files]
  proofs = {}
  cpus = os.sched_getaffinity(0) if hasattr(os, 'sched_getaffinity') else {0, 1}
  monkeypatch.setattr(_identity, 'reader_budget', lambda: (2, cpus))
  with pytest.raises(ValueError, match='artifact changed'):
    artifacts.verify_batch(tmp_path, [entries[0], ('b.so', entries[0][1])], proofs, {})
  assert not proofs
  with pytest.raises(ValueError, match='inconsistent'):
    artifacts.verify_batch(tmp_path, [entries[0], ('a.so', entries[1][1])], proofs, {})
  assert not proofs
  with pytest.raises(ValueError, match='outside'):
    artifacts.verify_batch(tmp_path, [('../x.so', entries[0][1])], proofs, {})
  assert not proofs
  result = artifacts.verify_batch(tmp_path, [*entries, *entries], proofs, {})
  assert result == {p.name: p for p in files} and set(proofs) == set(files)


def test_declaration_batch_and_region_fallback(tmp_path, monkeypatch):
  import torch
  from vecops import _precompile, _schema_bridge
  from vecops.graph.template_cache import TemplateStore
  from vecops.language._binding_recipe import DiscoveryBindings

  monkeypatch.setattr(_schema_bridge, '_registrations', {})
  store = TemplateStore(tmp_path / 'templates', identity='first')
  store.runtime_installation = ('generation',)
  def collect():
    _schema_bridge._registrations.clear()
    with collect_compile_requests() as collector:
      collector.bindings = DiscoveryBindings(store)
      for n in (16, 80):
        _make_binding_example()._explicit_binding((n,))(torch.empty(n), torch.empty(n))
    return collector
  first = collect()
  _precompile._materialize_requests(first.requests, 1)
  first.bindings.publish(cache.export_requests(first))
  assert store.writes == 2
  assert len(store.load("declarations-" + first.bindings._trace)["rows"]) == 2
  for test in ('first', 'changed', 'invalid'):
    store.identity = test
    if test == 'invalid':
      store.save('declarations-' + DiscoveryBindings(store)._trace,
                 dict(generation=first.bindings.generation, rows=[]))
    again = collect()
    assert again.bindings.restores == 1
    assert again.factory_calls == 0 and again.bindings.hits == 2
    assert [r.key[1:] for r in again.requests] == [r.key[1:] for r in first.requests]
    again.bindings.publish(cache.export_requests(again))
    assert store.load('declarations-' + again.bindings._trace)['rows']
