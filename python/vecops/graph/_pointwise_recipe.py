# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Relocatable pointwise lowering decisions; native bindings remain local."""
import hashlib
from ._torch_effects import EFFECTS_VERSION


def _policy(parallelism, vector_token, borrow_outputs, native_donation, registry):
  from vecops._identity import implementation_identity
  from vecops._installation import runtime_cache_identity
  from vecops.language._compiler.environment import registry_fingerprint

  installation = runtime_cache_identity()
  # Source tracing and manifest restore must use the same interpretation of
  # the installed runtime. The latter already uses the receipt implementation.
  implementation = installation[2] if installation is not None else implementation_identity()
  return (EFFECTS_VERSION, parallelism, vector_token, borrow_outputs, native_donation, implementation,
          registry_fingerprint() if registry is None else registry)


def policy_digest(policy):
  return hashlib.sha256(repr((1, policy)).encode()).hexdigest()


def contract(program, policy):
  return hashlib.sha256(repr((program, policy)).encode()).hexdigest()



class _Binding:
  _graph_artifact_prepared=True

  def __init__(self, function, specs):
    self.function,self.specs=function,specs

  def explicit_torch_binding(self):
    return self.function,self.specs


def export(key, pointwise, inplace, collector=None):
  from ._template import encode
  rows=[]
  for ordinal,(compiled,a,b,output,alpha) in pointwise.items():
    function,specs=compiled.explicit_torch_binding()
    schema=function._schema
    rows.append([ordinal,schema.name,schema.overload_name,str(schema),encode(specs),
                 encode(a),encode(b),encode(output),alpha,
                 encode(inplace.get(ordinal))])
  recipe = dict(version=1, contract=key, rows=rows)
  if collector:
    from vecops._installation import runtime_cache_identity
    from vecops._prepare_cache import export_native_manifest, export_requests

    try:
      installation = runtime_cache_identity()
      if installation is not None:
        packet = export_requests(collector, native_only=True)
        if manifest := export_native_manifest(collector, packet):
          recipe['native'] = dict(generation=installation[3], packet=packet, manifest=manifest)
      if 'native' not in recipe:
        # The JIT has no generation manifest. Carry the checked source
        # declarations so a new process can reopen the exact missing bridges.
        recipe['declarations'] = export_requests(collector)
    except (OSError, KeyError, ValueError, TypeError, RuntimeError, ImportError):
      pass  # An unexportable operator will be selected again on demand.
  return recipe


def _restore_native(payload, schemas):
  from vecops._build_session import build_frontier
  from vecops._installation import runtime_cache_identity
  from vecops._prepare_cache import load_native_manifest
  from vecops import _schema_bridge as bridge

  missing = {key for key in schemas if key not in bridge._registrations
             or not bridge._registrations[key].materialized}
  if not missing:
    return
  if declarations := payload.get('declarations'):
    import torch
    from vecops._precompile import CompileRequestCollector, _load_cached_requests
    from vecops._prepare_cache import restore_requests

    collector, staged = CompileRequestCollector(), {}
    restore_requests(collector, declarations, staged=staged)
    if not missing <= staged.keys():
      raise ValueError('incomplete pointwise declaration table')
    selected = {key: staged[key] for key in missing}
    for key, (_, registration, _) in selected.items():
      schema = bridge._torch_schema(key[1], registration.kernel_def, spec_order=registration.spec_order)
      if key[0] + '::' + schema != schemas[key]:
        raise ValueError('pointwise source schema changed')
    if _load_cached_requests(collector.requests, torch.get_num_threads()):
      raise ValueError('pointwise artifact unavailable')
    bridge.publish_restored_registrations(selected)
    bridge._materialize(tuple(row[1] for row in selected.values()), build=False)
    return
  manifest = payload.get('native')
  if manifest is None or (installation := runtime_cache_identity()) is None:
    return
  if manifest['generation'] != installation[3]:
    return
  with build_frontier('pointwise-manifest-load', validate=False, registrations=len(missing)):
    registrations = load_native_manifest(manifest['packet'], manifest['manifest'], required_bridges=missing)
    for (library, name), registration in registrations.items():
      schema = bridge._torch_schema(name, registration.kernel_def, spec_order=registration.spec_order)
      if library + '::' + schema != schemas[library, name]:
        raise ValueError('pointwise manifest schema changed')
    bridge.bind_manifest_registrations(registrations)


def restore(payload, key, instruction_count, *, verified_parent=False):
  if not isinstance(payload,dict) or payload.get('version')!=1 or payload.get('contract')!=key:
    return None
  from ._template import decode
  from ._replay import _native_owners
  import torch
  pointwise,inplace={},{}
  try:
    schemas = {}
    ordinals = set()
    for ordinal,name,overload,schema,specs,a,b,output,alpha,alias in payload['rows']:
      if type(ordinal)is not int or not 0<=ordinal<instruction_count or ordinal in ordinals:
        raise ValueError('invalid pointwise recipe ordinal')
      ordinals.add(ordinal)
      namespace,op=name.split('::')
      if namespace != 'vecops_language' or overload:
        raise ValueError('untracked pointwise overload')
      if schemas.setdefault((namespace, op), schema) != schema:
        raise ValueError('inconsistent pointwise schema')
      pointwise[ordinal] = (namespace, op, schema, decode(specs), decode(a), decode(b), decode(output), alpha)
      if alias is not None:inplace[ordinal]=decode(alias)
    if verified_parent:
      _restore_native(payload, schemas)
    for ordinal,(namespace,op,schema,specs,a,b,output,alpha) in pointwise.items():
      function=getattr(getattr(getattr(torch.ops,namespace),op),'default')
      if str(function._schema)!=schema:raise ValueError('pointwise schema changed')
      pointwise[ordinal]=(_Binding(function,specs),a,b,output,alpha)
    # Require published, current native registration owners before accepting
    # a recipe; an op name by itself is never evidence of a native binding.
    _native_owners((x[0].function for x in pointwise.values()),{})
  except (KeyError,ValueError,TypeError,AttributeError,RuntimeError,ImportError,OSError):
    return None
  return pointwise,inplace
