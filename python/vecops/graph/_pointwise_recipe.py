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


def contract(tape, execution, parallelism, vector_token, borrow_outputs, native_donation, *,
             registry=None, _resolved_policy=None):
  policy = (_policy(parallelism, vector_token, borrow_outputs, native_donation, registry)
            if _resolved_policy is None else _resolved_policy)
  def arguments(instruction, name):
    if name in {'vecops_comm::run','vecops_comm::consume'}:
      from vecops.distributed._template import describe
      return (describe(name,instruction.arguments[0]),*instruction.arguments[1:])
    return instruction.arguments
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
  return hashlib.sha256(repr((2, instructions, tensors, *policy)).encode()).hexdigest()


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

    if (installation := runtime_cache_identity()) is not None:
      try:
        packet = export_requests(collector, native_only=True)
        if manifest := export_native_manifest(collector, packet):
          recipe['native'] = dict(generation=installation[3], packet=packet, manifest=manifest)
      except (OSError, KeyError, ValueError, TypeError, RuntimeError, ImportError):
        pass  # The logical recipe remains useful with ordinary preparation.
  return recipe


def _restore_native(payload, schemas):
  from vecops._build_session import build_frontier
  from vecops._installation import runtime_cache_identity
  from vecops._prepare_cache import load_native_manifest
  from vecops import _schema_bridge as bridge

  missing = {key for key in schemas if key not in bridge._registrations}
  if not missing:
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
